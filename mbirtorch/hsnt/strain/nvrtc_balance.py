"""The projection of a strain field onto the strains in equilibrium, with CUDA kernels compiled at run time.

    balance = FastBalance(fill, nu)
    strain, info = balance.project(y, tol=1e-8, iters=2000)

Make a new FastBalance whenever the fills or the metric's weights w change. It takes a few milliseconds.

The arrays are (y, x, z), so x runs along axis 1. The strain's components are xx, yy, zz at the voxel centres and xy, yz, zx at the voxel edges.
The displacement z has the components x, y, z on the voxel faces normal to them. Entry v of a component is the face between voxel v and the next
one along the component's axis. All neighbours wrap around the grid's sides.

The strain nearest to y in the metric is y - M^-1 G^T z, where K z = G y and K = G M^-1 G^T. K is the stiffness of an elastic body whose stiffness
at each location is fill^2 / w. Conjugate gradients solve for z in single precision, with a multigrid cycle as the preconditioner. The strain itself is
kept in double precision. When the residual has fallen by the factor DROP, the strain takes the z found so far, and the next z starts from the
strain's own forces. So the strain's forces reach any tolerance that double precision allows. The solve ends early when nothing but rounding errors is
left of the forces."""
import ctypes
import gc
import math

import torch
import torch.nn.functional as F

from mbirtorch.hsnt.strain import nvrtc

BRICK = (2, 4, 16)         # voxels along the three axes of a brick. A block of threads works on one brick.
STEPS = 4                  # smoothing steps before and after the visit to the coarser grid, on the finest grid
COARSE_STEPS = 4           # ... and on the coarser grids
RATIO = 30.0               # the smoothing damps the eigenvalues between the largest one and the largest one over this
LAST_SIDE = 8              # grids with at most this many voxels a side have no coarser grid
LAST_STEPS = 16            # smoothing steps of the solve on the coarsest grid
LAST_RATIO = 60.0          # ... and their ratio
NEAR_POWER = 0.5           # a coarse face counts in the interpolation by its stiffness to this power
SIDE_WEIGHT = 0.25         # the weight of the farther coarse face across the component's axis in the interpolation
COARSE_GAIN = 2.0          # the stiffness of a coarse grid over the mean of the finer one's, because its voxels are twice as large
DIAG_FLOOR = 1e-12         # faces whose stiffness over that of full material is below this do not move
DROP = 1e-3                # the residual is made anew in double precision each time it has fallen by this factor
ROUNDING = 1.0             # forces below this many times 2^-52 of the norm of the terms that they are sums of are rounding errors
LOOK_SHARE = 0.7           # the share of the iterations predicted to remain that run before the next look at the residual
LOOK_MOST = 2              # ... and at most this many
GATHER = 64                # partial sums in the first of the two stages of a sum over the bricks

SOURCE = r'''
typedef long long idx;
#define THREADS (BI * BJ * BK)
// MU and LAM are the elastic constants in double precision. The kernels in single precision round them.

// A voxel: its number, the number of voxels, and the steps to the next and the last voxel along x, y and z.
struct Site { idx at, N, p[3], m[3]; };
__device__ __forceinline__ Site site_of(int n, int i, int j, int k)
{
    Site s; idx q = n;
    s.at = (i * q + j) * q + k; s.N = q * q * q;
    s.p[0] = j < n - 1 ? q : q - q * q;  s.p[1] = i < n - 1 ? q * q : q * q - s.N;  s.p[2] = k < n - 1 ? 1 : 1 - q;
    s.m[0] = j ? -q : q * q - q;         s.m[1] = i ? -q * q : s.N - q * q;         s.m[2] = k ? -1 : q - 1;
    return s;
}
// The voxel (i, j, k) of this thread in the brick that its block works on. here is false outside the grid.
#define VOXEL(n) int brick_ = list[blockIdx.x], t_ = threadIdx.x, nk_ = ((n) + BK - 1) / BK, nj_ = ((n) + BJ - 1) / BJ; \
    int k = brick_ % nk_ * BK + t_ % BK, j = brick_ / nk_ % nj_ * BJ + t_ / BK % BJ, i = brick_ / nk_ / nj_ * BI + t_ / (BK * BJ); \
    bool here = i < (n) && j < (n) && k < (n);

__device__ __forceinline__ int first(int e) { return e == 1 ? 1 : 0; }       // the two axes of the shears xy, yz, zx
__device__ __forceinline__ int second(int e) { return e == 0 ? 1 : 2; }
__device__ __forceinline__ int axis_of(int a) { return a == 0 ? 1 : a == 1 ? 0 : 2; }     // the array axis of x, y, z

// The sum of value over the block's threads.
__device__ __forceinline__ double block_sum(double value, double* room)
{
    room[threadIdx.x] = value; __syncthreads();
    for (int h = THREADS / 2; h; h >>= 1) { if (threadIdx.x < h) room[threadIdx.x] += room[threadIdx.x + h]; __syncthreads(); }
    return room[0];
}
#define SUM_TO(value, part) { __shared__ double room_[THREADS]; double s_ = block_sum(value, room_); if (!threadIdx.x) (part)[blockIdx.x] = s_; }

// f = K z at the three faces of a voxel, and the diagonal d of K. c holds the stiffness of the cells and of the xy, yz and zx edges.
// Its last part holds the cells' stiffness against a change of volume (LAM). Returns false where no location with material touches the faces.
__device__ __forceinline__ bool stiffness_product(const float* z, const float* c, const Site& s, float* f, float* d)
{
    const float mu = (float)(MU), lam = (float)(LAM), *cc = c + s.at;
    float c0 = cc[0], l0 = cc[4 * s.N], cn[3], ln[3], e0[3], em[3][2], any = c0;
    for (int a = 0; a < 3; ++a) { cn[a] = cc[s.p[a]]; ln[a] = cc[4 * s.N + s.p[a]]; any += cn[a]; f[a] = 0; d[a] = 0; }
    for (int e = 0; e < 3; ++e) {
        const float* ce = cc + (1 + e) * s.N;
        e0[e] = ce[0]; em[e][0] = ce[s.m[first(e)]]; em[e][1] = ce[s.m[second(e)]];
        any += e0[e] + em[e][0] + em[e][1];
    }
    if (!(any > 0)) return false;
    for (int a = 0; a < 3; ++a) d[a] = 2 * mu * (c0 + cn[a]) + lam * (l0 + ln[a]);
    for (int e = 0; e < 3; ++e) { d[first(e)] += mu * (e0[e] + em[e][1]); d[second(e)] += mu * (e0[e] + em[e][0]); }
    if (!z) return true;
    const float *Z[3] = {z + s.at, z + s.N + s.at, z + 2 * s.N + s.at};
    if (c0 > 0) {
        float t[3];
        for (int a = 0; a < 3; ++a) t[a] = Z[a][0] - Z[a][s.m[a]];
        float tr = l0 * lam * (t[0] + t[1] + t[2]);
        for (int a = 0; a < 3; ++a) f[a] += c0 * 2 * mu * t[a] + tr;
    }
    for (int a = 0; a < 3; ++a) if (cn[a] > 0) {
        float own = 0, tr = 0;
        for (int b = 0; b < 3; ++b) { float t = Z[b][s.p[a]] - (a == b ? Z[b][0] : Z[b][s.p[a] + s.m[b]]); tr += t; if (a == b) own = t; }
        f[a] -= cn[a] * 2 * mu * own + ln[a] * lam * tr;
    }
    for (int e = 0; e < 3; ++e) {
        int a = first(e), b = second(e);
        if (e0[e] > 0) { float t = mu * e0[e] * (Z[a][s.p[b]] - Z[a][0] + Z[b][s.p[a]] - Z[b][0]); f[a] -= t; f[b] -= t; }
        if (em[e][1] > 0) f[a] += mu * em[e][1] * (Z[a][0] - Z[a][s.m[b]] + Z[b][s.m[b] + s.p[a]] - Z[b][s.m[b]]);
        if (em[e][0] > 0) f[b] += mu * em[e][0] * (Z[a][s.m[a] + s.p[b]] - Z[a][s.m[a]] + Z[b][0] - Z[b][s.m[a]]);
    }
    return true;
}

// ---- one grid

// q = K p, and the sum of p q.
extern "C" __global__ void product(const int* list, const float* p, const float* c, float* q, double* part, int n)
{
    VOXEL(n)
    double sum = 0;
    if (here) {
        Site s = site_of(n, i, j, k);
        float f[3], d[3];
        stiffness_product(p, c, s, f, d);
        for (int a = 0; a < 3; ++a) { q[a * s.N + s.at] = f[a]; sum += (double)f[a] * p[a * s.N + s.at]; }
    }
    SUM_TO(sum, part)
}

// One smoothing step for K x = b: y becomes x + keep (x - y) + gain (b - K x) / diagonal. A null x is zero. fresh takes y as zero.
// If part is given, it gets the sum of b y.
extern "C" __global__ void smooth(const int* list, const float* x, const float* b, const float* c, float* y, double* part, int n, float keep, float gain, int fresh)
{
    VOXEL(n)
    double sum = 0;
    if (here) {
        Site s = site_of(n, i, j, k);
        float f[3], d[3];
        stiffness_product(x, c, s, f, d);
        for (int a = 0; a < 3; ++a) {
            idx to = a * s.N + s.at;
            float v = 0;
            if (d[a] > FLOOR) {
                float r = b[to], u = x ? x[to] : 0.0f;
                v = u + gain * (r - f[a]) / d[a];
                if (keep != 0) v += keep * (u - (fresh ? 0.0f : y[to]));
                sum += (double)r * v;
            }
            y[to] = v;
        }
    }
    if (part) SUM_TO(sum, part)
}

// The square root (or another power) of each face's stiffness over that of full material, and zero for the faces that do not move.
extern "C" __global__ void face_weight(const float* c, float* out, int n, float power)
{
    idx at = (idx)blockIdx.x * blockDim.x + threadIdx.x, q = n;
    if (at >= q * q * q) return;
    Site s = site_of(n, (int)(at / (q * q)), (int)(at / q % q), (int)(at % q));
    float f[3], d[3];
    stiffness_product(0, c, s, f, d);
    for (int a = 0; a < 3; ++a) out[a * s.N + at] = d[a] > FLOOR ? powf(d[a] / FULL, power) : 0.0f;
}

// ---- two grids. n is the finer grid's side and m the coarser one's. A grid with an odd side has no neighbours across its sides here.
__device__ __forceinline__ int wrap(int i, int n, bool around) { return i >= 0 && i < n ? i : !around ? -1 : i < 0 ? i + n : i - n; }

// The coarse faces near a fine face of component a and their weights: two along each axis.
struct Near { int t[3][2]; float w[3][2]; };
__device__ __forceinline__ Near near_of(int a, const int* q, int n, int m)
{
    Near o;
    bool around = !(n & 1);
    for (int ax = 0; ax < 3; ++ax) {
        int h = q[ax] >> 1, odd = q[ax] & 1;
        o.t[ax][0] = h;
        if (ax == axis_of(a)) { o.w[ax][0] = odd ? 1.0f : 0.5f; o.t[ax][1] = wrap(h - 1, m, around); o.w[ax][1] = odd ? 0.0f : 0.5f; }
        else { o.w[ax][0] = 1 - SIDE; o.t[ax][1] = wrap(odd ? h + 1 : h - 1, m, around); o.w[ax][1] = SIDE; }
        if (o.t[ax][1] < 0) { o.t[ax][1] = h; o.w[ax][1] = 0; }
    }
    return o;
}
// The sum of the coarse faces' weights near a fine face, and the sum of weight times v (if given).
__device__ __forceinline__ void from_coarse(const float* v, const float* weight, int a, const int* q, int n, int m, float& total, float& value)
{
    Near o = near_of(a, q, n, m);
    idx base = (idx)a * m * m * m;
    total = value = 0;
    for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y) {
        float w2 = o.w[0][x] * o.w[1][y];
        if (w2 == 0) continue;
        idx row = base + ((idx)o.t[0][x] * m + o.t[1][y]) * m;
        for (int z = 0; z < 2; ++z) if (o.w[2][z] != 0) { idx at = row + o.t[2][z]; float w = w2 * o.w[2][z] * weight[at]; total += w; if (v) value += w * v[at]; }
    }
}

// out = (b - K x) / (the sum of the coarse faces' weights near the face).
extern "C" __global__ void residual(const int* list, const float* x, const float* b, const float* c, const float* weight, float* out, int n, int m)
{
    VOXEL(n)
    if (!here) return;
    Site s = site_of(n, i, j, k);
    float f[3], d[3];
    int q[3] = {i, j, k};
    stiffness_product(x, c, s, f, d);
    for (int a = 0; a < 3; ++a) {
        idx to = a * s.N + s.at;
        float total = 0, none;
        if (d[a] > FLOOR) from_coarse(0, weight, a, q, n, m, total, none);
        out[to] = total > 0 ? (b[to] - f[a]) / total : 0.0f;
    }
}

// The transpose of the interpolation, after residual.
extern "C" __global__ void to_coarse(const int* list, const float* v, const float* weight, float* out, int n, int m)
{
    VOXEL(m)
    if (!here) return;
    idx M = (idx)m * m * m, N = (idx)n * n * n, at = ((idx)i * m + j) * m + k;
    int q[3] = {i, j, k};
    for (int a = 0; a < 3; ++a) {
        float own = weight[a * M + at], sum = 0;
        if (own > 0) {
            float w[3][4]; int t[3][4];
            for (int ax = 0; ax < 3; ++ax) for (int u = 0; u < 4; ++u) {
                bool along = ax == axis_of(a);
                t[ax][u] = wrap(2 * q[ax] + u - (along ? 0 : 1), n, !(n & 1));
                w[ax][u] = along ? (u == 1 ? 1.0f : u == 3 ? 0.0f : 0.5f) : u == 0 || u == 3 ? SIDE : 1 - SIDE;
                if (t[ax][u] < 0) w[ax][u] = 0;
            }
            for (int x = 0; x < 4; ++x) for (int y = 0; y < 4; ++y) {
                float w2 = w[0][x] * w[1][y], l = 0;
                if (w2 == 0) continue;
                const float* row = v + a * N + ((idx)t[0][x] * n + t[1][y]) * n;
                for (int z = 0; z < 4; ++z) if (w[2][z] != 0) l += w[2][z] * row[t[2][z]];
                sum += w2 * l;
            }
        }
        out[a * M + at] = own * sum;
    }
}

// x += the interpolation of the coarse v.
extern "C" __global__ void add_coarse(const int* list, const float* v, const float* weight, float* x, int n, int m)
{
    VOXEL(n)
    if (!here) return;
    idx N = (idx)n * n * n, at = ((idx)i * n + j) * n + k;
    int q[3] = {i, j, k};
    for (int a = 0; a < 3; ++a) {
        float total, value;
        from_coarse(v, weight, a, q, n, m, total, value);
        if (total > 0) x[a * N + at] += value / total;
    }
}

// The stiffness of the coarser grid's cells and edges: the mean of the finer one's over each one's surroundings, times gain.
extern "C" __global__ void coarsen(const float* c, float* out, int n, int m, float gain)
{
    idx M = (idx)m * m * m, N = (idx)n * n * n, at = (idx)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= M) return;
    int q[3] = {(int)(at / m / m), (int)(at / m % m), (int)(at % m)};
    for (int e = 0; e < 5; ++e) {                                        // the last part belongs to the cells, as the first
        bool off[3] = {false, false, false};
        if (e && e < 4) { off[axis_of(first(e - 1))] = true; off[axis_of(second(e - 1))] = true; }
        float sum = 0;
        for (int x = 0; x < 2 + off[0]; ++x) for (int y = 0; y < 2 + off[1]; ++y) for (int z = 0; z < 2 + off[2]; ++z) {
            int u[3] = {x, y, z}, t[3]; float w = 1;
            for (int ax = 0; ax < 3; ++ax) {
                t[ax] = wrap(2 * q[ax] + u[ax], n, !(n & 1));
                w *= t[ax] < 0 ? 0.0f : off[ax] && u[ax] != 1 ? 0.25f : 0.5f;
            }
            if (w > 0) sum += w * c[e * N + ((idx)t[0] * n + t[1]) * n + t[2]];
        }
        out[e * M + at] = gain * sum;
    }
}

// ---- the strain, in double precision. fill holds the fill of the cells and of the xy, yz and zx edges, zero without strain, and the cells' fill for LAM.
__device__ __forceinline__ double held(const double* fill, const double* w, int e, idx N, idx at)    // fill / w. A null w is the fill.
{
    return w ? fill[e * N + at] / w[(e ? 2 + e : 0) * N + at] : 1.0;
}

// c = fill^2 / w.
extern "C" __global__ void stiffness(const double* fill, const double* w, float* c, idx N)
{
    idx at = (idx)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= N) return;
    for (int e = 0; e < 5; ++e) { double f = fill[e * N + at]; c[e * N + at] = f > 0 ? (float)(f * held(fill, w, e % 4, N, at)) : 0.0f; }
}

// r = scale times the forces of the strain e at the faces, and the sum of the squared forces without scale. If terms is not zero, the sum is that
// of the squares of all the terms that the forces are sums of.
extern "C" __global__ void forces(const int* list, const double* e, const double* fill, float* r, double* part, int n, double scale, int terms)
{
    VOXEL(n)
    double sum = 0, squares = 0;
    if (here) {
        const double mu = MU, lam = LAM;
        Site s = site_of(n, i, j, k);
        const double *E = e + s.at, *g = fill + s.at;
        double f[3] = {0, 0, 0};
        const double* h = g + 4 * s.N;
        auto normal = [&](const double* X, double w, double l, int a) {
            for (int b = 0; b < 3; ++b) { double t = ((a == b ? 2 * mu * w : 0.0) + lam * l) * X[b * s.N]; squares += t * t; }
        };
        auto shear = [&](double t) { squares += 4 * mu * mu * t * t; };
        if (g[0] > 0) {
            double tr = h[0] * lam * (E[0] + E[s.N] + E[2 * s.N]);
            for (int a = 0; a < 3 && terms; ++a) normal(E, g[0], h[0], a);
            for (int a = 0; a < 3; ++a) f[a] += g[0] * 2 * mu * E[a * s.N] + tr;
        }
        for (int a = 0; a < 3; ++a) {
            const double* X = E + s.p[a]; double w = g[s.p[a]], l = h[s.p[a]];
            if (w > 0) f[a] -= w * 2 * mu * X[a * s.N] + l * lam * (X[0] + X[s.N] + X[2 * s.N]);
            if (w > 0 && terms) normal(X, w, l, a);
        }
        for (int q = 0; q < 3; ++q) {
            int a = first(q), b = second(q);
            const double *X = E + (3 + q) * s.N, *w = g + (1 + q) * s.N;
            double own = w[0] * X[0], last_b = w[s.m[b]] * X[s.m[b]], last_a = w[s.m[a]] * X[s.m[a]];
            f[a] += 2 * mu * (last_b - own);
            f[b] += 2 * mu * (last_a - own);
            if (terms) { shear(own); shear(own); shear(last_a); shear(last_b); }
        }
        for (int a = 0; a < 3; ++a) { r[a * s.N + s.at] = (float)(scale * f[a]); sum += f[a] * f[a]; }
    }
    SUM_TO(terms ? squares : sum, part)
}

// out = e - scale M^-1 G^T z at the locations with strain, and zero at the others. A null z is zero.
extern "C" __global__ void correct(const int* list, const double* e, const float* z, const double* fill, const double* w, double* out, int n, double scale)
{
    VOXEL(n)
    if (!here) return;
    Site s = site_of(n, i, j, k);
    const float *Z[3] = {z + s.at, z + s.N + s.at, z + 2 * s.N + s.at};
    if (fill[s.at] > 0) {
        double g = z ? scale * held(fill, w, 0, s.N, s.at) : 0.0;
        for (int a = 0; a < 3; ++a) { idx to = a * s.N + s.at; out[to] = e[to] - (z ? g * ((double)Z[a][0] - (double)Z[a][s.m[a]]) : 0.0); }
    } else for (int a = 0; a < 3; ++a) out[a * s.N + s.at] = 0;
    for (int q = 0; q < 3; ++q) {
        int a = first(q), b = second(q);
        idx to = (3 + q) * s.N + s.at;
        if (!(fill[(1 + q) * s.N + s.at] > 0)) { out[to] = 0; continue; }
        double t = z ? (double)Z[a][s.p[b]] - (double)Z[a][0] + (double)Z[b][s.p[a]] - (double)Z[b][0] : 0.0;
        out[to] = e[to] - (z ? 0.5 * scale * held(fill, w, 1 + q, s.N, s.at) * t : 0.0);
    }
}

// ---- conjugate gradients. sums holds the numbers named by the macros RS, OLD, PQ and RR.

// p = s + (RS / OLD) p, or p = s when OLD is zero.
extern "C" __global__ void cg_turn(const int* list, const float* s, float* p, const double* sums, int n)
{
    VOXEL(n)
    if (!here) return;
    float b = sums[OLD] > 0 ? (float)(sums[RS] / sums[OLD]) : 0.0f;
    idx N = (idx)n * n * n, at = ((idx)i * n + j) * n + k;
    for (int a = 0; a < 3; ++a) p[a * N + at] = s[a * N + at] + b * p[a * N + at];
}

// z += a p and r -= a q with a = RS / PQ, and the sum of r^2.
extern "C" __global__ void cg_step(const int* list, float* z, float* r, const float* p, const float* q, const double* sums, double* part, int n)
{
    VOXEL(n)
    double sum = 0;
    if (here) {
        float g = sums[PQ] > 0 ? (float)(sums[RS] / sums[PQ]) : 0.0f;
        idx N = (idx)n * n * n, at = ((idx)i * n + j) * n + k;
        for (int a = 0; a < 3; ++a) {
            idx to = a * N + at;
            z[to] += g * p[to];
            float v = r[to] - g * q[to];
            r[to] = v; sum += (double)v * v;
        }
    }
    SUM_TO(sum, part)
}

// Adds up count numbers in one partial sum per block.
extern "C" __global__ void gather(const double* part, double* out, int count)
{
    double sum = 0;
    for (idx at = (idx)blockIdx.x * THREADS + threadIdx.x; at < count; at += (idx)gridDim.x * THREADS) sum += part[at];
    SUM_TO(sum, out)
}
// sums[RS] moves to sums[OLD].
extern "C" __global__ void keep_old(double* sums) { sums[OLD] = sums[RS]; }
'''
NAMES = ('product', 'smooth', 'face_weight', 'residual', 'to_coarse', 'add_coarse', 'coarsen', 'stiffness', 'forces', 'correct', 'cg_turn', 'cg_step', 'gather',
         'keep_old')
RS, OLD, PQ, RR = range(4)                       # the places of the solver's sums: r s, the last r s, p K p and r r
THREADS = BRICK[0] * BRICK[1] * BRICK[2]


def chebyshev(top, ratio, steps):
    """The factors (keep, gain) of each smoothing step. Together the steps damp the eigenvalues between top / ratio and top."""
    centre, half = (top + top / ratio) / 2, (top - top / ratio) / 2
    rho = half / centre
    out = [(0.0, 1 / centre)]
    for _ in range(steps - 1):
        new = 1 / (2 * centre / half - rho)
        out.append((new * rho, 2 * new / half))
        rho = new
    return out


def flat(count):
    """The launch of one thread per number."""
    return (math.ceil(count / THREADS), 1, 1), (THREADS, 1, 1)


class Grid:
    """One grid of the multigrid cycle: the stiffness c of its cells and edges, its bricks with material and its work fields."""

    def __init__(self, K, c, finest):
        n = self.n = c.shape[1]
        self.c = c
        make = lambda: torch.zeros(3, n, n, n, device=c.device)
        weight = make()
        K.launch('face_weight', *flat(n ** 3), c, weight, n, NEAR_POWER)
        some = F.max_pool3d(weight.amax(0)[None, None], BRICK, ceil_mode=True)[0, 0] > 0
        self.list = some.reshape(-1).nonzero()[:, 0].to(torch.int32)
        self.bricks = (len(self.list), 1, 1), (THREADS, 1, 1)
        self.x, self.y = weight.zero_() if finest else make(), make()
        self.weight, self.b = (None, None) if finest else (weight, make())


class FastBalance:
    """The force balance of a body, and the projection of strains onto it. Its arrays stay on the GPU of the fills."""

    def __init__(self, fill, nu, w=None):
        """fill (4, n, n, n) holds the fill of the voxels and of the xy, yz and zx edges in double precision. It is zero at every location without
        strain. nu is Poisson's ratio. A body of several metals has fills (5, n, n, n): the first four hold the shear modulus over that of nu at a
        Young's modulus of one, and the last one holds each voxel's first Lame constant over that of nu. w (6, n, n, n) holds the metric's weight of each location, also in double precision. Without w, the metric
        is the strain energy, and each location's weight is its fill."""
        if not fill.is_cuda:
            raise ValueError('FastBalance needs the fills on a CUDA GPU')
        n = fill.shape[-1]
        if len(fill) == 4:
            fill = torch.cat([fill, fill[:1]])
        for what, x, parts in (('fills', fill, 5), ('weights w', w, 6)):
            if x is not None and (x.dtype != torch.float64 or x.shape != (parts, n, n, n) or x.device != fill.device):
                raise ValueError(f'FastBalance needs the {what} in double precision, of shape {(parts, n, n, n)} and on {fill.device}, '
                                 f'not {x.dtype} of shape {tuple(x.shape)} on {x.device}')
        self.device = fill.device
        with torch.cuda.device(self.device):
            self._build(fill.contiguous(), None if w is None else w.contiguous(), nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu)))

    def _build(self, fill, w, lam, mu):
        self.fill, self.w = fill, w
        n = self.n = fill.shape[1]
        full = 8 * mu + 2 * lam                                                 # the diagonal of K in full material
        self.K = nvrtc.compiled(SOURCE, NAMES, fast_math=True, BI=BRICK[0], BJ=BRICK[1], BK=BRICK[2], MU=repr(float(mu)), LAM=repr(float(lam)), FULL=f'{full!r}f',
                                FLOOR=f'{DIAG_FLOOR * full!r}f', SIDE=f'{SIDE_WEIGHT!r}f', RS=RS, OLD=OLD, PQ=PQ, RR=RR)
        # No eigenvalue of K over its diagonal exceeds that of a single cell or a single edge.
        most = lam * float((fill[4] / fill[0].clamp_min(torch.finfo(fill.dtype).tiny) * (fill[0] > 0)).max())
        self.top = max(4.0, 2 * (2 * mu + 3 * most) / (2 * mu + most))
        c = torch.empty(5, n, n, n, device=fill.device)
        self.K.launch('stiffness', *flat(n ** 3), self.fill, self.w, c, ctypes.c_longlong(n ** 3))
        self.grids = [Grid(self.K, c, True)]
        while self.grids[-1].n > LAST_SIDE:
            n = self.grids[-1].n
            m = (n + 1) // 2
            half = torch.empty(5, m, m, m, device=fill.device)
            self.K.launch('coarsen', *flat(m ** 3), self.grids[-1].c, half, n, m, COARSE_GAIN)
            self.grids.append(Grid(self.K, half, False))
        g = self.grids[0]
        self.r, self.z, self.p = (torch.zeros_like(g.x) for _ in range(3))
        self.part = torch.zeros(max(g.bricks[0][0], 1), dtype=torch.float64, device=fill.device)
        self.some, self.sums = (torch.zeros(k, dtype=torch.float64, device=fill.device) for k in (GATHER, 4))
        self.graph = None

    # ---- the kernels
    def _sum(self, place):
        """Adds up the bricks' sums in sums[place]."""
        count = len(self.grids[0].list)
        self.K.launch('gather', (GATHER, 1, 1), (THREADS, 1, 1), self.part, self.some, count)
        self.K.launch('gather', (1, 1, 1), (THREADS, 1, 1), self.some, self.sums[place:place + 1], GATHER)

    def _smooth(self, g, x, y, b, factors, zero, part=None):
        """Smoothing steps on the grid g from x, or from zero. y is the second field. Returns the field with the result and the other one."""
        for step, (keep, gain) in enumerate(factors):
            self.K.launch('smooth', g.bricks[0], g.bricks[1], g.list, None if zero and step == 0 else x, b, g.c, y,
                          part if step == len(factors) - 1 else None, g.n, keep, gain, int(zero and step == 1))
            x, y = y, x
        return x, y

    def _cycle(self, level, b, part=None):
        """One multigrid cycle for K x = b from zero. Returns the field with x and the grid's other field. part gets the bricks' sums of b x."""
        g = self.grids[level]
        if level == len(self.grids) - 1:
            return self._smooth(g, g.x, g.y, b, chebyshev(self.top, LAST_RATIO, LAST_STEPS), True, part)
        h = self.grids[level + 1]
        factors = chebyshev(self.top, RATIO, COARSE_STEPS if level else STEPS)
        x, y = self._smooth(g, g.x, g.y, b, factors, True)
        self.K.launch('residual', *g.bricks, g.list, x, b, g.c, h.weight, y, g.n, h.n)
        self.K.launch('to_coarse', *h.bricks, h.list, y, h.weight, h.b, g.n, h.n)
        coarse, _ = self._cycle(level + 1, h.b)
        self.K.launch('add_coarse', *g.bricks, g.list, coarse, h.weight, x, g.n, h.n)
        return self._smooth(g, x, y, b, factors, False, part)

    def _iterate(self):
        """One iteration of conjugate gradients on z, r and p."""
        g, K = self.grids[0], self.K
        s, q = self._cycle(0, self.r, self.part)
        self._sum(RS)
        K.launch('cg_turn', *g.bricks, g.list, s, self.p, self.sums, g.n)
        K.launch('product', *g.bricks, g.list, self.p, g.c, q, self.part, g.n)
        self._sum(PQ)
        K.launch('cg_step', *g.bricks, g.list, self.z, self.r, self.p, q, self.sums, self.part, g.n)
        self._sum(RR)
        K.launch('keep_old', (1, 1, 1), (1, 1, 1), self.sums)

    def _forces(self, e, scale, terms=False):
        """Sets r to scale times the forces of the strain e. Returns the norm of the forces, or with terms that of all the terms that they are sums
        of."""
        g = self.grids[0]
        self.K.launch('forces', *g.bricks, g.list, e, self.fill, self.r, self.part, g.n, ctypes.c_double(scale), terms)
        self._sum(RR)
        return math.sqrt(float(self.sums[RR]))

    def _correct(self, e, z, out, scale):
        g = self.grids[0]
        self.K.launch('correct', *g.bricks, g.list, e, z, self.fill, self.w, out, g.n, ctypes.c_double(scale))

    def _run(self, count):
        """Runs count iterations. The first call records them for the GPU, so that later ones need no work of the processor."""
        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            collects = gc.isenabled()
            gc.disable()                         # Python must not delete another solver's graph here, because CUDA then refuses the recording
            try:
                with torch.cuda.stream(_capture_stream()):
                    graph.capture_begin(capture_error_mode='thread_local')
                    try:
                        self._iterate()
                    finally:
                        graph.capture_end()
            finally:
                if collects:
                    gc.enable()
            self.graph = graph
        for _ in range(count):
            self.graph.replay()

    # ---- the projection
    def project(self, y, tol, iters):
        """Returns the strain in equilibrium that is nearest to y (6, n, n, n) in the metric, and a dict about the solve:
        iters          the iterations used
        rel_residual   the norm of the returned strain's forces over that of y's forces. It is NaN when y has a NaN or an infinity in the body.
        rounded        True when the forces came down to the rounding errors of double precision before rel_residual came down to tol
        The solve stops when rel_residual is at most tol, when the forces are rounding errors, or after iters iterations. The strain has the type of
        y. A strain in single precision has forces of its own from the rounding to that type, so its rel_residual can be above tol."""
        if y.shape != (6, self.n, self.n, self.n) or y.device != self.device:
            raise ValueError(f'project needs a strain of shape {(6, self.n, self.n, self.n)} on {self.device}, not {tuple(y.shape)} on {y.device}')
        with torch.cuda.device(self.device):
            return self._project(y, tol, iters)

    def _project(self, y, tol, iters):
        e = y.to(torch.float64).contiguous()
        out = torch.zeros_like(e)
        if not len(self.grids[0].list):
            return out.to(y.dtype), dict(iters=0, rel_residual=0.0, rounded=False)
        self._correct(e, None, out, 0.0)
        first = self._forces(out, 1.0)
        if first == 0 or not math.isfinite(first):
            return out.to(y.dtype), dict(iters=0, rel_residual=0.0 if first == 0 else math.nan, rounded=False)
        size = self._forces(out, 1 / first, terms=True) / first                 # r starts with norm 1, so single precision holds it
        least = ROUNDING * torch.finfo(torch.float64).eps * size
        self.sums.zero_(); self.z.zero_(); self.p.zero_()
        now = start = 1.0
        done, ahead, since = 0, 1, 0
        while now > tol and start > least and done < iters:
            goal = max(tol, DROP * start)
            count = min(ahead, iters - done)
            self._run(count)
            done, since = done + count, since + count
            now = math.sqrt(float(self.sums[RR]))
            if now <= goal or done == iters:
                self._correct(out, self.z, out, first)
                self.z.zero_()
                now = start = self._forces(out, 1 / first) / first
                since = 0
            elif now < start:
                left = math.log(now / goal) / math.log(start / now) * since
                ahead = min(max(1, int(LOOK_SHARE * left)), LOOK_MOST)
            else:
                ahead = 1
        rounded = tol < now <= least
        if y.dtype != torch.float64:
            out = out.to(y.dtype)
            now = self._forces(out.to(torch.float64), 1.0) / first
        return out, dict(iters=done, rel_residual=now, rounded=rounded)


_streams = {}


def _capture_stream():
    """The stream on which this process records its graphs, one for each GPU."""
    device = torch.cuda.current_device()
    if device not in _streams:
        _streams[device] = torch.cuda.Stream()
    return _streams[device]
