"""Ray-traced projection for strain tomography without stored matrices. FastTraced gives the rays of the package's RayTraced
(raytrace.py) to single precision. It finds the pieces of the rays inside the voxels again during each projection, in CUDA C++
kernels that are compiled at run time (nvrtc.py), so its memory does not grow with the number of pieces.

A projection follows every point ray through the voxels. The voxels' values lie next to each other in one small volume, and a voxel with a plane holds
a mark there that leads to its plane and its values in a table. A back-projection goes the other way: each voxel visits the point rays that can hit it.
So no two threads write to the same number.

FastTraced also projects volumes that differ from view to view (combined_fwd, combined_back and moments) for about the cost of one projection."""
import ctypes
import math
import weakref

import numpy as np
import torch

from . import nvrtc, raytrace
from .raytrace import (CUT_GRAD_MIN, CUT_MIN, CUT_TINY, PARALLEL_TOL, PATH_TIE, POINTS, STRIP_MIN, STRIP_SPAN_MIN,
                                            RayTraced)

CHANNELS = 4                    # the most volumes that one pass of the kernels projects
THREADS = 64                    # threads per block of the kernels
INPUTS_AT_ONCE = 40             # combined_back: the most input volumes that one pass sums (registers)
PIECES_PER_LAUNCH = 2 ** 30     # about how many pieces one launch of a kernel finds, so that no launch runs for seconds
VIEW_VOLUME_SHARE = 1 / 16      # combined_fwd and moments: the share of the GPU's memory for the volumes of the views that are projected together
COARSEN_BYTES = 2 ** 28         # coarse: about how much memory the grouping of its point rays takes at once
NUMBER_BYTES = 8                # the size of a double precision number and of a long integer
LEAST_EXTENT = 1e-20            # the least extent of a segment along a plane's normal that the kernels divide by, in voxels
SUMS_BYTES = 2 ** 28             # the memory of the paths of several metals while their point rays are sorted, at most
MOST_PLANES = 2 ** 23 - 3       # the marks that a single precision number that is not a number can hold
SHADOW_ROOM = 1e-3              # the room around a voxel's shadow on the detector, in distances between point rays
FAR = 1e30                      # a ray parameter past every volume
STEEP = 5e-3                    # where a ray crosses a voxel's face is found with more than single precision when its component across the face is smaller
STEEP_CUT = 0.05                # ... and the same limit in a voxel with a plane, where a small volume fraction enlarges the errors of the lengths
NEARLY = 2e-3                   # the derivative: a ray whose piece in a voxel extends less than this along the plane's normal may need double precision
DOUBT = 1e-5                    # a distance (in voxels) that is far above the rounding of single precision positions within a voxel
EDGE_TOL = 1e-11                # the derivative: distances (in voxels) below this count as zero. The rounding of positions in double precision is smaller
PROCESSOR_THREADS = 2048        # threads that one processor of an NVIDIA GPU holds at once (64 warps of 32)
FILLS = 16                      # the back-projection gives each voxel more threads until there are this many times the threads that the GPU holds
MOST_PARTS = 32                 # ... but at most this many threads per voxel, each of which sums a part of the views
BRICK = 4                       # the back-projection takes the voxels in cubes of this side, so that neighbouring threads read the same rays
WIDE, SLIM = 24, 24             # numbers per view in the double and in the single precision tables of a series
CODE_BITS = (1, 2, 4, 8, 16)    # the numbers of bits that can hold a point ray's ray within its pixel
WORD = 32                       # bits per stored word of those numbers

# The parts that all kernels share.
COMMON = r'''
typedef unsigned int uint;
typedef unsigned long long wide_uint;
#if Q == 1
typedef float vec;
#define HEAD(v) (v)
#elif Q == 2
typedef float2 vec;
#define HEAD(v) (v).x
#else
typedef float4 vec;
#define HEAD(v) (v).x
#endif
#define STOP 0xFF800001u                 // the mark of the layer of voxels around the box, where a ray ends. The marks are not numbers
#define MARK 0xFF800002u                 // the mark of the first voxel in the table of planes. The next ones follow
#define EACH(k, count) for (int k = 0; k < (count); k++)

__device__ __forceinline__ float lesser(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ float larger(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double lesser(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ double larger(double a, double b) { return fmax(a, b); }
__device__ __forceinline__ float size(float a) { return fabsf(a); }
__device__ __forceinline__ double size(double a) { return fabs(a); }
template <class R> __device__ __forceinline__ R within(R a, R lo, R hi) { return lesser(larger(a, lo), hi); }
__device__ __forceinline__ float channel(float v, int) { return v; }
__device__ __forceinline__ float channel(float2 v, int q) { return q ? v.y : v.x; }
__device__ __forceinline__ float channel(float4 v, int q) { return q == 0 ? v.x : q == 1 ? v.y : q == 2 ? v.z : v.w; }
__device__ __forceinline__ void set(float& v, int, float x) { v = x; }
__device__ __forceinline__ void set(float2& v, int q, float x) { if (q) v.y = x; else v.x = x; }
__device__ __forceinline__ void set(float4& v, int q, float x) { if (q == 0) v.x = x; else if (q == 1) v.y = x; else if (q == 2) v.z = x; else v.w = x; }

// The share of a segment on the material side of a plane, averaged over the plane's moves up to h each way. lo is the distance of the segment's
// lower end from the plane, d the segment's extent along the plane's normal, and turn is 1 / d. part is the length of the moves that lie between the
// segment's ends, divided by d. doubt says that the segment hardly extends along the normal and that an end of it lies near the edge of the moves. part
// jumps there, or nearly, and the rounding in single precision may decide it wrongly.
template <class R> __device__ __forceinline__ R strip(R lo, R d, R turn, R h, R& part, bool& doubt)
{
    R above = h - lo, hi = lo + d, below = hi + h;    // hi enters twice, and its rounding then cancels
    part = larger(lesser(lesser(2 * h, d), lesser(above, below)), (R)0) * turn;
    doubt = d < (R)NEAR_PLANE && lesser(size(above), size(below)) < d + (R)IN_DOUBT;
    return ((R)0.5 * part * (within(above, (R)0, d) + within(-h - lo, (R)0, d)) + within(h - hi, (R)0, 2 * h)) / (2 * h);
}

// raytrace.voxel_share: the share of a segment in the material of a cut voxel. span is the change of strip's share between an empty and a full voxel. The
// share's derivative with respect to the plane's offset is part / (2 h span), and exact_part finds part again where doubt is set. Distances along the plane's
// normal are counted from the voxel's corner that lies deepest in the material, so they stay exact in a nearly empty voxel. first is the distance of
// the segment's one end, and change that of the other end minus first. depth is the plane's distance from that corner, and end half the voxel's
// extent along the normal.
template <class R> __device__ __forceinline__ void voxel_share(R first, R change, R h, R depth, R end, R& share, R& span, R& part, bool& doubt)
{
    R lo = first + lesser(change, (R)0), d = larger(size(change), (R)LEAST_EXTENT), turn = 1 / d, unused;
    bool skip;
    R here = strip(lo - depth, d, turn, h, part, doubt), empty = strip(lo, d, turn, h, unused, skip), full = strip(lo - 2 * end, d, turn, h, unused, skip);
    span = larger(full - empty, (R)SPAN_MIN);
    share = within((here - empty) / span, (R)0, (R)1);
}

// voxel_share's part with the numbers that decide it in double precision. place is the signed distance from the plane of a point of the ray in or near the
// voxel. in and out are the lengths of the ray from the voxel's face to that point and from there to the other face, and along is the beam's component
// along the plane's normal. A ray on the upper edge of the plane's moves counts and one on the lower edge does not, as in RayTraced. So exactly one of
// two neighbouring rays has the derivative.
__device__ __forceinline__ float exact_part(double place, float in, float out, double along, double h)
{
    float turn = (float)along, a = -in * turn, b = out * turn, d = fmaxf(in + out, 0.0f) * fabsf(turn);
    if (d < (float)EDGE) return place <= h + EDGE && place > -h + EDGE;
    return fmaxf(fminf(fminf((float)(2 * h), d), fminf((float)(h - place) - fminf(a, b), (float)(h + place) + fmaxf(a, b))), 0.0f) / d;
}

// The position along the volume's axis i of the point ray at the detector position (row, chan), where its ray parameter is 0. RayTraced rounds it in
// the same order, so a ray that lies on a voxel's face there lies on it here.
__device__ __forceinline__ double position(const double* w, double row, double chan, int i)
{
    return __dadd_rn(__dmul_rn(row, w[3 + i]), __dadd_rn(__dmul_rn(chan, w[6 + i]), w[9 + i]));
}
'''

# How a point ray enters the box. It needs double precision, because a voxel's face can be nearly parallel to the ray.
ENTER = r'''
struct Entry { double x[3], in, out; int k[3]; };

// The detector's chip that holds a pixel. The chips are numbered row by row.
__device__ __forceinline__ int chip_of(int pixel) { return pixel / ACROSS * CHIPS / ACROSS * CHIPS + pixel % ACROSS * CHIPS / ACROSS; }

// The voxel along one axis that holds the position x, inside lo..hi.
__device__ __forceinline__ int cell(double x, int lo, int hi)
{
    int k = (int)floor(__dadd_rn(x, 0.5));
    return k < lo ? lo : k > hi ? hi : k;
}

// Where the point ray at the detector position (row, chan) enters and leaves the box lo..hi. Returns false when it misses the box.
__device__ __forceinline__ bool enter(const double* w, double row, double chan, const int* lo, const int* hi, Entry& e)
{
    bool hit = true;
    e.in = -FAR; e.out = FAR;
    EACH(i, 3) {
        double x = position(w, row, chan, i);
        double a = lo[i] - 0.5, b = hi[i] + 0.5, inv = w[12 + i];
        e.x[i] = x;
        if (inv == 0) hit = hit && x >= a && x <= b;
        else {
            a = (a - x) * inv; b = (b - x) * inv;
            e.in = fmax(e.in, fmin(a, b)); e.out = fmin(e.out, fmax(a, b));
        }
    }
    if (!(hit && e.out > e.in)) return false;
    EACH(i, 3) e.k[i] = cell(w[12 + i] == 0 ? e.x[i] : e.x[i] + e.in * w[i], lo[i], hi[i]);
    return true;
}
'''

# Writes the volumes that the projection reads: the box of voxels with a layer around it, and the values of the voxels with a plane.
FILL = COMMON + r'''
#if KIND == 1                                                        // sums of the inputs with the view's coefficients
__device__ __forceinline__ void values(const float* X, const float*, const float* C, long long f, int stride, float* out)
{
    EACH(q, Q) out[q] = 0;
    EACH(j, stride) { float x = X[f * stride + j]; EACH(q, Q) out[q] += C[q * stride + j] * x; }
}
#elif KIND == 3                                                      // the same for inputs with one value per BLOCK^3 voxels, times the volume E
__device__ __forceinline__ void values(const float* X, const float* E, const float* C, long long f, int stride, float* out)
{
    const long long m = WIDTH / BLOCK, at = (f / WIDTH / WIDTH / BLOCK * m + f / WIDTH % WIDTH / BLOCK) * m + f % WIDTH / BLOCK;
    const float v = E[f];
    EACH(q, Q) out[q] = 0;
    if (v != 0) EACH(j, stride) { float x = v * X[at * stride + j]; EACH(q, Q) out[q] += C[q * stride + j] * x; }
}
#elif KIND == 2                                                      // the volume times the powers 0 to 3 of the view's strain
__device__ __forceinline__ void values(const float* X, const float* E, const float* C, long long f, int stride, float* out)
{
    float s = 0, v = X[f];
    EACH(j, stride) s += C[j] * E[f * stride + j];
    EACH(q, Q) { out[q] = v; v *= s; }
}
#elif KIND == 4                                                      // how these change: E holds the strain's components and then their changes
__device__ __forceinline__ void values(const float* X, const float* E, const float* C, long long f, int stride, float* out)
{
    float s = 0, d = 0;
    EACH(j, stride / 2) { s += C[j] * E[f * stride + j]; d += C[j] * E[f * stride + stride / 2 + j]; }
    float v = X[f] * d;
    EACH(q, Q) { out[q] = (q + 1) * v; v *= s; }
}
#else
__device__ __forceinline__ void values(const float* X, const float*, const float*, long long f, int stride, float* out)
{
    EACH(q, Q) out[q] = X[f * stride + q];
}
#endif

// X (voxels, stride) are the inputs. C (views, rows of coefficients) holds what differs from view to view.
extern "C" __global__ void fill(const float* X, const float* E, const float* C, const unsigned char* seen, vec* vol, int stride, int rows, int n, int lo0,
                                int lo1, int lo2, int b0, int b1, int b2)
{
    long long size = (long long)b0 * b1 * b2, at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= size) return;
    int i = (int)(at / ((long long)b1 * b2)), j = (int)(at / b2 % b1), k = (int)(at % b2);
    vec v = {};
    if (i == 0 || j == 0 || k == 0 || i == b0 - 1 || j == b1 - 1 || k == b2 - 1) HEAD(v) = __uint_as_float(STOP);
    else {
        long long f = ((long long)(lo0 + i - 1) * n + (lo1 + j - 1)) * n + (lo2 + k - 1);
        if (!seen || seen[f]) {
            float out[Q];
            values(X, E, C + (long long)blockIdx.y * rows, f, stride, out);
            if (out[0] != out[0]) out[0] = __uint_as_float(0x7FC00000u);      // a value that is not a number must not look like a mark
            EACH(q, Q) set(v, q, out[q]);
        }
    }
    vol[blockIdx.y * size + at] = v;
}

// The values of the voxels with a plane (voxel, where), and their marks in the volumes.
extern "C" __global__ void mark(const float* X, const float* E, const float* C, const int* voxel, const int* where, vec* table, vec* vol, int stride,
                                int rows, int count, long long size)
{
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    float out[Q];
    values(X, E, C + (long long)blockIdx.y * rows, voxel[at], stride, out);
    vec v = {};
    EACH(q, Q) set(v, q, out[q]);
    table[(long long)blockIdx.y * count + at] = v;
    if (vol) ((uint*)(vol + blockIdx.y * size + where[at]))[0] = MARK + at;
}
'''

# The projection. A block follows the point rays of one or more pixels, one thread per point ray.
WALK = COMMON + ENTER + r'''
#define OUT (UNITS * RAYS)               // the rays that a block gives
#define PARTS (THREADS / OUT > 0 ? THREADS / OUT : 1)
#define PER_PART ((THREADS + PARTS - 1) / PARTS)

extern "C" __global__ void walk(const double* wides, const float* slims, const double* place, const vec* vols, long long size, const float4* planes,
                                const double* exact, const vec* tables, const vec* extras, int specials, const uint* codes, float* rays, int stride, int pixels, int lo0,
                                int lo1, int lo2, int hi0, int hi1, int hi2, int b1, int b2, float half, float weight)
{
    __shared__ float each[THREADS][Q], part[PARTS][OUT][Q], total[OUT][Q];
    __shared__ int ray_of[THREADS];
    const int view = blockIdx.y, id = threadIdx.x, lo[3] = {lo0, lo1, lo2}, hi[3] = {hi0, hi1, hi2};
    const float* s = slims + view * SLIM;
    const vec* vol = vols + (size > 0 ? view * size : 0);
    const vec* table = tables + (size > 0 ? (long long)view * specials : 0);
    const vec* extra = extras + (size > 0 ? (long long)view * specials : 0);
    for (int o = id; o < OUT; o += THREADS) EACH(q, Q) total[o][q] = 0;
    EACH(pass, PASSES) {
        const int k = pass * THREADS + id, own = PASSES > 1 ? 0 : k / POINT_RAYS, in = PASSES > 1 ? k : k % POINT_RAYS;
        const int unit = blockIdx.x * UNITS + own, r = in / SIDE, c = in % SIDE;
        const double* w = wides + (view * CHIPS * CHIPS + chip_of(unit)) * WIDE;
        bool on = own < UNITS && in < POINT_RAYS && unit < pixels;
        int mine = -1;
        float sum[Q];
        EACH(q, Q) sum[q] = 0;
        Entry e;
        if (on) {
#if GROUP
            uint word = codes[((long long)view * pixels + unit) * WORDS + in * BITS / 32];
            mine = own * RAYS + ((word >> (in * BITS % 32)) & ((1u << BITS) - 1));
#else
            mine = own * RAYS + (r / CELL) * CELLS + c / CELL;
#endif
            on = enter(w, place[unit / ACROSS * SIDE + r], place[unit % ACROSS * SIDE + c], lo, hi, e);
        }
        if (on) {
            float first[3], next[3], step[3], crossed[3] = {0, 0, 0};
            int jump[3];
            EACH(i, 3) {
                double inv = w[12 + i];
                bool up = inv > 0;
                first[i] = inv == 0 ? (float)FAR : (float)((e.k[i] + (up ? 0.5 : -0.5) - e.x[i]) * inv - e.in);
                next[i] = first[i];
                step[i] = s[12 + i];
                jump[i] = (i == 0 ? b1 * b2 : i == 1 ? b2 : 1) * (up ? 1 : -1);
            }
#if SPECIAL
            float from[3], rest[3];                                  // where the ray enters, from the middle of its first voxel, and what first leaves out
            EACH(i, 3) {
                double inv = w[12 + i];
                from[i] = (float)(e.x[i] + e.in * w[i] - e.k[i]);
                rest[i] = inv == 0 ? 0.0f : (float)((e.k[i] + (inv > 0 ? 0.5 : -0.5) - e.x[i]) * inv - e.in - first[i]);
            }
#endif
            int at = ((e.k[0] - lo0 + 1) * b1 + (e.k[1] - lo1 + 1)) * b2 + (e.k[2] - lo2 + 1);
            float t = 0;
            for (;;) {
                vec v = vol[at];
                uint bits = __float_as_uint(HEAD(v));
                float leave = fminf(next[0], fminf(next[1], next[2]));
                float length = leave - t;
                if (bits >= STOP) {
                    if (bits == STOP) break;
#if SPECIAL
                    int m = bits - MARK;
                    float4 plane = planes[2 * m], coef = planes[2 * m + 1];
                    float along = plane.x * s[0] + plane.y * s[1] + plane.z * s[2];
                    float ahead = fabsf(plane.x * s[6] + plane.y * s[7] + plane.z * s[8]);
                    float across = fabsf(plane.x * s[9] + plane.y * s[10] + plane.z * s[11]);
                    float h = fmaxf(half * fmaxf(ahead, across), (float)STRIP_LEAST);
                    // The ray's ends in this voxel are found again from its position near the voxel's middle, which has fewer digits to lose.
                    float normal[3] = {plane.x, plane.y, plane.z}, dist = 0, in = FAR, out = FAR;
                    bool steep = false;                              // whether the ray may cross a face that is nearly parallel to it
                    EACH(i, 3) {
                        float x = fmaf(t, s[i], -copysignf(crossed[i], s[i])) + (from[i] + t * s[3 + i]), y = x * s[15 + i];
                        in = fminf(in, s[18 + i] + y); out = fminf(out, s[18 + i] - y);
                        steep |= fabsf(s[i]) < (float)STEEP_CUT && 0.5f - fabsf(x) < 2 * fabsf(s[i]) + (float)IN_DOUBT;
                        dist += fabsf(normal[i]) * (0.5f + copysignf(x, x * normal[i]));
                    }
                    // A small error of the position is then a large one of the end. The crossings are found from the ray's start instead, and each sum and
                    // product is kept with its rounding error, which gives about twice the digits of single precision.
                    if (steep) {
                        in = FAR; out = FAR;
                        EACH(i, 3) if (s[15 + i] != 0) EACH(far, 2) {
                            const float k = crossed[i] - 1 + far, p = k * step[i], sum = first[i] + p, b = sum - first[i];
                            const float lost = (first[i] - (sum - b)) + (p - b) + fmaf(k, step[i], -p) + rest[i] + k * s[21 + i];
                            const float ahead = (sum - t) + lost;                      // from the ray's present point to the crossing
                            if (far) out = fminf(out, ahead); else in = fminf(in, -ahead);
                        }
                    }
                    length = fmaxf(in + out, 0.0f);
                    float share, span, part;
                    bool doubt;
                    voxel_share(dist - in * along, length * along, h, plane.w, 0.5f * (fabsf(plane.x) + fabsf(plane.y) + fabsf(plane.z)), share, span, part,
                                doubt);
                    vec x = table[m];
                    float plain = coef.x > 0 ? coef.x * share : 1.0f;                 // the part of the length that counts
#if MODE == 0
                    EACH(q, Q) sum[q] += length * plain * channel(x, q);
#else
                    if (doubt) {
                        const double* p = exact + 4 * m;
                        double turn = 0, up = 0, side = 0, where = -p[3];
                        EACH(i, 3) {
                            turn += p[i] * w[i]; up += p[i] * w[3 + i]; side += p[i] * w[6 + i];
                            where += p[i] * (e.x[i] - (e.k[i] + copysignf(crossed[i], s[i])));
                        }
                        double reach = fmax(HALF_STEP * fmax(fabs(up), fabs(side)), STRIP_LEAST);
                        part = exact_part(where + (e.in + t) * turn, in, out, turn, reach);
                    }
                    float slope = part / (2 * h * span);
                    float moved = coef.y + coef.z * share + coef.w * slope;            // ... and in the derivative
#if MODE == 1
                    EACH(q, Q) sum[q] += length * moved * channel(x, q);
#else
                    vec z = extra[m];
                    EACH(q, Q) sum[q] += length * (plain * channel(x, q) + (moved - plain) * channel(z, q));
#endif
#endif
#endif
                } else EACH(q, Q) sum[q] += length * channel(v, q);
                EACH(i, 3) if (next[i] <= leave) { crossed[i] += 1; next[i] = fmaf(crossed[i], step[i], first[i]); at += jump[i]; }
                t = leave;
            }
        }
        // The point rays' sums are added per ray in a fixed order, so that a projection gives the same bits each time.
        EACH(q, Q) each[id][q] = sum[q];
        ray_of[id] = mine;
        __syncthreads();
        for (int o = id; o < PARTS * OUT; o += THREADS) {
            float add[Q];
            EACH(q, Q) add[q] = 0;
            int p = o / OUT, out = o % OUT;
            for (int j = p * PER_PART; j < (p + 1) * PER_PART && j < THREADS; j++) if (ray_of[j] == out) EACH(q, Q) add[q] += each[j][q];
            EACH(q, Q) part[p][out][q] = add[q];
        }
        __syncthreads();
        for (int o = id; o < OUT; o += THREADS) EACH(q, Q) EACH(p, PARTS) total[o][q] += part[p][o][q];
        __syncthreads();
    }
    for (int o = id; o < OUT; o += THREADS) {
        int unit = blockIdx.x * UNITS + o / RAYS;
        if (unit < pixels) EACH(q, Q) rays[(((long long)view * pixels + unit) * RAYS + o % RAYS) * stride + q] = weight * total[o][q];
    }
}
'''

# The back-projection. Each thread takes one voxel and visits the point rays near its shadow on the detector.
GATHER = COMMON + r'''
extern "C" __global__ void gather(const double* wides, const float* slims, const double* place, const int* voxels, const float4* planes, const float* rays,
                                  const double* exact, const uint* codes, const float* C, const float* E, float* out, float* out2, int count, int views, int parts, int pixels, int n,
                                  int lo0, int lo1, int lo2, int hi0, int hi1, int hi2, int stride, int into, float half, float weight)
{
    long long which = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (which >= count) return;
    const int f = voxels[which], v0 = f / (n * n), v1 = f / n % n, v2 = f % n;
    const int turn_of = blockIdx.y, from = (long long)turn_of * views / parts, until = (long long)(turn_of + 1) * views / parts;   // the views that this thread sums
    const long long slot = LISTED || parts > 1 ? turn_of * (long long)count + which : f;                                      // the sums' place: by part and voxel of the list, or by voxel of the volume
    float sum[INPUTS];
    EACH(j, INPUTS) sum[j] = 0;
#if SPECIAL
    float4 plane = planes[2 * which], coef = planes[2 * which + 1];
    float end = 0.5f * (fabsf(plane.x) + fabsf(plane.y) + fabsf(plane.z));
#if MODE == 2
    float sum2[INPUTS];
    EACH(j, INPUTS) sum2[j] = 0;
#endif
#endif
    for (int view = from; view < until; view++) {
        const float* s = slims + view * SLIM;
        const double* w = wides + view * CHIPS * CHIPS * WIDE;               // the first chip's numbers. The chips differ in the origin alone
#if SPECIAL
        float along = plane.x * s[0] + plane.y * s[1] + plane.z * s[2];
        float ahead = plane.x * s[6] + plane.y * s[7] + plane.z * s[8];
        float across = plane.x * s[9] + plane.y * s[10] + plane.z * s[11];
        float h = fmaxf(half * fmaxf(fabsf(ahead), fabsf(across)), (float)STRIP_LEAST);
#if MODE > 0
        const double* p = exact + 4 * which;
        double turn = 0, up = 0, side = 0;
        EACH(k, 3) { turn += p[k] * w[k]; up += p[k] * w[3 + k]; side += p[k] * w[6 + k]; }
        const double reach = fmax(HALF_STEP * fmax(fabs(up), fabs(side)), STRIP_LEAST);
#endif
#endif
        float got[Q];
        EACH(q, Q) got[q] = 0;
#if SPECIAL && MODE == 2
        float got2[Q];
        EACH(q, Q) got2[q] = 0;
#endif
        for (int chip = 0; chip < CHIPS * CHIPS; chip++, w += WIDE) {
            const int top = chip / CHIPS * (POINT_ROWS / CHIPS), left = chip % CHIPS * (POINT_ROWS / CHIPS);     // the chip's first point rays
            double r = fma((double)v0, w[15], fma((double)v1, w[16], fma((double)v2, w[17], w[18])));
            double c = fma((double)v0, w[19], fma((double)v1, w[20], fma((double)v2, w[21], w[22])));
            double rf = floor(r), cf = floor(c);
            float dr = (float)(r - rf), dc = (float)(c - cf);                // the shadow's middle on the grid of point rays
            int r0 = (int)ceilf(dr - s[21]), r1 = (int)floorf(dr + s[21]), c0 = (int)ceilf(dc - s[22]), c1 = (int)floorf(dc + s[22]);
            int rb = (int)rf, cb = (int)cf;
            r0 = max(r0, top - rb); r1 = min(r1, top + POINT_ROWS / CHIPS - 1 - rb);
            c0 = max(c0, left - cb); c1 = min(c1, left + POINT_ROWS / CHIPS - 1 - cb);
            if (r0 > r1 || c0 > c1) continue;                                // the shadow lies beside this chip
            double middle = 0;                                               // the ray parameter of the voxel's middle
            if (s[23] != 0) middle = (v0 - w[9]) * w[0] + (v1 - w[10]) * w[1] + (v2 - w[11]) * w[2];
#if SPECIAL && MODE > 0
            const double row_part = r - rf, col_part = c - cf;
#endif
            for (int i = r0; i <= r1; i++) {
                const int row = rb + i;
                const float a = i - dr, x0 = a * s[12], x1 = a * s[13], x2 = a * s[14];
                for (int j = c0; j <= c1; j++) {
                    const float b = j - dc;
                    const float y0 = fmaf(b, s[15], x0), y1 = fmaf(b, s[16], x1), y2 = fmaf(b, s[17], x2);
                    float leave = fminf(s[18] - y0, fminf(s[19] - y1, s[20] - y2)), in = fminf(s[18] + y0, fminf(s[19] + y1, s[20] + y2));
                    if (!(leave + in > 0)) continue;
                    const int col = cb + j;
                    if (s[23] != 0) {                                      // the ends at faces that are nearly parallel to the ray need double precision
                        const int at[3] = {v0, v1, v2}, lo[3] = {lo0, lo1, lo2}, hi[3] = {hi0, hi1, hi2};
                        bool own = true;
                        EACH(k, 3) if (s[18 + k] == (float)FAR) {
                            const float room = 0.5f - fabsf((a * s[6 + k] + b * s[9 + k]) * STEP), near = fabsf(s[k]) + (float)IN_DOUBT;
                            if (room > near) continue;                     // the ray leaves the voxel through other faces
                            if (room < -near) { own = false; continue; }
                            const double x = position(w, place[row], place[col], k), inv = w[12 + k];
                            if (inv == 0) {                                // the ray never leaves its voxel along this axis: is it this one?
                                int m = (int)floor(__dadd_rn(x, 0.5));
                                m = m < lo[k] ? lo[k] : m > hi[k] ? hi[k] : m;
                                own = own && m == at[k] && x >= lo[k] - 0.5 && x <= hi[k] + 0.5;
                            } else {
                                const double e0 = (at[k] - 0.5 - x) * inv - middle, e1 = (at[k] + 0.5 - x) * inv - middle;
                                leave = fminf(leave, (float)fmax(e0, e1)); in = fminf(in, -(float)fmin(e0, e1));
                            }
                        }
                        if (!own || !(leave + in > 0)) continue;
                    }
                    const float length = leave + in;
                    const int local = row % SIDE * SIDE + col % SIDE;
                    const long long pixel = (long long)view * pixels + row / SIDE * ACROSS + col / SIDE;
#if GROUP
                    const uint word = codes[pixel * WORDS + local * BITS / 32];
                    const int own = (word >> (local * BITS % 32)) & ((1u << BITS) - 1);
#else
                    const int own = row % SIDE / CELL * CELLS + col % SIDE / CELL;
#endif
                    const float* y = rays + (pixel * RAYS + own) * stride;
#if SPECIAL
                    float share, span, part;
                    bool doubt;
                    voxel_share((a * ahead + b * across) * STEP - in * along + end, length * along, h, plane.w, end, share, span, part, doubt);
                    const float plain = coef.x > 0 ? coef.x * share : 1.0f;
#if MODE > 0
                    if (doubt) part = exact_part(((i - row_part) * up + (j - col_part) * side) * (2 * HALF_STEP) - p[3], in, leave, turn, reach);
                    const float moved = coef.y + coef.z * share + coef.w * part / (2 * h * span);
#endif
#if MODE == 1
                    const float entry = length * moved;
#else
                    const float entry = length * plain;
#endif
#if MODE == 2
                    const float entry2 = length * (moved - plain);
                    EACH(q, Q) got2[q] += entry2 * y[q];
#endif
#else
                    const float entry = length;
#endif
#if PACKED
                    const vec z = *(const vec*)y;
                    EACH(q, Q) got[q] += entry * channel(z, q);
#else
                    EACH(q, Q) got[q] += entry * y[q];
#endif
                }
            }
        }
#if POWERS                                                           // the derivative of the powers 1 to Q of the view's strain
        float strain = 0, power = 1, slope = 0;
        EACH(j, INPUTS) strain += C[view * into + j] * E[(long long)f * into + j];
        EACH(q, Q) { slope += (q + 1) * power * got[q]; power *= strain; }
        EACH(j, INPUTS) sum[j] += C[view * into + j] * slope;
#elif COMBINE
        EACH(q, Q) EACH(j, INPUTS) sum[j] += C[(view * Q_ALL + q) * into + j] * got[q];
#else
        EACH(q, Q) sum[q] += got[q];
#endif
#if SPECIAL && MODE == 2
        EACH(q, Q) sum2[q] += got2[q];
#endif
    }
    EACH(j, INPUTS) out[slot * into + j] += weight * sum[j];
#if SPECIAL && MODE == 2
    EACH(j, INPUTS) out2[slot * into + j] += weight * sum2[j];
#endif
}
'''

# Sorts each pixel's point rays by their paths through the material. The paths need double precision, because equal paths must stay equal.
SORT = COMMON + ENTER + r'''
#define BASE 0xFFF0000000000001ull       // the marks: this one for the layer around the box, and the next ones for the voxels with a plane

extern "C" __global__ void fill(const double* cut, wide_uint* vol, int n, int lo0, int lo1, int lo2, int b0, int b1, int b2)
{
    long long size = (long long)b0 * b1 * b2, at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= size) return;
    int i = (int)(at / ((long long)b1 * b2)), j = (int)(at / b2 % b1), k = (int)(at % b2);
    if (i == 0 || j == 0 || k == 0 || i == b0 - 1 || j == b1 - 1 || k == b2 - 1) { vol[at] = BASE; return; }
    double x = cut[((long long)(lo0 + i - 1) * n + (lo1 + j - 1)) * n + (lo2 + k - 1)];
    vol[at] = x == x ? __double_as_longlong(x) : 0x7FF8000000000000ull;
}

extern "C" __global__ void mark(const int* where, wide_uint* vol, int count)
{
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < count) vol[where[at]] = BASE + 1 + at;
}

// planes (count, 4) holds the unit normals and the offsets. Without a volume (vol), a path is the ray's length in the box. For the metals of one sample, one launch per
// metal adds its paths times weight to sums (views, pixels, POINT_RAYS), and the launch with finish sorts by them. sums is null for one metal.
extern "C" __global__ void sort(const double* wides, const float* slims, const double* place, const wide_uint* vol, const double* planes, uint* codes,
                                int pixels, int lo0, int lo1, int lo2, int hi0, int hi1, int hi2, int b1, int b2, double half, double* sums, double weight, int finish)
{
    __shared__ long long key[UNITS * POINT_RAYS];
    __shared__ int code[UNITS * POINT_RAYS];
    const int view = blockIdx.y, id = threadIdx.x, lo[3] = {lo0, lo1, lo2}, hi[3] = {hi0, hi1, hi2};
    const float* s = slims + view * SLIM;
    EACH(pass, PASSES) {
        const int k = pass * THREADS + id, own = PASSES > 1 ? 0 : k / POINT_RAYS, in = PASSES > 1 ? k : k % POINT_RAYS;
        const int unit = blockIdx.x * UNITS + own, r = in / SIDE, c = in % SIDE;
        if (own >= UNITS || in >= POINT_RAYS) continue;
        const double* w = wides + (view * CHIPS * CHIPS + chip_of(unit)) * WIDE;
        double total = 0;
        Entry e;
        if (unit < pixels && enter(w, place[unit / ACROSS * SIDE + r], place[unit % ACROSS * SIDE + c], lo, hi, e)) {
            if (!vol) total = e.out - e.in;
            else {
                double start[3], gap[3];
                float first[3], next[3], step[3], crossed[3] = {0, 0, 0};
                int jump[3], last = 3;
                EACH(i, 3) {
                    double inv = w[12 + i];
                    bool up = inv > 0;
                    start[i] = inv == 0 ? FAR : (e.k[i] + (up ? 0.5 : -0.5) - e.x[i]) * inv;
                    gap[i] = fabs(inv);
                    first[i] = inv == 0 ? (float)FAR : (float)(start[i] - e.in);
                    next[i] = first[i];
                    step[i] = s[12 + i];
                    jump[i] = (i == 0 ? b1 * b2 : i == 1 ? b2 : 1) * (up ? 1 : -1);
                }
                int at = ((e.k[0] - lo0 + 1) * b1 + (e.k[1] - lo1 + 1)) * b2 + (e.k[2] - lo2 + 1);
                wide_uint run = 0;                                     // the value of the voxels since the ray parameter since
                double since = e.in;
                float before[3] = {0, 0, 0};
                for (;;) {
                    const wide_uint v = vol[at];
                    if (v != run) {                                    // only here the crossing is found in double precision
                        double now = last == 0 ? fma(crossed[0] - 1.0, gap[0], start[0]) : last == 1 ? fma(crossed[1] - 1.0, gap[1], start[1])
                                   : last == 2 ? fma(crossed[2] - 1.0, gap[2], start[2]) : e.in;
                        if (run > BASE) {
                            const double* plane = planes + 4 * (run - BASE - 1);
                            double along = 0, ahead = 0, across = 0, dist = 0, end = 0;
                            EACH(i, 3) {
                                along += plane[i] * w[i]; ahead += plane[i] * w[3 + i]; across += plane[i] * w[6 + i]; end += 0.5 * fabs(plane[i]);
                                dist += plane[i] * (e.x[i] + since * w[i] - e.k[i] - (w[i] < 0 ? -(double)before[i] : (double)before[i]));
                            }
                            double h = fmax(half * fmax(fabs(ahead), fabs(across)), STRIP_LEAST), share, span, part;
                            bool doubt;
                            voxel_share(dist + end, (now - since) * along, h, plane[3] + end, end, share, span, part, doubt);
                            total += (now - since) * share;
                        } else if (run) total += (now - since) * __longlong_as_double(run);
                        if (v == BASE) break;
                        run = v; since = now;
                        EACH(i, 3) before[i] = crossed[i];
                    }
                    const float leave = fminf(next[0], fminf(next[1], next[2]));
                    EACH(i, 3) if (next[i] <= leave) { crossed[i] += 1; next[i] = fmaf(crossed[i], step[i], first[i]); at += jump[i]; last = i; }
                }
            }
        }
        if (sums && unit < pixels) total = sums[((long long)view * pixels + unit) * POINT_RAYS + in] += weight * total;
        // Equal paths keep the package's order of the point rays: ray after ray, and row after row within a ray.
        const int order = ((r / CELL * CELLS + c / CELL) * CELL + r % CELL) * CELL + c % CELL;
        key[own * POINT_RAYS + in] = (long long)rint(total / TIE) * POINT_RAYS + order;
    }
    if (!finish) return;
    __syncthreads();
    EACH(pass, PASSES) {
        const int k = pass * THREADS + id, own = PASSES > 1 ? 0 : k / POINT_RAYS, in = PASSES > 1 ? k : k % POINT_RAYS;
        if (own >= UNITS || in >= POINT_RAYS) continue;
        int rank = 0;
        const long long mine = key[own * POINT_RAYS + in];
        EACH(j, POINT_RAYS) rank += key[own * POINT_RAYS + j] < mine;
        code[own * POINT_RAYS + in] = rank / (POINT_RAYS / RAYS);
    }
    __syncthreads();
    for (int j = id; j < UNITS * WORDS; j += THREADS) {
        const int own = j / WORDS, unit = blockIdx.x * UNITS + own;
        if (unit >= pixels) break;
        uint word = 0;
        for (int i = 0, in = j % WORDS * (32 / BITS); i < 32 / BITS && in < POINT_RAYS; i++, in++) word |= (uint)code[own * POINT_RAYS + in] << (i * BITS);
        codes[((long long)view * pixels + unit) * WORDS + j % WORDS] = word;
    }
}
'''



def _one_name(device):
    """Returns the device with its number, so that 'cuda' and 'cuda:0' lead to the same tables."""
    device = torch.device(device)
    return torch.device('cuda', torch.cuda.current_device()) if device.type == 'cuda' and device.index is None else device


_geometries = weakref.WeakKeyDictionary()        # a base's MultiProjector -> the tables of its views (_series_tables)


class _Layout:
    """The even grid of point rays on the detector, which every pixel cuts into equal squares. cells is RayTraced's _cells, and pixel_rays the number of rays of
    a pixel. side is the number of point rays along a pixel, cell along a ray's cell, and across the number of pixels along the detector."""

    def __init__(self, cells, rays_of_pixel):
        rows, chans, w, self.cell = cells
        middle = np.unique(rows)                                 # the cells' positions along the detector
        self.cells = math.isqrt(rays_of_pixel)
        self.across = len(middle) // self.cells
        self.pixels, self.rays = self.across ** 2, rays_of_pixel
        if self.pixels * self.rays != len(rows):
            raise ValueError('FastTraced: the rays of the wrapped projector do not lie on an even grid')
        o = ((np.arange(self.cell) + 0.5) / self.cell - 0.5) * w
        self.place = (middle[:, None] + o[None, :]).reshape(-1)  # each point ray's position, computed as RayTraced computes it
        self.step = float(w / self.cell)
        self.side = self.cell * self.cells
        self.point_rays = self.side ** 2
        self.bits = next(b for b in CODE_BITS if 2 ** b >= self.rays)
        self.words = -(-self.point_rays * self.bits // WORD)
        self.units = max(1, THREADS // self.point_rays)          # the pixels of one block
        self.passes = -(-self.point_rays // THREADS)

    def defines(self):
        """Returns the compiler's macros for this layout."""
        return dict(CELL=self.cell, CELLS=self.cells, SIDE=self.side, RAYS=self.rays, POINT_RAYS=self.point_rays, ACROSS=self.across, BITS=self.bits,
                    WORDS=self.words, UNITS=self.units, PASSES=self.passes, THREADS=THREADS, POINT_ROWS=len(self.place), WIDE=WIDE, SLIM=SLIM,
                    FAR=repr(FAR), STRIP_LEAST=repr(STRIP_MIN), SPAN_MIN=repr(STRIP_SPAN_MIN), LEAST_EXTENT=repr(LEAST_EXTENT), TIE=repr(PATH_TIE),
                    STEP=f'{self.step!r}f', HALF_STEP=repr(0.5 * self.step), STEEP_CUT=repr(STEEP_CUT), EDGE=repr(EDGE_TOL), NEAR_PLANE=repr(NEARLY), IN_DOUBT=repr(DOUBT))


class JoinedGroups:
    """The groups of point rays that the projectors of one sample's metals share (join_groups)."""

    def __init__(self, projectors, weights):
        self.metals = [(p._copy(_leader=None, _tangent=False), float(w)) for p, w in zip(projectors, weights)]      # copies, so that no projector leads back to itself
        self._groups, self._geometry = {}, {}

    def _entry(self, s, device):
        """Finds the groups of series s when they are missing or when the geometry changed."""
        first = self.metals[0][0]
        geo = first._series_geometry(s)
        if s not in self._groups or self._geometry.get(s) != geo:
            self._groups[s], self._geometry[s] = first._sort(s, _one_name(device), self.metals), geo


def join_groups(projectors, weights):
    """Makes the FastTraced projectors of one sample's metals join the same point rays to a ray. Call it before their first projection. weights holds what a length of
    each metal takes out of the beam. A ray's transmission is the product of what the metals transmit, so its paths in the metals must belong to the same point rays.
    Each metal's own groups would join the point rays with a short path in one metal to those with a short path in another. The pieces of one metal
    (RayTraced.give_planes) take the groups of their whole sample."""
    first = projectors[0]
    if first.group_paths:
        if all(p._sample_cut is not None for p in projectors):
            sample = type(first)(first.base, first.points, first._sample_cut, None, first.move, group_paths=True)
            sample._mp.chip_moves = first._mp.chip_moves
            projectors, weights, pieces = [sample], [1.0], projectors
        else:
            pieces = projectors
        shared = JoinedGroups(projectors, weights)
        for p in pieces:
            p._leader = shared


class FastTraced(RayTraced):
    """RayTraced without stored matrices. Use it in place of RayTraced on a CUDA device, with the same arguments. Its rays are RayTraced's to single
    precision. with_tangent and on_the_fly change nothing here, because nothing is stored and tangent() costs as much as a projection.

    combined_fwd, combined_back and moments project volumes that differ from view to view. coarse() gives a cheaper copy for every kind of projector.
    With group_paths, each point ray's ray within its pixel is kept, and it is found again when the geometry changes. The copies that moved() makes read the
    same numbers."""

    def __init__(self, base, points=POINTS, cut=None, support=None, move=(0.0, 0.0, 0.0), with_tangent=False, on_the_fly=False,
                 group_paths=False, slope_fill=None, even=None):
        if RayTraced.point_rays.__module__ != raytrace.__name__:
            raise NotImplementedError('FastTraced finds its point rays itself, so it cannot follow a replaced RayTraced.point_rays. '
                                      'Use RayTraced for that')
        super().__init__(base, points, cut, support, move, with_tangent, False, group_paths, slope_fill, even)
        self._per_pixel = base.factor ** 2 if getattr(base, 'sub_rays', False) else 1        # the rays of a pixel
        self._layout_ = _Layout(self._cells, self._per_pixel)
        self._tables = {}             # what the kernels need of the cut and the support, shared with the copies
        self._group_geometry = {}     # group_paths: series -> the geometry of its groups, shared with the copies
        self._coarse_groups = {}      # group_paths: series -> the groups that coarse's copy takes from this one's
        self._fine = None             # in coarse's copies: the projector with all the point rays

    # ---- the copies ----
    def _copy(self, **changes):
        """Returns a copy that shares this projector's tables, with some attributes changed."""
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.__dict__.update(changes)
        return other

    def _rewrap(self, base):
        if base is self.base:
            return self
        other = type(self)(base, self.points, self.cut, self.support, self.move, self.with_tangent, False, self.group_paths, self.slope_fill, self.even)
        other._mp.chip_moves = self._mp.chip_moves
        other._given_planes, other._sample_cut = self._given_planes, self._sample_cut
        return other

    def with_q(self, Q):
        """Returns this projector for Q stacked volumes. The copy shares the tables."""
        return self if Q == self.Q else self._copy(Q=Q)

    def moved(self, t, cut=None, support=None):
        """Returns a FastTraced that sees the volume's content moved by t, as RayTraced.moved does."""
        other = type(self)(self.base, self.points, cut, support, tuple(m + float(v) for m, v in zip(self.move, t)),
                           self.with_tangent, False, self.group_paths)
        if self.group_paths:
            other._leader = self._leader or self
        return other

    def coarse(self, points):
        """Returns a cheaper copy with points x points point rays per ray. Its back is the adjoint of its fwd. With group_paths, its rays join point rays
        that lie where this projector's rays join theirs. Use it for the curvature inside a solve whose gradient and loss come from this projector."""
        if not 1 <= int(points) <= self.points:
            raise ValueError(f'FastTraced.coarse takes 1 to {self.points} point rays along each axis')
        if int(points) == self._fly_points:
            return self
        cells = self._cells[:3] + (self._cells[3] // self._fly_points * int(points),)
        return self._copy(_fly_points=int(points), _cells=cells, _layout_=_Layout(cells, self._per_pixel), _coarse_groups={},
                          _fine=self._fine or self)

    def tangent(self):
        """Returns the derivative of this projector's rays with respect to its cut, as RayTraced.tangent does."""
        return self if self.cut is None else self._copy(_tangent=True)

    def _plain(self):
        if self.cut is None:
            raise ValueError('FastTraced: split_fwd and split_back need a cut')
        return self._copy(_tangent=False) if self._tangent else self

    def matrix_entries(self):
        """Returns an empty dictionary, because no matrices are stored."""
        return {}

    # ---- what the kernels need ----
    def _defines(self, s):
        """Returns the compiler's macros for series s: the layout's and the number of chips along the detector."""
        chips = len(self._chip_moves(s))
        if self._layout_.across % chips:
            raise ValueError(f'FastTraced: {self._layout_.across} pixels do not divide into {chips} chips')
        return dict(self._layout_.defines(), CHIPS=chips)

    def _cut_planes(self, device):
        return super()._cut_planes(_one_name(device))

    def _box(self):
        """Returns the first and the last voxel along each axis that the rays see, as two lists."""
        if 'box' not in self._tables:
            lo, hi = [0, 0, 0], [self._mp.n - 1] * 3
            if self.support is not None:
                on = [self.support.any(a).any(b).nonzero()[:, 0] for a, b in ((2, 1), (2, 0), (1, 0))]
                if len(on[0]):
                    lo, hi = [int(x[0]) for x in on], [int(x[-1]) for x in on]
            self._tables['box'] = lo, hi
        return self._tables['box']

    def _series_tables(self, s, device):
        """Returns the tables of series s's views on device: one in double precision (views, chips of the detector, WIDE), three in single precision (views,
        SLIM), and the point rays' positions along the detector. The three are the projection's, the back-projection's, and the back-projection's for the voxels
        with a plane. Projectors of the same base share the tables."""
        device = _one_name(device)
        lay, kept = self._layout_, _geometries.setdefault(self._mp, {})
        geo, key = self._series_geometry(s), (s, str(device), self.move, lay.side, lay.across)
        hit = kept.get(key)
        if hit is not None and hit[0] == geo:
            return hit[1]
        host = kept.get(s)
        if host is None or host[0] != geo:                      # each view's direction, row and channel vectors and its origin without the move
            mp = self._mp
            T, shift = self._transform(s)
            rows = []
            for v, a in enumerate(mp.parts[s][1].angles):
                a, off = float(a), float(mp.offsets[s]) + float(mp.view_extra[s][v])
                eu = np.array([-math.sin(a), math.cos(a), 0.0])
                rows.append(np.concatenate([T @ np.array([math.cos(a), math.sin(a), 0.0]), T[:, 2], T @ eu,
                                            T @ (-off * eu - shift) + (mp.n - 1) / 2.0]))
            host = kept[s] = geo, np.stack(rows)
            if not np.isfinite(host[1]).all():
                raise ValueError('FastTraced: a mount, an angle or an offset is not a finite number')
        D, ej, eu, origin = (host[1][:, i:i + 3] for i in range(0, 12, 3))
        origin = origin - np.asarray(self.move)
        flat = np.abs(D) < PARALLEL_TOL                          # the ray runs along this axis's planes
        D = np.where(flat, 0.0, D)
        inv = np.where(flat, 0.0, 1.0 / np.where(flat, 1.0, D))
        start = lay.place[0]
        dot = lambda a, b: (a * b).sum(1, keepdims=True)
        moves = self._pixel_pitch() * self._chip_moves(s).reshape(-1, 2)     # a chip's place moves the origin of its point rays

        def of_chip(row, chan):
            """Returns the table's rows (views, WIDE) for a chip that is displaced by row and chan."""
            x = origin + row * ej + chan * eu if row or chan else origin
            return np.concatenate([D, ej, eu, x, inv, ej / lay.step, (-dot(x, ej) - start) / lay.step, eu / lay.step, (-dot(x, eu) - start) / lay.step], 1)
        wide = np.stack([of_chip(*m) for m in moves], 1)
        reach = lambda e: 0.5 * np.abs(e).sum(1, keepdims=True) / lay.step + SHADOW_ROOM
        near = D.astype(np.float32)
        step = np.abs(inv)
        slim = np.concatenate([near, D - near, ej, eu, step, inv, np.where(flat, FAR, 0.5 * step), step - step.astype(np.float32)], 1)

        def slim_back(limit):
            """Returns the back-projection's table. Along the axes whose direction component is below limit, the kernel finds a ray's ends in double precision."""
            steep = np.abs(D) < limit
            turn = np.where(steep, 0.0, inv) * lay.step
            return np.concatenate([near, D - near, ej, eu, ej * turn, eu * turn, np.where(steep, FAR, 0.5 * np.abs(inv)), reach(ej), reach(eu),
                                   steep.any(1, keepdims=True)], 1)
        out = []
        for x, width, dtype in ((wide, WIDE, torch.float64), (slim, SLIM, torch.float32), (slim_back(STEEP), SLIM, torch.float32),
                                (slim_back(STEEP_CUT), SLIM, torch.float32)):
            full = np.zeros(x.shape[:-1] + (width,))
            full[..., :x.shape[-1]] = x
            out.append(torch.as_tensor(full, dtype=dtype, device=device).contiguous())
        out.append(torch.as_tensor(lay.place, dtype=torch.float64, device=device))
        kept[key] = geo, tuple(out)
        return kept[key][1]

    def _edge_planes(self, device):
        """Returns the boundary's empty and full voxels that slope_fill gives a plane: their flat indices, normals and offsets, and whether each is empty."""
        cut = self.cut.to(device, torch.float64)
        empty, full = cut <= CUT_MIN, cut >= 1 - CUT_MIN
        mask = raytrace.boundary_voxels(cut) & (empty | full) & (raytrace.block_gradient(cut).norm(dim=-1) >= CUT_GRAD_MIN)
        if self.even is not None:
            mask = mask & ~self.even.to(device)
        moved = torch.where(empty, self.slope_fill, 1 - self.slope_fill).to(cut.dtype)[mask]
        nrm = raytrace.plane_normals(cut, mask) if bool(mask.any()) else torch.zeros(0, 3, dtype=cut.dtype, device=device)
        return torch.nonzero(mask.reshape(-1))[:, 0], nrm, raytrace.plane_offsets(nrm, moved), empty[mask]

    def _specials(self, device, tangent):
        """Returns the voxels with a plane that the rays see: their flat indices, their places in the padded box, their table (count, 8), and their planes' unit
        normals and offsets in double precision (count, 4). A row of the table holds the plane's unit normal, its distance from the voxel's corner deepest in
        the material and four numbers. The first number is 1 over the voxel's volume fraction, or 0 for a voxel whose whole length counts in the projection.
        The other three give the part of the length that counts in the derivative: the second, plus the third times the share in the material, plus the
        fourth times the share's change with the offset. tangent adds the voxels that slope_fill gives a plane."""
        device = _one_name(device)
        tangent = bool(tangent and self.slope_fill is not None)
        key = ('specials', str(device), tangent)
        if key in self._tables:
            return self._tables[key]
        n = self._mp.n
        depth = lambda nrm, off: off + 0.5 * nrm.abs().sum(-1)                  # the plane's distance from the voxel's corner deepest in the material
        if self.cut is None:
            index, planes, exact = torch.zeros(0, dtype=torch.long, device=device), torch.zeros(0, 8, device=device), torch.zeros(0, 4, device=device)
        else:
            index, nrm, off = self._cut_planes(device)
            cut = self.cut.reshape(-1).to(device, torch.float64)[index]
            zero = torch.zeros_like(off)
            planes = torch.cat([nrm, torch.stack([depth(nrm, off), 1 / cut, zero, zero, 1 / raytrace.cut_area(nrm, off).clamp_min(CUT_TINY)], 1)], 1)
            exact = torch.cat([nrm, off[:, None]], 1)
            if tangent:
                index_, nrm, off, empty = self._edge_planes(device)
                zero, fill = torch.zeros_like(off), torch.full_like(off, 1 / self.slope_fill)
                edge = torch.cat([nrm, torch.stack([depth(nrm, off), zero, torch.where(empty, zero, fill), torch.where(empty, fill, -fill), zero], 1)], 1)
                index, planes, exact = torch.cat([index, index_]), torch.cat([planes, edge]), torch.cat([exact, torch.cat([nrm, off[:, None]], 1)])
            if self.support is not None:
                keep = self.support.reshape(-1).to(device)[index]
                index, planes, exact = index[keep], planes[keep], exact[keep]
        lo, hi = self._box()
        i, j, k = torch.div(index, n * n, rounding_mode='floor'), torch.div(index, n, rounding_mode='floor') % n, index % n
        at = lambda x: torch.div(x, BRICK, rounding_mode='floor')                 # noqa: E731
        order = torch.argsort(((at(i) * n + at(j)) * n + at(k)) * n ** 3 + index)
        index, planes, exact, i, j, k = index[order], planes[order], exact[order], i[order], j[order], k[order]
        b1, b2 = hi[1] - lo[1] + 3, hi[2] - lo[2] + 3
        where = ((i - lo[0] + 1) * b1 + (j - lo[1] + 1)) * b2 + (k - lo[2] + 1)
        if len(index) > MOST_PLANES:
            raise ValueError(f'FastTraced: {len(index)} voxels have a plane, and the kernels can mark {MOST_PLANES}. Use a cut whose planes lie at the '
                             'surface alone')
        self._tables[key] = index.int(), where.int(), planes.to(torch.float32).contiguous(), exact.to(torch.float64).contiguous()
        return self._tables[key]

    def _ordinary(self, device, tangent):
        """Returns the flat indices of the voxels that the rays see and that have no plane, cube by cube of side BRICK."""
        device = _one_name(device)
        tangent = bool(tangent and self.slope_fill is not None)
        key = ('ordinary', str(device), tangent)
        if key not in self._tables:
            seen = (torch.ones(self._mp.n ** 3, dtype=torch.bool, device=device) if self.support is None else
                    self.support.reshape(-1).to(device).clone())
            seen[self._specials(device, tangent)[0].long()] = False
            n, m = self._mp.n, -(-self._mp.n // BRICK)                          # the voxels cube by cube
            full = torch.zeros((m * BRICK,) * 3, dtype=torch.bool, device=device)
            full[:n, :n, :n] = seen.reshape(n, n, n)
            at = torch.nonzero(full.reshape(m, BRICK, m, BRICK, m, BRICK).permute(0, 2, 4, 1, 3, 5).reshape(-1))[:, 0].int()
            digit = lambda below, base: torch.div(at, below, rounding_mode='floor') % base      # noqa: E731
            axis = lambda k: digit(BRICK ** 3 * m ** (2 - k), m) * BRICK + digit(BRICK ** (2 - k), BRICK)      # noqa: E731
            self._tables[key] = (axis(0) * n + axis(1)) * n + axis(2)
        return self._tables[key]

    def _seen(self, device):
        """Returns the support on device as bytes, or None for all voxels."""
        device = _one_name(device)
        if self.support is None:
            return None
        key = 'seen', str(device)
        if key not in self._tables:
            self._tables[key] = self.support.to(device).contiguous()
        return self._tables[key]

    def _shape(self):
        """Returns the padded box's sides."""
        lo, hi = self._box()
        return [b - a + 3 for a, b in zip(lo, hi)]

    # ---- the groups of group_paths ----
    def _entry(self, s, device):
        """Finds the groups of series s's point rays when they are missing or when the geometry changed. RayTraced's callers ask for them with this name."""
        device = _one_name(device)
        if not self.group_paths:
            return
        if self._leader is not None:
            self._leader._entry(s, device)
            return
        if self._fine is not None:
            self._fine._entry(s, device)
            return
        geo = self._series_geometry(s)
        if s not in self._groups or self._group_geometry.get(s) != geo:
            self._groups[s] = self._sort(s, device)             # a new tensor, since others may hold the old one
            self._group_geometry[s] = geo

    def _sort(self, s, device, metals=None):
        """Returns each point ray's ray within its pixel, for series s, by the point rays' paths through the material. The numbers are packed into words. metals
        lists the projectors of a sample's metals with a weight for each, and the paths are then the weighted sums of all metals' paths."""
        lay, views = self._layout_, self._views[s]
        wide, slim, _, _, place = self._series_tables(s, device)
        K = nvrtc.compiled(SORT, ('fill', 'mark', 'sort'), Q=1, **self._defines(s))
        out = torch.empty(views * lay.pixels * lay.words, dtype=torch.int32, device=device)
        metals = [(self, 1.0)] if metals is None else metals
        bodies = [one._sort_volume(K, device) for one, _ in metals]
        most = None if len(metals) == 1 else max(1, SUMS_BYTES // (8 * lay.pixels * lay.point_rays))
        for v0, v1 in self._launches(views, most):
            sums = None if len(metals) == 1 else torch.zeros((v1 - v0) * lay.pixels * lay.point_rays, dtype=torch.float64, device=device)
            for m, ((_, weight), (vol, planes, lo, hi, shape)) in enumerate(zip(metals, bodies)):
                K.launch('sort', (-(-lay.pixels // lay.units), v1 - v0, 1), (THREADS, 1, 1), wide[v0:v1], slim[v0:v1], place, vol, planes,
                         out[v0 * lay.pixels * lay.words:], lay.pixels, *lo, *hi, shape[1], shape[2], ctypes.c_double(0.5 * lay.step), sums, ctypes.c_double(weight),
                         int(m == len(metals) - 1))
        return out

    def _sort_volume(self, K, device):
        """Returns what the kernel sort reads of this projector's cut: the volume, the planes, the box's first and last voxels and the padded box's sides."""
        lo, hi = self._box()
        vol = planes = None
        shape = self._shape()
        if self.cut is not None:
            index, nrm, off = self._cut_planes(device)
            n = self._mp.n
            at = torch.stack([torch.div(index, n * n, rounding_mode='floor'), torch.div(index, n, rounding_mode='floor') % n, index % n], 1)
            at = at - torch.tensor(lo, device=device)
            keep = ((at >= 0) & (at <= torch.tensor([b - a for a, b in zip(lo, hi)], device=device))).all(1)
            at = at[keep] + 1
            where = ((at[:, 0] * shape[1] + at[:, 1]) * shape[2] + at[:, 2]).int()
            planes = torch.cat([nrm, off[:, None]], 1)[keep].contiguous()
            size = math.prod(shape)
            vol = torch.empty(size, dtype=torch.int64, device=device)
            cut = self.cut.reshape(-1).to(device, torch.float64).contiguous()
            K.launch('fill', (-(-size // THREADS), 1, 1), (THREADS, 1, 1), cut, vol, n, *lo, *shape)
            K.launch('mark', (-(-len(where) // THREADS), 1, 1), (THREADS, 1, 1), where, vol, len(where))
        return vol, planes, lo, hi, shape

    def _codes(self, s, device):
        """Returns the packed numbers of the rays that series s's point rays join, or None when neighbouring point rays join."""
        if not self.group_paths:
            return None
        lead = self._leader or self._fine or self
        lead._entry(s, device)
        codes = lead._groups[s]
        if codes.device != device:
            codes = codes.to(device)
        if self._fine is None:
            return codes
        hit = self._coarse_groups.get(s)
        if hit is None or hit[0] is not codes:
            hit = self._coarse_groups[s] = codes, self._coarsen(codes, self._fine._layout_)
        return hit[1]

    def _coarsen(self, codes, fine):
        """Returns the packed numbers for this copy's fewer point rays, from the packed numbers codes of the layout fine. A point ray here stands for the
        point rays of fine that lie nearest to it. A pixel's point rays are sorted by the mean number of those, and each ray joins as many of them."""
        lay, device = self._layout_, codes.device
        shifts = torch.arange(0, WORD, fine.bits, device=device)
        near = torch.div(torch.arange(fine.side, device=device) * lay.side, fine.side, rounding_mode='floor')
        near = (near[:, None] * lay.side + near[None, :]).reshape(-1)
        many = torch.bincount(near, minlength=lay.point_rays)
        r = torch.arange(lay.side, device=device)
        ray, inner = torch.div(r, lay.cell, rounding_mode='floor'), r % lay.cell
        order = (((ray[:, None] * lay.cells + ray[None, :]) * lay.cell + inner[:, None]) * lay.cell + inner[None, :]).reshape(-1)
        out = []
        for part in torch.split(codes.reshape(-1, fine.words), max(1, COARSEN_BYTES // (NUMBER_BYTES * (fine.point_rays + lay.point_rays)))):
            code = ((part[:, :, None] >> shifts) & (2 ** fine.bits - 1)).reshape(len(part), -1)[:, :fine.point_rays]
            total = torch.zeros(len(part), lay.point_rays, device=device, dtype=torch.float64).index_add_(1, near, code.double()) / many
            key = torch.round(total * fine.point_rays).long() * lay.point_rays + order
            place = torch.argsort(torch.argsort(key, 1), 1)
            new = torch.div(place, lay.point_rays // lay.rays, rounding_mode='floor')
            full = torch.zeros(len(part), lay.words * WORD // lay.bits, device=device, dtype=torch.long)
            full[:, :lay.point_rays] = new
            word = (full.reshape(len(part), lay.words, -1) << torch.arange(0, WORD, lay.bits, device=device)).sum(-1)
            out.append(torch.where(word >= 2 ** 31, word - 2 ** 32, word).int())
        return torch.cat(out).reshape(-1).contiguous()

    # ---- the projections ----
    def _launches(self, views, most=None):
        """Returns the ranges of views that one launch of a kernel takes, for a series of views views. most is the most views at once."""
        pieces = len(self._layout_.place) ** 2 * sum(self._shape()) / 2
        step = max(1, int(PIECES_PER_LAUNCH // pieces))
        step = step if most is None else min(step, most)
        return [(v, min(v + step, views)) for v in range(0, views, step)]

    def _first_views(self):
        """Returns the number of each series' first view, counted over all series."""
        return [sum(self._views[:s]) for s in range(len(self._views))]

    def _on(self, x):
        """Returns the tensor x in single precision, in one piece. It must lie on a CUDA device."""
        if x.device.type != 'cuda':
            raise RuntimeError('FastTraced: the volumes and the rays must lie on a CUDA device')
        return x.to(torch.float32).contiguous()

    def _mode(self, split):
        """Returns the kernels' number for the projection (0), its derivative (1) or both parts of split_fwd (2)."""
        return 2 if split else int(self._tangent)

    def _project(self, X, Q, extra=None, kind=0, E=None, C=None, series=None, view=None, block=1):
        """Returns the rays (rays, Q) of the volumes X (voxels, volumes). series takes one series, and view one of its views. kind names what
        differs from view to view. 0: nothing. 1: the volumes are the sums of X with the coefficients C (views, Q, volumes). 2: they are X times the powers 0 to 3 of
        the sum of E (voxels, components) with the coefficients C (views, components). 3: as 1, for X with one value per block^3 voxels, times the
        volume E (voxels, 1). 4: the changes of 2's last three outputs (moment_slopes_fwd). extra are split_fwd's second volumes."""
        lay, device, mode = self._layout_, X.device, self._mode(extra is not None)
        index, where, planes, exact = self._specials(device, mode > 0)
        lo, hi = self._box()
        shape, size, n, count = self._shape(), math.prod(self._shape()), self._mp.n, len(index)
        which = range(len(self._views)) if series is None else [series]
        many = sum(self._views[s] if view is None else 1 for s in which)
        out = torch.empty(many * self.rays_per_view, Q, device=device, dtype=torch.float32)
        seen, first = self._seen(device), self._first_views()
        for q0 in range(0, Q, CHANNELS):
            q = min(CHANNELS, Q - q0)
            room = 4 if q == 3 else q                                       # three channels are stored as four
            defines = dict(Q=q, SPAN_MIN=repr(STRIP_SPAN_MIN), LEAST_EXTENT=repr(LEAST_EXTENT), EDGE=repr(EDGE_TOL), NEAR_PLANE=repr(NEARLY), IN_DOUBT=repr(DOUBT))
            F = nvrtc.compiled(FILL, ('fill', 'mark'), KIND=kind, **defines, **(dict(BLOCK=block, WIDTH=n) if kind == 3 else {}))

            def volumes(v0, v1):
                """Returns the volumes of the views v0 to v1, counted over all series, and the values of the voxels with a plane."""
                m = v1 - v0
                vol = torch.empty(m * size, room, device=device, dtype=torch.float32)
                table, more = torch.empty(m * count, room, device=device), None
                x = X.reshape(-1)[q0:] if kind == 0 else X
                e, stride, rows, c = (None, X.shape[1], 0, None) if kind == 0 else (E, X.shape[1] if kind in (1, 3) else E.shape[1],
                                                                                   C[0].numel(), C[v0:v1].contiguous())
                if kind in (1, 3) and q0:
                    c = C[v0:v1, q0:].contiguous()
                    rows = c[0].numel()
                F.launch('fill', (-(-size // THREADS), m, 1), (THREADS, 1, 1), x, e, c, seen, vol, stride, rows, n, *lo, *shape)
                if count:
                    grid = (-(-count // THREADS), m, 1)
                    F.launch('mark', grid, (THREADS, 1, 1), x, e, c, index, where, table, vol, stride, rows, count, ctypes.c_longlong(size))
                    if extra is not None:
                        more = torch.empty(m * count, room, device=device)
                        F.launch('mark', grid, (THREADS, 1, 1), extra.reshape(-1)[q0:], e, c, index, where, more, None, stride, rows, count,
                                 ctypes.c_longlong(size))
                return vol, table, more
            one = volumes(0, 1) if kind == 0 or (kind != 2 and len(C) == 1) else None
            budget = VIEW_VOLUME_SHARE * torch.cuda.get_device_properties(device).total_memory
            most = None if one is not None else max(1, int(budget // (size * room * X.element_size())))
            r = 0
            for s in which:
                wide, slim, _, _, place = self._series_tables(s, device)
                codes = self._codes(s, device)
                W = nvrtc.compiled(WALK, ('walk',), Q=q, MODE=mode, SPECIAL=int(count > 0), GROUP=int(self.group_paths), **self._defines(s))
                views = self._views[s]
                for v0, v1 in self._launches(views, most) if view is None else [(view, view + 1)]:
                    vol = table = more = None                       # the memory of the last views' volumes is free for the next ones
                    vol, table, more = one or volumes(first[s] + v0, first[s] + v1)
                    W.launch('walk', (-(-lay.pixels // lay.units), v1 - v0, 1), (THREADS, 1, 1), wide[v0:v1], slim[v0:v1], place, vol,
                             ctypes.c_longlong(0 if one else size), planes, exact, table, more, count, None if codes is None else codes[v0 * lay.pixels * lay.words:],
                             out.reshape(-1)[r * self.rays_per_view * Q + q0:], Q, lay.pixels, *lo, *hi, shape[1], shape[2], 0.5 * lay.step,
                             self._scale / lay.cell ** 2)
                    r += v1 - v0
        return out

    def _back(self, Y, split=False, C=None, series=None, view=None, density=None, block=1, E=None):
        """Returns the adjoint (voxels, volumes) of _project applied to the rays Y (rays, Q). With split it returns two volumes: the projection's adjoint, and
        the derivative's minus the projection's. C (views, Q, inputs) are combined_fwd's coefficients. density (voxels) and block are combined_fwd's, and
        the result then has one row per block. With E (voxels, components), C has the shape (views, components), and the result is moment_slopes_back's. The voxels are taken in lists whose sums use at most VIEW_VOLUME_SHARE of the GPU's memory."""
        lay, device, mode, Q = self._layout_, Y.device, self._mode(split), Y.shape[1]
        index, _, planes, exact = self._specials(device, mode > 0)
        ordinary = self._ordinary(device, mode > 0)
        lo, hi = self._box()
        n = self._mp.n
        busy = FILLS * PROCESSOR_THREADS * torch.cuda.get_device_properties(device).multi_processor_count
        into = Q if C is None else C.shape[-1]
        out = torch.zeros((n // block) ** 3, into, device=device, dtype=torch.float32)
        room = VIEW_VOLUME_SHARE * torch.cuda.get_device_properties(device).total_memory / (into * out.element_size())      # the voxels of one list
        out2 = torch.zeros_like(out) if split else None
        which, first = range(len(self._views)) if series is None else [series], self._first_views()
        for q0 in range(0, Q, CHANNELS):
            q = min(CHANNELS, Q - q0)
            for j0 in range(0, into if C is not None else 1, INPUTS_AT_ONCE):
                inputs = q if C is None else min(INPUTS_AT_ONCE, into - j0)
                # The GPU reads two or four numbers at once only from an address that is a multiple of their size.
                packed = Q == q and q in (2, 4) and Y.data_ptr() % (q * Y.element_size()) == 0
                defines = dict(Q=q, INPUTS=inputs, COMBINE=int(C is not None), Q_ALL=Q, GROUP=int(self.group_paths), PACKED=int(packed), LISTED=int(density is not None), POWERS=int(E is not None))
                r = 0
                for s in which:
                    wide, _, *slims, place = self._series_tables(s, device)
                    codes = self._codes(s, device)
                    for v0, v1 in self._launches(self._views[s]) if view is None else [(view, view + 1)]:
                        c = None if C is None else C[first[s] + v0:first[s] + v1].reshape(-1)[q0 * into + j0:]
                        for special, voxels in ((0, ordinary), (1, index)):
                            if len(voxels) == 0:
                                continue
                            G = nvrtc.compiled(GATHER, ('gather',), SPECIAL=special, MODE=mode if special else 0, **defines, **self._defines(s))
                            if density is not None:
                                G = nvrtc.compiled(GATHER, ('gather',), SPECIAL=special, MODE=mode if special else 0, **defines, **self._defines(s))
                                each = max(1, int(room))
                                for at in range(0, len(voxels), each):
                                    some = voxels[at:at + each]
                                    parts = max(1, min(MOST_PARTS, v1 - v0, -(-busy // len(some)), each // len(some)))
                                    sums = out.new_zeros(parts * len(some), into)
                                    G.launch('gather', (-(-len(some) // THREADS), parts, 1), (THREADS, 1, 1), wide[v0:v1], slims[special][v0:v1], place, some,
                                             planes[at:] if special else planes, Y.reshape(-1)[r * self.rays_per_view * Q + q0:], exact[at:] if special else exact,
                                             None if codes is None else codes[v0 * lay.pixels * lay.words:], c, None, sums.reshape(-1)[j0:], None, len(some), v1 - v0,
                                             parts, lay.pixels, n, *lo, *hi, Q, into, 0.5 * lay.step, self._scale / lay.cell ** 2)
                                    sums = sums if parts == 1 else sums.reshape(parts, len(some), into).sum(0)
                                    f = some.long()
                                    i, j, k = (torch.div(x, block, rounding_mode='floor') for x in (torch.div(f, n * n, rounding_mode='floor'),
                                                                                                    torch.div(f, n, rounding_mode='floor') % n, f % n))
                                    out.index_add_(0, (i * (n // block) + j) * (n // block) + k, sums.mul_(density[f][:, None]))
                                continue
                            parts = min(MOST_PARTS, v1 - v0, -(-busy // len(voxels)))
                            places = [None if x is None else x if parts == 1 else x.new_zeros(parts * len(voxels), into) for x in (out, out2)]
                            G.launch('gather', (-(-len(voxels) // THREADS), parts, 1), (THREADS, 1, 1), wide[v0:v1], slims[special][v0:v1], place, voxels, planes,
                                     Y.reshape(-1)[r * self.rays_per_view * Q + q0:], exact, None if codes is None else codes[v0 * lay.pixels * lay.words:], c, E,
                                     places[0].reshape(-1)[q0 if C is None else j0:], None if out2 is None else places[1].reshape(-1)[q0:], len(voxels), v1 - v0,
                                     parts, lay.pixels, n, *lo, *hi, Q, into, 0.5 * lay.step, self._scale / lay.cell ** 2)
                            if parts > 1:
                                for x, y in zip((out, out2), places):
                                    if x is not None:
                                        x.index_add_(0, voxels, y.reshape(parts, len(voxels), into).sum(0))
                        r += v1 - v0
        return (out, out2) if split else out

    def _volumes(self, vols):
        """Returns the volumes vols (n, n, n, Q) as single precision numbers (voxels, Q)."""
        return self._on(vols.reshape(self._mp.n ** 3, -1))

    def project_series(self, s, vols):
        """Returns series s's rays for the volumes (n, n, n, Q)."""
        X = self._volumes(vols)
        return self._project(X, X.shape[1], series=s).to(vols.dtype)

    def fwd(self, vols):
        """Returns the rays (rays, Q) of the volumes (n, n, n, Q), series after series."""
        X = self._volumes(vols)
        return self._project(X, X.shape[1]).to(vols.dtype)

    def back(self, rays):
        """Returns the adjoint of fwd applied to rays (rays, Q): volumes (n, n, n, Q)."""
        n = self._mp.n
        return self._back(self._on(rays)).reshape(n, n, n, -1).to(rays.dtype)

    def split_fwd(self, vols, extra):
        """Returns fwd(vols) + tangent().fwd(extra) - fwd(extra) for the volumes vols and extra (n, n, n, Q), for the cost of one projection. It needs a
        projector with a cut."""
        X, Z = self._volumes(vols), self._volumes(extra)
        return self._plain()._project(X, X.shape[1], extra=Z).to(vols.dtype)

    def split_back(self, rays):
        """Returns back(rays) and tangent().back(rays) - back(rays), each (n, n, n, Q). It is the adjoint of split_fwd."""
        n = self._mp.n
        return tuple(x.reshape(n, n, n, -1).to(rays.dtype) for x in self._plain()._back(self._on(rays), split=True))

    def _coefficients(self, C, shape):
        """Returns the coefficients C on their device in single precision, after a check of their shape. None in shape stands for any number."""
        if len(C.shape) != len(shape) or any(b is not None and a != b for a, b in zip(C.shape, shape)):
            raise ValueError(f'FastTraced: the coefficients have the shape {tuple(C.shape)}, not {shape}')
        return self._on(C)

    def _block(self, density, block):
        """Returns the volume density (n, n, n) in single precision, after a check of it and of the blocks' side."""
        n = self._mp.n
        if density.shape != (n, n, n) or block < 1 or n % block:
            raise ValueError(f'FastTraced: density has the shape {tuple(density.shape)} and block is {block}. They must be {(n, n, n)} and a divisor of {n}')
        return self._on(density).reshape(-1)

    def combined_fwd(self, X, C, density=None, block=1):
        """Returns the rays (rays, Qout) of volumes that are other sums of the volumes X (n, n, n, Qin) in each view. C (views, Qout, Qin) holds the sums'
        coefficients, with the views counted over all series. Output k of a ray in view v is the sum over j of C[v, k, j] times that ray of fwd(X[..., j]). It costs
        about as much as fwd of Qout volumes.

        With density (n, n, n), X holds one value for each block of block^3 voxels, and every voxel's inputs are its block's values times density. This
        gives the same rays as the voxels' own inputs and needs no array of them.

        A C with one entry in place of one per view holds the coefficients of every view. The sums are then made once."""
        views = 1 if len(C) == 1 else sum(self._views)
        if density is not None:
            d = self._block(density, block)
            x = self._on(X.reshape((self._mp.n // block) ** 3, -1))
            c = self._coefficients(C, (views, None, x.shape[1]))
            return self._project(x, c.shape[1], kind=3, E=d[:, None], C=c, block=block).to(X.dtype)
        x = self._volumes(X)
        c = self._coefficients(C, (views, None, x.shape[1]))
        return self._project(x, c.shape[1], kind=1, C=c).to(X.dtype)

    def combined_back(self, Y, C, density=None, block=1):
        """Returns the adjoint of combined_fwd applied to the rays Y (rays, Qout): volumes (n, n, n, Qin), or the blocks' (n / block, n / block, n / block,
        Qin) with density."""
        n = self._mp.n
        c = self._coefficients(C, (sum(self._views), Y.shape[1], None))
        if density is not None:
            d, m = self._block(density, block), n // block
            return self._back(self._on(Y), C=c, density=d, block=block).reshape(m, m, m, -1).to(Y.dtype)
        return self._back(self._on(Y), C=c).reshape(n, n, n, -1).to(Y.dtype)

    def moments(self, v, e, w):
        """Returns the rays (rays, 4) of the volumes v, v s, v s^2 and v s^3, for v (n, n, n) and a value s per voxel and view. s is the sum over c of w[view, c]
        e[..., c], for the components e (n, n, n, components) and the coefficients w (views, components). Use it for the
        spread and the skew of the strain along the rays."""
        x, E = self._volumes(v[..., None] if v.dim() == 3 else v), self._volumes(e)
        c = self._coefficients(w, (sum(self._views), E.shape[1]))
        return self._project(x, CHANNELS, kind=2, E=E, C=c).to(v.dtype)

    def moment_slopes_fwd(self, v, e, d, w):
        """Returns how the last three outputs of moments change with the strain: the rays (rays, 3) of v t, 2 v s t and 3 v s^2 t. v, e and w are those of moments,
        and t is the sum over c of w[view, c] d[..., c] for the change d (n, n, n, components) of the strain e."""
        c = self._coefficients(w, (sum(self._views), e.shape[-1]))
        return self._project(self._volumes(v[..., None]), 3, kind=4, E=torch.cat([self._volumes(e), self._volumes(d)], 1), C=c).to(v.dtype)

    def moment_slopes_back(self, y, v, e, w):
        """Returns the adjoint of moment_slopes_fwd in d applied to the rays y (rays, 3): the volumes (n, n, n, components)."""
        c = self._coefficients(w, (sum(self._views), e.shape[-1]))
        out = self._back(self._on(y), C=c, E=self._volumes(e)).mul_(self._volumes(v[..., None]))
        return out.reshape(e.shape).to(v.dtype)

    def view_ops(self, v, Q):
        """Returns two functions for view v (counted over all series). The first projects volumes (n, n, n, Q) to that view's rays (rays per view, Q), and the
        second is its adjoint."""
        if self._tangent:
            raise NotImplementedError('FastTraced.view_ops: a tangent copy has no single-view functions')
        s, n = 0, self._mp.n
        while v >= self._views[s]:
            v -= self._views[s]
            s += 1

        def fwd(vols):
            X = self._volumes(vols)
            return self._project(X, X.shape[1], series=s, view=v).to(vols.dtype)

        def back(rays):
            return self._back(self._on(rays), series=s, view=v).reshape(n, n, n, -1).to(rays.dtype)
        return fwd, back
