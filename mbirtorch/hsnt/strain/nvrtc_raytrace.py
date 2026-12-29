"""The CUDA kernels of raytrace.plane_normals and raytrace.plane_offsets, compiled at run time (nvrtc.py).

They follow the same steps as the functions in raytrace, in double precision, with one kernel in place of thousands of
small GPU operations. raytrace uses them for volumes on a CUDA device."""
import torch

from . import raytrace
from .nvrtc import compiled

THREADS = 64                      # threads per block of the kernels
CONSTANTS = ('CUT_TINY', 'CUT_POLISH', 'CUT_SLOPE_MIN', 'CUT_FIT_ITERS', 'CUT_FIT_STEP', 'CUT_FIT_RIDGE', 'CUT_FIT_HALVINGS')
# CONSTANTS: raytrace's constants that the kernels take

SOURCE = r"""
typedef double real;
const real TINY = CUT_TINY;

__device__ __forceinline__ real larger(real a, real b) { return a > b ? a : b; }
__device__ __forceinline__ real lesser(real a, real b) { return a < b ? a : b; }
__device__ __forceinline__ real within(real a, real lo, real hi) { return lesser(larger(a, lo), hi); }

// A plane's normal turned into the first octant: the sorted components m1 <= m2 <= m3, divided by their sum s.
struct Octant { real m1, m2, m3, s; };

__device__ __forceinline__ Octant octant(const real* n)
{
    real a = fabs(n[0]), b = fabs(n[1]), c = fabs(n[2]), t;
    const real s = a + b + c;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    if (a > b) { t = a; a = b; b = t; }
    return {a / s, b / s, c / s, s};
}

// raytrace.cut_volume
__device__ __forceinline__ real cut_volume(const Octant& o, real alpha)
{
    const real m1 = o.m1, m2 = o.m2, m3 = o.m3, m12 = m1 + m2;
    const bool flip = alpha > 0.5;
    const real a = flip ? 1 - alpha : alpha;
    real v;
    if (a < m1) v = a * a * a / larger(6 * m1 * m2 * m3, TINY);
    else if (a < m2 || a < lesser(m12, m3) || m3 < m12) {
        v = (3 * a * a - 3 * a * m1 + m1 * m1) / larger(6 * m2 * m3, TINY);
        if (a >= m2) {
            const real d = larger(6 * m1 * m2 * m3, TINY), x = a - m2, y = larger(a - m3, 0);
            v -= x * x * x / d;
            if (a >= lesser(m12, m3)) v -= y * y * y / d;
        }
    }
    else v = (2 * a - m12) / (2 * m3);
    return flip ? 1 - v : v;
}

// raytrace.cut_slope
__device__ __forceinline__ real cut_slope(const Octant& o, real alpha)
{
    const real m1 = o.m1, m2 = o.m2, m3 = o.m3, m12 = m1 + m2, a = alpha > 0.5 ? 1 - alpha : alpha;
    if (a < m1) return a * a / larger(2 * m1 * m2 * m3, TINY);
    if (a < m2 || a < lesser(m12, m3) || m3 < m12) {
        real s = (2 * a - m1) / larger(2 * m2 * m3, TINY);
        if (a >= m2) {
            const real d = larger(2 * m1 * m2 * m3, TINY), x = a - m2, y = larger(a - m3, 0);
            s -= x * x / d;
            if (a >= lesser(m12, m3)) s -= y * y / d;
        }
        return s;
    }
    return 1 / m3;
}

// The middle root of x^3 + b2 x^2 + b1 x + b0.
__device__ __forceinline__ real middle_root(real b2, real b1, real b0)
{
    const real p = larger(b2 * b2 / 9 - b1 / 3, TINY), q = (b1 * b2 - 3 * b0) / 6 - b2 * b2 * b2 / 27, r = sqrt(p);
    const real turn = acos(within(q / (p * r), -1, 1)) / 3;
    return r * (sqrt(3.0) * sin(turn) - cos(turn)) - b2 / 3;
}

// raytrace.cut_alpha
__device__ __forceinline__ real cut_alpha(const Octant& o, real frac)
{
    const real m1 = o.m1, m2 = o.m2, m3 = o.m3, m12 = m1 + m2, d123 = 6 * m1 * m2 * m3, v = lesser(frac, 1 - frac);
    const bool above = m3 < m12;
    const real v1 = m1 * m1 / larger(6 * m2 * m3, TINY), v2 = v1 + (m2 - m1) / (2 * m3);
    const real v3 = above ? (m3 * m3 * (3 * m12 - m3) + m1 * m1 * (m1 - 3 * m3) + m2 * m2 * (m2 - 3 * m3)) / larger(d123, TINY) : m12 / (2 * m3);
    real a;
    if (v < v1) a = cbrt(d123 * v);
    else if (v < v2) a = within(0.5 * (m1 + sqrt(larger(m1 * m1 + 8 * m2 * m3 * (v - v1), 0))), m1, m2);
    else if (v < v3) a = within(middle_root(-3 * m12, 3 * (m1 * m1 + m2 * m2), d123 * v - m1 * m1 * m1 - m2 * m2 * m2), m2, lesser(m12, m3));
    else if (above) a = within(middle_root(-1.5, 1.5 * (m1 * m1 + m2 * m2 + m3 * m3), 0.5 * (d123 * v - m1 * m1 * m1 - m2 * m2 * m2 - m3 * m3 * m3)), m3, 0.5);
    else a = m3 * v + m12 / 2;
    return frac > 0.5 ? 1 - a : a;
}

// raytrace.plane_offsets
__device__ __forceinline__ real plane_offset(const Octant& o, real frac)
{
    real alpha = cut_alpha(o, frac);
    for (int k = 0; k < CUT_POLISH; ++k)
        alpha = within(alpha - (cut_volume(o, alpha) - frac) / larger(cut_slope(o, alpha), CUT_SLOPE_MIN), 0, 1);
    return (alpha - 0.5) * o.s;
}

// The volume fractions on the material side of the plane n in the 27 voxels of its voxel's block, minus the block's own. Returns the sum of their squares.
__device__ __forceinline__ real residual(const real* n, const real* block, const bool* inside, real* r)
{
    const Octant o = octant(n);
    const real off = plane_offset(o, block[13]);
    real sum = 0;
    for (int k = 0; k < 27; ++k) {
        r[k] = 0;
        if (inside[k]) {
            const real along = n[0] * (k / 9 - 1) + n[1] * (k / 3 % 3 - 1) + n[2] * (k % 3 - 1);
            r[k] = cut_volume(o, within((off - along) / o.s + 0.5, 0, 1)) - block[k];
            sum += r[k] * r[k];
        }
    }
    return sum;
}

__device__ __forceinline__ void unit(real* v)
{
    const real s = larger(sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), TINY);
    v[0] /= s; v[1] /= s; v[2] /= s;
}

__device__ __forceinline__ void cross(const real* a, const real* b, real* c)
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ __forceinline__ void moved(const real* n, const real* t1, const real* t2, real x, real y, real* out)
{
    for (int k = 0; k < 3; ++k) out[k] = n[k] + x * t1[k] + y * t2[k];
    unit(out);
}

// The unit normals of the planes of count voxels (raytrace.fit_normals). V (n0, n1, n2) holds the volume fractions, at the voxels' flat indices, and normals
// (count, 3) holds the search's start. The kernel writes the result there.
extern "C" __global__ void fit(const real* __restrict__ V, const int* __restrict__ at, real* __restrict__ normals, int n0, int n1, int n2, int count)
{
    const int me = blockIdx.x * blockDim.x + threadIdx.x;
    if (me >= count) return;
    const int i = at[me] / (n1 * n2), j = at[me] / n2 % n1, l = at[me] % n2;
    real block[27];
    bool inside[27];
    for (int k = 0; k < 27; ++k) {
        const int a = i + k / 9 - 1, b = j + k / 3 % 3 - 1, c = l + k % 3 - 1;
        const int a_ = max(0, min(a, n0 - 1)), b_ = max(0, min(b, n1 - 1)), c_ = max(0, min(c, n2 - 1));
        inside[k] = a == a_ && b == b_ && c == c_;
        block[k] = V[((size_t)a_ * n1 + b_) * n2 + c_];
    }
    real n[3] = {normals[3 * me], normals[3 * me + 1], normals[3 * me + 2]}, r[27], ra[27], rb[27];
    real err = residual(n, block, inside, r);
    for (int it = 0; it < CUT_FIT_ITERS; ++it) {
        int least = 0;                                                      // the axis farthest from the normal
        for (int k = 1; k < 3; ++k) if (fabs(n[k]) < fabs(n[least])) least = k;
        real e[3] = {0, 0, 0}, t1[3], t2[3], trial[3];
        e[least] = 1;
        cross(n, e, t1); unit(t1);
        cross(n, t1, t2);
        moved(n, t1, t2, CUT_FIT_STEP, 0, trial); residual(trial, block, inside, ra);
        moved(n, t1, t2, 0, CUT_FIT_STEP, trial); residual(trial, block, inside, rb);
        real aa = CUT_FIT_RIDGE, ab = 0, bb = CUT_FIT_RIDGE, ga = 0, gb = 0;
        for (int k = 0; k < 27; ++k) {
            const real x = (ra[k] - r[k]) / CUT_FIT_STEP, y = (rb[k] - r[k]) / CUT_FIT_STEP;
            aa += x * x; ab += x * y; bb += y * y; ga += x * r[k]; gb += y * r[k];
        }
        const real det = aa * bb - ab * ab, x = -(bb * ga - ab * gb) / det, y = -(aa * gb - ab * ga) / det;
        real share = 1;
        for (int h = 0; h < CUT_FIT_HALVINGS; ++h, share *= 0.5) {
            moved(n, t1, t2, share * x, share * y, trial);
            const real now = residual(trial, block, inside, ra);
            if (now < err) {
                err = now;
                for (int k = 0; k < 27; ++k) r[k] = ra[k];
                for (int k = 0; k < 3; ++k) n[k] = trial[k];
                break;
            }
        }
    }
    for (int k = 0; k < 3; ++k) normals[3 * me + k] = n[k];
}

// The offsets of the planes with the unit normals (count, 3) whose material side holds the fractions frac of their voxels.
extern "C" __global__ void offsets(const real* __restrict__ normals, const real* __restrict__ frac, real* __restrict__ out, int count)
{
    const int me = blockIdx.x * blockDim.x + threadIdx.x;
    if (me < count) out[me] = plane_offset(octant(normals + 3 * me), frac[me]);
}
"""


def _launch(name, count, *args):
    """Runs the kernel name with one thread per plane, for count planes."""
    kernels = compiled(SOURCE, ('fit', 'offsets'), **{k: getattr(raytrace, k) for k in CONSTANTS})
    kernels.launch(name, (-(-count // THREADS), 1, 1), (THREADS, 1, 1), *args, count)


def fit_planes(Vd, mask, normals):
    """Returns the unit normals (k, 3) of the planes of the k voxels of mask (n, n, n) in the float64 volume fractions Vd
    (n, n, n). The search starts from the unit normals (k, 3)."""
    out = normals.clone(memory_format=torch.contiguous_format)
    at = torch.nonzero(mask.reshape(-1))[:, 0].int()
    _launch('fit', len(at), Vd.contiguous(), at, out, *Vd.shape)
    return out


def offsets(nrm, frac):
    """Returns raytrace.plane_offsets of the unit normals nrm (k, 3) and the volume fractions frac (k,)."""
    out = torch.empty(len(nrm), dtype=torch.float64, device=nrm.device)
    _launch('offsets', len(nrm), nrm.to(torch.float64).contiguous(), frac.to(torch.float64).contiguous(), out)
    return out
