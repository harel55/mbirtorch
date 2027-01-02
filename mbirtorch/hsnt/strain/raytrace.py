"""Ray-traced projection for strain tomography. RayTraced replaces the projections of one of the package's projectors
(a MultiProjector, a DetectorSubRays or a FineProjector) by rays traced exactly through the voxels, taken as cubes. It
keeps that projector's rays, their order and their units.

Each ray is the mean of points x points point rays spread evenly over its detector cell. Each point ray follows the
beam's true direction. A mount's rotation therefore turns the rays, and the volume is not interpolated. With a cut
(the volume fractions), each partly filled voxel holds its material on one side of a plane. The plane's volume
fractions in the voxel's block of neighbours are nearest to the cut's in least squares, and the voxel's part on the
material side of the plane has the voxel's volume fraction. In a cut voxel each point ray stands for its strip of the
detector cell, so the rays change smoothly as a plane moves from one point ray to the next. RayTraced.tangent gives
the projections' derivative with respect to the cut's volume fractions, for fitting them."""
import itertools
import math

import numpy as np
import torch

from ._dist import active
from .geometry import rotation_matrix
from .memory import chunk_items
from .model import _warn_once
from .tomo import DetectorSubRays, FineProjector, MultiProjector, _geometry_key

POINTS = 4                  # RayTraced: point rays per ray along each detector axis
KERNEL_Q = 4                # RayTraced: the most volumes that one on-the-fly projection takes
PIECES_AT_ONCE = 2 ** 26     # RayTraced: about how many pieces the compiled tracer lists at once (memory)
PIECE_BYTES = 150            # ... and about how many bytes of memory each piece takes there
TRACE_CHUNK = 2 ** 26       # RayTraced: the most plane crossings traced at once (memory)
PARALLEL_TOL = 1e-12        # RayTraced: a beam direction component below this counts as zero
CUT_MIN = 1e-4              # plane cuts: a voxel is cut when its volume fraction lies between this and 1 minus this, ...
CUT_GRAD_MIN = 1e-3         # ... and when the volume fractions' gradient there is at least this long
BOUNDARY_LEVEL = 0.5        # boundary_voxels: the volume fraction that lies between those of a boundary voxel's block
BLOCK_WEIGHTS = (1.0, 2.0, 1.0)     # plane cuts: the gradient's weights across each other axis of a voxel's block
CUT_POLISH = 2              # plane cuts: Newton steps that refine each plane's position after its closed form
CUT_SLOPE_MIN = 1e-12       # ... and the least slope of the cut volume that such a step divides by
CUT_FIT_ITERS = 3           # plane cuts: Gauss-Newton iterations of each plane's normal
CUT_FIT_STEP = 1e-4         # ... the finite-difference step along each of the normal's two tangent directions
CUT_FIT_HALVINGS = 6        # ... the most halvings of an iteration's step
CUT_FIT_RIDGE = 1e-12       # ... added to the diagonal of each 2 x 2 system
CUT_FIT_CHUNK = 2 ** 18     # ... the most planes fitted at once (memory)
CUT_TINY = 1e-300           # plane cuts: the smallest denominator in the cut volume's formula
STRIP_MIN = 1e-4            # plane cuts: the least half width (in voxels) of a point ray's strip along a plane's normal
STRIP_SPAN_MIN = 1e-9       # plane cuts: the least change of a strip's share across a voxel that voxel_share divides by
PATH_TIE = 1e-7             # group_paths: point rays whose paths agree to this (voxels) count as equal
GRID_TOL = 1e-6             # RayTraced: the largest distance (in spacings) of a point ray from an even detector grid
BLOCKED = ('inner', '_pool', '_unpool')     # the wrapped projector's parts that RayTraced does not pass on
BLOCK_SHIFTS = tuple(itertools.product(range(-(len(BLOCK_WEIGHTS) // 2), len(BLOCK_WEIGHTS) // 2 + 1), repeat=3))
# plane cuts: the voxels of a voxel's block, as shifts along the three axes, with the voxel itself in the middle


def cut_volume(m, alpha):
    """Returns the volume of the part of the unit cube [0, 1]^3 where m . z <= alpha. m (..., 3) holds nonnegative
    entries that sum to 1, and alpha (...) lies in [0, 1]. The formula is that of Scardovelli and Zaleski (2000). It is
    written so that small entries of m cost no accuracy."""
    m, _ = torch.sort(m, -1)
    m1, m2, m3 = m.unbind(-1)
    flip = alpha > 0.5
    a = torch.where(flip, 1 - alpha, alpha)                  # the volume is symmetric about alpha = 1/2
    m12 = m1 + m2
    d23 = (6 * m2 * m3).clamp_min(CUT_TINY)
    d123 = (6 * m1 * m2 * m3).clamp_min(CUT_TINY)
    v1 = a ** 3 / d123                                       # a < m1
    v2 = (3 * a * a - 3 * a * m1 + m1 * m1) / d23            # m1 <= a < m2
    v3 = v2 - (a - m2).clamp_min(0) ** 3 / d123              # m2 <= a < min(m1 + m2, m3)
    v4 = v3 - (a - m3).clamp_min(0) ** 3 / d123              # m3 <= a, when m3 < m1 + m2
    v5 = (2 * a - m12) / (2 * m3)                            # m1 + m2 <= a, when m3 >= m1 + m2
    v = torch.where(a < m1, v1, torch.where(a < m2, v2, torch.where(a < torch.minimum(m12, m3), v3,
                                                                    torch.where(m3 < m12, v4, v5))))
    return torch.where(flip, 1 - v, v)


def cut_slope(m, alpha):
    """Returns the derivative of cut_volume(m, alpha) with respect to alpha, for the same m and alpha. It is the area
    of the plane m . z = alpha inside the unit cube, divided by the length of m."""
    m, _ = torch.sort(m, -1)
    m1, m2, m3 = m.unbind(-1)
    a = torch.where(alpha > 0.5, 1 - alpha, alpha)           # the slope is symmetric about alpha = 1/2
    m12 = m1 + m2
    d23 = (2 * m2 * m3).clamp_min(CUT_TINY)
    d123 = (2 * m1 * m2 * m3).clamp_min(CUT_TINY)
    s1 = a * a / d123                                        # a < m1
    s2 = (2 * a - m1) / d23                                  # m1 <= a < m2
    s3 = s2 - (a - m2).clamp_min(0) ** 2 / d123              # m2 <= a < min(m1 + m2, m3)
    s4 = s3 - (a - m3).clamp_min(0) ** 2 / d123              # m3 <= a, when m3 < m1 + m2
    s5 = 1 / m3                                              # m1 + m2 <= a, when m3 >= m1 + m2
    return torch.where(a < m1, s1, torch.where(a < m2, s2, torch.where(a < torch.minimum(m12, m3), s3,
                                                                    torch.where(m3 < m12, s4, s5))))


def block_gradient(V):
    """Returns the gradient (n0, n1, n2, 3) of the volume fractions V (n0, n1, n2) over each voxel's block of
    neighbours (Youngs' differences). Each component is the central difference along its axis, averaged with
    BLOCK_WEIGHTS across each of the two other axes. Beyond the grid's edge the volume fractions continue along
    each axis as a straight line through the last two voxels, so every axis needs at least two voxels."""
    if V.ndim != 3 or min(V.shape) < 2:
        raise ValueError(f'block_gradient needs a 3D grid of at least two voxels along each axis, '
                         f'not {tuple(V.shape)}')
    w = torch.tensor(BLOCK_WEIGHTS, dtype=V.dtype, device=V.device)
    w = w / w.sum()
    half = len(BLOCK_WEIGHTS) // 2                  # the block reaches this many voxels each way
    P = V
    for ax in range(3):                             # the grid continued beyond each face by the block's reach
        m = P.shape[ax]
        first, second = P.narrow(ax, 0, 1), P.narrow(ax, 1, 1)
        last, before = P.narrow(ax, m - 1, 1), P.narrow(ax, m - 2, 1)
        P = torch.cat([first - k * (second - first) for k in range(half, 0, -1)] + [P]
                      + [last + k * (last - before) for k in range(1, half + 1)], ax)
    out = []
    for ax in range(3):
        n = V.shape[ax]
        d = (P.narrow(ax, 2 * half, n) - P.narrow(ax, 0, n)) / (2 * half)
        for other in (a for a in range(3) if a != ax):
            d = sum(w[k] * d.narrow(other, k, V.shape[other]) for k in range(len(BLOCK_WEIGHTS)))
        out.append(d)
    return torch.stack(out, -1)


def _cut_voxels(Vd, cut_min, grad_min):
    """Returns cut_mask's voxels of the float64 volume fractions Vd (n, n, n), and block_gradient of Vd."""
    g = block_gradient(Vd)
    return (Vd > cut_min) & (Vd < 1 - cut_min) & (g.norm(dim=-1) >= grad_min), g


def cut_mask(V, cut_min=CUT_MIN, grad_min=CUT_GRAD_MIN):
    """Returns the voxels (n, n, n) that plane_cuts cuts in the volume fractions V (n, n, n). A voxel is cut when its
    volume fraction lies between cut_min and 1 - cut_min and block_gradient there is at least grad_min long. Use it
    when only the cut voxels are needed, since it skips the planes' fit."""
    return _cut_voxels(V.detach().to(torch.float64), cut_min, grad_min)[0]


def _compiled_planes(x):
    """Returns whether the planes of the tensor x are found by compiled kernels (nvrtc_raytrace), which need a CUDA device
    and PyTorch's run-time compiler."""
    if not x.is_cuda:
        return False
    from .nvrtc import available
    if not available():
        _warn_once(None, 'nvrtc', "PyTorch's CUDA run-time compiler (libnvrtc) was not found, so the planes of the partly filled voxels are "
                   'found without compiled kernels. The planes are the same, and finding them takes many times longer. Install '
                   'PyTorch from its own wheels, which bring the compiler, to use the kernels.')
        return False
    return True


def plane_offsets(nrm, frac):
    """Returns the offsets (k,) of the planes with the unit normals nrm (k, 3) whose material side holds the volume
    fractions frac (k,) of their voxels. The offsets are those of plane_cuts."""
    if _compiled_planes(nrm):
        from .nvrtc_raytrace import offsets
        return offsets(nrm, frac)
    s = nrm.abs().sum(-1)
    m = nrm.abs() / s[:, None]                     # the cube's corners turned so that every entry of m is positive
    alpha = cut_alpha(m, frac)
    for _ in range(CUT_POLISH):
        alpha = (alpha - (cut_volume(m, alpha) - frac) / cut_slope(m, alpha).clamp_min(CUT_SLOPE_MIN)).clamp(0, 1)
    return (alpha - 0.5) * s


def cut_alpha(m, frac):
    """Returns the alpha (...) at which cut_volume(m, alpha) is frac (...), for m (..., 3) as cut_volume takes it. The
    formula is that of Scardovelli and Zaleski (2000), and rounding leaves an error of about the square root of the
    machine precision where two entries of m are small."""
    m1, m2, m3 = torch.sort(m, -1)[0].unbind(-1)
    m12, d123 = m1 + m2, 6 * m1 * m2 * m3
    v = torch.minimum(frac, 1 - frac)                        # the volume is symmetric about alpha = 1/2
    above = m3 < m12
    v1 = m1 * m1 / (6 * m2 * m3).clamp_min(CUT_TINY)         # the volumes at alpha = m1, m2 and min(m1 + m2, m3)
    v2 = v1 + (m2 - m1) / (2 * m3)
    v3 = torch.where(above, (m3 * m3 * (3 * m12 - m3) + m1 * m1 * (m1 - 3 * m3) + m2 * m2 * (m2 - 3 * m3))
                     / d123.clamp_min(CUT_TINY), m12 / (2 * m3))

    def root(b2, b1, b0):                                    # the middle root of x^3 + b2 x^2 + b1 x + b0
        p = (b2 * b2 / 9 - b1 / 3).clamp_min(CUT_TINY)
        q = (b1 * b2 - 3 * b0) / 6 - b2 ** 3 / 27
        turn = torch.acos((q / p ** 1.5).clamp(-1, 1)) / 3
        return p.sqrt() * (math.sqrt(3) * torch.sin(turn) - torch.cos(turn)) - b2 / 3
    a1 = (d123 * v) ** (1 / 3)
    a2 = 0.5 * (m1 + (m1 * m1 + 8 * m2 * m3 * (v - v1)).clamp_min(0).sqrt())
    a3 = root(-3 * m12, 3 * (m1 * m1 + m2 * m2), d123 * v - m1 ** 3 - m2 ** 3)
    a4 = root(torch.full_like(v, -1.5), 1.5 * (m1 * m1 + m2 * m2 + m3 * m3),
              0.5 * (d123 * v - m1 ** 3 - m2 ** 3 - m3 ** 3))
    within = lambda a, lo, hi: torch.minimum(torch.maximum(a, lo), hi)      # each piece of the volume holds in its range alone
    a = torch.where(v < v1, a1, torch.where(v < v2, within(a2, m1, m2), torch.where(
        v < v3, within(a3, m2, torch.minimum(m12, m3)),
        torch.where(above, within(a4, m3, torch.full_like(v, 0.5)), m3 * v + m12 / 2))))
    return torch.where(frac > 0.5, 1 - a, a)


def block_fractions(nrm, off):
    """Returns the volume fractions (k, block voxels) on the material side of the planes with the unit normals nrm
    (k, 3) and the offsets off (k,) of plane_cuts, in each voxel of the plane's voxel's block (BLOCK_SHIFTS)."""
    s = nrm.abs().sum(-1)
    m = (nrm.abs() / s[:, None])[:, None, :].expand(-1, len(BLOCK_SHIFTS), -1)
    shifts = torch.tensor(BLOCK_SHIFTS, dtype=nrm.dtype, device=nrm.device)
    return cut_volume(m, ((off[:, None] - nrm @ shifts.T) / s[:, None] + 0.5).clamp(0, 1))


def block_values(V, mask):
    """Returns the volume fractions (k, block voxels) of the blocks (BLOCK_SHIFTS) of the k voxels of mask (n, n, n) in
    V (n, n, n), and whether each block voxel lies in the grid (k, block voxels). A block voxel outside the grid gets
    the value of the nearest voxel in the grid."""
    idx = torch.nonzero(mask)
    shifts = torch.tensor(BLOCK_SHIFTS, dtype=idx.dtype, device=idx.device)
    top = torch.tensor(V.shape, dtype=idx.dtype, device=idx.device) - 1
    at = idx[:, None, :] + shifts[None]
    inside = ((at >= 0) & (at <= top)).all(-1)
    at = torch.minimum(at.clamp_min(0), top)
    return V[at[..., 0], at[..., 1], at[..., 2]], inside


def _unit(v):
    """Returns the vectors v (..., 3) scaled to unit length."""
    return v / v.norm(dim=-1, keepdim=True).clamp_min(CUT_TINY)


def fit_normals(block, inside, start):
    """Returns the unit normals (k, 3) of the planes whose volume fractions (block_fractions) are nearest in least
    squares to block (k, block voxels), the volume fractions of k voxels' blocks (block_values). Each plane holds its
    own voxel's volume fraction, and the block voxels where inside (k, block voxels) is False are left out. The search
    starts from the unit normals start (k, 3), and a plane moves only when its misfit falls."""
    target = block[:, len(BLOCK_SHIFTS) // 2]                  # each voxel's own volume fraction

    def residual(nrm):
        r = block_fractions(nrm, plane_offsets(nrm, target)) - block
        return torch.where(inside, r, torch.zeros_like(r))
    nrm = start.clone()
    res = residual(nrm)
    err = (res ** 2).sum(-1)
    eye = torch.eye(2, dtype=nrm.dtype, device=nrm.device)
    axes = torch.arange(3, device=nrm.device)
    for _ in range(CUT_FIT_ITERS):
        least = (nrm.abs().argmin(-1, keepdim=True) == axes).to(nrm.dtype)       # the axis farthest from the normal
        t1 = _unit(torch.linalg.cross(nrm, least))
        t2 = torch.linalg.cross(nrm, t1)
        J = torch.stack([(residual(_unit(nrm + CUT_FIT_STEP * t)) - res) / CUT_FIT_STEP for t in (t1, t2)], -1)
        Jt = J.transpose(1, 2)
        step = -torch.linalg.solve(Jt @ J + CUT_FIT_RIDGE * eye, Jt @ res[..., None])[..., 0]
        share = torch.ones_like(err)
        for _ in range(CUT_FIT_HALVINGS):
            trial = _unit(nrm + (share * step[:, 0])[:, None] * t1 + (share * step[:, 1])[:, None] * t2)
            r = residual(trial)
            e = (r ** 2).sum(-1)
            better = e < err
            nrm = torch.where(better[:, None], trial, nrm)
            res = torch.where(better[:, None], r, res)
            err = torch.where(better, e, err)
            share = torch.where(better, torch.zeros_like(share), 0.5 * share)    # a plane that moved waits
            if not bool((share > 0).any()):
                break
    return nrm


def plane_normals(Vd, mask, g=None):
    """Returns the outward unit normals (k, 3) that plane_cuts gives the k voxels of mask (n, n, n) in the float64 volume
    fractions Vd (n, n, n). g is block_gradient of Vd, when the caller has it. Use it when only some planes are needed."""
    nrm = _unit(-(block_gradient(Vd) if g is None else g)[mask])
    if _compiled_planes(Vd):
        from .nvrtc_raytrace import fit_planes
        return fit_planes(Vd, mask, nrm)
    block, inside = block_values(Vd, mask)
    return torch.cat([fit_normals(block[i:i + CUT_FIT_CHUNK], inside[i:i + CUT_FIT_CHUNK], nrm[i:i + CUT_FIT_CHUNK])
                      for i in range(0, len(nrm), CUT_FIT_CHUNK)] or [nrm])


def plane_cuts(V, cut_min=CUT_MIN, grad_min=CUT_GRAD_MIN):
    """Returns the planes that cut the partly filled voxels of the volume fractions V (n, n, n). It returns a mask
    (n, n, n) of the cut voxels (cut_mask), their outward unit normals (cut voxels, 3) and their offsets (cut voxels,).
    A cut voxel holds its material where (x - c) . normal <= offset, with x and the voxel's centre c in voxels. The part
    of the voxel on that side has the voxel's volume fraction. The plane's volume fractions in the voxel's block are
    nearest to V's in least squares (fit_normals), with the block voxels outside the grid left out, so the planes of an
    exact plane's volume fractions lie on it. The search starts from the direction down block_gradient."""
    Vd = V.detach().to(torch.float64)
    mask, g = _cut_voxels(Vd, cut_min, grad_min)
    nrm = plane_normals(Vd, mask, g)
    return mask, nrm, plane_offsets(nrm, Vd[mask])


def boundary_voxels(V):
    """Returns the voxels (n, n, n) at the material's boundary in the volume fractions V (n, n, n). The block of voxels around
    such a voxel holds volume fractions of at least BOUNDARY_LEVEL and volume fractions below it."""
    f, k = V[None, None], len(BLOCK_WEIGHTS)
    top = torch.nn.functional.max_pool3d(f, k, stride=1, padding=k // 2)[0, 0]
    bottom = -torch.nn.functional.max_pool3d(-f, k, stride=1, padding=k // 2)[0, 0]
    return (top >= BOUNDARY_LEVEL) & (bottom < BOUNDARY_LEVEL)


def cut_area(nrm, off):
    """Returns the area (in voxel faces) of each plane inside its voxel, for the unit normals nrm (..., 3) and the
    offsets off (...) that plane_cuts gives. It is also the derivative of the voxel's volume fraction with respect to
    the plane's offset."""
    s = nrm.abs().sum(-1)
    return cut_slope(nrm.abs() / s[..., None], off / s + 0.5) / s


def _share(s0, s1):
    """Returns the share of each segment that lies on the material side of a plane. s0 and s1 are the signed distances
    of the segment's ends from the plane, and they are negative on the material side."""
    den = s0.abs() + s1.abs()
    return torch.where(den > 0, ((-s0).clamp_min(0) + (-s1).clamp_min(0)) / den.clamp_min(CUT_TINY),
                       torch.ones_like(den))


def strip_share(s0, s1, h):
    """Returns _share averaged over the plane's positions within h (in voxels) of its own along its normal. A point ray
    then stands for a strip of rays, and h is the strip's half width along the normal. s0, s1 and h have one shape."""
    lo, d = torch.minimum(s0, s1), (s0 - s1).abs().clamp_min(CUT_TINY ** 0.5)

    def total(o):                                    # the integral of the share over the plane's moves up to o
        x = o - lo
        return torch.where(x <= 0, torch.zeros_like(x), torch.where(x < d, 0.5 * x * x / d, x - 0.5 * d))
    return (total(h) - total(-h)) / (2 * h)


def strip_slope(s0, s1, h):
    """Returns the derivative of strip_share with respect to the plane's offset."""
    return (_share(s0 - h, s1 - h) - _share(s0 + h, s1 + h)) / (2 * h)


def voxel_share(s0, s1, h, off, nrm):
    """Returns the share of each point ray's segment in a cut voxel that lies in the material, and the derivative of that
    share with respect to the plane's offset. The share is 0 when the plane leaves the voxel empty and 1 when it leaves
    the voxel full, and it changes continuously between them. s0, s1 and h are strip_share's. off holds the planes'
    offsets, and nrm (..., 3) holds their unit normals."""
    end = 0.5 * nrm.abs().sum(-1)                    # the voxel is empty at the offset -end and full at end
    empty = strip_share(s0 + off + end, s1 + off + end, h)
    full = strip_share(s0 + off - end, s1 + off - end, h)
    span = (full - empty).clamp_min(STRIP_SPAN_MIN)
    return ((strip_share(s0, s1, h) - empty) / span).clamp(0, 1), strip_slope(s0, s1, h) / span


def _assemble(rows, cols, vals, shape, device):
    """Returns the sparse CSR matrix of the given shape on device whose entries are the concatenated lists rows, cols
    and vals, sorted by row and then by column, and its transpose."""
    row = torch.cat(rows) if rows else torch.zeros(0, dtype=torch.long, device=device)
    col = torch.cat(cols) if cols else torch.zeros(0, dtype=torch.long, device=device)
    val = (torch.cat(vals) if vals else torch.zeros(0, dtype=torch.float64, device=device)).to(torch.float32)
    crow = torch.zeros(shape[0] + 1, dtype=torch.long, device=device)
    crow[1:] = torch.cumsum(torch.bincount(row, minlength=shape[0]), 0)
    del row
    A = _csr(crow, col, val, shape)
    crow_t, col_t, val_t = _transpose(crow, col, val, shape[1])
    return A, _csr(crow_t, col_t, val_t, (shape[1], shape[0]))


def _segments(O, D, lo, hi):
    """Returns the pieces of the rays O + t D inside the voxels of the box lo..hi. O (K, 3) holds the rays' points and D
    (3,) their common unit direction, in voxel index coordinates (voxel k spans k - 1/2 to k + 1/2 along each axis). lo
    and hi are the box's first and last voxel along each axis. It returns each piece's ray (S,), its voxel (S, 3) and
    the ray parameters t0 (S,) and t1 (S,) of its ends."""
    K, dev, dt = O.shape[0], O.device, O.dtype
    t_in = torch.full((K,), -math.inf, device=dev, dtype=dt)
    t_out = torch.full((K,), math.inf, device=dev, dtype=dt)
    hit = torch.ones(K, dtype=torch.bool, device=dev)
    ts = []
    for i in range(3):
        a, b = lo[i] - 0.5, hi[i] + 0.5
        if abs(float(D[i])) < PARALLEL_TOL:          # the ray runs along this axis's planes
            hit &= (O[:, i] >= a) & (O[:, i] <= b)
            continue
        planes = torch.arange(lo[i], hi[i] + 2, device=dev, dtype=dt) - 0.5
        t = (planes[None, :] - O[:, i:i + 1]) / float(D[i])
        ts.append(t)
        t_in = torch.maximum(t_in, torch.minimum(t[:, 0], t[:, -1]))
        t_out = torch.minimum(t_out, torch.maximum(t[:, 0], t[:, -1]))
    hit &= t_out > t_in
    idx = torch.nonzero(hit)[:, 0]
    if len(idx) == 0:
        e = torch.zeros(0, device=dev, dtype=dt)
        return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, 3, dtype=torch.long, device=dev), e, e
    a_, b_ = t_in[idx, None], t_out[idx, None]
    T = torch.cat([t[idx] for t in ts] + [a_, b_], 1)
    T, _ = torch.sort(torch.minimum(torch.maximum(T, a_), b_), 1)
    t0, t1 = T[:, :-1], T[:, 1:]
    keep = t1 > t0
    r = idx[:, None].expand_as(t0)[keep]
    t0, t1 = t0[keep], t1[keep]
    Dt = torch.as_tensor(D, device=dev, dtype=dt)
    mid = O[r] + (0.5 * (t0 + t1))[:, None] * Dt
    vox = torch.floor(mid + 0.5).long()
    for i in range(3):                               # rounding can put a midpoint on the box's face
        vox[:, i].clamp_(int(lo[i]), int(hi[i]))
    return r, vox, t0, t1


def _voxel_pieces(O, D, last):
    """Returns the ray parameters t0 (S,) and t1 (S,) at which the rays O + t D enter and leave one voxel each. O (S, 3)
    holds each ray's point relative to its voxel's centre, and D (3,) is the common unit direction. A ray that misses its
    voxel has t1 <= t0. last (S, 3) is True where the voxel is the box's last one along an axis. As in _segments, a ray on
    the plane between two voxels that runs along it belongs to the upper voxel, and to the box's last voxel on its face."""
    t0 = torch.full((len(O),), -math.inf, device=O.device, dtype=O.dtype)
    t1 = torch.full_like(t0, math.inf)
    for i in range(3):
        x = O[:, i]
        if abs(float(D[i])) < PARALLEL_TOL:
            inside = (x >= -0.5) & ((x < 0.5) | (last[:, i] & (x == 0.5)))
            t1 = torch.where(inside, t1, torch.full_like(t1, -math.inf))
            continue
        a, b = (-0.5 - x) / float(D[i]), (0.5 - x) / float(D[i])
        t0, t1 = torch.maximum(t0, torch.minimum(a, b)), torch.minimum(t1, torch.maximum(a, b))
    return t0, t1


def _transpose(crow, col, val, ncols):
    """Returns the CSR arrays (crow, col, val) of the transpose of the CSR matrix (crow, col, val) with ncols columns."""
    rows = torch.repeat_interleave(torch.arange(len(crow) - 1, device=col.device), crow[1:] - crow[:-1])
    order = torch.argsort(col, stable=True)
    crow_t = torch.zeros(ncols + 1, dtype=torch.long, device=col.device)
    crow_t[1:] = torch.cumsum(torch.bincount(col, minlength=ncols), 0)
    return crow_t, rows[order], val[order]


def _csr(crow, col, val, shape):
    """Returns the sparse CSR tensor of the arrays, with 32-bit indices when they fit."""
    if int(crow[-1]) < 2 ** 31 - 1 and shape[1] < 2 ** 31 - 1:
        crow, col = crow.to(torch.int32), col.to(torch.int32)
    return torch.sparse_csr_tensor(crow, col, val, size=shape, check_invariants=False)


def _layout(base):
    """Returns the MultiProjector whose geometry the rays of base follow, the number g of its detector cells per output
    pixel along each detector axis, whether each of those cells is its own ray, and the factor on the lengths."""
    if isinstance(base, DetectorSubRays):
        return base.inner, base.factor, base.sub_rays, 1.0
    if isinstance(base, FineProjector):
        return base.inner, base.factor, base.sub_rays, 1.0 / base.factor
    if isinstance(base, MultiProjector):
        return base, 1, True, 1.0
    raise TypeError('RayTraced wraps a MultiProjector, a DetectorSubRays or a FineProjector')


def _cells(mp, g, sub_rays, points):
    """Returns the rays of one view: each ray's detector row and channel (rays,), in voxels of mp from the detector's
    centre, the width of its detector cell, and the number of point rays along each detector axis."""
    L, w, half = mp.sub * mp.n, 1.0 / mp.sub, mp.n / 2.0
    P = L // g
    if g == 1 or sub_rays:
        r, c, fr, fc = np.meshgrid(np.arange(P), np.arange(P), np.arange(g), np.arange(g), indexing='ij')
        return ((r * g + fr).ravel() + 0.5) * w - half, ((c * g + fc).ravel() + 0.5) * w - half, w, points
    r, c = np.meshgrid(np.arange(P), np.arange(P), indexing='ij')
    return (r.ravel() * g + g / 2) * w - half, (c.ravel() * g + g / 2) * w - half, g * w, points * g


class _Grouped:
    """Holds a projector's groups of point rays (group_paths), for a copy whose rays join the same point rays."""

    def __init__(self, groups):
        self._groups = groups

    def _entry(self, s, device):
        """The groups are already there, so no matrices are built."""


class RayTraced:
    """The projections of a MultiProjector, a DetectorSubRays or a FineProjector (base), computed by rays traced
    exactly through the voxels, taken as cubes. The rays, their order and their units are those of base. Each ray is
    the mean of points x points point rays spread evenly over its detector cell. A ray that base gives as the mean of
    g x g detector cells (DetectorSubRays or FineProjector without sub_rays) has points g along each axis. Each point
    ray follows the beam's true direction through the mount (permutation, flips, rotation and shift), and nothing wraps
    around the volume's edges. Use it when a mount's rotation should turn the rays instead of interpolating the volume,
    or with a cut.

    cut: volume fractions (n, n, n) on base's volume grid. Each partly filled voxel then holds its material on one side
    of a plane (plane_cuts), and its matrix entries are the ray's length on that side divided by the voxel's volume
    fraction. Each point ray's length there is the mean over the point ray's strip of the detector cell. Projections
    are then right only for volumes that are those fractions times a value per voxel, such as the volume fractions
    themselves and the fractions times the strain. support: a mask (n, n, n) of the voxels that the rays see (by
    default the voxels with cut > 0, or all voxels without a cut). The volumes must be zero outside it. move: the
    volume's content is seen moved by this many voxels along the volume's axes.

    The matrices are built at the first projection, on the input's device, and kept. They are built again when base's
    geometry changes (set_mount, set_view_offsets and set_view_angles, which go to base). The rays cannot be split over
    processes. base must have ror_mask False.

    on_the_fly: True finds the uncut voxels' lengths during each projection instead of storing them. Only the cut voxels'
    entries are stored, so the memory grows with the material's surface and not with its volume. The projections are the
    same to single precision. Use it when the stored matrices do not fit in memory, since each projection takes longer.
    It needs a CUDA device and Triton.

    group_paths: with the sub-rays of a transmission average (base.sub_rays), each of a pixel's rays is the mean of the
    pixel's point rays with the nearest paths through the material, instead of neighbouring point rays. The number of
    rays, their weights and each pixel's mean path stay the same. A pixel averages transmissions, so its rays' mean
    paths should not join a short path and a long one, as neighbours do at a face almost parallel to the beam. The
    copies that moved() makes join the same point rays. It takes one material, and it does not work with on_the_fly.

    slope_fill: a number between CUT_MIN and 1/2, or None. A boundary voxel (boundary_voxels) that is empty or full has no
    plane, and a small change of its volume fraction gives it one. With slope_fill, tangent() takes the mean change of such a
    voxel's rays while its volume fraction moves by slope_fill from empty or full, with the plane that its neighbours give it.
    Without it, tangent() spreads the change evenly over the voxel. Use a value about as large as a fit's steps of these
    volume fractions, because their rays change unevenly near empty and full. even: a mask (n, n, n) of the voxels that keep
    the even change, such as those that hold more material than a full voxel. The copies that moved() makes have no slope_fill.

    with_tangent: with a cut, the matrices of tangent() are built in the same tracing as the projection's. Without it,
    tangent() builds them at its first use, and that tracing also builds the projection's matrices again."""

    traced = True

    def __init__(self, base, points=POINTS, cut=None, support=None, move=(0.0, 0.0, 0.0), with_tangent=False,
                 on_the_fly=False, group_paths=False, slope_fill=None, even=None):
        if active():
            raise NotImplementedError('RayTraced does not split its rays over processes')
        if slope_fill is not None and not CUT_MIN < slope_fill < 0.5:
            raise ValueError(f'RayTraced: slope_fill must lie between {CUT_MIN} and 0.5, not {slope_fill}')
        mp, g, sub_rays, scale = _layout(base)
        if mp.ror_mask:
            raise ValueError('RayTraced needs a projector with ror_mask False')
        self.base, self.points, self.move = base, int(points), tuple(float(v) for v in move)
        self._mp, self._scale = mp, scale
        self._cells = _cells(mp, g, sub_rays, self.points)
        self.rays_per_view = len(self._cells[0])
        n = mp.n
        if cut is not None:
            cut = torch.as_tensor(cut).detach().reshape(n, n, n)
        if support is None and cut is not None:
            support = cut > 0
        self.cut = cut
        self.support = None if support is None else torch.as_tensor(support).detach().reshape(n, n, n).bool()
        self.slope_fill = slope_fill
        self.even = None if even is None else torch.as_tensor(even).detach().reshape(n, n, n).bool()
        self.Q = base.Q
        views = [p.V for _, p in mp.parts]
        if list(base.counts) != [v * self.rays_per_view for v in views]:
            raise ValueError('RayTraced: the ray counts of the wrapped projector do not match its layout')
        self._views = views
        self._mats = {}               # series -> (geometry, A, A^T, D, D^T), shared with the copies that with_q makes
        self._planes = {}             # device -> the cut's planes (_cut_planes), shared with the copies
        self._given_planes = None     # the planes that give_planes has set
        self._sample_cut = None       # the cut of the whole sample that give_planes has set
        self._token = object()        # names this object's cut, support and move in geometry_key
        self.with_tangent = bool(with_tangent)
        self.on_the_fly = bool(on_the_fly)
        self.group_paths = bool(group_paths)
        if self.group_paths and self.on_the_fly:
            raise NotImplementedError('RayTraced: group_paths does not work with on_the_fly')
        if self.group_paths and not getattr(base, 'sub_rays', False):
            raise ValueError('RayTraced: group_paths needs a projector with the sub-rays of a transmission average')
        self._pixel_rays = base.factor ** 2 if self.group_paths else 1      # the rays that share a pixel's point rays
        self._leader = None           # group_paths: the projector whose paths group a moved copy's point rays
        self._groups = {}             # group_paths: (series, view) -> each point ray's ray, shared with the copies
        self._rays_ = {}              # (series, device) -> (geometry, _ray_tensors), shared with the copies
        self._box_ = None             # _box's result, once it is known
        self._fly_points = self.points           # the point rays that find the uncut voxels' lengths (fewer in coarse's copy)
        self._tangent = False         # True in the copies that tangent() makes: they add D, the tangent's difference

    def __getattr__(self, name):
        if name.startswith('__') or name in ('base',) + BLOCKED:
            raise AttributeError(name)
        if name == 'with_sub_rays':
            f = getattr(self.base, 'with_sub_rays')
            return lambda on: self._rewrap(f(on))
        return getattr(self.base, name)

    def _rewrap(self, base):
        """Returns a RayTraced of base with this one's points, cut, support and move."""
        if base is self.base:
            return self
        other = RayTraced(base, self.points, self.cut, self.support, self.move, self.with_tangent,
                          self.on_the_fly, self.group_paths, self.slope_fill, self.even)
        other._mp.chip_moves = self._mp.chip_moves
        other._given_planes, other._sample_cut = self._given_planes, self._sample_cut
        return other

    def with_q(self, Q):
        """Returns this projector for Q stacked volumes. The copy shares the matrices."""
        if Q == self.Q:
            return self
        other = object.__new__(RayTraced)
        other.__dict__.update(self.__dict__)
        other.Q = Q
        return other

    def moved(self, t, cut=None, support=None):
        """Returns a RayTraced of the same projector that sees the volume's content moved by t (voxels along the
        volume's axes) further than this one does, with its own cut and support. With group_paths, the copy's rays join
        the point rays that this projector's rays join, so the two projectors' rays can be combined."""
        other = RayTraced(self.base, self.points, cut, support, tuple(m + float(v) for m, v in zip(self.move, t)),
                          self.with_tangent, self.on_the_fly, self.group_paths)
        if self.group_paths:
            other._leader = self._leader or self
        return other

    def coarse(self, points):
        """Returns a cheaper copy of this projector with on_the_fly. The copy finds the uncut voxels' lengths with
        points x points point rays per ray, and it shares the matrices of the cut voxels. Its back is still the adjoint
        of its fwd. Use it for the curvature inside a solve whose gradient and loss come from this projector. Without
        on_the_fly it returns this projector, because the stored matrices cost the same for any number of point rays."""
        if not 1 <= int(points) <= self.points:
            raise ValueError(f'RayTraced.coarse takes 1 to {self.points} point rays along each axis')
        if not self.on_the_fly or int(points) == self._fly_points:
            return self
        other = object.__new__(RayTraced)
        other.__dict__.update(self.__dict__)
        other._fly_points = int(points)
        return other

    def tangent(self):
        """Returns the derivative of this projector's rays with respect to its cut c. Let u be a value per voxel. When
        c changes by dc, the rays of the volume c u with the cut c change by tangent().fwd(dc u) to first order. Each
        plane's normal is held in this derivative. Use it for a fit's gradient with respect to the volume fractions.
        An uncut voxel's entries are the projection's. A cut voxel's entry for a ray is the mean over the ray's point
        rays of the change of each point ray's length on the material side per unit change of the voxel's volume
        fraction. slope_fill changes the entries of the boundary's empty and full voxels. Without a cut, it returns this
        projector. The copy shares the matrices."""
        if self.cut is None:
            return self
        other = object.__new__(RayTraced)
        other.__dict__.update(self.__dict__)
        other._tangent = True
        return other

    def geometry_key(self):
        """Returns a value that describes this projector's geometry, as tomo._geometry_key does for the package's."""
        return ('traced', self.points, self._fly_points, self.move, id(self._token), _geometry_key(self.base),
                tuple(self._chip_moves(s).tobytes() for s in range(len(self._views))))

    def set_chip_moves(self, moves):
        """Displaces the chips of a detector that is made of chips x chips equal parts. moves (series, chips, chips, 2)
        holds each chip's place minus its place on the detector's even grid, along the rows and the channels, in detector
        pixels. On a chip that is displaced by +1 channel, the sample's shadow appears one channel lower. None takes the
        displacements away. Every projector with the same base follows them. Use it when the chips lie apart from their
        nominal places. A fit must make its ray maps again afterwards (TomoFit.sync). It needs stored matrices."""
        if moves is not None:
            moves = np.array(moves, float)
            if moves.ndim != 4 or moves.shape[0] != len(self._mp.parts) or moves.shape[1] != moves.shape[2] or moves.shape[3] != 2:
                raise ValueError(f'set_chip_moves: the displacements have the shape {moves.shape}, not (series, chips, chips, 2)')
        self._mp.chip_moves = moves

    def base_chip_moves(self):
        """Returns the displacements that set_chip_moves set, or None."""
        return self._mp.chip_moves

    def _chip_moves(self, s):
        """Returns the displacements (chips, chips, 2) of series s's chips. A detector without them counts as one chip."""
        moves = self._mp.chip_moves
        return np.zeros((1, 1, 2)) if moves is None else moves[s]

    def _pixel_pitch(self):
        """Returns the distance between the detector's pixels, in voxels."""
        return self._mp.n / (getattr(self.base, 'n_det', None) or self._mp.n * self._mp.sub)

    def chip_of_rays(self, s, chips):
        """Returns the chip (rays per view,) of each ray of a view of series s, on a detector of chips x chips chips that
        are numbered row by row."""
        at = lambda x: np.clip(np.floor((x + self._mp.n / 2.0) * chips / self._mp.n).astype(int), 0, chips - 1)
        rows, chans = self._cells[:2]
        return at(rows) * chips + at(chans)

    # ---- the geometry ----
    def _series_geometry(self, s):
        """Returns a value that changes when series s's geometry changes."""
        mp = self._mp
        tr, p = mp.parts[s]
        return (tr, p.angles.tobytes(), float(mp.offsets[s]), np.asarray(mp.view_extra[s], float).tobytes(),
                self._chip_moves(s).tobytes())

    def _transform(self, s):
        """Returns series s's map from its frame to the volume's index axes (3, 3) and its shift (3,)."""
        (perm, signs, shift, rot), _ = self._mp.parts[s]
        Pi = np.zeros((3, 3))
        for i, p in enumerate(perm):
            Pi[p, i] = 1.0                           # series axis i is the volume's axis perm[i]
        return Pi @ np.diag(np.asarray(signs, float)) @ rotation_matrix(rot), np.asarray(shift, float)

    def point_rays(self, s, v, device=None):
        """Returns the point rays of view v of series s: their points (rays per view x points^2, 3) and their common
        unit direction (3,), in the volume's voxel index coordinates. A ray's point rays follow each other, in the order
        (detector row, channel) of their positions in its cell. The points are a numpy array, or with device a float64
        tensor that is computed there."""
        mp = self._mp
        T, shift = self._transform(s)
        a = float(mp.parts[s][1].angles[v])
        off = float(mp.offsets[s]) + float(mp.view_extra[s][v])
        rows, chans, w, M = self._cells
        o = ((np.arange(M) + 0.5) / M - 0.5) * w
        moves, chip_shift = self._chip_moves(s), None
        if moves.any():                              # a chip's displacement moves the origin of its point rays
            along = self._pixel_pitch() * np.stack([T[:, 2], T @ np.array([-math.sin(a), math.cos(a), 0.0])])       # the row and channel directions
            chip_shift = np.repeat(moves.reshape(-1, 2)[self.chip_of_rays(s, len(moves))] @ along, M * M, 0)
        D = T @ np.array([math.cos(a), math.sin(a), 0.0])
        if device is not None:                       # the same points as a sum of a row's, a channel's and a fixed vector
            on = lambda x: torch.as_tensor(np.asarray(x, np.float64), device=device)
            eu = np.array([-math.sin(a), math.cos(a), 0.0])
            fixed = T @ (-off * eu - shift) + (mp.n - 1) / 2.0 - np.asarray(self.move)
            J = (on(rows)[:, None] + on(o)[None, :])[:, :, None, None] * on(T[:, 2])
            U = (on(chans)[:, None] + on(o)[None, :])[:, None, :, None] * on(T @ eu) + on(fixed)
            X = (J + U).reshape(-1, 3)
            return (X if chip_shift is None else X + on(chip_shift)), D
        J = np.broadcast_to(rows[:, None, None] + o[None, :, None], (len(rows), M, M))
        U = np.broadcast_to(chans[:, None, None] + o[None, None, :], (len(rows), M, M)) - off
        P0 = np.stack([-math.sin(a) * U, math.cos(a) * U, J], -1).reshape(-1, 3)    # the series frame, centred
        c = (mp.n - 1) / 2.0
        X = (P0 - shift) @ T.T + c - np.asarray(self.move)
        return (X if chip_shift is None else X + chip_shift), D

    def _strips(self, s, v, nrm):
        """Returns the half width (k,) of a point ray's strip along each of the unit normals nrm (k, 3), in view v of
        series s. The strip is as wide as the distance between neighbouring point rays."""
        T, _ = self._transform(s)
        a = float(self._mp.parts[s][1].angles[v])
        _, _, w, M = self._cells
        across = np.stack([T @ np.array([-math.sin(a), math.cos(a), 0.0]), T @ np.array([0.0, 0.0, 1.0])], 1)
        across = torch.as_tensor(across, dtype=nrm.dtype, device=nrm.device)     # the channel and row directions
        return (0.5 * w / M * (nrm @ across).abs().amax(1)).clamp_min(STRIP_MIN)

    def _group(self, s, v, k0, count, r, path, total=None):
        """Returns the ray of view v (count,) that each of the point rays k0, k0 + 1, ... belongs to. r and path are the
        traced pieces' point rays, counted from k0, and their lengths through the material. total holds each point ray's sum of
        those lengths, when the caller has it."""
        per = self._cells[3] ** 2
        device = (r if total is None else total).device
        if self._pixel_rays == 1:
            return torch.div(torch.arange(k0, k0 + count, device=device), per, rounding_mode='floor')
        if self._leader is not None:
            return self._leader._groups[s, v][k0:k0 + count].to(device).long()
        m = self._pixel_rays * per                          # the point rays of a pixel, one after the other
        if total is None:
            total = torch.zeros(count, dtype=path.dtype, device=path.device).index_add_(0, r, path)
        total = torch.round(total / PATH_TIE)               # equal paths keep the point rays' order, whatever their sums' rounding
        order = torch.argsort(total.reshape(-1, m), dim=1, stable=True)
        place = torch.empty_like(order).scatter_(1, order, torch.arange(m, device=device).expand_as(order))
        first = torch.arange(len(order), device=device)[:, None] * self._pixel_rays + k0 // per
        ray = (first + torch.div(place, per, rounding_mode='floor')).reshape(-1)
        if k0 == 0:
            self._groups[s, v] = torch.empty(self.rays_per_view * per, dtype=torch.int32, device=device)
        self._groups[s, v][k0:k0 + count] = ray.int()
        return ray

    def _point_grid(self):
        """Returns the even detector grid that a view's point rays lie on: the first row and channel, the spacing, and
        each grid point's point ray (rows, channels), -1 where there is none. Returns None when they lie on no such
        grid."""
        rows, chans, w, M = self._cells
        step, o = w / M, ((np.arange(M) + 0.5) / M - 0.5) * w
        first, place = [], []
        for x in (rows, chans):
            x = x[:, None] + o[None, :]
            k = (x - x.min()) / step
            if np.abs(k - np.rint(k)).max() > GRID_TOL:
                return None
            first.append(float(x.min()))
            place.append(np.rint(k).astype(np.int64))
        ray = np.full((place[0].max() + 1, place[1].max() + 1), -1, np.int64)
        ray[place[0][:, :, None], place[1][:, None, :]] = np.arange(len(rows) * M * M).reshape(-1, M, M)
        if (ray >= 0).sum() != len(rows) * M * M:                  # two point rays at one place
            return None
        return first, step, ray

    def _cut_segments(self, s, v, X, D, vox, grid, last):
        """Returns _segments' pieces of view v's point rays X inside the voxels vox (C, 3) alone. It tries only the point
        rays near each voxel's shadow on the detector, so its cost grows with the voxels and not with the volume. grid is
        _point_grid's result, with the point rays as a tensor. last (3,) is the box's last voxel along each axis."""
        (row0, chan0), step, ray = grid
        T, _ = self._transform(s)
        a = float(self._mp.parts[s][1].angles[v])
        axes = np.stack([T[:, 2], T @ np.array([-math.sin(a), math.cos(a), 0.0])])          # the row and channel directions
        rows, chans, w, M = self._cells
        o0 = (0.5 / M - 0.5) * w
        on = lambda x: torch.as_tensor(x, dtype=X.dtype, device=X.device)
        at = (vox.to(X.dtype) - X[0]) @ on(axes.T) + on([rows[0] + o0 - row0, chans[0] + o0 - chan0])
        half = 0.5 * np.abs(axes).sum(1)                                     # half the shadow's width along each direction
        near = torch.ceil((at - on(half)) / step - GRID_TOL).long()          # the first point ray that can hit each voxel
        many = [int(2 * h / step + 2 * GRID_TOL) + 1 for h in half]          # ... and how many to try
        shift = torch.cartesian_prod(*(torch.arange(m, device=X.device) for m in many))
        size = torch.tensor(ray.shape, device=X.device)
        out = []
        for c in torch.split(torch.arange(len(vox), device=X.device), max(1, TRACE_CHUNK // len(shift))):
            k = near[c][:, None, :] + shift[None]
            hit = ((k >= 0) & (k < size)).all(-1)
            which, k = c[torch.nonzero(hit)[:, 0]], k[hit]
            r = ray[k[:, 0], k[:, 1]]
            r, which = r[r >= 0], which[r >= 0]
            t0, t1 = _voxel_pieces(X[r] - vox[which].to(X.dtype), D, vox[which] == last)
            keep = t1 > t0
            out.append((r[keep], vox[which[keep]], t0[keep], t1[keep]))
        return tuple(torch.cat(x) for x in zip(*out))

    # ---- the matrices ----
    def _columns(self, device):
        """Returns the volume voxels (flat indices) that are the matrices' columns, or None for all voxels."""
        if self.support is None:
            return None
        return torch.nonzero(self.support.reshape(-1).to(device))[:, 0]

    def _cut_planes(self, device):
        """Returns plane_cuts of the cut on device, as the flat indices of the cut voxels, their normals and their
        offsets. They are found once for each device, so every series' matrices use the same planes."""
        key = str(torch.device(device))
        hit = self._planes.get(key)
        if hit is None and self._given_planes is not None:
            hit = self._planes[key] = tuple(x.to(device) for x in self._given_planes)
        if hit is None and self._planes:
            hit = self._planes[key] = tuple(x.to(device) for x in next(iter(self._planes.values())))
        if hit is None:
            mask, nrm, off = plane_cuts(self.cut.to(device))
            hit = self._planes[key] = (torch.nonzero(mask.reshape(-1))[:, 0], nrm, off)
        return hit

    def give_planes(self, index, normals, offsets, sample_cut=None):
        """Sets the planes of the cut voxels, which the projector otherwise finds from its cut. index holds the flat indices of the voxels, normals (k, 3) the
        planes' unit normals out of the material, and offsets (k,) their offsets, as plane_cuts gives them. The cut must hold each voxel's volume fraction on
        that side of its plane. Call it before the first projection. The projector keeps the planes when the scans move. When the volume is a piece of a sample,
        sample_cut (n, n, n) is the cut of the whole sample, and nvrtc_trace.join_groups sorts the point rays by their paths through that."""
        if self.cut is None or self._planes:
            raise RuntimeError('RayTraced.give_planes needs a projector with a cut that has not projected yet')
        self._given_planes, self._sample_cut = (index, normals, offsets), sample_cut

    def given_planes(self):
        """Returns the arguments of give_planes, or None when it was not called."""
        return None if self._given_planes is None else (*self._given_planes, self._sample_cut)

    def hold_planes(self, other):
        """Gives the planes of this projector's cut the directions that they have in the traced projector other, whose cut is a
        nearby one. Use it for the trials of a step on the volume fractions, before the first projection. The rays then change
        smoothly with the volume fractions.

        A voxel whose volume fraction can be cut in both projectors is cut here if it is cut in other, with other's normal. Its
        offset still gives it its own volume fraction. Every other voxel gets the plane that plane_cuts finds. The copies that
        moved made are projectors of their own."""
        if self.cut is None or other.cut is None:
            raise ValueError('RayTraced.hold_planes needs two projectors with a cut')
        if self._planes:
            raise RuntimeError('RayTraced.hold_planes must come before the first projection')
        device = other.cut.device
        index, theirs, _ = other._cut_planes(device)
        cut, before = (x.to(device, torch.float64).reshape(-1) for x in (self.cut, other.cut))
        both = (cut > CUT_MIN) & (cut < 1 - CUT_MIN) & (before > CUT_MIN) & (before < 1 - CUT_MIN)
        held = torch.zeros_like(both)
        held[index] = both[index]
        volume = cut.reshape(self.cut.shape)
        own, gradient = _cut_voxels(volume, CUT_MIN, CUT_GRAD_MIN)
        fresh = own & ~both.reshape(own.shape)
        nrm = torch.zeros(len(cut), 3, dtype=torch.float64, device=device)
        nrm[index] = theirs.to(torch.float64)
        nrm[fresh.reshape(-1)] = plane_normals(volume, fresh, gradient).to(torch.float64)
        index = torch.nonzero(held | fresh.reshape(-1))[:, 0]
        self._planes[str(device)] = index, nrm[index], plane_offsets(nrm[index], cut[index])

    def _box(self):
        """Returns the first and the last voxel along each axis that the rays see, as two lists."""
        if self._box_ is None:
            self._box_ = [0, 0, 0], [self._mp.n - 1] * 3
            if self.support is not None and bool(self.support.any()):
                idx = torch.nonzero(self.support)
                self._box_ = idx.min(0).values.tolist(), idx.max(0).values.tolist()
        return self._box_

    def _ray_tensors(self, s, device):
        """Returns what triton_raytrace.project needs of series s on device: each view's direction, row vector, channel
        vector and origin (views, 12), the rays' rows and channels, and the point rays' offsets."""
        if self._chip_moves(s).any():
            raise NotImplementedError('RayTraced: displaced chips do not work with on_the_fly')
        geo, key = self._series_geometry(s), (s, str(device), self._fly_points)
        hit = self._rays_.get(key)
        if hit is None or hit[0] != geo:
            mp = self._mp
            T, shift = self._transform(s)
            rows, chans, w, _ = self._cells
            M = self._fly_side()
            views = []
            for v, a in enumerate(mp.parts[s][1].angles):
                a, off = float(a), float(mp.offsets[s]) + float(mp.view_extra[s][v])
                eu = np.array([-math.sin(a), math.cos(a), 0.0])
                x0 = T @ (-off * eu - shift) + (mp.n - 1) / 2.0 - np.asarray(self.move)
                views.append(np.concatenate([T @ np.array([math.cos(a), math.sin(a), 0.0]), T[:, 2], T @ eu, x0]))
            f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device).contiguous()
            hit = (geo, (f32(views), f32(rows), f32(chans), f32(((np.arange(M) + 0.5) / M - 0.5) * w)))
            self._rays_[key] = hit
        return hit[1]

    def _fly_side(self):
        """Returns the number of point rays along each side of a ray's detector cell that _lengths takes."""
        return self._cells[3] // self.points * self._fly_points

    def _lengths(self, s, X, Y=None, view=None):
        """The projections with every voxel uncut, found on the fly. It returns series s's rays of the volumes X
        (n^3, Q), or with Y the adjoint (n^3, Q) of the rays Y. view takes one view of the series."""
        from .triton_raytrace import project
        n, back = self._mp.n, Y is not None
        src = Y if back else X
        if src.device.type != 'cuda':
            raise RuntimeError('RayTraced: on_the_fly needs volumes and rays on a CUDA device')
        views, rows, chans, offs = self._ray_tensors(s, src.device)
        views = views if view is None else views[view:view + 1]
        lo, hi = self._box()
        out = torch.zeros(n ** 3 if back else len(views) * len(rows), src.shape[1], device=src.device,
                          dtype=torch.float32)
        for q in range(0, src.shape[1], KERNEL_Q):               # the kernels take up to KERNEL_Q volumes at once
            one = src.shape[1] <= KERNEL_Q
            a = (src if one else src[:, q:q + KERNEL_Q]).contiguous()
            b = out if one else torch.zeros(len(out), a.shape[1], device=out.device, dtype=torch.float32)
            project(*((b, a) if back else (a, b)), views, rows, chans, offs, n, lo, hi,
                    self._scale / self._fly_side() ** 2, back)
            if not one:
                out[:, q:q + KERNEL_Q] = b
        return out

    def _build(self, s, device, tangent=False):
        """Returns series s's matrix (rays, columns) and its transpose, as sparse CSR tensors on device. With on_the_fly
        it is that matrix minus the one with every voxel uncut, with entries for the cut voxels only. With tangent
        and a cut, it then returns D and its transpose: the tangent's matrix minus the projection's, with entries for
        the cut voxels only. Otherwise those two are None."""
        mp, n = self._mp, self._mp.n
        rows_, _, _, M = self._cells
        rpv, per = self.rays_per_view, M * M
        cols = self._columns(device)
        ncols = n ** 3 if cols is None else len(cols)
        colmap = None
        if cols is not None:
            colmap = torch.full((n ** 3,), -1, dtype=torch.long, device=device)
            colmap[cols] = torch.arange(len(cols), device=device)
        lo, hi = self._box()
        if self._leader is not None:
            self._leader._entry(s, device)                  # its rays group this copy's point rays
        cutv = None
        if self.cut is not None:
            idx, nrm, off = self._cut_planes(device)
            cutv = (torch.zeros(n ** 3, dtype=torch.bool, device=device),
                    torch.zeros(n ** 3, 3, dtype=torch.float64, device=device),
                    torch.zeros(n ** 3, dtype=torch.float64, device=device),
                    self.cut.reshape(-1).to(device, torch.float64),
                    torch.ones(n ** 3, dtype=torch.float64, device=device))
            cutv[0][idx] = True
            cutv[1][idx] = nrm
            cutv[2][idx] = off
            cutv[4][idx] = cut_area(nrm, off).clamp_min(CUT_TINY)     # the volume fraction's change per offset
        fill = None if self.cut is None else self.cut.reshape(-1).to(device, torch.float64)
        tangent = tangent and cutv is not None
        crossings = sum(hi[i] - lo[i] + 2 for i in range(3)) + 2
        whole_px = per * self._pixel_rays
        chunk = max(1, TRACE_CHUNK // (crossings * whole_px)) * whole_px     # point rays per chunk: whole pixels
        weight = self._scale / per
        main, diff = ([], [], []), ([], [], [])
        grid = cut_vox = None
        if self.on_the_fly and cutv is not None and len(idx):       # only the cut voxels' entries are kept: trace those alone
            grid = self._point_grid()
            last = torch.tensor(hi, device=device)
            cut_vox = torch.stack([torch.div(idx, n * n, rounding_mode='floor'), torch.div(idx, n, rounding_mode='floor') % n,
                                   idx % n], 1)
            cut_vox = cut_vox[((cut_vox >= torch.tensor(lo, device=device)) & (cut_vox <= last)).all(1)]
            if grid is not None:
                grid = grid[:2] + (torch.as_tensor(grid[2], device=device),)
                chunk = rpv * per                                   # a view at once

        def add(lists, v, ray, r, f, ln):
            """Adds the pieces' lengths ln, summed per ray and column, to the entry lists. ray holds each point ray's
            ray, and r the pieces' point rays."""
            col = f if colmap is None else colmap[f]
            keep = col >= 0
            row = v * rpv + ray[r[keep]]
            key, inv = torch.unique(row * ncols + col[keep], return_inverse=True)
            val = torch.zeros(len(key), dtype=torch.float64, device=device).index_add_(0, inv, ln[keep] * weight)
            lists[0].append(torch.div(key, ncols, rounding_mode='floor'))
            lists[1].append(key % ncols)
            lists[2].append(val)

        compiled = not self.on_the_fly and self._compiled(device)
        if compiled:
            self._build_views(s, device, lo, hi, cutv, fill, tangent, weight, add, main, diff)
        for v in range(0 if compiled else self._views[s]):
            X, D = self.point_rays(s, v, device)
            Dt = torch.as_tensor(D, device=device)
            if cutv is not None:
                half = torch.ones(n ** 3, dtype=torch.float64, device=device)
                half[idx] = self._strips(s, v, nrm)
            for k0 in range(0, len(X), chunk):
                O = X[k0:k0 + chunk]
                r, vox, t0, t1 = (_segments(O, D, lo, hi) if grid is None else
                                  self._cut_segments(s, v, O, D, cut_vox, grid, last))
                f = (vox[:, 0] * n + vox[:, 1]) * n + vox[:, 2]
                ln = t1 - t0
                whole = ln.clone() if self.on_the_fly else None
                gain = None
                if cutv is not None:
                    c_ = torch.nonzero(cutv[0][f])[:, 0]
                    if len(c_):
                        fc, vc = f[c_], vox[c_].to(torch.float64)
                        base_pt = O[r[c_]] - vc
                        s0 = ((base_pt + t0[c_, None] * Dt) * cutv[1][fc]).sum(-1) - cutv[2][fc]
                        s1 = ((base_pt + t1[c_, None] * Dt) * cutv[1][fc]).sum(-1) - cutv[2][fc]
                        chord, h = ln[c_], half[fc]
                        share, slope = voxel_share(s0, s1, h, cutv[2][fc], cutv[1][fc])
                        ln[c_] = chord * share / cutv[3][fc]
                        gain = chord * slope                      # the length's change per unit of the plane's offset
                ray = self._group(s, v, k0, len(O), r, ln if self.cut is None else ln * fill[f])
                if gain is not None and tangent:
                    add(diff, v, ray, r[c_], fc, gain / cutv[4][fc] - ln[c_])
                if gain is not None and self.on_the_fly:
                    add(main, v, ray, r[c_], fc, ln[c_] - whole[c_])
                if not self.on_the_fly:
                    add(main, v, ray, r, f, ln)
        shape = (self._views[s] * rpv, ncols)
        A, At = _assemble(*main, shape, device)
        del main
        if not tangent:
            return A, At, None, None
        return (A, At) + _assemble(*diff, shape, device)

    def _with_edges(self, s, device, D, Dt):
        """Returns D and D^T of series s with the entries that slope_fill gives the boundary's empty and full voxels."""
        fill, cut = self.slope_fill, self.cut.to(device, torch.float64)
        empty, full = cut <= CUT_MIN, cut >= 1 - CUT_MIN
        mask = boundary_voxels(cut) & (empty | full) & (block_gradient(cut).norm(dim=-1) >= CUT_GRAD_MIN)
        if self.even is not None:
            mask = mask & ~self.even.to(device)
        if not bool(mask.any()):
            return D, Dt
        nrm = plane_normals(cut, mask)
        moved = torch.where(mask, torch.where(empty, fill, 1 - fill), cut)
        q = object.__new__(RayTraced)                      # the same rays with planes in those voxels alone
        q.__dict__.update(self.__dict__)
        q.cut, q._mats, q.slope_fill = moved, {}, None
        q.on_the_fly = True                                # _build then returns the entries minus the whole voxels'
        q._planes = {str(torch.device(device)): (torch.nonzero(mask.reshape(-1))[:, 0], nrm, plane_offsets(nrm, moved[mask]))}
        q._leader = _Grouped((self._leader or self)._groups) if self.group_paths else None
        E, Et = q._build(s, device)[:2]
        # The entries are lengths per unit volume fraction. An empty voxel gains fill of them. A full voxel loses the difference
        # between its whole lengths and 1 - fill of them.
        scale = torch.where(empty.reshape(-1), 1.0, -(1 - fill) / fill).to(torch.float32)
        cols = self._columns(device)
        scale = scale if cols is None else scale[cols]
        row = torch.repeat_interleave(torch.arange(Et.shape[0], device=device), Et.crow_indices().diff().long())
        E = _csr(E.crow_indices(), E.col_indices(), E.values() * scale[E.col_indices().long()], E.shape)
        Et = _csr(Et.crow_indices(), Et.col_indices(), Et.values() * scale[row], Et.shape)
        return D + E, Dt + Et

    def _compiled(self, device):
        """Returns whether _build may take the compiled tracer (triton_raytrace.pieces), which needs a CUDA device and Triton."""
        if torch.device(device).type != 'cuda':
            return False
        try:
            from . import triton_raytrace                     # noqa: F401
        except ImportError:
            _warn_once(None, 'triton', 'RayTraced builds its matrices view by view, because Triton cannot be imported. The matrices are the same, and '
                       'each build takes about twice as long on a large GPU. Install triton for this Python to use the compiled tracer.')
            return False
        return True

    def _build_views(self, s, device, lo, hi, cutv, fill, tangent, weight, add, main, diff):
        """_build's pass over series s's views with the compiled tracer, which takes several views at once. The arguments are
        _build's. It gives the same entries as the pass view by view, to rounding."""
        from .triton_raytrace import pieces
        rpv, per, n = self.rays_per_view, self._cells[3] ** 2, self._mp.n
        K = rpv * per
        along = sum(hi[i] - lo[i] + 1 for i in range(3)) / 2          # about how many voxels a point ray crosses
        step = chunk_items(device, K * along * PIECE_BYTES, max(1, int(PIECES_AT_ONCE // (K * along))))
        where = None
        if cutv is not None:
            cut_idx = torch.nonzero(cutv[0])[:, 0]
            where = torch.zeros(n ** 3, dtype=torch.long, device=device)
            where[cut_idx] = torch.arange(len(cut_idx), device=device)
            nrm = cutv[1][cut_idx]
        for v0 in range(0, self._views[s], step):
            views = range(v0, min(v0 + step, self._views[s]))
            rays = [self.point_rays(s, v, device) for v in views]
            O = torch.stack([x for x, _ in rays])
            Dt = torch.as_tensor(np.stack([d for _, d in rays]), device=device)
            r, f, t0, t1 = pieces(O, Dt, n, lo, hi)
            r, f, O = r.long(), f.long(), O.reshape(-1, 3)
            ln = t1 - t0
            gain = None
            if cutv is not None:
                c_ = torch.nonzero(cutv[0][f])[:, 0]
                if len(c_):
                    fc, rc = f[c_], r[c_]
                    vc = torch.div(rc, K, rounding_mode='floor')
                    vox = torch.stack([torch.div(fc, n * n, rounding_mode='floor'),
                                       torch.div(fc, n, rounding_mode='floor') % n, fc % n], 1).to(torch.float64)
                    normal, offset = cutv[1][fc], cutv[2][fc]
                    first = ((O[rc] - vox) * normal).sum(-1) - offset
                    slope = (Dt[vc] * normal).sum(-1)
                    h = torch.stack([self._strips(s, v, nrm) for v in views])[vc, where[fc]]
                    chord = ln[c_]
                    share, turn = voxel_share(first + t0[c_] * slope, first + t1[c_] * slope, h, offset, normal)
                    ln[c_] = chord * share / cutv[3][fc]
                    gain = chord * turn
            path = ln if fill is None else ln * fill[f]
            total = torch.zeros(len(views) * K, dtype=path.dtype, device=device).index_add_(0, r, path)
            ray = torch.cat([self._group(s, v, 0, K, None, None, total[i * K:(i + 1) * K]) + i * rpv for i, v in enumerate(views)])
            if gain is not None and tangent:
                add(diff, v0, ray, r[c_], fc, gain / cutv[4][fc] - ln[c_])
            add(main, v0, ray, r, f, ln)

    def _entry(self, s, device):
        """Returns series s's matrices (A, A^T, D, D^T) on device. They are built when missing, when the series'
        geometry changed, or when this copy is a tangent and D is missing."""
        geo = self._series_geometry(s)
        hit = self._mats.get(s)
        if hit is None or hit[0] != geo or (self._tangent and hit[3] is None):
            hit = self._build(s, device, self.with_tangent or self._tangent)
            if self.slope_fill is not None and hit[2] is not None:
                hit = hit[:2] + self._with_edges(s, device, *hit[2:])
            hit = (geo,) + hit
            self._mats[s] = hit
        dev = torch.device(device)
        if hit[1].device != dev:
            hit = (geo,) + tuple(None if m is None else m.to(dev) for m in hit[1:])
            self._mats[s] = hit
        return hit[1:]

    def _matrix(self, s, device):
        """Returns series s's matrix and its transpose on device, built when missing or when its geometry changed."""
        return self._entry(s, device)[:2]

    def matrix_entries(self):
        """Returns the number of stored entries of each series' matrix that has been built (its transpose holds as
        many)."""
        return {s: int(h[1].values().numel()) for s, h in self._mats.items()}

    # ---- the projections ----
    def _gather(self, vols):
        n = self._mp.n
        X = vols.reshape(n ** 3, -1)
        cols = self._columns(vols.device)
        return (X if cols is None else X[cols]).to(torch.float32), cols

    def _spread(self, X):
        """Returns the volumes (n^3, Q) of the columns X (columns, Q), zero in the voxels that are not columns."""
        cols = self._columns(X.device)
        if cols is None:
            return X
        full = torch.zeros(self._mp.n ** 3, X.shape[1], device=X.device, dtype=X.dtype)
        full[cols] = X
        return full

    def _apply(self, s, X):
        """Returns series s's matrix times X (columns, Q). A tangent copy adds D times X."""
        if self.on_the_fly and self.cut is None:
            return self._lengths(s, self._spread(X))
        A, _, D, _ = self._entry(s, X.device)
        Y = A @ X + D @ X if self._tangent else A @ X
        return Y + self._lengths(s, self._spread(X)) if self.on_the_fly else Y

    def _apply_t(self, s, Y):
        """Returns the transpose of series s's matrix times Y (series s's rays, Q). A tangent copy adds D^T times Y."""
        cols = self._columns(Y.device)
        whole = None
        if self.on_the_fly:
            whole = self._lengths(s, None, Y)
            whole = whole if cols is None else whole[cols]
            if self.cut is None:
                return whole
        _, At, _, Dt = self._entry(s, Y.device)
        X = At @ Y + Dt @ Y if self._tangent else At @ Y
        return X if whole is None else X + whole

    def project_series(self, s, vols):
        """Returns series s's rays for the volumes (n, n, n, Q)."""
        X, _ = self._gather(vols)
        return self._apply(s, X).to(vols.dtype)

    def fwd(self, vols):
        """Returns the rays (rays, Q) of the volumes (n, n, n, Q), series after series."""
        X, _ = self._gather(vols)
        return torch.cat([self._apply(s, X) for s in range(len(self._views))], 0).to(vols.dtype)

    def back(self, rays):
        """Returns the adjoint of fwd applied to rays (rays, Q): volumes (n, n, n, Q)."""
        n, dev = self._mp.n, rays.device
        acc = None
        for s, r in enumerate(torch.split(rays, list(self.counts), 0)):
            b = self._apply_t(s, r.to(torch.float32).contiguous())
            acc = b if acc is None else acc + b
        cols = self._columns(dev)
        if cols is None:
            out = acc
        else:
            out = torch.zeros(n ** 3, rays.shape[1], device=dev, dtype=torch.float32)
            out[cols] = acc
        return out.reshape(n, n, n, -1).to(rays.dtype)

    def split_fwd(self, vols, extra):
        """Returns fwd(vols) + tangent().fwd(extra) - fwd(extra) for the volumes vols and extra (n, n, n, Q). It takes
        one projection where the three calls take three. It needs a projector with a cut. Use it for a change of the
        volume fractions that moves a plane in part of each voxel's change only (extra)."""
        (X, _), (Z, _) = self._gather(vols), self._gather(extra)
        plain = self._plain()
        return torch.cat([plain._apply(s, X) + self._difference(s, X.device)[0] @ Z
                          for s in range(len(self._views))], 0).to(vols.dtype)

    def split_back(self, rays):
        """Returns back(rays) and tangent().back(rays) - back(rays), each (n, n, n, Q), for the cost of one
        back-projection. It is the adjoint of split_fwd."""
        n, dev, cols, plain = self._mp.n, rays.device, self._columns(rays.device), self._plain()
        out = None
        for s, r in enumerate(torch.split(rays, list(self.counts), 0)):
            r = r.to(torch.float32).contiguous()
            two = (plain._apply_t(s, r), self._difference(s, dev)[1] @ r)
            out = two if out is None else tuple(a + b for a, b in zip(out, two))
        if cols is not None:
            full = [torch.zeros(n ** 3, rays.shape[1], device=dev, dtype=torch.float32) for _ in out]
            for f, x in zip(full, out):
                f[cols] = x
            out = full
        return tuple(x.reshape(n, n, n, -1).to(rays.dtype) for x in out)

    def _plain(self):
        """Returns this projector without the tangent. The copy shares the matrices."""
        if self.cut is None:
            raise ValueError('RayTraced: split_fwd and split_back need a cut')
        if not self._tangent:
            return self
        other = object.__new__(RayTraced)
        other.__dict__.update(self.__dict__)
        other._tangent = False
        return other

    def _difference(self, s, device):
        """Returns series s's tangent matrix minus its matrix, and the transpose, on device."""
        return self.tangent()._entry(s, device)[2:]

    def view_ops(self, v, Q):
        """Returns two functions for view v (counted over all series). The first projects volumes (n, n, n, Q) to that
        view's rays (rays per view, Q), and the second is its adjoint. TomoFit.edge_levels uses them
        (tomo._single_view_ops). A tangent copy has no such functions."""
        if self._tangent:
            raise NotImplementedError('RayTraced.view_ops: a tangent copy has no single-view functions')
        s = 0
        while v >= self._views[s]:
            v -= self._views[s]
            s += 1
        r0, r1 = v * self.rays_per_view, (v + 1) * self.rays_per_view
        n = self._mp.n

        def rows(device):
            A, _ = self._matrix(s, device)
            crow, col, val = A.crow_indices().long(), A.col_indices().long(), A.values()
            a, b = int(crow[r0]), int(crow[r1])
            local = torch.repeat_interleave(torch.arange(r1 - r0, device=device), crow[r0 + 1:r1 + 1] - crow[r0:r1])
            return local, col[a:b], val[a:b]

        fly, stored = self.on_the_fly, not (self.on_the_fly and self.cut is None)

        def fwd(vols):
            X, _ = self._gather(vols)
            out = (self._lengths(s, self._spread(X), view=v) if fly else
                   torch.zeros(r1 - r0, X.shape[1], device=vols.device, dtype=torch.float32))
            if not stored:
                return out.to(vols.dtype)
            local, col, val = rows(vols.device)
            out.index_add_(0, local, val[:, None] * X[col])
            return out.to(vols.dtype)

        def back(rays):
            cols = self._columns(rays.device)
            m = n ** 3 if cols is None else len(cols)
            acc = torch.zeros(m, rays.shape[1], device=rays.device, dtype=torch.float32)
            if fly:
                whole = self._lengths(s, None, rays.to(torch.float32), view=v)
                acc += whole if cols is None else whole[cols]
            if stored:
                local, col, val = rows(rays.device)
                acc.index_add_(0, col, val[:, None] * rays.to(torch.float32)[local])
            if cols is not None:
                out = torch.zeros(n ** 3, rays.shape[1], device=rays.device, dtype=torch.float32)
                out[cols] = acc
                acc = out
            return acc.reshape(n, n, n, -1).to(rays.dtype)

        return fwd, back
