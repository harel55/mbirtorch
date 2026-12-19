"""Ray-traced projection for strain tomography. RayTraced replaces the projections of one of the package's projectors
(a MultiProjector, a DetectorSubRays or a FineProjector) by rays traced exactly through the voxels, taken as cubes. It
keeps that projector's rays, their order and their units.

Each ray is the mean of points x points point rays spread evenly over its detector cell. Each point ray follows the
beam's true direction. A mount's rotation therefore turns the rays, and the volume is not interpolated. With a cut
(the volume fractions), each partly filled voxel holds its material on one side of a plane. The plane is normal to the
volume fractions' gradient, and the voxel's part on the material side of the plane has the voxel's volume fraction.
RayTraced.tangent gives the projections' derivative with respect to the cut's volume fractions, for fitting them."""
import math

import numpy as np
import torch

from ._dist import active
from .geometry import rotation_matrix
from .tomo import DetectorSubRays, FineProjector, MultiProjector, _geometry_key

POINTS = 4                  # RayTraced: point rays per ray along each detector axis
TRACE_CHUNK = 2 ** 24       # RayTraced: the most plane crossings traced at once (memory)
PARALLEL_TOL = 1e-12        # RayTraced: a beam direction component below this counts as zero
CUT_MIN = 1e-4              # plane cuts: a voxel is cut when its volume fraction lies between this and 1 minus this, ...
CUT_GRAD_MIN = 1e-3         # ... and when the volume fractions' gradient there is at least this long
CUT_BISECT = 60             # plane cuts: bisection steps for each plane's position
CUT_TINY = 1e-300           # plane cuts: the smallest denominator in the cut volume's formula
BLOCKED = ('inner', '_pool', '_unpool')     # the wrapped projector's parts that RayTraced does not pass on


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


def plane_cuts(V, cut_min=CUT_MIN, grad_min=CUT_GRAD_MIN):
    """Returns the planes that cut the partly filled voxels of the volume fractions V (n, n, n). It returns a mask
    (n, n, n) of the cut voxels, their outward unit normals (cut voxels, 3) and their offsets (cut voxels,). A cut voxel
    holds its material where (x - c) . normal <= offset, with x and the voxel's centre c in voxels. The part of the voxel
    on that side has the voxel's volume fraction. The normal points down the volume fractions' gradient (central
    differences). A voxel is cut when its volume fraction lies between cut_min and 1 - cut_min and the gradient there is
    at least grad_min long."""
    Vd = V.detach().to(torch.float64)
    g = torch.stack(torch.gradient(Vd), -1)
    gl = g.norm(dim=-1)
    mask = (Vd > cut_min) & (Vd < 1 - cut_min) & (gl >= grad_min)
    nrm = -g[mask] / gl[mask][:, None]
    s = nrm.abs().sum(-1)
    m = nrm.abs() / s[:, None]                     # the cube's corners turned so that every entry of m is positive
    target = Vd[mask]
    lo, hi = torch.zeros_like(target), torch.ones_like(target)
    for _ in range(CUT_BISECT):
        mid = 0.5 * (lo + hi)
        below = cut_volume(m, mid) < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return mask, nrm, (0.5 * (lo + hi) - 0.5) * s


def cut_area(nrm, off):
    """Returns the area (in voxel faces) of each plane inside its voxel, for the unit normals nrm (..., 3) and the
    offsets off (...) that plane_cuts gives. It is also the derivative of the voxel's volume fraction with respect to
    the plane's offset."""
    s = nrm.abs().sum(-1)
    return cut_slope(nrm.abs() / s[..., None], off / s + 0.5) / s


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
    fraction. Projections are then right only for volumes that are those fractions times a value per voxel, such as
    the volume fractions themselves and the fractions times the strain. support: a mask (n, n, n) of the voxels that
    the rays see (by default the voxels with cut > 0, or all voxels without a cut). The volumes must be zero outside
    it. move: the volume's content is seen moved by this many voxels along the volume's axes.

    The matrices are built at the first projection, on the input's device, and kept. They are built again when base's
    geometry changes (set_mount, set_view_offsets and set_view_angles, which go to base). The rays cannot be split over
    processes. base must have ror_mask False.

    with_tangent: with a cut, the matrices of tangent() are built in the same tracing as the projection's. Without it,
    tangent() builds them at its first use, and that tracing also builds the projection's matrices again."""

    traced = True

    def __init__(self, base, points=POINTS, cut=None, support=None, move=(0.0, 0.0, 0.0), with_tangent=False):
        if active():
            raise NotImplementedError('RayTraced does not split its rays over processes')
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
        self.Q = base.Q
        views = [p.V for _, p in mp.parts]
        if list(base.counts) != [v * self.rays_per_view for v in views]:
            raise ValueError('RayTraced: the ray counts of the wrapped projector do not match its layout')
        self._views = views
        self._mats = {}               # series -> (geometry, A, A^T, D, D^T), shared with the copies that with_q makes
        self._token = object()        # names this object's cut, support and move in geometry_key
        self.with_tangent = bool(with_tangent)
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
        return RayTraced(base, self.points, self.cut, self.support, self.move, self.with_tangent)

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
        volume's axes) further than this one does, with its own cut and support."""
        return RayTraced(self.base, self.points, cut, support, tuple(m + float(v) for m, v in zip(self.move, t)),
                         self.with_tangent)

    def tangent(self):
        """Returns the derivative of this projector's rays with respect to its cut c. Let u be a value per voxel. When
        c changes by dc, the rays of the volume c u with the cut c change by tangent().fwd(dc u) to first order. Each
        plane's normal is held in this derivative. Use it for a fit's gradient with respect to the volume fractions.
        An uncut voxel's entries are the projection's. A cut voxel's entry for a ray is the mean over the ray's point
        rays of the change of each point ray's length on the material side per unit change of the voxel's volume
        fraction. Without a cut, it returns this projector. The copy shares the matrices."""
        if self.cut is None:
            return self
        other = object.__new__(RayTraced)
        other.__dict__.update(self.__dict__)
        other._tangent = True
        return other

    def geometry_key(self):
        """Returns a value that describes this projector's geometry, as tomo._geometry_key does for the package's."""
        return ('traced', self.points, self.move, id(self._token), _geometry_key(self.base))

    # ---- the geometry ----
    def _series_geometry(self, s):
        """Returns a value that changes when series s's geometry changes."""
        mp = self._mp
        tr, p = mp.parts[s]
        return (tr, p.angles.tobytes(), float(mp.offsets[s]), np.asarray(mp.view_extra[s], float).tobytes())

    def _transform(self, s):
        """Returns series s's map from its frame to the volume's index axes (3, 3) and its shift (3,)."""
        (perm, signs, shift, rot), _ = self._mp.parts[s]
        Pi = np.zeros((3, 3))
        for i, p in enumerate(perm):
            Pi[p, i] = 1.0                           # series axis i is the volume's axis perm[i]
        return Pi @ np.diag(np.asarray(signs, float)) @ rotation_matrix(rot), np.asarray(shift, float)

    def point_rays(self, s, v):
        """Returns the point rays of view v of series s: their points (rays per view x points^2, 3) and their common
        unit direction (3,), in the volume's voxel index coordinates. A ray's point rays follow each other, in the order
        (detector row, channel) of their positions in its cell."""
        mp = self._mp
        T, shift = self._transform(s)
        a = float(mp.parts[s][1].angles[v])
        off = float(mp.offsets[s]) + float(mp.view_extra[s][v])
        rows, chans, w, M = self._cells
        o = ((np.arange(M) + 0.5) / M - 0.5) * w
        J = np.broadcast_to(rows[:, None, None] + o[None, :, None], (len(rows), M, M))
        U = np.broadcast_to(chans[:, None, None] + o[None, None, :], (len(rows), M, M)) - off
        P0 = np.stack([-math.sin(a) * U, math.cos(a) * U, J], -1).reshape(-1, 3)    # the series frame, centred
        c = (mp.n - 1) / 2.0
        X = (P0 - shift) @ T.T + c - np.asarray(self.move)
        return X, T @ np.array([math.cos(a), math.sin(a), 0.0])

    # ---- the matrices ----
    def _columns(self, device):
        """Returns the volume voxels (flat indices) that are the matrices' columns, or None for all voxels."""
        if self.support is None:
            return None
        return torch.nonzero(self.support.reshape(-1).to(device))[:, 0]

    def _build(self, s, device, tangent=False):
        """Returns series s's matrix (rays, columns) and its transpose, as sparse CSR tensors on device. With tangent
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
        if self.support is not None and len(cols):
            idx = torch.nonzero(self.support)
            lo, hi = idx.min(0).values.tolist(), idx.max(0).values.tolist()
        else:
            lo, hi = [0, 0, 0], [n - 1] * 3
        cutv = None
        if self.cut is not None:
            mask, nrm, off = plane_cuts(self.cut.to(device))
            cutv = (mask.reshape(-1), torch.zeros(n ** 3, 3, dtype=torch.float64, device=device),
                    torch.zeros(n ** 3, dtype=torch.float64, device=device),
                    self.cut.reshape(-1).to(device, torch.float64),
                    torch.ones(n ** 3, dtype=torch.float64, device=device))
            cutv[1][cutv[0]] = nrm
            cutv[2][cutv[0]] = off
            cutv[4][cutv[0]] = cut_area(nrm, off).clamp_min(CUT_TINY)     # the volume fraction's change per offset
        tangent = tangent and cutv is not None
        crossings = sum(hi[i] - lo[i] + 2 for i in range(3)) + 2
        chunk = max(1, TRACE_CHUNK // (crossings * per)) * per       # point rays per chunk: whole rays
        weight = self._scale / per
        main, diff = ([], [], []), ([], [], [])

        def add(lists, v, k0, r, f, ln):
            """Adds the pieces' lengths ln, summed per ray and column, to the entry lists."""
            col = f if colmap is None else colmap[f]
            keep = col >= 0
            row = v * rpv + torch.div(k0 + r[keep], per, rounding_mode='floor')
            key, inv = torch.unique(row * ncols + col[keep], return_inverse=True)
            val = torch.zeros(len(key), dtype=torch.float64, device=device).index_add_(0, inv, ln[keep] * weight)
            lists[0].append(torch.div(key, ncols, rounding_mode='floor'))
            lists[1].append(key % ncols)
            lists[2].append(val)

        for v in range(self._views[s]):
            X, D = self.point_rays(s, v)
            X = torch.as_tensor(X, device=device)
            Dt = torch.as_tensor(D, device=device)
            for k0 in range(0, len(X), chunk):
                O = X[k0:k0 + chunk]
                r, vox, t0, t1 = _segments(O, D, lo, hi)
                f = (vox[:, 0] * n + vox[:, 1]) * n + vox[:, 2]
                ln = t1 - t0
                if cutv is not None:
                    c_ = torch.nonzero(cutv[0][f])[:, 0]
                    if len(c_):
                        fc, vc = f[c_], vox[c_].to(torch.float64)
                        base_pt = O[r[c_]] - vc
                        s0 = ((base_pt + t0[c_, None] * Dt) * cutv[1][fc]).sum(-1) - cutv[2][fc]
                        s1 = ((base_pt + t1[c_, None] * Dt) * cutv[1][fc]).sum(-1) - cutv[2][fc]
                        den = s0.abs() + s1.abs()
                        frac = torch.where(den > 0, ((-s0).clamp_min(0) + (-s1).clamp_min(0)) / den.clamp_min(CUT_TINY),
                                           torch.ones_like(den))
                        ln[c_] = ln[c_] * frac / cutv[3][fc]
                        if tangent:
                            # A point ray that crosses the plane inside the voxel gains 1 / |D . normal| of length on
                            # the material side per unit of the plane's offset. The others do not change.
                            dn = (Dt * cutv[1][fc]).sum(-1).abs()
                            gain = torch.where((s0 * s1 < 0) & (dn > 0), 1 / dn.clamp_min(CUT_TINY),
                                               torch.zeros_like(dn))
                            add(diff, v, k0, r[c_], fc, gain / cutv[4][fc] - ln[c_])
                add(main, v, k0, r, f, ln)
        shape = (self._views[s] * rpv, ncols)
        A, At = _assemble(*main, shape, device)
        del main
        if not tangent:
            return A, At, None, None
        return (A, At) + _assemble(*diff, shape, device)

    def _entry(self, s, device):
        """Returns series s's matrices (A, A^T, D, D^T) on device. They are built when missing, when the series'
        geometry changed, or when this copy is a tangent and D is missing."""
        geo = self._series_geometry(s)
        hit = self._mats.get(s)
        if hit is None or hit[0] != geo or (self._tangent and hit[3] is None):
            hit = (geo,) + self._build(s, device, self.with_tangent or self._tangent)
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

    def _apply(self, s, X):
        """Returns series s's matrix times X (columns, Q). A tangent copy adds D times X."""
        A, _, D, _ = self._entry(s, X.device)
        return A @ X + D @ X if self._tangent else A @ X

    def _apply_t(self, s, Y):
        """Returns the transpose of series s's matrix times Y (series s's rays, Q). A tangent copy adds D^T times Y."""
        _, At, _, Dt = self._entry(s, Y.device)
        return At @ Y + Dt @ Y if self._tangent else At @ Y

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

        def fwd(vols):
            X, _ = self._gather(vols)
            local, col, val = rows(vols.device)
            out = torch.zeros(r1 - r0, X.shape[1], device=vols.device, dtype=torch.float32)
            out.index_add_(0, local, val[:, None] * X[col])
            return out.to(vols.dtype)

        def back(rays):
            local, col, val = rows(rays.device)
            cols = self._columns(rays.device)
            m = n ** 3 if cols is None else len(cols)
            acc = torch.zeros(m, rays.shape[1], device=rays.device, dtype=torch.float32)
            acc.index_add_(0, col, val[:, None] * rays.to(torch.float32)[local])
            if cols is not None:
                out = torch.zeros(n ** 3, rays.shape[1], device=rays.device, dtype=torch.float32)
                out[cols] = acc
                acc = out
            return acc.reshape(n, n, n, -1).to(rays.dtype)

        return fwd, back
