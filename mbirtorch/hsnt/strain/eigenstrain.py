"""Elastic strain from an eigenstrain, for strain tomography with the physics built in.

A residual-stress field is the elastic response of a body to an eigenstrain (an incompatible, stress-free strain such
as thermal or plastic strain): the body deforms by a displacement u, its total strain is sym(grad u), and its elastic
strain is the total strain less the eigenstrain. The elastic strain is in equilibrium and free of traction on the free
surfaces by construction, and every such field is the response to some eigenstrain. Fitting an eigenstrain on a coarse
basis therefore fits only physically admissible strain fields, with far fewer unknowns than a strain per voxel.

EigenstrainMap solves the elastic problem on the voxel grid with finite elements: one trilinear hexahedral element per
voxel, 2 x 2 x 2 Gauss points, the element's stiffness weighted by the voxel's volume fraction (an empty voxel carries
none, so the sample's surface is free), displacements at the voxel corners. It gives the linear map S from an eigenstrain
per voxel to the elastic strain per voxel (the element's mean) and its adjoint, both by conjugate gradients on the
stiffness matrix, which is never formed. Coarse bases (CoarseBasis) map fewer coefficients to the per-voxel eigenstrain.

Arrays are on the tomography's volume axes (y, x, z), and strains are in COMPONENTS order xx, yy, zz, xy, yz, xz with
tensor shears.
"""
import math
import time
import warnings

import numpy as np
import torch

CG_ITERS = 2000            # conjugate-gradient iterations of each elastic solve, at most
CG_TOL = 1e-8              # ... until the residual norm falls below this fraction of the right-hand side's
STIFFNESS_RIDGE = 1e-9     # a ridge on every displacement, relative to the typical diagonal stiffness: it fixes the
                           # displacement of corners that touch no material, and it removes the free body's rigid motions
GAUSS = 0.5 / math.sqrt(3.0)   # the 2-point Gauss rule's offsets from the element centre, in voxel units
MG_COARSEST = 4            # multigrid: the grid is halved while it has an even side of more than this many voxels
MG_SMOOTH = 2              # multigrid: damped-Jacobi sweeps before and after each coarse-grid correction
MG_OMEGA = 0.6             # multigrid: the Jacobi damping, at most (each grid lowers it as MG_SMOOTH_MAX requires)
MG_SMOOTH_MAX = 1.5        # multigrid: each grid's damping times the largest eigenvalue of D^-1 K stays below this; above
#                            2 the sweeps amplify some error and the preconditioner is not positive definite
MG_POWER_ITERS = 30        # multigrid: power iterations for each grid's largest eigenvalue of D^-1 K
PROBE_COLORS = 3           # CoarseBasis.column_norms: coefficients this many grid points apart are probed together
MG_COARSE_ITERS = 10       # multigrid: Jacobi-preconditioned CG iterations on the coarsest grid
STENCIL_OFFSETS = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]  # a coarse node's neighbours
MG_DTYPE = torch.float32   # multigrid: the preconditioner's precision (the outer conjugate gradients stay in float64)
AXIS_OF = (1, 0, 2)        # the volume axis along x, y, z
WARM_START = 'last'        # the start of each elastic solve: 'none' (zero), 'last' (the last solution of the same kind)
                           # or 'span' (the best combination of the last WARM_SPAN solutions of any kind)
WARM_SPAN = 8              # warm start 'span': the number of past solutions kept
WARM_RCOND = 1e-10         # warm start 'span': directions of the past solutions with a smaller relative energy are dropped
MG_COARSE_DIRECT = False   # multigrid: solve the coarsest grid with a precomputed pseudo-inverse instead of MG_COARSE_ITERS
                           # CG iterations
MG_DIRECT_MAX = 4000       # ... only when the coarsest grid has at most this many unknowns
MG_DIRECT_RCOND = 1e-6     # ... the pseudo-inverse drops eigenvalues below this fraction of the largest (the rigid motions)
MG_FUSED = False           # multigrid: apply each coarse stencil as one product over its 27 neighbours (not 27
                           # products), and move between grids by slices (not by interpolation and its gradient)
MG_COMPILE_K = False       # on a GPU, compile the finest grids' stiffness products (EigenstrainMap._compile_fine; rounding-level)
MG_CUDA_GRAPH = False      # multigrid: on a GPU, replay the V-cycle as a recorded CUDA graph (needs MG_COARSE_DIRECT)
MG_GRAPH_WARMUP = 3        # ... V-cycles run on a side stream before the recording, as CUDA graphs require


def _corners(u):
    """The eight corner values of every element from corner-node values u (n+1, n+1, n+1, ...): a dict keyed by the
    corner's offsets (a, b, c) along the volume axes."""
    n = u.shape[0] - 1
    return {(a, b, c): u[a:a + n, b:b + n, c:c + n] for a in (0, 1) for b in (0, 1) for c in (0, 1)}


def _gauss_points():
    """The 8 Gauss points of an element as offsets (p, q, r) in [0, 1] along the volume axes."""
    g = (0.5 - GAUSS, 0.5 + GAUSS)
    return [(p, q, r) for p in g for q in g for r in g]


_GRAD_COEFS = {}
_CORNERS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def _grad_coefs(device, dtype):
    """(8 Gauss points, 3 volume axes, 8 corners): the weight of each corner's value in the derivative along each axis
    at each Gauss point (trilinear element, unit voxel)."""
    key = (str(device), dtype)
    if key not in _GRAD_COEFS:
        k = torch.zeros(8, 3, 8, dtype=torch.float64)
        for g, pt in enumerate(_gauss_points()):
            for j, corner in enumerate(_CORNERS):
                for ax in range(3):
                    wgt = 1.0
                    for o in range(3):
                        if o != ax:
                            wgt *= pt[o] if corner[o] else 1 - pt[o]
                    k[g, ax, j] = wgt if corner[ax] else -wgt
        _GRAD_COEFS[key] = k.to(device=device, dtype=dtype)
    return _GRAD_COEFS[key]


def element_strains(u):
    """Total strain sym(grad u) at each element's 8 Gauss points, (8, n, n, n, 6), from corner displacements u
    (n+1, n+1, n+1, 3) in (x, y, z) components. One einsum over the 8 corner slices (no cuDNN, whose float64 3-D kernels
    failed to load on the cluster, q1400/q1401)."""
    n = u.shape[0] - 1
    cs = torch.stack([u[a:a + n, b:b + n, c:c + n] for (a, b, c) in _CORNERS]).reshape(8, -1)   # (8 corners, n^3 * 3)
    gr = (_grad_coefs(u.device, u.dtype).reshape(24, 8) @ cs).reshape(8, 3, n, n, n, 3)       # (8, axis, n, n, n, component)
    dx, dy, dz = gr[:, AXIS_OF[0]], gr[:, AXIS_OF[1]], gr[:, AXIS_OF[2]]
    return torch.stack([dx[..., 0], dy[..., 1], dz[..., 2], 0.5 * (dy[..., 0] + dx[..., 1]),
                        0.5 * (dz[..., 1] + dy[..., 2]), 0.5 * (dz[..., 0] + dx[..., 2])], -1)


def element_strains_T(sig):
    """The transpose of element_strains: nodal values (n+1, n+1, n+1, 3) from per-Gauss-point strain-space values
    sig (8, n, n, n, 6), such as the stress-like derivative of an energy."""
    n = sig.shape[1]
    h = 0.5 * sig
    rows = [None] * 3                                         # the derivative along each spatial axis, by component
    rows[AXIS_OF[0]] = torch.stack([sig[..., 0], h[..., 3], h[..., 5]], -1)
    rows[AXIS_OF[1]] = torch.stack([h[..., 3], sig[..., 1], h[..., 4]], -1)
    rows[AXIS_OF[2]] = torch.stack([h[..., 5], h[..., 4], sig[..., 2]], -1)
    dG = torch.stack(rows, 1).reshape(24, -1)                 # (8 Gauss points x 3 volume axes, n^3 * 3)
    cs = (_grad_coefs(sig.device, sig.dtype).reshape(24, 8).T @ dG).reshape(8, n, n, n, 3)
    out = torch.zeros(n + 1, n + 1, n + 1, 3, device=sig.device, dtype=sig.dtype)
    for j, (a, b, c) in enumerate(_CORNERS):
        out[a:a + n, b:b + n, c:c + n] += cs[j]
    return out


def _stress(e, w, lam, mu):
    """The derivative of the strain energy (1/2) sum w (e : C : e) / 8 over the Gauss points with respect to e
    (8, n, n, n, 6), tensor shears: w/8 (mu e_ii + lam tr / 2) on the normal components and w/8 (2 mu e_ij) on the
    shears. The energy is the one of _Level.energy and EigenstrainMap._energy."""
    tr = e[..., 0] + e[..., 1] + e[..., 2]
    wk = (w / 8)[None, ..., None]
    return wk * torch.cat([mu * e[..., :3] + 0.5 * lam * tr[..., None], 2 * mu * e[..., 3:]], -1)


class _Level:
    """One grid of the elastic problem: stiffness weights w (n, n, n), the energy, the stiffness matrix times a nodal
    displacement, and the matrix's diagonal (approximate, for Jacobi)."""

    def __init__(self, w, lam, mu):
        self.w, self.lam, self.mu = w, lam, mu
        n = w.shape[0]; self.n = n
        around = torch.zeros(n + 1, n + 1, n + 1, device=w.device, dtype=w.dtype)
        for (a, b, c) in _corners(around):
            around[a:a + n, b:b + n, c:c + n] += w
        self.ridge = STIFFNESS_RIDGE * float(lam + 2 * mu)
        self.diag = ((lam + 2 * mu) * around / 8 + self.ridge)[..., None]

    def energy(self, u, es):
        e = element_strains(u) - es[None]
        tr = e[..., 0] + e[..., 1] + e[..., 2]
        dens = self.mu * ((e[..., :3] ** 2).sum(-1) + 2 * (e[..., 3:] ** 2).sum(-1)) + 0.5 * self.lam * tr * tr
        return 0.5 * (self.w[None] * dens).sum() / 8

    def K(self, u):
        return element_strains_T(_stress(element_strains(u), self.w, self.lam, self.mu)) + self.ridge * u


def _prolong(uc, fused=None):
    """Corner-node values (m+1)^3 of a grid to its twice-as-fine grid's (2m+1)^3, trilinearly."""
    m = uc.shape[0] - 1
    if MG_FUSED if fused is None else fused:
        out = uc
        for ax in range(3):                                   # linear interpolation along each axis in turn
            shape = list(out.shape); shape[ax] = 2 * m + 1
            fine = out.new_empty(shape)
            fine[(slice(None),) * ax + (slice(0, None, 2),)] = out
            fine[(slice(None),) * ax + (slice(1, None, 2),)] = 0.5 * (out.narrow(ax, 0, m) + out.narrow(ax, 1, m))
            out = fine
        return out
    x = uc.permute(3, 0, 1, 2)[None]
    return torch.nn.functional.interpolate(x, size=(2 * m + 1,) * 3, mode='trilinear', align_corners=True)[0].permute(1, 2, 3, 0)


def _restrict(uf, fused=None):
    """The transpose of _prolong."""
    m = (uf.shape[0] - 1) // 2
    if MG_FUSED if fused is None else fused:
        out = uf
        for ax in range(3):                                   # the transpose of each axis's interpolation in turn
            even = out[(slice(None),) * ax + (slice(0, None, 2),)]
            half = 0.5 * out[(slice(None),) * ax + (slice(1, None, 2),)]
            c = even.clone()
            c.narrow(ax, 0, m).add_(half); c.narrow(ax, 1, m).add_(half)
            out = c
        return out
    with torch.enable_grad():
        x0 = torch.zeros(m + 1, m + 1, m + 1, uf.shape[-1], device=uf.device, dtype=uf.dtype, requires_grad=True)
        return torch.autograd.grad(_prolong(x0, False), x0, grad_outputs=uf)[0]


class _StencilLevel:
    """A coarse grid of the multigrid hierarchy: the Galerkin operator R K P of the next finer grid's stiffness K, with P
    the trilinear prolongation and R its transpose. It is stored as a 3 x 3 block for each node and each of its 27
    neighbours, and found by applying R K P to probe vectors. Use it in place of a coarse grid with averaged weights,
    which does not match the fine problem near holes and surfaces and makes the multigrid converge slowly."""

    def __init__(self, K_fine, m, dtype, device, fused=None):
        self.n, self.fused = m, MG_FUSED if fused is None else fused
        N = m + 1
        S = torch.zeros(N ** 3, 27, 3, 3, dtype=dtype, device=device)
        idx = torch.arange(N, device=device)
        rows = torch.arange(N ** 3, device=device)
        for colour in STENCIL_OFFSETS:                        # the probe nodes are 3 apart, so each node meets one
            o = [(colour[ax] % 3 - idx) % 3 for ax in range(3)]                  # its probe node's offset: 0, +1, -1
            o = [torch.where(oa == 2, -1, oa) + 1 for oa in o]
            j = (o[0][:, None, None] * 9 + o[1][None, :, None] * 3 + o[2][None, None, :]).reshape(-1)
            for k in range(3):
                e = torch.zeros(N, N, N, 3, dtype=dtype, device=device)
                e[colour[0] % 3::3, colour[1] % 3::3, colour[2] % 3::3, k] = 1
                S[rows, j, :, k] = _restrict(K_fine(_prolong(e, fused)), fused).reshape(-1, 3)
        self.S = S.reshape(N, N, N, 27, 3, 3)
        self.diag = torch.diagonal(self.S[..., 13, :, :], dim1=-2, dim2=-1).clone()

    def dense(self):
        """The operator as a dense symmetric matrix (3 (n+1)^3, 3 (n+1)^3) in float64, unknowns ordered node-major."""
        N = self.n + 1
        dev = self.S.device
        node = torch.arange(N ** 3, device=dev).reshape(N, N, N)
        A = torch.zeros(N ** 3, 3, N ** 3, 3, dtype=torch.float64, device=dev)
        for j, (a, b, c) in enumerate(STENCIL_OFFSETS):
            src = [slice(max(0, -o), N - max(0, o)) for o in (a, b, c)]          # nodes whose neighbour is inside
            dst = [slice(max(0, o), N + min(0, o)) for o in (a, b, c)]
            rows, cols = node[src[0], src[1], src[2]].reshape(-1), node[dst[0], dst[1], dst[2]].reshape(-1)
            A[rows, :, cols, :] = self.S[src[0], src[1], src[2], j].reshape(-1, 3, 3).double()
        A = A.reshape(3 * N ** 3, 3 * N ** 3)
        return 0.5 * (A + A.T)

    def K(self, u):
        N = self.n + 1
        up = torch.nn.functional.pad(u.permute(3, 0, 1, 2), (1, 1, 1, 1, 1, 1)).permute(1, 2, 3, 0)
        if self.fused:
            nb = torch.stack([up[1 + a:1 + a + N, 1 + b:1 + b + N, 1 + c:1 + c + N] for (a, b, c) in STENCIL_OFFSETS], 3)
            return torch.einsum('xyzkij,xyzkj->xyzi', self.S, nb)
        out = torch.zeros_like(u)
        for j, (a, b, c) in enumerate(STENCIL_OFFSETS):
            out += torch.einsum('...ij,...j->...i', self.S[..., j, :, :],
                                up[1 + a:1 + a + N, 1 + b:1 + b + N, 1 + c:1 + c + N])
        return out


def _vcycle(levels, i, r, fused=None):
    """One multigrid V-cycle for K_i x = r from x = 0: damped Jacobi, the coarse-grid correction, damped Jacobi."""
    L = levels[i]
    if i == len(levels) - 1 and getattr(L, 'inv', None) is not None:   # the coarsest grid: its pseudo-inverse
        return (L.inv @ r.reshape(-1).to(L.inv.dtype)).reshape(r.shape).to(r.dtype)
    if i == len(levels) - 1:                                  # the coarsest grid: preconditioned CG
        x = torch.zeros_like(r); res = r.clone(); z = res / L.diag; d = z.clone(); rz = float((res * z).sum())
        for _ in range(MG_COARSE_ITERS):
            if not rz > 0:
                break
            q = L.K(d); dq = float((d * q).sum())
            if not dq > 0:                                    # d is a rigid-body motion, which K does not resist
                break
            a = rz / dq; x = x + a * d; res = res - a * q
            z = res / L.diag; rz_new = float((res * z).sum()); d = z + (rz_new / rz) * d; rz = rz_new
        return x
    omega = getattr(L, 'omega', MG_OMEGA)
    x = omega * r / L.diag
    for _ in range(MG_SMOOTH - 1):
        x = x + omega * (r - L.K(x)) / L.diag
    x = x + _prolong(_vcycle(levels, i + 1, _restrict(r - L.K(x), fused), fused), fused)
    for _ in range(MG_SMOOTH):
        x = x + omega * (r - L.K(x)) / L.diag
    return x


def _damping(L):
    """The Jacobi damping of grid L: MG_OMEGA, lowered so that it times the largest eigenvalue of D^-1 K (by
    MG_POWER_ITERS power iterations) stays below MG_SMOOTH_MAX. Rough bodies, such as fits of measured samples, need
    the lower damping."""
    gen = torch.Generator(device=L.diag.device).manual_seed(0)
    x = torch.randn(L.diag.shape[:3] + (3,), device=L.diag.device, dtype=L.diag.dtype, generator=gen)
    lam = 0.0
    for _ in range(MG_POWER_ITERS):
        y = L.K(x) / L.diag
        lam = max(lam, float((x * L.diag * y).sum() / (x * L.diag * x).sum()))
        x = y / y.norm()
    return min(MG_OMEGA, MG_SMOOTH_MAX / lam) if lam > 0 else MG_OMEGA


class EigenstrainMap:
    """The linear map from an eigenstrain per voxel (n, n, n, 6) to the elastic strain per voxel (n, n, n, 6) of a
    body with stiffness weights w (n, n, n) (the volume fraction, in [0, 1]) and Lame constants over Young's modulus
    lam, mu (scalars or (n, n, n)), free of traction where it meets empty voxels. Use apply for the map and adjoint
    for its transpose. Each call solves the elastic problem once by conjugate gradients to the relative tolerance tol.
    The speed options are warm (the start of each solve, as WARM_START), coarse_direct (as MG_COARSE_DIRECT), fused
    (as MG_FUSED), graph (as MG_CUDA_GRAPH) and mg_dtype (the multigrid preconditioner's precision, as MG_DTYPE).
    They change the solutions only within tol. stats counts the solves, their iterations and their seconds."""

    def __init__(self, w, nu, dtype=torch.float64, tol=CG_TOL, warm=WARM_START, coarse_direct=MG_COARSE_DIRECT,
                 mg_dtype=MG_DTYPE, fused=MG_FUSED, graph=MG_CUDA_GRAPH):
        if warm not in ('none', 'last', 'span'):
            raise ValueError(f"warm must be 'none', 'last' or 'span', not {warm!r}")
        self.tol, self.warm, self.fused = tol, warm, fused
        self.w = w.to(dtype).clamp(0, 1)
        self.lam = nu / ((1 + nu) * (1 - 2 * nu)); self.mu = 1 / (2 * (1 + nu))
        n = w.shape[0]; self.n = n; self.dtype = dtype; self.device = w.device
        ones = torch.zeros(n + 1, n + 1, n + 1, device=w.device, dtype=dtype)   # the material around each corner
        for (a, b, c), _ in _corners(ones).items():
            ones[a:a + n, b:b + n, c:c + n] += self.w
        self.diag = ((self.lam + 2 * self.mu) * ones / 8 + STIFFNESS_RIDGE * float(self.lam + 2 * self.mu))[..., None]
        self.fine = _Level(self.w, self.lam, self.mu)                        # the operator, in dtype
        self.mg_dtype = mg_dtype
        self.levels = [_Level(self.w.to(mg_dtype), self.lam, self.mu)]       # the multigrid hierarchy, in mg_dtype
        self._hierarchy(coarse_direct)
        if MG_COMPILE_K and self.device.type == 'cuda':
            self._compile_fine()
        self.graph, self._graph = graph, None
        self._warm = {}
        self._span = []                                    # warm start 'span': past solutions u and their K u
        self.last_iters = {}
        self.stats = dict(solves=0, iters=0, seconds=0.0)   # all solves of this map: count, CG iterations, seconds

    def _compile_fine(self):
        """Replaces the stiffness products of the finest grids (the solves' own and each hierarchy's first) by versions
        compiled with torch.compile, which fuse the element strains, the stresses and their transpose (MG_COMPILE_K).
        Call it after the hierarchy is built: the coarse grids are found from the plain products."""
        firsts = [p['levels'][0] for p in self._pieces] if self._pieces else [self.levels[0]]
        for L in [self.fine] + firsts:
            L.K = torch.compile(L.K, dynamic=False)

    def _coarsen(self, levels, coarse_direct):
        """Appends the coarse grids to the multigrid hierarchy levels (a list that holds its finest grid)."""
        while levels[-1].n % 2 == 0 and levels[-1].n > MG_COARSEST:
            levels.append(_StencilLevel(levels[-1].K, levels[-1].n // 2, self.mg_dtype, self.device, self.fused))
        for L in levels[:-1]:                                     # the grids that smooth
            L.omega = _damping(L)
        if coarse_direct and len(levels) > 1:
            self._coarse_inverse(levels[-1])

    def _level_on(self, box, keep):
        """The finest multigrid grid of one piece: the stiffness of the elements in box (three slices) times keep
        (the piece's elements, as 0 or 1), in mg_dtype."""
        L = self.levels[0]
        return _Level(L.w[box] * keep, L.lam, L.mu)

    def _hierarchy(self, coarse_direct):
        """Builds the multigrid: coarse grids below self.levels for a body (w > 0) in one piece, or, for a body in
        several separate pieces, one hierarchy for each piece on a cube around it (self._pieces). Pieces are separate
        when they share no node. The coarse grids of one hierarchy over all pieces would span the gaps between them,
        and the solves would then need several times more iterations (four times, for three blocks one voxel apart)."""
        from scipy import ndimage
        self._pieces = None
        n, step = self.n, 1                                       # the side of a piece's cube is a multiple of step
        while n % 2 == 0 and n > MG_COARSEST:
            n, step = n // 2, 2 * step
        lab, k = ndimage.label((self.w > 0).cpu().numpy(), structure=np.ones((3, 3, 3)))
        if k <= 1 or step == 1:
            self._coarsen(self.levels, coarse_direct)
            return
        self._pieces = []
        for p, box in enumerate(ndimage.find_objects(lab)):
            extent = max(max(s.stop - s.start for s in box), 2 * MG_COARSEST)   # so that the cube can be coarsened
            side = min(step * -(-extent // step), self.n)
            start = [min(max(s.start - (side - (s.stop - s.start)) // 2, 0), self.n - side) for s in box]
            box = tuple(slice(a, a + side) for a in start)
            keep = torch.as_tensor(lab[box] == p + 1, device=self.device, dtype=self.mg_dtype)
            levels = [self._level_on(box, keep)]
            self._coarsen(levels, coarse_direct)
            nodes = torch.zeros(side + 1, side + 1, side + 1, device=self.device, dtype=self.mg_dtype)
            for (a, b, c) in _CORNERS:                            # the piece's nodes
                nodes[a:a + side, b:b + side, c:c + side] = torch.maximum(nodes[a:a + side, b:b + side, c:c + side],
                                                                         keep)
            self._pieces.append(dict(box=tuple(slice(a, a + side + 1) for a in start), nodes=nodes[..., None],
                                     levels=levels))

    def _multigrid(self):
        """True when the solves are preconditioned by multigrid V-cycles (not by Jacobi)."""
        return len(self.levels) > 1 or self._pieces is not None

    def _vcycle_all(self, r):
        """One V-cycle for K x = r (r in mg_dtype): on the one hierarchy, or on each piece's own hierarchy, with
        Jacobi on the nodes of no piece."""
        if self._pieces is None:
            return _vcycle(self.levels, 0, r, self.fused)
        z = r / self.levels[0].diag
        for p in self._pieces:
            box, m = p['box'], p['nodes']
            z[box] = z[box] * (1 - m) + _vcycle(p['levels'], 0, r[box] * m, self.fused) * m
        return z

    def _coarse_inverse(self, L):
        """Sets L.inv, the pseudo-inverse of the coarsest grid's operator L (float64), which then replaces the coarsest
        grid's CG iterations in each V-cycle. A grid with more than MG_DIRECT_MAX unknowns keeps the CG iterations."""
        size = 3 * (L.n + 1) ** 3
        if size > MG_DIRECT_MAX:
            warnings.warn(f'EigenstrainMap: the coarsest multigrid grid has {size} unknowns, more than MG_DIRECT_MAX '
                          f'= {MG_DIRECT_MAX}, so it is solved by CG iterations instead of a direct solve. The strains '
                          f'are the same to the solver tolerance, and only the speed-up is lost. Use a grid side with '
                          f'more factors of 2, or raise MG_DIRECT_MAX in mbirtorch.hsnt.strain.eigenstrain.')
            return
        ev, Q = torch.linalg.eigh(L.dense())
        keep = ev > MG_DIRECT_RCOND * float(ev.max())
        L.inv = (Q[:, keep] / ev[keep]) @ Q[:, keep].T

    def _start(self, f, key):
        """The start of a solve of K u = f under key (see WARM_START)."""
        if self.warm == 'last' and key in self._warm:
            return self._warm[key].clone()
        if self.warm == 'span' and self._span:
            U = torch.stack([p[0] for p in self._span]).reshape(len(self._span), -1)
            KU = torch.stack([p[1] for p in self._span]).reshape(len(self._span), -1)
            G = U @ KU.T
            G = (0.5 * (G + G.T)).double().cpu(); b = (U @ f.reshape(-1)).double().cpu()
            ev, Q = torch.linalg.eigh(G)
            keep = ev > WARM_RCOND * float(ev.max().clamp_min(0))
            if bool(keep.any()):
                coef = Q[:, keep] @ ((Q[:, keep].T @ b) / ev[keep])
                return (coef.to(device=U.device, dtype=U.dtype) @ U).reshape(f.shape)
        return torch.zeros_like(f)

    def _energy(self, u, es):
        """The strain energy (1/2) sum w (eps - es) : C : (eps - es) over the Gauss points (each 1/8 of the voxel)."""
        e = element_strains(u) - es[None]
        tr = e[..., 0] + e[..., 1] + e[..., 2]
        dens = self.mu * ((e[..., :3] ** 2).sum(-1) + 2 * (e[..., 3:] ** 2).sum(-1)) + 0.5 * self.lam * tr * tr
        return 0.5 * (self.w[None] * dens).sum() / 8

    def _K(self, u):
        """The stiffness matrix times u (plus the ridge)."""
        return self.fine.K(u)

    def _force(self, es):
        """The nodal forces of eigenstrain es (n, n, n, 6): minus the energy's gradient at u = 0 (linear in es)."""
        es = es.to(self.dtype)
        return element_strains_T(_stress(es[None].expand(8, *es.shape), self.w, self.lam, self.mu))

    def _force_T(self, v):
        """The transpose of _force at nodal v (n+1, n+1, n+1, 3)."""
        return _stress(element_strains(v.to(self.dtype)), self.w, self.lam, self.mu).sum(0)

    def _linear_T(self, fn, v, shape):
        """The transpose of the linear function fn applied to v, by a vector-Jacobian product."""
        with torch.enable_grad():
            x0 = torch.zeros(shape, device=v.device, dtype=self.dtype, requires_grad=True)
            return torch.autograd.grad(fn(x0), x0, grad_outputs=v.to(self.dtype))[0]

    def _mean_strain(self, u):
        """Each element's mean total strain, (n, n, n, 6)."""
        return element_strains(u).mean(0)

    def _precondition(self, r):
        """A multigrid V-cycle when the grid can be coarsened, Jacobi otherwise."""
        if not self._multigrid():
            return r / self.diag
        if self.graph and r.is_cuda:
            if self._graph is None:
                self._capture(r)
            if self._graph:
                self._graph_in.copy_(r)
                self._graph.replay()
                return self._graph_out.clone()
        return self._vcycle_all(r.to(self.mg_dtype)).to(r.dtype)

    def _capture(self, r):
        """Records the V-cycle as a CUDA graph (self._graph), which replays it without launching each kernel from
        Python. It needs a V-cycle without host synchronizations, so coarse_direct must be on. Sets self._graph to
        False, with a warning, when the recording fails."""
        def cycle(x):
            return self._vcycle_all(x.to(self.mg_dtype)).to(x.dtype)
        why = None
        hierarchies = [p['levels'] for p in self._pieces] if self._pieces else [self.levels]
        if any(getattr(levels[-1], 'inv', None) is None for levels in hierarchies):
            why = 'the coarsest grid is not solved directly (coarse_direct is off or the grid is too large)'
        else:
            try:
                self._graph_in = torch.zeros_like(r)
                side = torch.cuda.Stream(r.device)
                side.wait_stream(torch.cuda.current_stream(r.device))
                with torch.cuda.stream(side):
                    for _ in range(MG_GRAPH_WARMUP):
                        cycle(self._graph_in)
                torch.cuda.current_stream(r.device).wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._graph_out = cycle(self._graph_in)
                self._graph = g
                return
            except RuntimeError as err:
                why = f'the recording failed ({err})'
        warnings.warn(f'EigenstrainMap: the multigrid V-cycle is not replayed as a CUDA graph, because {why}. The '
                      f'strains are the same, and only the speed-up of graph replay is lost. Turn on coarse_direct '
                      f'(MG_COARSE_DIRECT) and fused (MG_FUSED) to use the graph.')
        self._graph = False

    def solve(self, f, key):
        """u with K u = f, by flexible preconditioned conjugate gradients (multigrid), from a warm start (WARM_START)
        that uses the past solutions under key."""
        t0 = time.perf_counter()
        u = self._start(f, key)
        r = f - self._K(u); z = self._precondition(r); d = z.clone()
        rz, f2, rr = torch.stack([(r * z).sum(), (f * f).sum(), (r * r).sum()]).tolist()   # one device sync
        it = 0
        for it in range(CG_ITERS):
            if rr <= self.tol ** 2 * f2:
                break
            if not rz > 0:
                if not self._multigrid():
                    break
                warnings.warn('EigenstrainMap: the multigrid preconditioner broke down (it is not positive definite '
                              'for this body), so the elastic solves of this map continue with Jacobi preconditioning. '
                              'The strains are the same to the solver tolerance, but these solves take several times '
                              'longer. Lower MG_SMOOTH_MAX in mbirtorch.hsnt.strain.eigenstrain if this warning repeats.')
                self.levels, self._pieces = self.levels[:1], None
                z = self._precondition(r); d = z.clone(); rz = float((r * z).sum())
                continue
            q = self._K(d); a = rz / float((d * q).sum())
            u = u + a * d; r_new = r - a * q; z_new = self._precondition(r_new)
            num, rz_new, rr = torch.stack([(r_new * (z_new - z)).sum(), (r_new * z_new).sum(),
                                           (r_new * r_new).sum()]).tolist()
            beta = num / rz                                                  # Polak-Ribiere: robust to a varying preconditioner
            r, z = r_new, z_new; rz = rz_new; d = z + max(beta, 0.0) * d
        self._warm[key] = u.detach()
        if self.warm == 'span':
            self._span = (self._span + [(u.detach(), (f - r).detach())])[-WARM_SPAN:]   # K u = f - r
        self.last_iters[key] = it
        if u.is_cuda:
            torch.cuda.synchronize(u.device)
        self.stats['solves'] += 1; self.stats['iters'] += it; self.stats['seconds'] += time.perf_counter() - t0
        return u

    def apply(self, es):
        """The elastic strain per voxel (n, n, n, 6) of the eigenstrain es (n, n, n, 6)."""
        es = es.to(self.dtype)
        u = self.solve(self._force(es).detach(), "apply")
        return (self._mean_strain(u) - es) * (self.w > 0)[..., None]

    def adjoint(self, g):
        """The transpose of apply at g (n, n, n, 6)."""
        g = (g.to(self.dtype) * (self.w > 0)[..., None])
        a = element_strains_T(g[None].expand(8, *g.shape) / 8)                              # A^T g (nodal)
        v = self.solve(a, 'adjoint')                                                         # K^-1 A^T g (K symmetric)
        return self._force_T(v) - g


class CoarseBasis:
    """An eigenstrain on a grid `spacing` voxels apart, interpolated trilinearly to every voxel: coefficients
    (m, m, m, 6) with m = ceil((n - 1) / spacing) + 1. spacing 1 is the identity."""

    def __init__(self, n, spacing, device='cpu', dtype=torch.float64):
        self.n, self.s = n, int(spacing)
        self.m = n if self.s == 1 else int(math.ceil((n - 1) / self.s)) + 1
        self.device, self.dtype = device, dtype

    def shape(self):
        return (self.m, self.m, self.m, 6)

    def apply(self, c):
        if self.s == 1:
            return c
        span = (self.m - 1) * self.s                                # the coarse grid covers voxels 0 .. span
        x = c.permute(3, 0, 1, 2)[None]
        up = torch.nn.functional.interpolate(x, size=(span + 1,) * 3, mode='trilinear', align_corners=True)
        return up[0, :, :self.n, :self.n, :self.n].permute(1, 2, 3, 0)

    def column_norms(self, fn):
        """The squared norm of fn(e) for each coefficient's unit vector e, (m, m, m, 6), for a linear map fn from
        coefficients to a field (n, n, n, ...). Coefficients PROBE_COLORS grid points apart are probed together, and
        each voxel's share goes to the nearest probed coefficient. A map that reaches past a coefficient's own support
        (such as an elastic solve) gets approximate norms, which serve a preconditioner."""
        K = PROBE_COLORS
        out = torch.zeros(self.shape(), device=self.device, dtype=self.dtype)
        t = torch.arange(self.n, device=self.device, dtype=self.dtype) / self.s       # voxel positions, in grid points
        own = []                                          # for each colour a: the probed coefficient nearest each voxel
        for a in range(K):
            j = a + K * torch.round((t - a) / K).long()
            own.append(torch.where((j >= 0) & (j < self.m), j, torch.full_like(j, -1)))
        for a in range(K):
            for b in range(K):
                for c in range(K):
                    ja, jb, jc = own[a], own[b], own[c]
                    valid = (ja[:, None, None] >= 0) & (jb[None, :, None] >= 0) & (jc[None, None, :] >= 0)
                    flat = (ja[:, None, None] * self.m + jb[None, :, None]) * self.m + jc[None, None, :]
                    for q in range(6):
                        e = torch.zeros(self.shape(), device=self.device, dtype=self.dtype)
                        e[a::K, b::K, c::K, q] = 1
                        f2 = (fn(e) ** 2).reshape(self.n, self.n, self.n, -1).sum(-1).to(self.dtype)
                        col = torch.zeros(self.m ** 3, device=self.device, dtype=self.dtype)
                        col.index_add_(0, flat[valid], f2[valid])
                        out[..., q] += col.reshape(self.m, self.m, self.m)
        return out

    def adjoint(self, g):
        if self.s == 1:
            return g
        x0 = torch.zeros(self.shape(), device=g.device, dtype=g.dtype)
        _, vjp = torch.func.vjp(self.apply, x0)
        return vjp(g)[0]


def lame(nu):
    """The Lame constants over Young's modulus, (lambda, mu), of an isotropic material with Poisson's ratio nu."""
    return nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))


def lame_dnu(nu):
    """The derivatives of lame(nu) with respect to nu, (d lambda / d nu, d mu / d nu)."""
    return (1 + 2 * nu * nu) / ((1 + nu) ** 2 * (1 - 2 * nu) ** 2), -1 / (2 * (1 + nu) ** 2)


def _stress_field(e, lamw, muw):
    """The derivative of the strain energy (1/2) sum e : C(x) : e / 8 over the Gauss points with respect to e
    (8, n, n, n, 6), tensor shears, for the stiffness-weighted Lame fields lamw, muw (n, n, n)."""
    tr = e[..., 0] + e[..., 1] + e[..., 2]
    lk, mk = (lamw / 8)[None, ..., None], (muw / 8)[None, ..., None]
    return torch.cat([mk * e[..., :3] + 0.5 * lk * tr[..., None], 2 * mk * e[..., 3:]], -1)


class _FieldLevel:
    """One grid of a bonded elastic problem whose stiffness varies by voxel: the stiffness-weighted Lame fields lamw,
    muw (n, n, n), the stiffness matrix times a nodal displacement, and its approximate diagonal (for Jacobi). ref is
    the typical stiffness lambda + 2 mu that sets the ridge."""

    def __init__(self, lamw, muw, ref):
        self.lamw, self.muw, self.ref = lamw, muw, ref
        n = lamw.shape[0]; self.n = n
        around = torch.zeros(n + 1, n + 1, n + 1, device=lamw.device, dtype=lamw.dtype)
        for (a, b, c) in _corners(around):
            around[a:a + n, b:b + n, c:c + n] += lamw + 2 * muw
        self.ridge = STIFFNESS_RIDGE * float(ref)
        self.diag = (around / 8 + self.ridge)[..., None]

    def K(self, u):
        return element_strains_T(_stress_field(element_strains(u), self.lamw, self.muw)) + self.ridge * u


class BondedEigenstrainMap(EigenstrainMap):
    """The linear map from each material's eigenstrain (R, n, n, n, 6) to each material's elastic strain
    (n, n, n, R, 6) in one bonded body: the union of the materials. Each voxel's stiffness mixes the materials by their
    fills (Voigt: C = sum_r f_r s_r C(nu_r), with fills f (R, n, n, n) in [0, 1], stiffness ratios s (R,) relative to
    the first material, and Poisson's ratios nu (R,)), and the union is free of traction where it meets empty voxels.
    All materials of a voxel share its total strain, so material r's elastic strain is the total strain less its own
    eigenstrain, in the voxels it fills. Use apply, adjoint and dparams (the derivative with respect to the stiffness).
    The solves work like EigenstrainMap's, and they take the same speed options."""

    def __init__(self, fills, ratios, nus, dtype=torch.float64, tol=CG_TOL, warm=WARM_START,
                 coarse_direct=MG_COARSE_DIRECT, mg_dtype=MG_DTYPE, fused=MG_FUSED, graph=MG_CUDA_GRAPH):
        if warm not in ('none', 'last', 'span'):
            raise ValueError(f"warm must be 'none', 'last' or 'span', not {warm!r}")
        self.tol, self.warm, self.fused = tol, warm, fused
        self.f = fills.to(dtype).clamp(0, 1)
        self.R, n = fills.shape[0], fills.shape[1]; self.n = n; self.dtype = dtype; self.device = fills.device
        self.ratios = [float(s) for s in ratios]; self.nus = [float(v) for v in nus]
        self.lam_r = [s * lame(v)[0] for s, v in zip(self.ratios, self.nus)]
        self.mu_r = [s * lame(v)[1] for s, v in zip(self.ratios, self.nus)]
        lamw = sum(self.f[r] * self.lam_r[r] for r in range(self.R))
        muw = sum(self.f[r] * self.mu_r[r] for r in range(self.R))
        ref = max(lr + 2 * mr for lr, mr in zip(self.lam_r, self.mu_r))
        self.w = self.f.sum(0)                                   # the union's total fill (its body is w > 0)
        self.fine = _FieldLevel(lamw, muw, ref)
        self.diag = self.fine.diag
        self.mg_dtype = mg_dtype
        self.levels = [_FieldLevel(lamw.to(mg_dtype), muw.to(mg_dtype), ref)]
        self._hierarchy(coarse_direct)
        self.graph, self._graph = graph, None
        self._warm = {}
        self._span = []
        self.last_iters = {}
        self.stats = dict(solves=0, iters=0, seconds=0.0)

    def _level_on(self, box, keep):
        L = self.levels[0]
        return _FieldLevel(L.lamw[box] * keep, L.muw[box] * keep, L.ref)

    def _K(self, u):
        return self.fine.K(u)

    def _forces(self, es, lam_r, mu_r):
        """The nodal forces of the materials' eigenstrains es (R, n, n, n, 6) for the Lame constants lam_r, mu_r (R
        numbers): the sum of each material's, with its own stiffness f_r C_r."""
        es = es.to(self.dtype)
        return sum(element_strains_T(_stress_field(es[r][None].expand(8, *es[r].shape), self.f[r] * lam_r[r],
                                                   self.f[r] * mu_r[r])) for r in range(self.R))

    def apply(self, es):
        """Each material's elastic strain (n, n, n, R, 6) of the eigenstrains es (R, n, n, n, 6)."""
        es = es.to(self.dtype)
        u = self.solve(self._forces(es, self.lam_r, self.mu_r).detach(), 'apply')
        total = self._mean_strain(u)
        return torch.stack([(total - es[r]) * (self.f[r] > 0)[..., None] for r in range(self.R)], -2)

    def adjoint(self, g):
        """The transpose of apply at g (n, n, n, R, 6): eigenstrain-shaped (R, n, n, n, 6)."""
        g = torch.stack([g[..., r, :].to(self.dtype) * (self.f[r] > 0)[..., None] for r in range(self.R)])
        gs = g.sum(0)
        v = self.solve(element_strains_T(gs[None].expand(8, *gs.shape) / 8), 'adjoint')
        ev = element_strains(v)
        return torch.stack([_stress_field(ev, self.f[r] * self.lam_r[r], self.f[r] * self.mu_r[r]).sum(0) - g[r]
                            for r in range(self.R)])

    def dparams(self, es, dlam, dmu):
        """The change of apply(es) (n, n, n, R, 6) per unit change of the materials' Lame constants (over the first
        material's Young's modulus) along the direction dlam, dmu (R numbers each), with es held: one more solve."""
        es = es.to(self.dtype)
        u = self.solve(self._forces(es, self.lam_r, self.mu_r).detach(), 'apply')
        dl = sum(self.f[r] * dlam[r] for r in range(self.R)); dm = sum(self.f[r] * dmu[r] for r in range(self.R))
        rhs = self._forces(es, dlam, dmu) - element_strains_T(_stress_field(element_strains(u), dl, dm))
        du = self.solve(rhs, 'dparams')
        total = self._mean_strain(du)
        return torch.stack([total * (self.f[r] > 0)[..., None] for r in range(self.R)], -2)
