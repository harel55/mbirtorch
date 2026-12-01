"""Tests of the strain-level edge model of the tomographic strain fit (TomoFit.edge_levels)."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.tomo import MultiProjector

ANGLES = np.linspace(0, np.pi, 5, endpoint=False)
LEVEL_MOUNTS = [('x', ANGLES), (((1, 2, 0), (1, 1, 1), (0.4, -2.3, 2.0), (-0.35, 1.93, -0.63)), ANGLES)]
LEVEL_N = 8                     # the tests' volume side
LEVEL_SPAN = 2e-2               # the strain range inside the material (wide, so the levels' spacing shows in the error)
LEVEL_DENSITY = 0.5             # the material's density
LEVEL_COUNTS = (4, 8, 16, 32, 64, 128)   # test_edge_levels_brute_force: the level counts compared with the exact sum
LEVEL_BRUTE_TOL = 1.5e-3        # ... the largest difference of the neutrons through the sample at the most levels
LEVEL_ADJOINT_RTOL = 1e-4       # the adjoint checks' tolerance (single-precision projections)
LEVEL_VIEW_ATOL = 1e-5          # test_single_view_ops: one view's rays against the projector's, relative to the largest
LEVEL_FD_REL = 1e-6             # FitB.level_system's checks: the central differences' step, relative to the densities
LEVEL_FD_RTOL = 1e-6            # ... and their tolerance, relative to the largest entry
LEVEL_JVP_MOVE = 1e-2           # test_edge_levels_jvp: the step moves each voxel's strain by this share of a level spacing
LEVEL_JVP_RTOL = 1e-3           # ... and the tolerance of the central differences (single-precision projections)
LEVEL_FR_RANGE = (0.3, 0.4)     # ... each voxel's strain sits this far past its lower level (start, width; level spacings)
LEVEL_NOISE = 0.05              # test_edge_levels_system_gradient: the data's relative perturbation
LEVEL_EIGEN_SPACING = 4         # test_edge_levels_eigenstrain_step: the eigenstrain grid's spacing
LEVEL_EIGEN_SCALE = 1e-3        # ... the true coefficients' scale
LEVEL_EIGEN_STEPS = 3           # ... the steps taken
LEVEL_EIGEN_COUNT = 16          # ... the level count
LEVEL_DEFAULT_COUNT = 16        # the other tests' level count
CONTAM_BINS = (100, 140)        # the contamination component's bins ...
CONTAM_SHARE = 0.05             # ... and its share there
KERNEL = (0.0, 0.001, 0.002, 0.0, 0.1, 0.02, 0.0, 0.0)   # the resolution kernel's parameters (as in test_hsnt_strain)
DOSE = 50.0                     # counts per bin at full transmission
LEVEL_EIGEN_DOSE = 1e7          # test_edge_levels_eigenstrain_step's counts per bin, so the data outweigh the ridge
LEVEL_EIGEN_GAIN = 0.2          # ... whose steps lower the strain error by at least this factor in all


def _level_fit(kind='multi', C=6, levels=LEVEL_DEFAULT_COUNT, seed=3, dose=DOSE):
    """A TomoFit with edge_levels on a small cube of one bcc material, with a float64 model, a resolution kernel and one
    contamination component. kind 'plain' uses a Projector, 'multi' a MultiProjector with LEVEL_MOUNTS and 'fine' a
    FineProjector (factor 2) with them. The strain is random inside the cube, over LEVEL_SPAN. The data are ones, with
    dose counts per bin at full transmission."""
    from mbirtorch.hsnt.strain.model import Hybrid2, FitB
    from mbirtorch.hsnt.strain.tomo import TomoFit, Projector, FineProjector
    from mbirtorch.hsnt.strain.geometry import series_weights
    n = m = LEVEL_N
    if kind == 'plain':
        pr, wts = Projector(n, ANGLES, 2, ror_mask=False), series_weights([('z', ANGLES)])
    elif kind == 'multi':
        pr, wts = MultiProjector(n, LEVEL_MOUNTS, 2, channel_offsets=[0.0, 0.3], ror_mask=False), series_weights(LEVEL_MOUNTS)
    else:
        pr = FineProjector(n // 2, LEVEL_MOUNTS, 2, channel_offsets=[0.0, 0.3], ror_mask=False, factor=2)
        wts = series_weights(LEVEL_MOUNTS)
    if C == 1:
        wts = None
    dev = pr.fwd(torch.zeros(m, m, m, 2)).device
    lam = np.linspace(2.0, 4.4, 300)
    M = Hybrid2(lam, np.full_like(lam, dose), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1,
                device=dev, dtype=torch.float64)
    g = torch.zeros(M.n_global, dtype=torch.float64, device=dev)
    sl = M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    g[M.res_sl[0]:M.res_sl[1]] = torch.tensor(KERNEL, dtype=torch.float64)
    rpv = getattr(pr, 'rays_per_view', m * m)
    P = pr.V * rpv; kw = dict(device=dev, dtype=torch.float64)
    f = torch.zeros(1, M.K, **kw); f[0, CONTAM_BINS[0]:CONTAM_BINS[1]] = CONTAM_SHARE
    fit = FitB(M, torch.ones(P, M.K, **kw), g, torch.ones(P, 1, **kw), f, eps=torch.zeros(P, 1, **kw), chunk=16)
    gen = torch.Generator().manual_seed(seed)
    V = torch.zeros(m, m, m, 1)
    a, b = m // 4, 3 * m // 4
    V[a:b, a:b, a:b, 0] = LEVEL_DENSITY
    E = LEVEL_SPAN * torch.rand(m, m, m, 1, C, generator=gen) * (V[..., None] > 0)
    tf = TomoFit(fit, pr, V.to(dev), E.to(dev), weights=wts, elastic=[(211e9, 0.29)])
    tf.edge_levels = levels
    tf.set_level_grid()
    return tf


def _level_model(tf, E=None):
    """Returns the model (P, K) of all rays under the edge_levels model at the strain E (the current one by default)."""
    E = tf.E if E is None else E
    fit = tf.fit; cache = fit._state(fit.g); rpv = tf._rays_per_view()
    with torch.no_grad():
        return torch.cat([fit.level_mean(slice(v * rpv, (v + 1) * rpv), tf._level_rays(v, tf.V, E),
                                         tf._level_spectra(v), cache)[0] for v in range(tf.proj.V)])


def _dense_chunk(tf, v):
    """Returns the slice of view v's chunk of rays that holds the most material, and those rays' densities at the
    levels (chunk, R, L) in float64."""
    fit = tf.fit; rpv = tf._rays_per_view()
    Wl = tf._level_rays(v, tf.V, tf.E).double()
    starts = list(range(0, rpv, fit.chunk))
    a = max(starts, key=lambda s: float(Wl[s:s + fit.chunk].sum()))
    return slice(v * rpv + a, v * rpv + a + fit.chunk), Wl[a:a + fit.chunk]


@pytest.mark.parametrize("kind", ["plain", "multi", "fine"])
def test_single_view_ops(kind):
    """_single_view_ops gives each view's rows of the projector's own projection, and its second function is the
    adjoint of the first."""
    from mbirtorch.hsnt.strain.tomo import _single_view_ops
    tf = _level_fit(kind)
    Q = 3
    proj = tf.proj.with_q(Q)
    m = tf.V.shape[0]; rpv = tf._rays_per_view()
    gen = torch.Generator().manual_seed(4)
    x = torch.rand(m, m, m, Q, generator=gen).to(tf.V.device)
    full = proj.fwd(x)
    for v in range(proj.V):
        fwd, back = _single_view_ops(proj, v, Q)
        rays = fwd(x)
        assert torch.allclose(rays, full[v * rpv:(v + 1) * rpv], rtol=0, atol=LEVEL_VIEW_ATOL * float(full.abs().max())), v
        y = torch.randn(rays.shape, generator=gen).to(rays.device)
        a, b = float((rays * y).sum()), float((x * back(y)).sum())
        assert abs(a - b) <= LEVEL_ADJOINT_RTOL * abs(a), (v, a, b)


def test_edge_levels_brute_force():
    """The edge_levels model's neutrons through the sample (each ray's transmission through the resolution kernel)
    approach the exact sum of every voxel's shifted edge along each ray as the levels grow, and match it at
    LEVEL_COUNTS[-1] levels within LEVEL_BRUTE_TOL."""
    tf = _level_fit('multi')
    fit, M = tf.fit, tf.fit.M
    V, E = tf.V, tf.E
    m = V.shape[0]; rpv = tf._rays_per_view()
    inside = torch.nonzero(V[..., 0] > 0)
    nin = inside.shape[0]
    i, j, k = inside[:, 0], inside[:, 1], inside[:, 2]
    one = torch.zeros(m, m, m, nin, device=V.device)
    one[i, j, k, torch.arange(nin)] = V[i, j, k, 0]
    A = tf.proj.with_q(nin).fwd(one).double()                                     # (P, voxels): each voxel's density
    Ein = E[i, j, k, 0].double()                                                  # (voxels, C)
    cache = fit._state(fit.g); Rb = cache[1]
    with torch.no_grad():
        X = torch.cat([A[v * rpv:(v + 1) * rpv] @ M.spectra(fit.g, (Ein @ tf._view_weights()[v].double())[:, None])[:, 0]
                       for v in range(tf.proj.V)])
        exact = M.apply_band(torch.exp(-X), Rb)
    errs = []
    for L in LEVEL_COUNTS:
        tf.edge_levels = L
        tf.set_level_grid()
        with torch.no_grad():
            X = torch.cat([torch.einsum('prl,lrk->pk', tf._level_rays(v, V, E).double(), tf._level_spectra(v))
                           for v in range(tf.proj.V)])
            errs.append(float((M.apply_band(torch.exp(-X), Rb) - exact).abs().max()))
    print('edge_levels brute-force error by level count', dict(zip(LEVEL_COUNTS, errs)))
    assert all(b < a for a, b in zip(errs, errs[1:])), errs
    assert errs[-1] < LEVEL_BRUTE_TOL, errs


def test_edge_levels_system_gradient():
    """FitB.level_system's gradient matches central differences of the deviance in the rays' densities at the levels."""
    tf = _level_fit('multi')
    fit = tf.fit
    gen = torch.Generator().manual_seed(5)
    m0 = _level_model(tf)
    fit.T = m0 * (1 + LEVEL_NOISE * torch.randn(m0.shape, generator=gen, dtype=m0.dtype).to(m0.device))
    cache = fit._state(fit.g); rpv = tf._rays_per_view()
    v = 1; sl, Wl = _dense_chunk(tf, v)
    mus = tf._level_spectra(v)
    loss = lambda W: float(fit.deviance_terms(sl, fit.level_mean(sl, W, mus, cache)[0], fit.T_chunk(sl)).sum())
    grad, _ = fit.level_system(sl, Wl, mus, cache)
    d = torch.randn(Wl.shape, generator=gen, dtype=Wl.dtype).to(Wl.device)
    h = LEVEL_FD_REL * float(Wl.abs().max())
    fd = (loss(Wl + h * d) - loss(Wl - h * d)) / (2 * h)
    an = float((grad * d.reshape(grad.shape)).sum())
    assert abs(fd - an) <= LEVEL_FD_RTOL * float((grad.abs() * d.abs().reshape(grad.shape)).sum()), (fd, an)


def test_edge_levels_system_curvature():
    """At noiseless data, FitB.level_system's Fisher information is the deviance's Hessian in the rays' densities at
    the levels: its product with a direction matches central differences of the gradient."""
    tf = _level_fit('multi')
    fit = tf.fit
    fit.T = _level_model(tf)
    cache = fit._state(fit.g); rpv = tf._rays_per_view()
    v = 2; sl, Wl = _dense_chunk(tf, v)
    mus = tf._level_spectra(v)
    _, F = fit.level_system(sl, Wl, mus, cache)
    gen = torch.Generator().manual_seed(6)
    d = torch.randn(Wl.shape, generator=gen, dtype=Wl.dtype).to(Wl.device)
    h = LEVEL_FD_REL * float(Wl.abs().max())
    fd = (fit.level_system(sl, Wl + h * d, mus, cache)[0] - fit.level_system(sl, Wl - h * d, mus, cache)[0]) / (2 * h)
    an = torch.einsum('pab,pb->pa', F, d.reshape(d.shape[0], -1))
    assert torch.allclose(fd, an, rtol=0, atol=LEVEL_FD_RTOL * float(an.abs().max())), float((fd - an).abs().max())


def test_edge_levels_adjoint():
    """_level_back is the adjoint of _level_jvp at the same strain."""
    tf = _level_fit('multi')
    gen = torch.Generator().manual_seed(7)
    dE = torch.randn(tf.E.shape, generator=gen).to(tf.E.device)
    Z = tf._level_jvp(dE, tf.V, tf.E)
    Y = torch.randn(Z.shape, generator=gen).to(Z.device)
    a, b = float((Z.double() * Y).sum()), float((dE.double() * tf._level_back(Y, tf.V, tf.E)).sum())
    assert abs(a - b) <= LEVEL_ADJOINT_RTOL * abs(a), (a, b)


def test_edge_levels_jvp():
    """_level_jvp's interval channels give the change of the rays' densities at the levels: the central differences
    of those densities equal the differences of neighbouring channels over the spacing. Every voxel's strain sits
    inside a level interval (LEVEL_FR_RANGE) and the step moves it by LEVEL_JVP_MOVE of a spacing, so no voxel crosses
    a level, and the densities are linear in the strain over the step."""
    tf = _level_fit('multi', C=1)
    lo, step, L = tf._level_grid
    gen = torch.Generator().manual_seed(8)
    k = torch.randint(0, L - 2, tf.E.shape, generator=gen).to(tf.E.device)
    fr = LEVEL_FR_RANGE[0] + LEVEL_FR_RANGE[1] * torch.rand(tf.E.shape, generator=gen).to(tf.E.device)
    E = (lo + step * (k + fr)).to(tf.E.dtype)
    dE = torch.rand(tf.E.shape, generator=gen).to(tf.E.device)
    h = LEVEL_JVP_MOVE * float(step)
    rays = lambda E_: torch.cat([tf._level_rays(v, tf.V, E_).reshape(-1, L) for v in range(tf.proj.V)])
    fd = (rays(E + h * dE).double() - rays(E - h * dE).double()) / (2 * h)
    u = tf._level_jvp(dE, tf.V, E).double()                                     # (P, L - 1)
    zero = torch.zeros_like(u[:, :1])
    an = (torch.cat([zero, u], 1) - torch.cat([u, zero], 1)) / float(step)
    assert torch.allclose(fd, an, rtol=0, atol=LEVEL_JVP_RTOL * float(an.abs().max())), float((fd - an).abs().max())


def test_edge_levels_strain_gradient():
    """The strain gradient that eigenstrain_step uses (_level_back of level_system's gradient) matches central
    differences of the edge_levels deviance in the strain. The strains sit inside level intervals as in
    test_edge_levels_jvp, so no voxel crosses a level."""
    tf = _level_fit('multi', C=1)
    fit = tf.fit
    lo, step, L = tf._level_grid
    gen = torch.Generator().manual_seed(10)
    k = torch.randint(0, L - 2, tf.E.shape, generator=gen).to(tf.E.device)
    fr = LEVEL_FR_RANGE[0] + LEVEL_FR_RANGE[1] * torch.rand(tf.E.shape, generator=gen).to(tf.E.device)
    E = (lo + step * (k + fr)).to(tf.E.dtype)
    m0 = _level_model(tf, E)
    fit.T = m0 * (1 + LEVEL_NOISE * torch.randn(m0.shape, generator=gen, dtype=m0.dtype).to(m0.device))
    _, G, _ = tf._level_pass(tf.V, E, system=True)
    gE = tf._level_back(G, tf.V, E)
    dE = torch.rand(tf.E.shape, generator=gen).to(tf.E.device)
    h = LEVEL_JVP_MOVE * float(step)
    fd = (tf._level_pass(tf.V, E + h * dE)[0] - tf._level_pass(tf.V, E - h * dE)[0]) / (2 * h)
    an = float((gE.double() * dE).sum())
    assert abs(fd - an) <= LEVEL_JVP_RTOL * float((gE.double() * dE).abs().sum()), (fd, an)


def test_edge_levels_strain_curvature():
    """At noiseless data, the Gauss-Newton curvature product that eigenstrain_step uses (_level_back of the interval
    channels' Fisher information times _level_jvp) matches central differences of the strain gradient. The strains
    sit inside level intervals as in test_edge_levels_jvp, so no voxel crosses a level."""
    tf = _level_fit('multi', C=1)
    fit = tf.fit
    lo, step, L = tf._level_grid
    gen = torch.Generator().manual_seed(11)
    k = torch.randint(0, L - 2, tf.E.shape, generator=gen).to(tf.E.device)
    fr = LEVEL_FR_RANGE[0] + LEVEL_FR_RANGE[1] * torch.rand(tf.E.shape, generator=gen).to(tf.E.device)
    E = (lo + step * (k + fr)).to(tf.E.dtype)
    fit.T = _level_model(tf, E)
    _, _, F = tf._level_pass(tf.V, E, system=True)
    dE = torch.rand(tf.E.shape, generator=gen).to(tf.E.device)
    an = tf._level_back(torch.einsum('pab,pb->pa', F, tf._level_jvp(dE, tf.V, E).float()), tf.V, E).double()
    h = LEVEL_JVP_MOVE * float(step)
    grad = lambda E_: tf._level_back(tf._level_pass(tf.V, E_, system=True)[1], tf.V, E_).double()
    fd = (grad(E + h * dE) - grad(E - h * dE)) / (2 * h)
    assert torch.allclose(fd, an, rtol=0, atol=LEVEL_JVP_RTOL * float(an.abs().max())), float((fd - an).abs().max())


def test_edge_levels_eigenstrain_step():
    """eigenstrain_step with edge_levels lowers the edge_levels model's deviance on that model's noiseless data at every
    step, and the steps cut the strain error by at least LEVEL_EIGEN_GAIN in all. With edge_levels None, level_count
    is None and the step uses the mean-strain model."""
    tf = _level_fit('multi', levels=LEVEL_EIGEN_COUNT, dose=LEVEL_EIGEN_DOSE)
    sp = LEVEL_EIGEN_SPACING
    gen = torch.Generator().manual_seed(9)
    state = tf._eigen_state(sp)
    c_true = LEVEL_EIGEN_SCALE * torch.randn(state['basis'].shape(), generator=gen, dtype=torch.float64).to(tf.V.device)
    E_true = tf.eigen_strain(c_true, sp)[..., None, :].to(tf.E.dtype)
    tf.set_level_grid(E_true)
    tf.fit.T = _level_model(tf, E_true)
    tf.E = torch.zeros_like(tf.E); tf.sync()
    tf._eigen = None
    own = tf.V[..., 0] > 0
    err = lambda: float((tf.E - E_true)[own].pow(2).mean().sqrt())
    losses, errs = [tf.level_loss()], [err()]
    for _ in range(LEVEL_EIGEN_STEPS):
        tf.eigenstrain_step(sp)
        tf.set_level_grid(E_true)                      # the losses are compared on one grid
        losses.append(tf.level_loss()); errs.append(err())
    print('edge_levels eigenstrain steps: losses', losses, 'strain RMS errors', errs)
    assert all(b < a for a, b in zip(losses, losses[1:])), (losses, errs)
    assert errs[-1] < LEVEL_EIGEN_GAIN * errs[0], (losses, errs)
    tf.edge_levels = None
    assert tf.level_count() is None
