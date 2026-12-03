"""Tests of the fiber texture components (shape_model 'fiber', TomoFit.set_texture_components)."""
import math

import numpy as np
import pytest
import torch

from test_hsnt_strain import _LeanProjector, _speedups_off, _unit, LEAN_BINS, LEAN_CHUNKS, LEAN_CG_ITERS

FIBER_TEST_DOSE = 400.0           # counts per bin at transmission 1 of the small fit's data
FIBER_SPHERE_POINTS = 96          # points on each circle of the independent orientation average
FIBER_SPHERE_TOL = 1e-6           # the factor's largest difference from the independent average
FIBER_FD_STEP = 1e-5              # the step of the central finite differences
FIBER_FD_RTOL = 1e-4              # relative tolerance of the finite-difference checks
FIBER_RANDOM_CASES = 200          # random components in the non-negativity check
FIBER_TRUNCATION_TOL = 1e-4       # the largest negative factor that the truncated series may give
FIBER_ZERO_MISFIT_TOL = 1e-8      # the data loss at the truth, relative to the loss of a random powder
FIBER_RECOVERY_SHARE = 0.1        # weight steps from a perturbed start must remove all but this share of the loss
FIBER_RECOVERY_STEPS = 6          # ... in this many steps


def _fiber_model(lam, K=2, kernel='march_dollase'):
    """A Hybrid2 with shape_model 'fiber', K components and one bcc material, on the CPU in float64."""
    from mbirtorch.hsnt.strain.model import Hybrid2
    M = Hybrid2(lam, np.full_like(lam, FIBER_TEST_DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3,
                n_contam=1, device='cpu', dtype=torch.float64, shape_model='fiber', texture_basis=K)
    M.fiber_kernel = kernel
    return M


def _cone_average(kernel, s, axis, crystal_dir, H, beam, st, n=FIBER_SPHERE_POINTS):
    """The texture factor by direct averaging on the sphere, with no Legendre series: the pole density of the plane
    normals H (unit vectors of one reflection family) averaged over the diffraction cone (normals y with y . beam =
    st). A plane normal h at angle b from a crystal direction c lies on the circle at angle b about c's sample
    direction, so the pole density at y is the mean, over the circle of points x at angle b about y, of the axis
    density at x, averaged over h and over the cubic equivalents of crystal_dir. The axis density is normalized to a
    mean of 1 over the sphere by Gauss-Legendre quadrature."""
    from mbirtorch.hsnt.strain.model import fiber_kernel_density, cubic_orbit
    t, w = np.polynomial.legendre.leggauss(400)
    norm = 0.5 * float((torch.as_tensor(w) * fiber_kernel_density(kernel, torch.tensor(s, dtype=torch.float64),
                                                                    torch.as_tensor(t))).sum())
    ang = 2 * np.pi * np.arange(n) / n
    axis = np.asarray(axis, float) / np.linalg.norm(axis)

    def frame(a):
        e = np.eye(3)[int(np.argmin(np.abs(a)))]
        u = np.cross(a, e); u /= np.linalg.norm(u)
        return u, np.cross(a, u)

    u, v = frame(beam)
    Y = st * beam + math.sqrt(1 - st * st) * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)        # the cone
    orbit = cubic_orbit(crystal_dir)
    tot = 0.0
    for h in H:
        for c in orbit:
            b = abs(float(h @ c))                     # cos of the angle between the normal and the crystal direction
            sb = math.sqrt(max(0.0, 1 - b * b))
            for y in Y:
                yu, yv = frame(y)
                X = b * y + sb * (np.cos(ang)[:, None] * yu + np.sin(ang)[:, None] * yv)
                tot += float(fiber_kernel_density(kernel, torch.tensor(s, dtype=torch.float64),
                                                  torch.as_tensor(X @ axis)).mean())
    return tot / (len(H) * len(orbit) * len(Y)) / norm


@pytest.mark.parametrize('kernel,s,code', [('march_dollase', 0.6, 1), ('watson', 6.0, 2)])
def test_fiber_factor_matches_sphere_average(kernel, s, code):
    """The factor of a single fiber component (Hybrid2.fiber_tables) equals an independent average over the sphere
    (_cone_average) at several views, reflections and wavelengths."""
    from mbirtorch.hsnt.strain.model import FIBER_CRYSTAL_DIRS
    from mbirtorch.hsnt.strain.bragg import LATTICES
    lam = np.linspace(2.0, 4.4, 120)
    M = _fiber_model(lam, K=1, kernel=kernel)
    gen = torch.Generator().manual_seed(4)
    M.view_dirs = _unit(torch.randn(3, 3, generator=gen, dtype=torch.float64)).numpy()
    g = torch.zeros(M.n_global, dtype=torch.float64); g[M.slices[0]['a']] = 2.8665
    axis = [0.3, -0.5, 0.81]
    M.set_fiber_component(g, 0, 0, code, axis, s)
    F = 1 + M.fiber_tables(g, 0)[0]
    allowed = LATTICES['bcc']
    checked = 0
    for ie, n in enumerate(M.mats[0]['ns'].tolist()[:3]):
        n = int(round(n)); hm = int(math.isqrt(n)) + 1
        H = np.array([(h, k, l) for h in range(-hm, hm + 1) for k in range(-hm, hm + 1) for l in range(-hm, hm + 1)
                      if h * h + k * k + l * l == n and allowed(abs(h), abs(k), abs(l))], float) / math.sqrt(n)
        e = 2 * 2.8665 / math.sqrt(n)
        for frac in (0.95, 0.7):
            kb = int(torch.argmin((M.lamf - frac * e).abs()))
            st = float(M.lamf[kb]) / e
            if st >= 1.0 or float(M.lamf[kb]) < float(M.lam[0]):
                continue
            for v in (0, 2):
                ref = _cone_average(kernel, s, axis, FIBER_CRYSTAL_DIRS[code], H, M.view_dirs[v], st)
                assert abs(float(F[v, ie, kb]) - ref) < FIBER_SPHERE_TOL, (ie, frac, v, float(F[v, ie, kb]), ref)
                checked += 1
    assert checked >= 6


@pytest.mark.parametrize('kernel', ['march_dollase', 'watson'])
def test_fiber_factor_nonnegative(kernel):
    """For random components across the strength range and random weights projected onto the allowed set, every
    ray's factor (texture_factor_rays) is non-negative up to the series' truncation, and zero weights give a random
    powder's factor of 1. The projection keeps the weights non-negative with sums of at most 1."""
    from mbirtorch.hsnt.strain.model import FIBER_STRENGTH_RANGE, FIBER_CRYSTAL_DIRS
    from mbirtorch.hsnt.strain.tomo import TomoFit
    lam = np.linspace(2.0, 4.4, 150)
    K = 3
    M = _fiber_model(lam, K=K, kernel=kernel)
    gen = torch.Generator().manual_seed(8)
    M.view_dirs = _unit(torch.randn(20, 3, generator=gen, dtype=torch.float64)).numpy()
    lo, hi = FIBER_STRENGTH_RANGE[kernel]
    g = torch.zeros(M.n_global, dtype=torch.float64); g[M.slices[0]['a']] = 2.8665
    worst = 0.0
    for case in range(FIBER_RANDOM_CASES // 10):
        for k in range(K):
            code = 1 + int(torch.randint(len(FIBER_CRYSTAL_DIRS), (1,), generator=gen))
            s = lo + (hi - lo) * float(torch.rand(1, generator=gen)) if case % 3 else (lo if k % 2 else hi)
            M.set_fiber_component(g, 0, k, code, torch.randn(3, generator=gen, dtype=torch.float64).numpy(), s)
        Q = TomoFit._component_project(2 * torch.randn(10, 1, K, generator=gen, dtype=torch.float64),
                                       torch.ones(1, K, dtype=torch.bool))[:, 0]
        assert bool((Q >= 0).all()) and bool((Q.sum(-1) <= 1 + 1e-12).all())
        views = torch.randint(20, (10,), generator=gen)
        fac = M.texture_factor_rays(g, 0, views, Q)
        worst = min(worst, float(fac.min()))
    assert worst > -FIBER_TRUNCATION_TOL, worst
    one = M.texture_factor_rays(g, 0, torch.arange(5), torch.zeros(5, K, dtype=torch.float64))
    assert torch.allclose(one, torch.ones_like(one))


def test_fiber_truncation_bound():
    """At each kernel's strength bounds, the left-out Legendre degrees beyond FIBER_MAX_DEGREE add at most the bound
    the constants state to any factor (the sum of (2 l + 1) |rho_l|, with |S_l| <= 1 and |P_l| <= 1)."""
    from mbirtorch.hsnt.strain.model import FIBER_MAX_DEGREE, FIBER_STRENGTH_RANGE, fiber_kernel_legendre
    stated = {'march_dollase': 2e-6, 'watson': 4e-9}
    for kernel, (lo, hi) in FIBER_STRENGTH_RANGE.items():
        for s in (lo, hi):
            rho = fiber_kernel_legendre(kernel, torch.tensor(s, dtype=torch.float64), 2 * FIBER_MAX_DEGREE)
            l = torch.arange(0, 2 * FIBER_MAX_DEGREE + 1, 2, dtype=torch.float64)
            tail = float(((2 * l + 1) * rho.abs())[l > FIBER_MAX_DEGREE].sum())
            assert tail < stated[kernel], (kernel, s, tail)


def _fiber_tomo_fit(seed=31, K=2, noiseless=True):
    """A small tomographic fit on the CPU in float64 with fiber components: one bcc material in a cube, the strain
    tensor and counts made by the fit's own model from true components and true per-voxel weights (noiseless by
    default). Returns the fit and the true state (weights and x block)."""
    from mbirtorch.hsnt.strain.model import FitB
    from mbirtorch.hsnt.strain.tomo import TomoFit
    n, nv, rpv = 6, 8, 48
    gen = torch.Generator().manual_seed(seed)
    proj = _LeanProjector(n, nv, rpv, gen)
    lam = np.linspace(2.0, 4.4, LEAN_BINS)
    M = _fiber_model(lam, K=K)
    g = torch.zeros(M.n_global, dtype=torch.float64)
    sl = M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    g[M.res_sl[0]:M.res_sl[1]] = torch.tensor([0.0, 0.001, 0.002, 0.0, 0.1, 0.02, 0.0, 0.0], dtype=torch.float64)
    g[M.kap_sl[0]:M.kap_sl[1]] = 0.05
    d = _unit(torch.randn(nv, 3, generator=gen, dtype=torch.float64))
    w = torch.stack([d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2, 2 * d[:, 0] * d[:, 1], 2 * d[:, 1] * d[:, 2],
                     2 * d[:, 0] * d[:, 2]], 1)
    P = nv * rpv
    proj.Q = M.R * (1 + w.shape[1])
    kw = dict(dtype=torch.float64)
    fit = _speedups_off(FitB(M, torch.ones(P, M.K, **kw), g, torch.ones(P, 1, **kw), torch.zeros(M.J, M.K, **kw),
                             eps=torch.zeros(P, 1, **kw), chunk=P // LEAN_CHUNKS))
    M.view_dirs = d.numpy()
    fit.ray_view = torch.arange(nv).repeat_interleave(rpv)
    V = torch.zeros(n, n, n, 1, **kw); V[1:5, 1:5, 1:5] = 1.0
    x = torch.linspace(-1.0, 1.0, n, **kw)[:, None, None].expand(n, n, n)
    E = 1e-3 * torch.stack([c * x for c in (1.0, -0.5, 0.3, 0.2, -0.1, 0.05)], -1)[..., None, :] * V[..., None]
    tf = _speedups_off(TomoFit(fit, proj, V, E, weights=w, cg_iters=LEAN_CG_ITERS))
    tf.set_texture_components()
    M.set_fiber_component(fit.g, 0, 0, 2, [1.0, 0.1, 0.0], 0.6)
    M.set_fiber_component(fit.g, 0, 1, 1, [0.6, 0.7, 0.2], 0.5)
    share = 0.5 + 0.4 * x
    tf.Tx = torch.stack([0.8 * (1 - share), 0.9 * share], -1)[..., None, :] * V[..., None]
    tf.sync()
    with torch.no_grad():
        m = torch.cat([fit.mean(s)[0] for s in fit.chunks()])
    fit.T = m.clone() if noiseless else torch.poisson(FIBER_TEST_DOSE * m, generator=gen) / FIBER_TEST_DOSE
    return tf, tf.Tx.clone(), fit.g.clone()


def test_fiber_weight_gradient():
    """With fiber components, TomoFit.texture_gradient equals central finite differences of the data loss along a
    random direction of the per-voxel weights and for one weight."""
    tf, Tx_true, _ = _fiber_tomo_fit(noiseless=False)
    fit = tf.fit

    def loss(Tx):
        fit.tex_Q = tf.texture_rays(tf.V, Tx, fit.W)
        return float(fit.data_loss())

    with torch.no_grad():
        Tx0 = 0.7 * Tx_true
        fit.tex_Q = tf.texture_rays(tf.V, Tx0, fit.W); tf.Tx = Tx0
        grad = tf.texture_gradient()
        gen = torch.Generator().manual_seed(3)
        D = torch.randn(Tx0.shape, generator=gen, dtype=torch.float64) * tf.V[..., None]
        fd = (loss(Tx0 + FIBER_FD_STEP * D) - loss(Tx0 - FIBER_FD_STEP * D)) / (2 * FIBER_FD_STEP)
        ref = float((grad * D).sum())
        assert abs(fd - ref) < FIBER_FD_RTOL * abs(ref), (fd, ref)
        Dj = torch.zeros_like(Tx0); Dj[2, 3, 2, 0, 1] = 1.0
        fd = (loss(Tx0 + FIBER_FD_STEP * Dj) - loss(Tx0 - FIBER_FD_STEP * Dj)) / (2 * FIBER_FD_STEP)
        assert abs(fd - float(grad[2, 3, 2, 0, 1])) < FIBER_FD_RTOL * float(grad.abs().max()), (fd, float(grad[2, 3, 2, 0, 1]))


def test_fiber_zero_misfit_and_recovery():
    """On noiseless data made by the fit's own model, the fit's state has (almost) no misfit, the weight step and the
    shape step find nothing to improve there, and from perturbed weights and a perturbed axis and strength the steps
    remove almost all of the misfit."""
    from mbirtorch.hsnt.strain.model import FIBER_SLOTS
    tf, Tx_true, g_true = _fiber_tomo_fit()
    fit = tf.fit; M = fit.M
    with torch.no_grad():
        powder = tf.texture_rays(tf.V, torch.zeros_like(Tx_true), fit.W)
        fit.tex_Q, keep = powder, fit.tex_Q
        loss_powder = float(fit.data_loss())
        fit.tex_Q = keep
        loss0 = float(fit.data_loss())
        assert loss0 < FIBER_ZERO_MISFIT_TOL * loss_powder, (loss0, loss_powder)
        assert tf.texture_step() == 0.0
        assert tf.fiber_shape_step() == 0.0
        assert torch.equal(fit.g, g_true) and torch.equal(tf.Tx, Tx_true)
        # perturbed start: the weights halved, one axis turned and one strength changed
        code, ax, s = M.fiber_components(fit.g, 0)[1]
        M.set_fiber_component(fit.g, 0, 1, code, ax + np.array([0.08, -0.05, 0.03]), s + 0.06)
        tf.Tx = 0.5 * Tx_true; tf.sync()
        start = float(fit.data_loss())
        for _ in range(FIBER_RECOVERY_STEPS):
            tf.texture_step()
            tf.fiber_shape_step()
        end = float(fit.data_loss())
    assert end < FIBER_RECOVERY_SHARE * start, (start, end)
    assert bool((tf.Tx >= 0).all()) and bool((tf.Tx.sum(-1) <= 1 + 1e-12).all())
    x0 = M.slices[0]['x'][0]
    assert M.lb[x0:x0 + 2 * FIBER_SLOTS].equal(fit.g[x0:x0 + 2 * FIBER_SLOTS])          # the global step leaves them alone


def test_fiber_add_component_finds_truth():
    """fiber_add_component, from a random powder on data made with one true component, switches on a component with
    the true crystal direction and an axis near the true one, and lowers the data loss."""
    tf, Tx_true, g_true = _fiber_tomo_fit(K=2)
    fit = tf.fit; M = fit.M
    true_code, true_ax, _ = M.fiber_components(g_true, 0)[0]
    with torch.no_grad():
        Tx = Tx_true.clone(); Tx[..., 1] = 0.0                     # data from the first component only
        tf.Tx = Tx; tf.sync()
        fit.T = torch.cat([fit.mean(s)[0] for s in fit.chunks()])
        M.set_fiber_component(fit.g, 0, 0, 0, [0, 0, 1.0], 0.6); M.set_fiber_component(fit.g, 0, 1, 0, [0, 0, 1.0], 0.6)
        tf.Tx = torch.zeros_like(Tx); tf.sync()
        start = float(fit.data_loss())
        info = tf.fiber_add_component()
        code, ax, _ = M.fiber_components(fit.g, 0)[info['component']]
    assert info['loss_change'] < -0.5 * start
    assert code == true_code
    assert math.degrees(math.acos(min(1.0, abs(float(np.dot(ax, true_ax)))))) < 15.0


def test_fiber_weight_prior():
    """The fiber weights' smoothness prior is off by default (0). With it on, texture_gradient equals central finite
    differences of the data loss plus the prior, its per-component standard deviations follow the stated mapping
    (TEXTURE_SMOOTH_SD times the degree-4 coefficient's RMS factor over the component's), and texture_step lowers the
    objective."""
    from mbirtorch.hsnt.strain.tomo import TEXTURE_SMOOTH_SD
    tf, Tx_true, _ = _fiber_tomo_fit(noiseless=False)
    fit = tf.fit; M = fit.M
    assert tf.texture_prior(Tx_true) == 0.0
    tf.fiber_smooth_sd = TEXTURE_SMOOTH_SD
    with torch.no_grad():
        Tx0 = 0.7 * Tx_true
        tf.Tx = Tx0; tf.sync()
        grad = tf.texture_gradient()
        inv = tf._fiber_inv_var
        assert bool((inv > 0).all())
        # the mapping, by direct sums: a degree-4 coefficient and each component over the same bins
        e = 2.0 * fit.g[M.slices[0]['a']] / torch.sqrt(M.mats[0]['ns'])
        st = M.lamf[None, :] / e[:, None]; below = (st < 1) & (M.lamf[None, :] >= M.lam[0])
        p4 = (35 * st ** 4 - 30 * st ** 2 + 3) / 8
        c = float((M.mats[0]['k4'][:, None] * p4)[below].pow(2).mean().sqrt())
        G = M.fiber_tables(fit.g, 0)
        for k in range(2):
            f = float(G[k][:, below].pow(2).mean().sqrt())
            assert abs(float(inv[0, k]) - (f / (TEXTURE_SMOOTH_SD * c)) ** 2) < 1e-9 * float(inv[0, k])

        def objective(Tx):
            fit.tex_Q = tf.texture_rays(tf.V, Tx, fit.W)
            return float(fit.data_loss()) + tf.texture_prior(Tx)

        gen = torch.Generator().manual_seed(5)
        D = torch.randn(Tx0.shape, generator=gen, dtype=torch.float64) * tf.V[..., None]
        fd = (objective(Tx0 + FIBER_FD_STEP * D) - objective(Tx0 - FIBER_FD_STEP * D)) / (2 * FIBER_FD_STEP)
        ref = float((grad * D).sum())
        assert abs(fd - ref) < FIBER_FD_RTOL * abs(ref), (fd, ref)
        fit.tex_Q = tf.texture_rays(tf.V, Tx0, fit.W)
        before = objective(Tx0)
        assert tf.texture_step() < 0
        assert objective(tf.Tx) < before
