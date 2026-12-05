"""Tests of the higher-order harmonic textures (shape_model 'cubic468' and 'cubic46810')."""
import itertools
import math

import numpy as np
import pytest
import torch

from test_hsnt_strain import (_LeanProjector, _speedups_off, _unit, LEAN_BINS, LEAN_CHUNKS, LEAN_CG_ITERS,
                              CUBIC46_FD_STEP)

ORDER_SPHERE = (40, 80)          # Gauss-Legendre nodes x azimuths of the independent sphere quadrature (exact to degree 79)
ORDER_CIRCLE_POINTS = 48         # points on each circle of the orientation average (exact for degree 10)
ORDER_ODF_AMPLITUDE = 0.3        # the orientation average's ODF: 1 + this times the degree-8 cubic harmonic
ORDER_RANK_TOL = 1e-8            # an eigenvalue of the symmetrizing projector above 1 - this counts as invariant
ORDER_TEST_DOSE = 400.0          # counts per bin at transmission 1 of the small fit's data
ORDER_ZERO_MISFIT_TOL = 1e-8     # the data loss at the truth, relative to a random powder's
ORDER_RECOVERY_SHARE = 0.1       # texture steps from a perturbed start must remove all but this share of the loss
ORDER_RECOVERY_STEPS = 6
ORDER_WEAK_PRIOR = (100.0, 100.0, 100.0)   # smooth, ridge and higher-degree ridge SDs of the recovery check (weak)


def _sphere():
    """Points (n, 3) and weights summing to 1 of a product quadrature on the sphere, independent of the package's."""
    zq, wq = np.polynomial.legendre.leggauss(ORDER_SPHERE[0])
    phi = 2 * np.pi * np.arange(ORDER_SPHERE[1]) / ORDER_SPHERE[1]
    Z, P = np.meshgrid(zq, phi, indexing='ij'); W = np.repeat(wq[:, None] / 2 / ORDER_SPHERE[1], ORDER_SPHERE[1], 1)
    r = np.sqrt(1 - Z ** 2)
    pts = np.stack([r * np.cos(P), r * np.sin(P), Z], -1).reshape(-1, 3)
    return torch.as_tensor(pts), torch.as_tensor(W.reshape(-1))


def _cubic_group():
    """The 48 matrices of the cubic point group (signed permutations)."""
    out = []
    for p in itertools.permutations(range(3)):
        for sg in itertools.product((1.0, -1.0), repeat=3):
            m = torch.zeros(3, 3, dtype=torch.float64)
            for i in range(3):
                m[i, p[i]] = sg[i]
            out.append(m)
    return out


@pytest.mark.parametrize('l,invariants', [(4, 1), (6, 1), (8, 1), (10, 1), (12, 2)])
def test_cubic_invariant_count(l, invariants):
    """The degree-l harmonics (2 l + 1 of them) hold this many functions invariant under the cubic point group (by
    symmetrizing them numerically), and for degrees 8 and 10 the package's crystal-side function (_cubic_raw) is
    invariant and lies in their span."""
    from mbirtorch.hsnt.strain.model import _harmonics_raw, _cubic_raw
    pts, w = _sphere()
    raw = _harmonics_raw(pts, l)
    assert raw.shape[1] == 2 * l + 1
    # orthonormal on this test's own quadrature, so no package normalization enters
    T = torch.linalg.inv(torch.linalg.cholesky((w[:, None, None] * raw[:, :, None] * raw[:, None, :]).sum(0))).T

    def basis(p):
        return _harmonics_raw(p, l) @ T

    Y = basis(pts)
    G = sum((w[:, None, None] * Y[:, :, None] * basis(pts @ R.T)[:, None, :]).sum(0) for R in _cubic_group()) / 48
    ev = torch.linalg.eigvalsh(0.5 * (G + G.T))
    assert int((ev > 1 - ORDER_RANK_TOL).sum()) == invariants
    assert float(ev[ev <= 1 - ORDER_RANK_TOL].abs().max()) < ORDER_RANK_TOL
    if l in (8, 10):
        k = _cubic_raw(pts, l)
        assert float(k.abs().max()) > 0.1
        for R in _cubic_group():
            assert float((_cubic_raw(pts @ R.T, l) - k).abs().max()) < 1e-12
        coef = torch.linalg.lstsq(Y, k[:, None]).solution
        assert float((Y @ coef - k[:, None]).abs().max()) < 1e-10


def _model(lam, shape='cubic468', nb=1):
    from mbirtorch.hsnt.strain.model import Hybrid2
    return Hybrid2(lam, np.full_like(lam, ORDER_TEST_DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3,
                   n_contam=1, device='cpu', dtype=torch.float64, shape_model=shape, texture_basis=nb)


def test_degree8_factor_matches_orientation_average():
    """The cubic468 factor of a pure degree-8 texture equals the attenuation share found by direct averaging: for each
    reflection hkl, each plane normal y on the diffraction cone and each crystal orientation that puts hkl along y,
    the orientation distribution 1 + a K8(the crystal direction along s) is averaged, with K8 the package's scaled
    crystal-side function. The model's coefficients for that distribution are a Y8(s) / 17 (the addition theorem)."""
    from mbirtorch.hsnt.strain.model import harmonics_l, _cubic_raw, _cubic4_raw, texture_blocks
    from mbirtorch.hsnt.strain.bragg import LATTICES
    lam = np.linspace(1.2, 4.4, 400)
    M = _model(lam)
    gen = torch.Generator().manual_seed(11)
    M.view_dirs = _unit(torch.randn(3, 3, generator=gen, dtype=torch.float64)).numpy()
    s8 = _unit([0.2, -0.5, 0.84])
    a8 = ORDER_ODF_AMPLITUDE
    g = torch.zeros(M.n_global, dtype=torch.float64)
    sl = M.slices[0]; g[sl['a']] = 2.8665
    b8 = texture_blocks('cubic468')[2]
    g[sl['x'][0] + b8[0]:sl['x'][0] + b8[1]] = a8 * harmonics_l(s8, 8) / 17
    F = M.texture_factor(g, 0)
    pts, w = _sphere()
    scale = math.sqrt(float((w * _cubic4_raw(pts) ** 2).sum()) / float((w * _cubic_raw(pts, 8) ** 2).sum()))
    nc = ORDER_CIRCLE_POINTS
    ang = 2 * np.pi * torch.arange(nc, dtype=torch.float64) / nc

    def frame(a):
        t = torch.where(a[..., :1].abs() < 0.9, torch.tensor([1.0, 0, 0], dtype=torch.float64),
                        torch.tensor([0, 1.0, 0], dtype=torch.float64))
        u = _unit(t - (t * a).sum(-1, keepdim=True) * a)
        return u, torch.linalg.cross(a, u)

    def rotate(k, th, s):
        c, sn = torch.cos(th)[..., None], torch.sin(th)[..., None]
        return s * c + torch.linalg.cross(k.expand_as(s), s) * sn + k * (k * s).sum(-1, keepdim=True) * (1 - c)

    allowed = LATTICES['bcc']
    checked = 0
    for ie, n in enumerate(M.mats[0]['ns'].tolist()[:4]):
        n = int(round(n)); hm = int(math.isqrt(n)) + 1
        H = _unit([(h, k, l) for h in range(-hm, hm + 1) for k in range(-hm, hm + 1) for l in range(-hm, hm + 1)
                   if h * h + k * k + l * l == n and allowed(abs(h), abs(k), abs(l))])
        e = 2 * 2.8665 / math.sqrt(n)
        for frac in (0.95, 0.7):
            kb = int(torch.argmin((M.lamf - frac * e).abs()))
            st = float(M.lamf[kb]) / e
            if st >= 1.0 or float(M.lamf[kb]) < float(M.lam[0]):
                continue
            for v in range(3):
                bm = torch.as_tensor(M.view_dirs[v])
                u, w_ = frame(bm)
                Y = st * bm + math.sqrt(1 - st * st) * (torch.cos(ang)[:, None] * u + torch.sin(ang)[:, None] * w_)
                ua, va = frame(H)
                ub, vb = frame(Y)
                rs = rotate(Y[:, None, :], -ang[None, :], s8.expand(nc, nc, 3))
                coords = torch.stack([(rs * Y[:, None]).sum(-1), (rs * ub[:, None]).sum(-1), (rs * vb[:, None]).sum(-1)], -1)
                cd = (coords[None, ..., 0:1] * H[:, None, None] + coords[None, ..., 1:2] * ua[:, None, None]
                      + coords[None, ..., 2:3] * va[:, None, None])
                direct = float((1 + a8 * scale * _cubic_raw(cd, 8)).mean())
                assert abs(float(F[v, ie, kb]) - direct) < 1e-10, (ie, frac, v, float(F[v, ie, kb]), direct)
                checked += 1
    assert checked > 10


def _order_fit(shape='cubic468', seed=29):
    """A small tomographic fit on the CPU in float64 with a per-voxel texture of shape model shape, noiseless counts from
    a true texture with parts of every degree, and the texture prior weak. Returns the fit and the true texture."""
    from mbirtorch.hsnt.strain.model import FitB, TEXTURE_COEFFS, TEXTURE_DEGREES, harmonics4, harmonics6, harmonics_l
    from mbirtorch.hsnt.strain.tomo import TomoFit
    n, nv, rpv = 6, 8, 48
    gen = torch.Generator().manual_seed(seed)
    proj = _LeanProjector(n, nv, rpv, gen)
    lam = np.linspace(2.0, 4.4, LEAN_BINS)
    nc = TEXTURE_COEFFS[shape]
    M = _model(lam, shape, nc)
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
    tf.set_texture_voxels(*ORDER_WEAK_PRIOR)
    dirs = [_unit(v) for v in ([0.3, 0.5, 0.81], [0.6, -0.4, 0.2], [0.1, 0.9, -0.4], [-0.7, 0.2, 0.6])]
    parts = [harmonics4(dirs[0]), harmonics6(dirs[1])] + [harmonics_l(dirs[i + 2], l) for i, l in
                                                           enumerate(TEXTURE_DEGREES[shape][2:])]
    true = 0.05 * torch.cat(parts)
    tf.Tx = true.reshape(1, 1, 1, 1, nc) * (1 + 0.5 * x[..., None, None]) * V[..., None]
    tf.sync()
    with torch.no_grad():
        fit.T = torch.cat([fit.mean(s)[0] for s in fit.chunks()]).clone()
    return tf, tf.Tx.clone()


@pytest.mark.parametrize('shape', ['cubic468', 'cubic46810'])
def test_order_zero_misfit_and_recovery(shape):
    """On noiseless data made by the fit's own model, the true per-voxel texture has (almost) no misfit and no data
    gradient, and from a perturbed texture the texture steps remove almost all of the misfit."""
    tf, Tx_true = _order_fit(shape)
    fit = tf.fit
    with torch.no_grad():
        fit.tex_Q = tf.texture_rays(tf.V, torch.zeros_like(Tx_true), fit.W)
        powder = float(fit.data_loss())
        fit.tex_Q = tf.texture_rays(tf.V, Tx_true, fit.W)
        assert float(fit.data_loss()) < ORDER_ZERO_MISFIT_TOL * powder
        g_true = tf._texture_system()[0]
        gen = torch.Generator().manual_seed(3)
        tf.Tx = 0.5 * Tx_true + 0.01 * torch.randn(Tx_true.shape, generator=gen, dtype=torch.float64) * tf.V[..., None]
        tf.sync()
        g_pert = tf._texture_system()[0]
        assert float(g_true.abs().max()) < 1e-6 * float(g_pert.abs().max())
        start = float(fit.data_loss())
        for _ in range(ORDER_RECOVERY_STEPS):
            tf.texture_step()
        end = float(fit.data_loss())
    assert end < ORDER_RECOVERY_SHARE * start, (start, end)


def test_order_texture_gradient():
    """With cubic468, TomoFit.texture_gradient equals central finite differences of the data loss plus the texture
    prior along a random direction."""
    tf, Tx_true = _order_fit()
    fit = tf.fit

    def objective(Tx):
        fit.tex_Q = tf.texture_rays(tf.V, Tx, fit.W)
        return float(fit.data_loss()) + tf.texture_prior(Tx)

    with torch.no_grad():
        Tx0 = 0.6 * Tx_true; tf.Tx = Tx0; tf.sync()
        grad = tf.texture_gradient()
        gen = torch.Generator().manual_seed(4)
        D = torch.randn(Tx0.shape, generator=gen, dtype=torch.float64) * tf.V[..., None]
        fd = (objective(Tx0 + CUBIC46_FD_STEP * D) - objective(Tx0 - CUBIC46_FD_STEP * D)) / (2 * CUBIC46_FD_STEP)
        ref = float((grad * D).sum())
    assert abs(fd - ref) < 1e-4 * abs(ref), (fd, ref)


@pytest.mark.parametrize('shape', ['cubic468', 'cubic46810'])
@pytest.mark.parametrize('case', ['views', 'field'])
def test_order_ray_spectrum_matches_dense(shape, case):
    """With cubic468 and cubic46810, the windowed per-ray spectra equal the dense sum over every fine bin, with the
    strain's spread, and so do their derivatives with respect to the global parameters, the strains (forward mode and
    spectra_de) and the lattice parameter (spectra_da). A texture strong enough to near CUBIC4_FLOOR sends the spectra
    to the dense sum, and floor_rays finds every ray that reaches it."""
    from mbirtorch.hsnt.strain.model import RayTexture, CUBIC4_FLOOR, TEXTURE_DEGREES, legendre_l, texture_blocks
    lam = np.linspace(1.2, 4.4, 600)
    nb = 2 if case == 'field' else 1
    M = _model(lam, shape, nb)
    gen = torch.Generator().manual_seed(5)
    g = torch.zeros(M.n_global, dtype=torch.float64)
    sl = M.slices[0]; ne = sl['h'][1] - sl['h'][0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3 + 0.1 * torch.rand(ne, generator=gen, dtype=torch.float64)
    g[sl['c'][0]] = 0.2
    g[sl['x'][0]:sl['x'][1]] = 0.04 * torch.randn(sl['x'][1] - sl['x'][0], generator=gen, dtype=torch.float64)
    M.view_dirs = _unit(torch.randn(8, 3, generator=gen, dtype=torch.float64)).numpy()
    P = 30
    eps = 2e-3 * torch.randn(P, 1, generator=gen, dtype=torch.float64)
    views = torch.arange(P) % 8
    if case == 'field':
        q = torch.rand(P, generator=gen, dtype=torch.float64)
        views = RayTexture(views, [torch.stack([q, 1 - q], 1)])
    sd = 3e-4 * torch.rand(P, 1, generator=gen, dtype=torch.float64)

    def run(dense, gg, ee):
        M.dense_spectra = dense
        return M.spectra(gg, ee, views, sd=sd)
    x = M.lamf / M.lam_ref
    assert M._ray_spectrum(g, 0, eps, views, sd, x, torch.zeros_like(x)) is not None    # the windowed path runs
    a, b = run(False, g, eps), run(True, g, eps)
    tol = 1e-10 * float(b.abs().max())
    assert torch.allclose(a, b, rtol=0, atol=tol)
    with torch.no_grad():                                 # the assembly without derivatives
        assert torch.allclose(run(False, g, eps), b, rtol=0, atol=tol)
    # The degree-8 part matters: without it the spectra differ.
    b8 = texture_blocks(shape)[2]
    g0 = g.clone(); g0[sl['x'][0] + b8[0] * nb:sl['x'][0] + b8[1] * nb] = 0.0
    assert not torch.allclose(run(True, g0, eps), b, rtol=0, atol=1e3 * tol)
    w = torch.randn_like(b)
    grads = []
    for dense in (False, True):
        gp = g.clone().requires_grad_(True)
        grads.append(torch.autograd.grad((run(dense, gp, eps) * w).sum(), gp)[0])
    assert torch.allclose(grads[0], grads[1], rtol=1e-8, atol=1e-10 * float(grads[1].abs().max()))
    tang = torch.randn_like(eps)
    jv = [torch.func.jvp(lambda ee: run(dense, g, ee), (eps,), (tang,))[1] for dense in (False, True)]
    assert torch.allclose(jv[0], jv[1], rtol=0, atol=1e-8 * float(jv[1].abs().max()))
    M.dense_spectra = False
    mu, de, _ = M.spectra_de(g, eps, 0, views, sd)
    assert torch.allclose(mu, b[:, 0], rtol=0, atol=tol)
    _, d_ref = torch.func.jvp(lambda ee: run(True, g, ee)[:, 0], (eps,), (torch.ones_like(eps),))
    assert torch.allclose(de, d_ref, rtol=0, atol=1e-8 * float(d_ref.abs().max()))
    tg = torch.zeros_like(g); tg[sl['a']] = 1.0
    _, d_ref = torch.func.jvp(lambda gg: run(True, gg, eps)[:, 0], (g,), (tg,))
    M.dense_spectra = False
    mu_da = M.spectra_da(g, eps, 0, views, sd)
    assert torch.allclose(mu_da[0], b[:, 0], rtol=0, atol=tol)
    assert torch.allclose(mu_da[1], d_ref, rtol=0, atol=1e-8 * float(d_ref.abs().max()))
    # A strong degree-8 texture: some rays reach the floor, floor_rays finds them, and the spectra take the dense sum.
    gs = g.clone(); gs[sl['x'][0] + b8[0] * nb:sl['x'][0] + b8[1] * nb] *= 60.0
    A = M._texture_term(gs, 0, views)
    st = (M.lamf[None, :] / (2 * 2.8665 / torch.sqrt(M.mats[0]['ns']))[:, None]).clamp(0, 1)
    fac = 1.0
    for i, l in enumerate(TEXTURE_DEGREES[shape]):
        fac = fac + M.mats[0]['k_deg'][i][None, :, None] * legendre_l(st, l)[None] * A[:, i, None, None]
    hit = (fac.amin(2) <= CUBIC4_FLOOR).any(1)
    assert bool(hit.any())
    assert bool((M.floor_rays(0, A) | ~hit).all())                       # Every ray at the floor is found.
    assert M._ray_spectrum(gs, 0, eps, views, sd, x, torch.zeros_like(x)) is None


def test_order_global_degree8():
    """With the degree-8 coefficients shared by every voxel (set_texture_global((8,)), cubic468), on noiseless data
    from a texture whose degree-8 part is the same everywhere: the shared block stays the same in every voxel through
    the texture steps, the steps remove almost all of the misfit from a perturbed start, the prior counts the shared
    ridge once, and the projected gradient matches finite differences along a direction in the allowed set. Without the
    call, every degree varies per voxel (the default)."""
    from mbirtorch.hsnt.strain.model import texture_blocks
    tf, Tx_true = _order_fit('cubic468')
    fit = tf.fit
    assert getattr(tf, 'tex_global', None) is None
    a8, b8 = texture_blocks('cubic468')[2]
    with torch.no_grad():
        Tx_true[..., a8:b8] = Tx_true[..., a8:b8].mean((0, 1, 2), keepdim=True)
        tf.Tx = Tx_true.clone(); tf.sync()
        fit.T = torch.cat([fit.mean(s)[0] for s in fit.chunks()]).clone()
        tf.set_texture_global((8,))
        assert bool(tf.tex_global[a8:b8].all()) and int(tf.tex_global.sum()) == b8 - a8
        n3 = float(Tx_true[..., 0, 0].numel())
        ridge = 0.5 * float((Tx_true[0, 0, 0, :, a8:b8] ** 2).sum()) / tf.tex_ridge6_sd ** 2
        base = tf.texture_prior(torch.where(tf.tex_global, torch.zeros_like(Tx_true), Tx_true))
        assert abs(tf.texture_prior(Tx_true) - base - ridge) < 1e-9 * max(ridge, 1e-30)
        gen = torch.Generator().manual_seed(7)
        tf.Tx = tf._texture_global_project(0.5 * Tx_true + 0.01 * torch.randn(Tx_true.shape, generator=gen,
                                                                               dtype=torch.float64) * tf.V[..., None])
        tf.sync()

        def objective(Tx):
            fit.tex_Q = tf.texture_rays(tf.V, Tx, fit.W)
            return float(fit.data_loss()) + tf.texture_prior(Tx)

        Tx0 = tf.Tx.clone()
        grad = tf._texture_global_project(tf.texture_gradient())
        D = tf._texture_global_project(torch.randn(Tx0.shape, generator=gen, dtype=torch.float64))
        fd = (objective(Tx0 + CUBIC46_FD_STEP * D) - objective(Tx0 - CUBIC46_FD_STEP * D)) / (2 * CUBIC46_FD_STEP)
        ref = float((grad * D).sum())
        assert abs(fd - ref) < 1e-4 * abs(ref), (fd, ref)
        fit.tex_Q = tf.texture_rays(tf.V, Tx0, fit.W)
        start = float(fit.data_loss())
        for _ in range(ORDER_RECOVERY_STEPS):
            tf.texture_step()
            blk = tf.Tx[..., a8:b8]
            assert float((blk - blk[:1, :1, :1]).abs().max()) < 1e-12
        end = float(fit.data_loss())
    assert end < ORDER_RECOVERY_SHARE * start, (start, end)


def test_order_texture_block_cubic468():
    """With shape_model 'cubic468' (39 coefficients per voxel), a texture block of 2 and the degree-8 coefficients
    shared (set_texture_global((8,))): the prior and its Hessian equal the one-per-voxel prior of the block-constant
    field (the shared ridge still counted once), texture_gradient matches finite differences along a direction in the
    allowed set, and texture steps lower the objective with the shared block the same in every texture cell."""
    from mbirtorch.hsnt.strain.model import texture_blocks
    tf, Tx_true = _order_fit('cubic468')
    fit = tf.fit
    block = 2
    n = tf.V.shape[0]
    tf.set_texture_voxels(*ORDER_WEAK_PRIOR, block=block)
    assert tf.Tx.shape[:3] == (n // block,) * 3 and tf.Tx.shape[-1] == Tx_true.shape[-1]
    tf.set_texture_global((8,))
    a8, b8 = texture_blocks('cubic468')[2]
    gen = torch.Generator().manual_seed(11)
    X = tf._texture_global_project(0.05 * torch.randn(tf.Tx.shape, generator=gen, dtype=torch.float64))
    with torch.no_grad():
        Xf = tf.texture_fine(X)
        prior_b, apply_b = tf.texture_prior(X), tf._texture_prior_apply(X)
        tf.tex_block = 1
        prior_1, apply_fine = tf.texture_prior(Xf), tf._texture_prior_apply(Xf)
        tf.tex_block = block
        apply_1 = tf._texture_coarse(apply_fine)
        assert abs(prior_b - prior_1) < 1e-12 * abs(prior_1), (prior_b, prior_1)
        assert torch.allclose(apply_b, apply_1, rtol=1e-12, atol=1e-12 * float(apply_1.abs().max()))
        tf.Tx = X; tf.sync()

        def objective(Tx):
            fit.tex_Q = tf.texture_rays(tf.V, Tx, fit.W)
            return float(fit.data_loss()) + tf.texture_prior(Tx)

        grad = tf._texture_global_project(tf.texture_gradient())
        D = tf._texture_global_project(torch.randn(X.shape, generator=gen, dtype=torch.float64))
        fd = (objective(X + CUBIC46_FD_STEP * D) - objective(X - CUBIC46_FD_STEP * D)) / (2 * CUBIC46_FD_STEP)
        ref = float((grad * D).sum())
        assert abs(fd - ref) < 1e-4 * abs(ref), (fd, ref)
        fit.tex_Q = tf.texture_rays(tf.V, X, fit.W)
        start = objective(X)
        for _ in range(ORDER_RECOVERY_STEPS):
            tf.texture_step()
            blk = tf.Tx[..., a8:b8]
            assert float((blk - blk[:1, :1, :1]).abs().max()) < 1e-12
        end = objective(tf.Tx)
    assert end < start, (start, end)
