"""Transmission averaging (TomoFit.set_transmission_average, FitB.set_group, FineProjector sub_rays): each detector
pixel's model is the mean of its fine pixels' transmissions, not the transmission of their mean path."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.tomo import FineProjector, MultiProjector, TomoFit

G = 4                     # rays per detector pixel (a fine grid of factor 2)
PIXELS = 24               # detector pixels in the FitB tests
BINS = 60                 # wavelength bins
DOSE = 50.0               # counts per bin at T = 1
FD_STEP = 1e-6            # relative step of the finite differences
FD_TOL = 1e-5             # relative tolerance of the gradients against the finite differences
PROJ_TOL = 1e-5          # the projector computes in single precision
N_DET = 6                 # the TomoFit test's detector side (fine grid 12)
MOUNTS = [('x', np.linspace(0, np.pi, 5, endpoint=False)), ('y', np.linspace(0, np.pi, 5, endpoint=False))]


def _model(dtype=torch.float64):
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1,
                device='cpu', dtype=dtype)
    g = torch.zeros(M.n_global, dtype=torch.float64)
    sl = M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    g[M.kap_sl[0]:M.kap_sl[1]] = 0.1
    return M, g


def _fit(M, g, T, W, eps, f):
    fit = FitB(M, T, g, W, f, eps=eps, chunk=8 * G)
    fit.lean_syncs = False
    return fit


def _maps(gen, rows):
    W = 0.5 + torch.rand(rows, 1, generator=gen, dtype=torch.float64)
    eps = 1e-3 * torch.randn(rows, 1, generator=gen, dtype=torch.float64)
    return W, eps


def _data(gen, M):
    T = 0.3 + 0.4 * torch.rand(PIXELS, M.K, generator=gen, dtype=torch.float64)
    f = torch.zeros(M.J, M.K, dtype=torch.float64); f[0, 20:30] = 0.02
    return T, f


def _grouped(M, g, T, W, eps, f):
    fit = _fit(M, g, T, W[::G], eps[::G], f)
    fit.set_group(G)
    fit.W, fit.eps = W.clone(), eps.clone()
    return fit


def test_fine_projector_sub_rays():
    """With sub_rays, each detector pixel's fine rays average to the default projection, and back is fwd's adjoint."""
    gen = torch.Generator().manual_seed(1)
    p = FineProjector(N_DET, MOUNTS, 2, ror_mask=False, factor=2)
    q = p.with_sub_rays(True)
    x = torch.rand(2 * N_DET, 2 * N_DET, 2 * N_DET, 2, generator=gen, dtype=torch.float64)
    a, b = p.fwd(x), q.fwd(x)
    assert b.shape[0] == G * a.shape[0] and q.rays_per_view == G * p.rays_per_view
    assert torch.allclose(b.reshape(-1, G, 2).mean(1), a, rtol=PROJ_TOL, atol=PROJ_TOL)
    y = torch.rand(b.shape, generator=gen, dtype=torch.float64)
    lhs, rhs = float((b * y).sum()), float((x * q.back(y)).sum())
    assert abs(lhs - rhs) <= PROJ_TOL * abs(lhs), (lhs, rhs)


def test_uniform_pixels_match_mean_path():
    """Pixels whose rays are alike give the mean-path model: the same loss, and per pixel the same gradient and Fisher
    information (summed over its rays)."""
    gen = torch.Generator().manual_seed(2)
    M, g = _model()
    T, f = _data(gen, M)
    W, eps = _maps(gen, PIXELS)
    one = _fit(M, g, T, W, eps, f)
    grp = _grouped(M, g, T, W.repeat_interleave(G, 0), eps.repeat_interleave(G, 0), f)
    assert abs(grp.data_loss() - one.data_loss()) <= 1e-10 * abs(one.data_loss())
    c1, cg = one._state(g), grp._state(g)
    g1, F1 = one.ray_system(slice(0, PIXELS), c1)
    gg, Fg = grp.ray_system(slice(0, G * PIXELS), cg)
    assert torch.allclose(gg.reshape(PIXELS, G, -1).sum(1), g1, rtol=1e-10, atol=1e-12)
    assert torch.allclose(Fg.reshape(PIXELS, G, *Fg.shape[1:]).sum(1), F1, rtol=1e-10, atol=1e-12)


def test_edge_pixels_match_sub_ray_reference():
    """Pixels whose rays differ: the loss is the deviance of each pixel's mean transmission over its rays, each ray's
    transmission from the full spectral model (a fit with one ray per row, evaluated on the rays)."""
    gen = torch.Generator().manual_seed(3)
    M, g = _model()
    T, f = _data(gen, M)
    W, eps = _maps(gen, G * PIXELS)
    grp = _grouped(M, g, T, W, eps, f)
    ref = _fit(M, g, T.repeat_interleave(G, 0), W, eps, f)
    m = torch.cat([ref.mean(s)[0] for s in ref.chunks()]).reshape(PIXELS, G, -1).mean(1)
    from mbirtorch.hsnt.strain.model import deviance_terms
    want = float(deviance_terms(m, T, M.d, None).sum())
    got = grp.data_loss()
    assert abs(got - want) <= 1e-10 * abs(want), (got, want)
    # the mean path's model differs at such pixels
    mean_path = _fit(M, g, T, W.reshape(PIXELS, G, 1).mean(1), eps.reshape(PIXELS, G, 1).mean(1), f).data_loss()
    assert abs(mean_path - want) > 1e-6 * abs(want)


def test_gradients_by_finite_differences():
    """ray_system's gradient for each ray's maps and global_grad's for the global parameters match central finite
    differences of the grouped loss."""
    gen = torch.Generator().manual_seed(4)
    M, g = _model()
    T, f = _data(gen, M)
    W, eps = _maps(gen, G * PIXELS)
    grp = _grouped(M, g, T, W, eps, f)
    grad, _ = grp.ray_system(slice(0, G * PIXELS), grp._state(g))       # (rays, 2): d/dW and d/dU, U = W eps
    for ray in (0, 5, 17, 42):
        h = FD_STEP * float(W[ray, 0])
        losses = []
        for s in (1, -1):
            Wt = W.clone(); Wt[ray, 0] += s * h
            et = eps.clone(); et[ray, 0] = W[ray, 0] * eps[ray, 0] / Wt[ray, 0]      # U held
            losses.append(_grouped(M, g, T, Wt, et, f).data_loss())
        fd = (losses[0] - losses[1]) / (2 * h)
        assert abs(float(grad[ray, 0]) - fd) <= FD_TOL * max(abs(fd), 1.0), (ray, float(grad[ray, 0]), fd)
    idx = [M.slices[0]['a'], M.slices[0]['h'][0], M.kap_sl[0]]
    gg = grp.global_grad(idx)
    for k, i in enumerate(idx):
        h = FD_STEP * max(abs(float(g[i])), 1.0)
        losses = []
        for s in (1, -1):
            gt = g.clone(); gt[i] += s * h
            losses.append(_grouped(M, gt, T, W, eps, f).data_loss() + float(grp.spline_penalty(gt)))
        fd = (losses[0] - losses[1]) / (2 * h)
        assert abs(float(gg[k]) - fd) <= FD_TOL * max(abs(fd), 1.0), (i, float(gg[k]), fd)


def _tomo(proj, V, E=None, seed=0):
    """A single-precision TomoFit on proj with flat data, for the volume fractions V (and strain E), with random view
    weights."""
    M, g = _model(torch.float32)
    P = sum(proj.counts)
    fit = FitB(M, torch.ones(P, M.K), g, torch.ones(P, 1), torch.zeros(M.J, M.K), eps=torch.zeros(P, 1), chunk=64)
    n, C = V.shape[0], 6
    E = torch.zeros(n, n, n, 1, C) if E is None else E
    w = 2 * torch.rand(proj.V, C, generator=torch.Generator().manual_seed(seed)) - 1
    return TomoFit(fit, proj, V, E, weights=w, elastic=[(211e9, 0.29)])


def test_tomofit_set_transmission_average():
    """On a fine grid, set_transmission_average gives the fit G rays per detector pixel, its loss equals the
    sub-ray reference, and a volume step lowers the objective."""
    gen = torch.Generator().manual_seed(5)
    proj = FineProjector(N_DET, MOUNTS, 2, ror_mask=False, factor=2)
    P = sum(proj.counts)
    n = 2 * N_DET
    V = torch.zeros(n, n, n, 1); V[3:9, 2:10, 3:8] = 0.08
    E = 1e-4 * torch.randn(n, n, n, 1, 6, generator=gen) * V[..., None]
    tf = _tomo(proj, V, E)
    fit, M = tf.fit, tf.fit.M
    tf.set_transmission_average()
    assert fit.group == G and fit.W.shape[0] == G * P and tf.w_ray.shape[0] == G * P
    # data: the rays' model averaged per pixel, with Poisson noise
    m = torch.cat([fit.mean(s)[0] for s in fit.chunks()]).reshape(P, G, -1).mean(1)
    fit.T = (torch.poisson(DOSE * m.double(), generator=gen) / DOSE).clamp_min(1.0 / DOSE).float()
    ref = FitB(M, fit.T.repeat_interleave(G, 0), fit.g, fit.W, fit.f, eps=fit.eps, chunk=64)
    mr = torch.cat([ref.mean(s)[0] for s in ref.chunks()]).reshape(P, G, -1).mean(1)
    from mbirtorch.hsnt.strain.model import deviance_terms
    want = float(deviance_terms(mr.double(), fit.T.double(), M.d.double(), None).sum())
    got = fit.data_loss()
    assert abs(got - want) <= 1e-5 * abs(want), (got, want)
    tf.V = (tf.V * 0.9).contiguous(); tf.sync()
    before = tf.loss()
    tf.volume_step()
    after = tf.loss()
    assert after < before, (before, after)


def test_unsupported_steps_refuse():
    """Steps that do not support transmission averaging refuse it with an error instead of mixing pixels and rays, and
    a grid without a FineProjector cannot turn it on."""
    n = 2 * N_DET
    V = torch.zeros(n, n, n, 1); V[3:9, 3:9, 3:9] = 0.08
    tf = _tomo(FineProjector(N_DET, MOUNTS, 2, ror_mask=False, factor=2), V)
    tf.set_transmission_average()
    with pytest.raises(NotImplementedError):
        tf.mount_step()
    with pytest.raises(NotImplementedError):
        tf.fit.pixel_step()
    plain = _tomo(MultiProjector(n, MOUNTS, 2, ror_mask=False), V)
    with pytest.raises(ValueError):
        plain.set_transmission_average()
