"""Transmission averaging (TomoFit.set_transmission_average, FitB.set_group, FineProjector sub_rays): each detector
pixel's model is the mean of its fine pixels' transmissions, not the transmission of their mean path."""
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.tomo import DetectorSubRays, FineProjector, MultiProjector, TomoFit

G = 4                     # rays per detector pixel (a fine grid of factor 2)
PIXELS = 24               # detector pixels in the FitB tests
BINS = 60                 # wavelength bins
DOSE = 50.0               # counts per bin at T = 1
FD_STEP = 1e-6            # relative step of the finite differences
FD_TOL = 1e-5             # relative tolerance of the gradients against the finite differences
PROJ_TOL = 1e-5          # the projector computes in single precision
N_DET = 6                 # the TomoFit test's detector side (fine grid 12)
MOUNTS = [('x', np.linspace(0, np.pi, 5, endpoint=False)), ('y', np.linspace(0, np.pi, 5, endpoint=False))]
ANGLES = np.linspace(0, np.pi, 6, endpoint=False)
# two series given as mounts (perm, signs, shift in voxels of the detector grid, rotation in degrees), for the mount and
# split tests
MOUNTED = [(((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), ANGLES),
           (((1, 2, 0), (1, 1, 1), (0.3, -0.2, 0.4), (0.8, -0.5, 0.3)), ANGLES)]
GEOM_TOL = 3e-2           # the mount and view-offset gradients against finite differences of the loss (single precision)
SPLIT_TOL = 1e-5          # split against unsplit sums (single-precision rays summed in another order)
WORLD = 2                 # processes in the split test
FISHER_PIXELS = 30        # the global step's Fisher subset in the split test, in detector pixels
REF_FACTOR = 8            # the sub-ray reference: the volume block-constant on a grid this many times finer
REF_MAX_ATTENUATION = 2.0  # ... with the attenuation scaled so that its longest path has this attenuation
CUBE_HALF = 2.5           # the reference test's cube: half its side, in voxels
EDGE_T_MARGIN = 1e-3      # the pixels compared: the reference transmission at least this far below 1
MEAN_PATH_GAIN = 0.5      # DetectorSubRays' transmission error: below this fraction of the mean path's ...
FINE_ERROR_RATIO = 1.5    # ... and below this multiple of a FineProjector's sub-rays' error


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


def _view_weights(views, seed=0):
    """Random strain weights (views, 6) for a projector with this many views."""
    return 2 * torch.rand(views, 6, generator=torch.Generator().manual_seed(seed)) - 1


def _tomo(proj, V, E=None, seed=0, weights=None):
    """A single-precision TomoFit on proj with flat data, for the volume fractions V (and strain E). weights holds the
    views' strain weights (views, 6), and by default they are random (_view_weights)."""
    M, g = _model(torch.float32)
    P = sum(proj.counts)
    fit = FitB(M, torch.ones(P, M.K), g, torch.ones(P, 1), torch.zeros(M.J, M.K), eps=torch.zeros(P, 1), chunk=64)
    n, C = V.shape[0], 6
    E = torch.zeros(n, n, n, 1, C) if E is None else E
    w = _view_weights(proj.V, seed) if weights is None else weights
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
    """Edge levels refuse transmission averaging, and a grid without a FineProjector cannot turn it on."""
    n = 2 * N_DET
    V = torch.zeros(n, n, n, 1); V[3:9, 3:9, 3:9] = 0.08
    tf = _tomo(FineProjector(N_DET, MOUNTS, 2, ror_mask=False, factor=2), V)
    tf.set_transmission_average()
    with pytest.raises(NotImplementedError):
        tf._no_transmission_average('edge_levels')
    with pytest.raises(NotImplementedError):
        tf.fit.pixel_step()
    plain = _tomo(MultiProjector(n, MOUNTS, 2, ror_mask=False), V)
    with pytest.raises(ValueError):
        plain.set_transmission_average()


def _grid_proj(grid, series):
    """The projector of a test grid: 'fine' (a FineProjector, volume side 2 N_DET) or 'detector' (a MultiProjector of
    side N_DET, averaged over 2 x 2 native pixels by set_transmission_average(factor=2))."""
    if grid == 'fine':
        return FineProjector(N_DET, series, 2, ror_mask=False, factor=2)
    return MultiProjector(N_DET, series, 2, ror_mask=False)


def _grid_volumes(grid, gen):
    """A cube-like volume with a hole for the test grid, and a strain field on it."""
    if grid == 'fine':
        n = 2 * N_DET
        V = torch.zeros(n, n, n, 1); V[3:9, 2:10, 3:8] = 0.08; V[5:7, 4:6, 4:6] = 0.0
    else:
        n = N_DET
        V = torch.zeros(n, n, n, 1); V[1:5, 1:5, 1:4] = 0.08; V[2, 2, 2] = 0.0
    E = 1e-4 * torch.randn(n, n, n, 1, 6, generator=gen) * V[..., None]
    return V, E


def _mounted_fit(series=MOUNTED, rows=None, seed=6, grid='fine', views=None):
    """A TomoFit with transmission averaging on the mounted series, with Poisson data from a nearby volume (the same
    data for any rows: rows picks this process's detector pixels of the full data). views lists this process's views
    of each series, and those views keep the strain weights that they have in the full fit. grid: 'fine' or
    'detector'."""
    gen = torch.Generator().manual_seed(seed)
    V, E = _grid_volumes(grid, gen)
    factor = None if grid == 'fine' else 2
    w_full = _view_weights(len(MOUNTED) * len(ANGLES))
    w = w_full if views is None else w_full.reshape(len(MOUNTED), len(ANGLES), -1)[:, views].reshape(-1, w_full.shape[1])
    full = _tomo(_grid_proj(grid, MOUNTED), V * 1.05, E, weights=w_full)
    full.set_transmission_average(factor)
    fit = full.fit; P = fit.P // G
    m = torch.cat([fit.mean(s_)[0] for s_ in fit.chunks()]).reshape(P, G, -1).mean(1)
    T = (torch.poisson(DOSE * m.double(), generator=gen) / DOSE).clamp_min(1.0 / DOSE).float()
    tf = _tomo(_grid_proj(grid, series), V, E, weights=w)
    if rows is None:
        tf.fit.T = T
    else:
        tf.fit.T = T[torch.as_tensor(rows)]
        tf.fit.ray_index = np.asarray(rows)
    tf.set_transmission_average(factor)
    return tf


def _geometry_gradient(tf, s_, put, h):
    """The loss's derivative for one geometry parameter of series s_ as the mount and per-view steps form it: the rays'
    exact gradient for (W, U) times the central difference of the series' projections. put(x) sets the parameter."""
    fit, R, C = tf.fit, tf.R, tf.C
    cache = fit._state(fit.g)
    Gr = torch.cat([fit.ray_system(sl, cache)[0] for sl in fit.chunks()])[:, :2 * R]
    n = tf.V.shape[0]
    vols = torch.cat([tf.V, (tf.V[..., None] * tf.E).reshape(n, n, n, R * C)], -1)
    b = np.cumsum([0] + tf.proj.counts); sl = slice(int(b[s_]), int(b[s_ + 1])); w = tf.w_ray[sl]
    put(h); a_ = tf.proj.project_series(s_, vols)
    put(-h); b_ = tf.proj.project_series(s_, vols)
    put(0.0)
    d = (a_ - b_) / (2 * h)
    J = torch.cat([d[:, :R], (d[:, R:].reshape(-1, R, C) * w[:, None, :]).sum(-1)], 1).double()
    return float((Gr[sl] * J).sum())


def _loss_at(tf, put, x):
    put(x); tf.sync()
    v = tf.fit.data_loss()
    put(0.0); tf.sync()
    return v


@pytest.mark.parametrize('grid', ['fine', 'detector'])
def test_mount_and_view_offset_gradients(grid):
    """With transmission averaging, the gradient the mount and per-view steps use (the rays' gradient times the
    projections' derivative) matches finite differences of the averaged loss for a mount shift, a rotation, the
    centre-of-rotation offset and one view's channel offset; and the loss after a mount change equals the sub-ray
    reference. On the fine grid and on the detector grid (DetectorSubRays)."""
    tf = _mounted_fit(grid=grid)
    proj = tf.proj
    (_, _, sh0, ro0), _ = proj.parts[1]
    off0 = proj.offsets[1]
    cases = [
        ('shift', lambda x: proj.set_mount(1, shift=[sh0[0] + x, sh0[1], sh0[2]]), 0.05),
        ('rotation', lambda x: proj.set_mount(1, rot=[ro0[0], ro0[1] + x, ro0[2]]), 0.2),
        ('offset', lambda x: proj.set_mount(1, offset=off0 + x), 0.05)]
    e0 = np.asarray(proj.view_extra[1], float).copy()

    def view(x):
        e = e0.copy(); e[2] += x
        proj.set_view_offsets(1, e)
    cases.append(('view offset', view, 0.05))
    for name, put, h in cases:
        g = _geometry_gradient(tf, 1, put, h)
        fd = (_loss_at(tf, put, h) - _loss_at(tf, put, -h)) / (2 * h)
        assert abs(g - fd) <= GEOM_TOL * max(abs(fd), 1e-3 * abs(tf.fit.data_loss())), (name, g, fd)
    put = cases[0][1]; put(0.1); tf.sync()
    fit, M = tf.fit, tf.fit.M
    P = fit.P // G
    ref = FitB(M, fit.T.repeat_interleave(G, 0), fit.g, fit.W, fit.f, eps=fit.eps, chunk=64)
    mr = torch.cat([ref.mean(s_)[0] for s_ in ref.chunks()]).reshape(P, G, -1).mean(1)
    from mbirtorch.hsnt.strain.model import deviance_terms
    want = float(deviance_terms(mr.double(), fit.T.double(), M.d.double(), None).sum())
    assert abs(fit.data_loss() - want) <= 1e-5 * abs(want)


@pytest.mark.parametrize('grid', ['fine', 'detector'])
def test_mount_and_view_steps_lower_the_loss(grid):
    """mount_step and view_offset_step run with transmission averaging and do not raise the loss."""
    tf = _mounted_fit(grid=grid)
    l0 = tf.loss()
    tf.mount_step()
    l1 = tf.loss()
    tf.view_offset_step()
    l2 = tf.loss()
    assert l1 <= l0 and l2 <= l1, (l0, l1, l2)


def _split_rows(rank, world):
    """This process's views (every world-th of each series) and their detector pixels in the full data's rows."""
    rpv = N_DET * N_DET
    views = np.arange(rank, len(ANGLES), world)
    rows = [s_ * len(ANGLES) * rpv + v * rpv + np.arange(rpv) for s_ in range(len(MOUNTED)) for v in views]
    return views, np.concatenate(rows)


def _split_numbers(tf):
    """The numbers the split test compares: the data loss, the global gradient and the global Fisher information from
    a subset of detector pixels."""
    fit, M = tf.fit, tf.fit.M
    idx = [M.slices[0]['a'], M.slices[0]['h'][0], M.kap_sl[0]]
    fit.fisher_rays = FISHER_PIXELS
    F = fit.subset_fisher(idx)
    return dict(loss=fit.data_loss(), grad=fit.global_grad(idx).numpy(), fisher=F.numpy(),
                pixels=fit.fisher_subset_info['pixels'])


def _split_worker(rank, world, init_file, out_file, grid):
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world)
    try:
        views, rows = _split_rows(rank, world)
        series = [(tr, ANGLES[views]) for tr, _ in MOUNTED]
        out = _split_numbers(_mounted_fit(series, rows, grid=grid, views=views))
        if rank == 0:
            np.savez(out_file, **out)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('grid', ['fine', 'detector'])
def test_split_matches_unsplit(grid):
    """With transmission averaging and the rays split over processes by views, the data loss, the global gradient and
    the Fisher information from the pixel subset equal the unsplit fit's, on the fine grid and on the detector grid."""
    one = _split_numbers(_mounted_fit(grid=grid))
    with tempfile.TemporaryDirectory() as d:
        init_file, out_file = os.path.join(d, 'init'), os.path.join(d, 'out.npz')
        mp.spawn(_split_worker, args=(WORLD, init_file, out_file, grid), nprocs=WORLD, join=True)
        two = dict(np.load(out_file))
    assert int(two['pixels']) == one['pixels']
    assert abs(float(two['loss']) - one['loss']) <= SPLIT_TOL * abs(one['loss'])
    np.testing.assert_allclose(two['grad'], one['grad'], rtol=SPLIT_TOL, atol=SPLIT_TOL * np.abs(one['grad']).max())
    np.testing.assert_allclose(two['fisher'], one['fisher'], rtol=SPLIT_TOL, atol=SPLIT_TOL * np.abs(one['fisher']).max())


def _up(x, f=2):
    """x (n, n, n, ...) made block-constant on a grid f times finer."""
    return x.repeat_interleave(f, 0).repeat_interleave(f, 1).repeat_interleave(f, 2)


def test_detector_sub_rays_projector():
    """DetectorSubRays: its back projection is the adjoint, project_series gives fwd's rows of that series, sub_rays=False
    gives each pixel's mean over its sub-rays, and the size of the projections follows the binning."""
    gen = torch.Generator().manual_seed(9)
    n, Q = N_DET, 3
    extra = [None, 0.1 * torch.randn(len(ANGLES), generator=gen).numpy()]
    det = DetectorSubRays(n, MOUNTED, Q, [0.0, 0.2], False, 2, extra)
    x = torch.rand(n, n, n, Q, generator=gen)
    a = det.fwd(x)
    assert a.shape == (len(MOUNTED) * len(ANGLES) * n * n * G, Q) and det.rays_per_view == n * n * G
    y = torch.rand(a.shape, generator=gen)
    lhs, rhs = float((a.double() * y.double()).sum()), float((x.double() * det.back(y).double()).sum())
    assert abs(lhs - rhs) <= PROJ_TOL * abs(lhs), (lhs, rhs)
    s1 = det.project_series(1, x)
    assert torch.allclose(s1, a[det.counts[0]:], rtol=PROJ_TOL, atol=PROJ_TOL * float(s1.abs().max()))
    mean = det.with_sub_rays(False).fwd(x)
    assert torch.allclose(mean, a.reshape(-1, G, Q).mean(1), rtol=PROJ_TOL, atol=PROJ_TOL * float(mean.abs().max()))


def test_detector_sub_rays_match_a_finer_reference():
    """On a cube, each detector pixel's mean sub-ray transmission from DetectorSubRays is close to that of a reference
    made from the volume block-constant on a grid REF_FACTOR times finer (each sub-pixel the mean of its finest rays), much
    closer than the transmission of the pixel's mean path, and about as close as a FineProjector's sub-rays."""
    n, f, k = N_DET + 2, 2, REF_FACTOR // 2
    series = [MOUNTED[0], (MOUNTED[1][0][:3] + ((0.0, 0.0, 0.0),), ANGLES)]        # the mounts without the rotation
    c = torch.arange(n, dtype=torch.float32) - (n - 1) / 2
    X, Y, Z = torch.meshgrid(c, c, c, indexing='ij')
    x = ((X.abs() <= CUBE_HALF) & (Y.abs() <= CUBE_HALF) & (Z.abs() <= CUBE_HALF)).float()[..., None]
    ref = FineProjector(n, series, 1, [0.0, 0.2], False, REF_FACTOR, sub_rays=True).fwd(_up(x, REF_FACTOR))
    ref = ref.reshape(-1, f, k, f, k).mean((2, 4)).reshape(-1, f * f)
    mu = REF_MAX_ATTENUATION / float(ref.max())
    T = lambda L: torch.exp(-mu * L).mean(1)
    Tr = T(ref)
    edge = Tr < 1 - EDGE_T_MARGIN
    err = lambda L: float((T(L) - Tr)[edge].pow(2).mean().sqrt())
    det = err(DetectorSubRays(n, series, 1, [0.0, 0.2], False, f).fwd(x).reshape(-1, f * f))
    fine = err(FineProjector(n, series, 1, [0.0, 0.2], False, f, sub_rays=True).fwd(_up(x)).reshape(-1, f * f))
    mean_path = err(MultiProjector(n, series, 1, [0.0, 0.2], False).fwd(x))
    assert det < MEAN_PATH_GAIN * mean_path, (det, mean_path)
    assert det < FINE_ERROR_RATIO * fine, (det, fine)


def test_detector_grid_average_matches_reference():
    """On the detector grid, set_transmission_average(factor=2) equals the sub-ray reference (each pixel's mean over its
    sub-rays' full model), differs from the mean path's loss at edge pixels, and a volume step lowers the objective."""
    gen = torch.Generator().manual_seed(10)
    V, E = _grid_volumes('detector', gen)
    det = _tomo(MultiProjector(N_DET, MOUNTED, 2, ror_mask=False), V, E)
    mean_path = _tomo(MultiProjector(N_DET, MOUNTED, 2, ror_mask=False), V, E)
    det.set_transmission_average(2)
    assert isinstance(det.proj, DetectorSubRays) and det.fit.group == G
    fit, M = det.fit, det.fit.M
    P = fit.P // G
    m = torch.cat([fit.mean(s_)[0] for s_ in fit.chunks()]).reshape(P, G, -1).mean(1)
    T = (torch.poisson(DOSE * m.double(), generator=gen) / DOSE).clamp_min(1.0 / DOSE).float()
    for t_ in (det, mean_path):
        t_.fit.T = T
    got = det.fit.data_loss()
    ref = FitB(M, T.repeat_interleave(G, 0), fit.g, fit.W, fit.f, eps=fit.eps, chunk=64)
    mr = torch.cat([ref.mean(s_)[0] for s_ in ref.chunks()]).reshape(P, G, -1).mean(1)
    from mbirtorch.hsnt.strain.model import deviance_terms
    want = float(deviance_terms(mr.double(), T.double(), M.d.double(), None).sum())
    assert abs(got - want) <= 1e-5 * abs(want), (got, want)
    Wg = fit.W.reshape(P, G, -1)
    assert float((Wg.amax(1) - Wg.amin(1)).max()) > 0                      # pixels whose sub-rays differ (edges)
    assert abs(mean_path.fit.data_loss() - got) > 1e-6 * abs(got)
    det.V = (det.V * 0.9).contiguous(); det.sync()
    before = det.loss()
    det.volume_step()
    assert det.loss() < before


def test_detector_grid_needs_a_factor():
    """On the detector grid, set_transmission_average needs the binning factor."""
    V, E = _grid_volumes('detector', torch.Generator().manual_seed(11))
    tf = _tomo(MultiProjector(N_DET, MOUNTED, 2, ror_mask=False), V, E)
    with pytest.raises(ValueError):
        tf.set_transmission_average()
