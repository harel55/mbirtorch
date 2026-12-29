"""Tests of the held-out continuation path of the strain smoothness prior (tomo.PriorPath) and of the methods it uses:
TomoFit.set_smooth_sd, TomoFit.heldout_deviance and FitB.set_ray_mask."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.tomo import MultiProjector, PriorPath, TomoFit

N = 12                           # the small phantom's voxels per axis
VIEWS = 12                       # views per rotation series
DOSE = 1000.0                    # counts per wavelength bin at full transmission
BINS = 80                        # wavelength bins
VOLUME = 0.5                     # the phantom's volume fraction inside its cube
BUMP_UE = 1000.0                 # the peak of the phantom's strain bump (micro-strain)
BUMP_WIDTH = 2.5                 # the bump's Gaussian standard deviation (voxels)


@pytest.fixture
def one_thread():
    """One intra-op thread for the test. Sums over several CPU threads can vary in the last bits from call to call, so
    a test that compares two computations bitwise needs this."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _mounts():
    """Three rotation series of VIEWS views each, about different axes."""
    ang = np.linspace(0, np.pi, VIEWS, endpoint=False)
    return [('x', ang), (((1, 2, 0), (1, 1, 1), (0.4, -2.3, 1.7), (-0.35, 1.93, -0.63)), ang),
            (((2, 0, 1), (-1, 1, -1), (3.0, -0.5, 0.25)), ang)]


def _fit_parts():
    """A projector and a FitB with flat data for the small phantom: one bcc material, one contamination component."""
    pr = MultiProjector(N, _mounts(), 2, channel_offsets=[0.0, 0.3, -0.2], ror_mask=False)
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1,
                device='cpu')
    g = torch.zeros(M.n_global, dtype=torch.float64)
    s = M.slices[0]
    g[s['a']] = 2.8665; g[s['h'][0]:s['h'][1]] = 0.3; g[s['c'][0]] = 0.2
    P = sum(pr.counts)
    fit = FitB(M, torch.ones(P, M.K), g, torch.ones(P, 1), torch.zeros(1, M.K), eps=torch.zeros(P, 1), chunk=512)
    return pr, fit


def _phantom():
    """The small phantom: a cube of material with a smooth strain bump (dilation), and Poisson data. Returns the
    volume fractions V, the true strain, the transmission and the held-out rays (the odd views of each series)."""
    pr, fit = _fit_parts()
    V = torch.zeros(N, N, N, 1); V[2:N - 2, 2:N - 2, 2:N - 2] = VOLUME
    x = torch.arange(N, dtype=torch.float32) - (N - 1) / 2
    X, Y, Z = torch.meshgrid(x, x, x, indexing='ij')
    bump = 1e-6 * BUMP_UE * torch.exp(-(X ** 2 + Y ** 2 + Z ** 2) / (2 * BUMP_WIDTH ** 2))
    E_true = bump[..., None, None] * (V[..., None] > 0)
    tf = TomoFit(fit, pr, V.clone(), E_true.clone(), smooth_order=2)
    tf.sync()
    with torch.no_grad():
        m = torch.cat([fit.mean(s)[0] for s in fit.chunks()])
    T = torch.poisson(DOSE * m.double(), generator=torch.Generator().manual_seed(1)).float() / DOSE
    view = torch.arange(T.shape[0]) // (N * N)
    held = (view % VIEWS) % 2 == 1
    return V, E_true, T, held


def _training_fit(V, T, held, smooth_sd):
    """A TomoFit of the phantom's data on the views that are not held out, from zero strain at the true volume
    fractions, which it holds."""
    pr, fit = _fit_parts()
    fit.T = T.clone()
    fit.set_ray_mask(~held)
    tf = TomoFit(fit, pr, V.clone(), torch.zeros(N, N, N, 1, 1), smooth_order=2, smooth_sd=smooth_sd)
    tf.hold_volume = True
    tf.sync()
    return tf


def test_set_smooth_sd_matches_construction():
    """set_smooth_sd gives the prior weight of a fit built with that SD, and setting the first SD back gives the
    first weight bitwise."""
    V, _, T, held = _phantom()
    a, b = _training_fit(V, T, held, 3e-4), _training_fit(V, T, held, 1.2e-3)
    w0 = a.smooth_E
    a.set_smooth_sd(1.2e-3)
    assert a.smooth_E == b.smooth_E and a.smooth_sd == b.smooth_sd
    a.set_smooth_sd(3e-4)
    assert a.smooth_E == w0
    assert a._strain_prior_value(b.E) == _training_fit(V, T, held, 3e-4)._strain_prior_value(b.E)


def test_heldout_deviance_matches_end_of_fit_value(one_thread):
    """heldout_deviance equals the end-of-fit value of the driver's --holdout-views (the fit's ray weights set to the
    held-out rays for one data_loss), bitwise, and leaves the fit's ray weights as they were."""
    V, _, T, held = _phantom()
    tf = _training_fit(V, T, held, 3e-4)
    for _ in range(2):
        tf.volume_step()
    w_before = tf.fit.ray_weight
    value = tf.heldout_deviance(held)
    assert tf.fit.ray_weight is w_before
    w0 = tf.fit.ray_weight                                   # the driver's prior_select
    tf.fit.ray_weight = held.to(w0.dtype)
    try:
        with torch.no_grad():
            ref = float(tf.data_loss(tf.V, tf.E))
    finally:
        tf.fit.ray_weight = w0
    assert value == ref
    # it is the deviance of a fit whose likelihood holds the held-out rays only
    other = _training_fit(V, T, ~held, 3e-4)
    other.V, other.E = tf.V.clone(), tf.E.clone()
    assert abs(other.data_loss(other.V, other.E) - value) <= 1e-9 * value


def _cubic_fit(T, mask, storage):
    """A small FitB with eight views and the cubic4 model (as tests/test_hsnt_strain.py's), the transmission T, one
    noisy open beam shared by every view, the ray mask mask and the transmission storage storage."""
    lam = np.linspace(2.0, 4.4, 300)
    M = Hybrid2(lam, np.full_like(lam, 50.0), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=5, n_contam=1,
                device='cpu', dtype=torch.float64, shape_model='cubic4')
    gen = torch.Generator().manual_seed(0)
    g = torch.zeros(M.n_global, dtype=torch.float64)
    s = M.slices[0]
    g[s['a']] = 2.8665; g[s['h'][0]:s['h'][1]] = 0.3; g[s['c'][0]] = 0.2
    d = torch.randn(8, 3, generator=gen, dtype=torch.float64); M.view_dirs = (d / d.norm(dim=1, keepdim=True)).numpy()
    P = T.shape[0]
    W = 0.5 + torch.rand(P, 1, generator=gen, dtype=torch.float64)
    eps = 1e-3 * torch.randn(P, 1, generator=gen, dtype=torch.float64)
    fit = FitB(M, T.clone(), g, W, torch.zeros(1, M.K, dtype=torch.float64), eps=eps, chunk=16, ray_mask=mask,
               t_storage=storage, **({'t_prefetch': False} if storage == 'host' else {}))
    fit.ray_view = torch.arange(P) % 8
    return fit


@pytest.mark.parametrize('storage', ['device', 'host'])
def test_set_ray_mask_with_shared_open_beam(storage):
    """A fit whose ray mask is cleared by set_ray_mask equals a fit built with every ray: the open beam's sums, the
    data loss and the count of data points, with the default and the host storage of the transmission."""
    P, K = 40, 300
    gen = torch.Generator().manual_seed(7)
    pix = torch.arange(P) // 8
    s_ = 0.9 + 0.2 * torch.rand(P, generator=gen, dtype=torch.float64)
    O = torch.poisson(50.0 * torch.ones(5, K, dtype=torch.float64), generator=gen).clamp_min(1.0)
    T = (0.5 + 0.5 * torch.rand(P, K, generator=gen, dtype=torch.float64))
    mask = torch.arange(P) % 2 == 0
    a = _cubic_fit(T, mask, storage)
    a.set_shared_open_beam(O, pix, s_)
    a.set_ray_mask(None)
    b = _cubic_fit(T, None, storage)
    b.set_shared_open_beam(O, pix, s_)
    assert a.n_points == b.n_points and a.ray_weight is None
    assert torch.allclose(a.shared_open_beam['S_sum'], b.shared_open_beam['S_sum'], rtol=1e-12)
    assert torch.allclose(a.shared_open_beam['b'], b.shared_open_beam['b'], rtol=1e-12)
    assert abs(a.data_loss() - b.data_loss()) <= 1e-10 * abs(b.data_loss())


def test_prior_path_rules():
    """The sequential rule's stage, stop and return rules on given deviances: stages grow by growth, the path stops after
    patience stages without a new low, the chosen SD is the lowest stage's, and restore puts back that stage's state.
    limit stops the path at the largest SD, and stage_tol lengthens a stage until the strain change is small."""
    path = PriorPath(1e-4, factor=2.0, stage_iters=4, growth=1.5, patience=2, rule='sequential')
    x = torch.zeros(3)
    devs, it, ends = [10.0, 8.0, 7.0, 7.5, 7.2], 0, []
    for d in devs:
        while not path.stage_over(it):
            it += 1
        x.fill_(d)
        sd = path.end_stage(it, d, [x])
        ends.append(it)
        if sd is None:
            break
    assert ends == [4, 10, 19, 33, 54]                       # stage lengths 4, 6, 9, 14, 21
    assert path.done and path.chosen_sd == pytest.approx(4e-4) and path.best == 2
    rec = path.restore([x])
    assert rec['stage'] == 2 and float(x[0]) == 7.0
    capped = PriorPath(1e-4, stage_iters=1, limit=2e-4, rule='sequential')
    assert capped.end_stage(1, 5.0, [x]) == pytest.approx(2e-4) and capped.end_stage(2, 4.0, [x]) is None
    slow = PriorPath(1e-4, stage_iters=2, stage_tol=1.0)
    assert not slow.stage_over(2, 3.0) and slow.stage_over(3, 0.5)
    assert slow.stage_over(6, 3.0)                            # PATH_STAGE_MAX_FACTOR x 2 iterations at the latest
    burn = PriorPath(1e-4, stage_iters=3, first_iters=8)
    assert not burn.stage_over(7) and burn.stage_over(8)
    burn.end_stage(8, 5.0, [x])
    assert not burn.stage_over(10) and burn.stage_over(11)


PATH_START_SD = 1e-5             # the phantom path's first smoothness SD (strong prior: almost no strain)
PATH_STAGE = 5                   # the phantom path's iterations per stage
SWEEP_ITERS = 30                 # the iterations of each separate fit of the comparison sweep
# The chosen SD's true strain error may exceed a neighbouring SD's by this fraction. Held-out deviance cannot see the
# strain's null space (12-07 audit), so it finds the truth-best SD only this closely (0.4% with exact beam directions).
TRUTH_BEST_TOL = 0.01


def _strain_error_ue(tf, E_true, V):
    """The RMS strain error inside the material (micro-strain)."""
    inside = V[..., 0] > 0
    return 1e6 * float((tf.E[..., 0, 0] - E_true[..., 0, 0])[inside].pow(2).mean().sqrt())


def test_prior_path_picks_truth_best_sd():
    """On the small phantom, the path's chosen SD has the lowest true strain error, within TRUTH_BEST_TOL, among
    separate fits at it and at the SDs one factor below and above it, the path's chosen state is that of its chosen stage, and the path takes
    fewer iterations than those three fits."""
    V, E_true, T, held = _phantom()
    tf = _training_fit(V, T, held, PATH_START_SD)
    path = PriorPath(PATH_START_SD, stage_iters=PATH_STAGE)
    it = 0
    while not path.done:
        it += 1
        tf.volume_step()
        if path.stage_over(it):
            sd = path.end_stage(it, tf.heldout_deviance(held), [tf.V, tf.E], error=_strain_error_ue(tf, E_true, V))
            if path.restored:
                tf.sync()
            if sd is not None:
                tf.set_smooth_sd(sd)
    rec = path.restore([tf.V, tf.E])
    tf.set_smooth_sd(path.chosen_sd); tf.sync()
    assert path.chosen_sd > PATH_START_SD * path.factor
    assert _strain_error_ue(tf, E_true, V) == pytest.approx(rec['error'], rel=1e-6)
    errors = {}
    for k in (-1, 0, 1):
        sd = path.chosen_sd * path.factor ** k
        one = _training_fit(V, T, held, sd)
        for _ in range(SWEEP_ITERS):
            one.volume_step()
        errors[k] = _strain_error_ue(one, E_true, V)
    assert errors[0] < (1 + TRUTH_BEST_TOL) * min(errors[-1], errors[1]), errors
    assert it < 3 * SWEEP_ITERS


def test_prior_path_paired_rule():
    """The paired rule: after the first stage, each pair runs the current SD and then, from the same state, the weaker
    SD. A weaker SD with the lower held-out deviance is accepted and starts the next pair, the first weaker SD that
    is not accepted ends the path, and the chosen state is the current SD's branch of that last pair."""
    path = PriorPath(1e-4, factor=2.0, stage_iters=3, first_iters=5)
    x = torch.zeros(2)
    # (iteration, deviance, the next SD, whether the state was put back) for: first, same, weaker (accepted), same, weaker
    for it, d, sd_next, restored in ((5, 10.0, 1e-4, False), (8, 9.0, 2e-4, True), (11, 8.5, 2e-4, False),
                                     (14, 8.4, 4e-4, True), (17, 8.6, None, False)):
        assert not path.stage_over(it - 1) and path.stage_over(it)
        x.fill_(it)
        sd = path.end_stage(it, d, [x])
        assert (sd == pytest.approx(sd_next) if sd_next else sd is None) and path.restored == restored, (it, sd)
        if restored:                                 # back at the pair's start: the state after iteration 5, then 11
            assert float(x[0]) == (5.0 if it == 8 else 11.0)
    assert [s['branch'] for s in path.stages] == ['first', 'same', 'next', 'same', 'next']
    assert path.chosen_sd == pytest.approx(2e-4) and path.best == 3
    rec = path.restore([x])
    assert rec['it'] == 14 and float(x[0]) == 14.0
    capped = PriorPath(1e-4, stage_iters=1, limit=2e-4)
    assert capped.end_stage(1, 5.0, [x]) == pytest.approx(1e-4)          # first, then same at 1e-4
    assert capped.end_stage(2, 5.0, [x]) == pytest.approx(2e-4)          # weaker at 2e-4
    assert capped.end_stage(3, 4.0, [x]) is None and capped.chosen_sd == pytest.approx(2e-4)


def test_hold_open_beam():
    """With hold_open_beam, a global step leaves the shared open beam's estimate as it was. Without it, the estimate
    follows the fit."""
    P, K = 40, 300
    gen = torch.Generator().manual_seed(7)
    pix = torch.arange(P) // 8
    s_ = 0.9 + 0.2 * torch.rand(P, generator=gen, dtype=torch.float64)
    O = torch.poisson(50.0 * torch.ones(5, K, dtype=torch.float64), generator=gen).clamp_min(1.0)
    T = 0.5 + 0.5 * torch.rand(P, K, generator=gen, dtype=torch.float64)
    for hold in (True, False):
        fit = _cubic_fit(T, None, 'device')
        fit.set_shared_open_beam(O, pix, s_)
        fit.hold_open_beam = hold
        b0 = fit.shared_open_beam['b'].clone()
        fit.global_step()
        fit.refresh_open_beam()
        same = torch.equal(fit.shared_open_beam['b'], b0)
        assert same == hold, hold


def _density_fit(V, T):
    """A TomoFit of the phantom's data with the volume-fraction smoothness prior (density_smooth=True)."""
    pr, fit = _fit_parts()
    fit.T = T.clone()
    tf = TomoFit(fit, pr, V.clone(), torch.zeros(N, N, N, 1, 1), smooth_order=2, density_smooth=True, voxel_scale=0.5)
    tf.sync()
    return tf


def test_set_density_rel_matches_construction(monkeypatch):
    """set_density_rel gives the volume-fraction prior of a fit built with that relative SD (DENSITY_SMOOTH_REL),
    bitwise, with the grid scaling of voxel_scale; setting the default back gives the default prior."""
    import mbirtorch.hsnt.strain.tomo as tomo
    V, _, T, _ = _phantom()
    V = V * (1 + 0.1 * torch.rand(V.shape, generator=torch.Generator().manual_seed(3)))
    a = _density_fit(V, T)
    w0, s0 = a.smooth_V.clone(), a.sigma_V.clone()
    monkeypatch.setattr(tomo, 'DENSITY_SMOOTH_REL', 0.05)
    b = _density_fit(V, T)
    a.set_density_rel(0.05)
    assert torch.equal(a.smooth_V, b.smooth_V) and torch.equal(a.sigma_V, b.sigma_V) and a.density_rel == 0.05
    assert a._dens_prior_value(V) == b._dens_prior_value(V)
    monkeypatch.undo()
    a.set_density_rel(tomo.DENSITY_SMOOTH_REL)
    assert torch.equal(a.smooth_V, w0) and torch.equal(a.sigma_V, s0)


def test_prior_path_toward_stronger():
    """With factor < 1 the path strengthens the prior step by step, and limit is then the smallest SD tried."""
    x = torch.zeros(1)
    path = PriorPath(0.2, factor=0.5, stage_iters=1, limit=0.05)
    assert path.end_stage(1, 5.0, [x]) == pytest.approx(0.2)            # first, then the current SD's branch
    assert path.end_stage(2, 5.0, [x]) == pytest.approx(0.1)            # the next (stronger) SD
    assert path.end_stage(3, 4.0, [x]) == pytest.approx(0.1)            # accepted; the next pair
    assert path.end_stage(4, 4.0, [x]) == pytest.approx(0.05)
    assert path.end_stage(5, 3.0, [x]) is None and path.chosen_sd == pytest.approx(0.05)   # 0.025 is past the limit


def test_volume_step_with_the_relative_density_prior():
    """With density_relative, volume steps from a start 20 % too thin lower the fit's objective every time, and the
    objective is the data loss plus the prior on the scaled fractions."""
    from mbirtorch.hsnt.strain import tomo
    V, _, T, _ = _phantom()
    tf = _density_fit(0.8 * V, T)
    tf.density_relative = True
    losses = [tf.loss()]
    for _ in range(3):
        tf.volume_step()
        losses.append(tf.loss())
    assert all(b < a for a, b in zip(losses, losses[1:]))
    assert isinstance(tf._wts, tomo.RelativeDensityWeights)
    own = V[..., 0] > 0
    assert abs(float(tf.V[..., 0][own].mean() / V[..., 0][own].mean()) - 1) < 0.05
