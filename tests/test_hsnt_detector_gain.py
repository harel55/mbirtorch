"""The detector gain (FitB.set_detector_gain, FitB.detector_gain_step, TomoFit.detector_gain_step): a pattern fixed on
the detector times a level per view, plus a level per view and detector tile, fitted with the volume from the
transmission alone. The phantoms are given as transmissions only, with no open beam."""
import warnings

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.model import FallbackWarning, FitB, Hybrid2, deviance_terms
from mbirtorch.hsnt.strain.tomo import MultiProjector, TomoFit

N = 10                                   # the volume's and the detector's side
VIEWS = 8                                # views per series
ANGLES = np.linspace(0, np.pi, VIEWS, endpoint=False)
MOUNTS = [('x', ANGLES), ('y', ANGLES)]
BINS = 60                                # wavelength bins
DOSE = 1000.0                            # counts per bin at T = 1
BLOCK = (slice(2, 8), slice(3, 7), slice(2, 8))   # the sample: a block of full volume fraction
DRIFT = 0.04                             # the drift's largest log gain inside the rectangle
RECT = (slice(2, 7), slice(3, 9))        # the drifting rectangle on the detector (sharp edges)
TILE_LEVEL_SD = 0.01                     # the per-view, per-tile levels' standard deviation (log gain)
START_SCALE = 0.8                        # the joint fits start from the true volume times this
START_GAIN_ITER = 4                      # ... and fit the gain from this iteration on
ITERS = 16                               # ... for this many iterations
FEW_COUNTS = 0.02                        # the pattern-prior test: its counts as a share of DOSE
FEW_VIEWS = 4                            # ... and the views, nearest the drift's zero, that hold its pixels with few data
GAIN_TOL = 1e-5                          # the noiseless log gain recovered at the true volume
SAME_TOL = 1e-4                          # the no-drift control: the volume with the gain against the volume without


def _model():
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1,
                device='cpu', dtype=torch.float32)
    g = torch.zeros(M.n_global, dtype=torch.float64)
    sl = M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    g[M.kap_sl[0]:M.kap_sl[1]] = 0.1
    return M, g


def _truth():
    V = torch.zeros(N, N, N, 1)
    V[BLOCK] = 1.0
    return V


def _tomo(T, V, **kw):
    """A TomoFit on the CPU with the transmission T (None: flat) that starts at the volume V. kw goes to FitB."""
    M, g = _model()
    pr = MultiProjector(N, MOUNTS, 2, ror_mask=False)
    P = sum(pr.counts)
    T = torch.ones(P, M.K) if T is None else T.float()
    fit = FitB(M, T, g, torch.ones(P, 1), torch.zeros(M.J, M.K), eps=torch.zeros(P, 1), chunk=400, **kw)
    w = 2 * torch.rand(pr.V, 6, generator=torch.Generator().manual_seed(0)) - 1
    return TomoFit(fit, pr, V.clone(), torch.zeros(N, N, N, 1, 6), weights=w)


def _layout(P):
    """Each row's view and detector pixel, each pixel's tile (2 x 2 tiles) and the number of views."""
    rows = np.arange(P)
    per = N * N
    rr, cc = np.divmod(np.arange(per), N)
    tile = (rr >= N // 2) * 2 + (cc >= N // 2)
    return rows // per, rows % per, tile, P // per


def _model_transmission():
    tf = _tomo(None, _truth())
    tf.sync()
    return torch.cat([tf.fit.mean(sl)[0] for sl in tf.fit.chunks()]).double()


def _drift(P, tiles=True, seed=3, step=1):
    """The true log gain per row: a sharp rectangle whose level rises linearly over the views, plus random levels per
    view and tile. The rectangle's level has mean 0 over every step-th view (the views in the likelihood), as the
    gauge has it."""
    view, pixel, tile, nv = _layout(P)
    rect = np.zeros((N, N)); rect[RECT] = 1
    alpha = DRIFT * np.linspace(-1, 1, nv)
    alpha -= alpha[::step].mean()
    ell = alpha[view] * rect.ravel()[pixel]
    if tiles:
        lev = TILE_LEVEL_SD * np.random.default_rng(seed).standard_normal((nv, 4))
        ell = ell + lev[view, tile[pixel]]
    return torch.as_tensor(ell)


def _with_gain(tf, extra=None, prior=True):
    view, pixel, tile, nv = _layout(tf.fit.P)
    tf.fit.set_detector_gain(view, pixel, nv, N * N, tile=tile, extra_rows=extra, pattern_prior=prior)
    return tf


def _joint(T, gain):
    tf = _tomo(T, _truth() * START_SCALE)
    if gain:
        _with_gain(tf)
    for it in range(ITERS):
        tf.volume_step()
        if gain and it >= START_GAIN_ITER:
            tf.detector_gain_step()
    return tf


def test_recovers_a_sharp_drift_at_the_true_volume():
    """At the true volume, the gain step without the pattern's prior recovers a sharp rectangular drift and the per-tile
    levels from noiseless transmissions, and the fit's loss is then the Poisson deviance of the data against the model times the gain."""
    m = _model_transmission()
    ell = _drift(m.shape[0])
    T = m * torch.exp(ell)[:, None]
    tf = _with_gain(_tomo(T, _truth()), prior=False)
    before = tf.data_loss()
    for _ in range(2):
        tf.detector_gain_step()
    got = tf.fit.detector_gain['gain']
    assert float((got.log() - ell).abs().max()) < GAIN_TOL
    want = float(deviance_terms(m * got[:, None], T.float(), tf.fit.M.d).sum())
    assert tf.data_loss() == pytest.approx(want, rel=1e-3, abs=1e-6) and tf.data_loss() < 1e-6 * before
    dg = tf.fit.detector_gain
    view, pixel, tile, nv = _layout(m.shape[0])
    for t in range(4):                                   # the gauge: the pattern's mean is 0 on each tile
        assert abs(float(dg['s'][torch.as_tensor(tile == t)].mean())) < 1e-12
    assert abs(float(dg['a'].mean())) < 1e-12 and float((dg['a'] ** 2).mean()) == pytest.approx(1.0)


def test_joint_fit_with_a_drift():
    """With a drift, the volume fitted jointly with the gain is much closer to the truth than the volume fitted
    without it."""
    m = _model_transmission()
    T = m * torch.exp(_drift(m.shape[0]))[:, None]
    plain, joint = _joint(T, False), _joint(T, True)
    err = lambda tf: float((tf.V - _truth()).norm() / _truth().norm())
    assert err(joint) < 0.2 * err(plain)
    assert joint.data_loss() < 0.01 * plain.data_loss()


def test_no_drift_changes_nothing():
    """Without a drift, the gain step leaves the gain at 1 and the loss as it was at the true volume, the joint fit
    gives the same volume as the fit without the gain, and with Poisson noise the deviance falls by no more than its
    number of parameters allows (twice the drop is a chi-square)."""
    m = _model_transmission()
    tf = _with_gain(_tomo(m, _truth()))
    before = tf.data_loss()
    tf.detector_gain_step()
    assert float(tf.fit.detector_gain['gain'].log().abs().max()) < 1e-6
    assert tf.data_loss() <= before + 1e-6
    plain, joint = _joint(m, False), _joint(m, True)
    assert float((joint.V - plain.V).norm() / plain.V.norm()) < SAME_TOL
    gen = torch.Generator().manual_seed(7)
    d = float(tf.fit.M.d[0])
    noisy = torch.poisson(m * d, generator=gen) / d
    tf = _with_gain(_tomo(noisy, _truth()))
    before = tf.data_loss()
    drop = sum(tf.detector_gain_step()['loss_drop'] for _ in range(3))
    view, pixel, tile, nv = _layout(m.shape[0])
    dof = nv * 5 + N * N                                 # levels per view and tile, pattern levels, pattern values
    assert drop == pytest.approx(before - tf.data_loss(), rel=1e-4)    # a single-precision model
    assert 0 <= 2 * drop <= dof + 5 * np.sqrt(2 * dof)      # twice the loss's drop: a chi-square


def test_heldout_views_get_their_own_levels():
    """Rows outside the likelihood (held-out views) given as extra rows get their own view levels, and they do not
    move the pattern or the other views' levels."""
    m = _model_transmission()
    ell = _drift(m.shape[0], step=2)
    T = m * torch.exp(ell)[:, None]
    view, pixel, tile, nv = _layout(m.shape[0])
    held = torch.as_tensor(view % 2 == 1)
    fits = []
    for extra in (None, held):
        tf = _tomo(T, _truth())
        tf.fit.ray_weight = (~held).float()
        _with_gain(tf, extra, prior=False)
        for _ in range(2):
            tf.detector_gain_step()
        fits.append(tf.fit.detector_gain)
    assert torch.equal(fits[0]['s'], fits[1]['s']) and torch.equal(fits[0]['a'][0::2], fits[1]['a'][0::2])
    assert float((fits[1]['gain'].log() - ell).abs().max()) < GAIN_TOL
    assert float(fits[0]['gain'][held].sub(1).abs().max()) == 0.0


def test_unidentifiable_cases_warn():
    """With fewer than DETECTOR_GAIN_MIN_VIEWS views in the likelihood the gain stays at 1, and a pixel seen in too
    few views keeps a pattern value of 0; each with a FallbackWarning."""
    from mbirtorch.hsnt.strain.model import DETECTOR_GAIN_MIN_VIEWS
    m = _model_transmission()
    T = m * torch.exp(_drift(m.shape[0]))[:, None]
    view, pixel, tile, nv = _layout(m.shape[0])
    tf = _with_gain(_tomo(T, _truth()))
    tf.fit.ray_weight = torch.as_tensor(view < DETECTOR_GAIN_MIN_VIEWS - 1).float()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        tf.detector_gain_step()
    assert any(issubclass(x.category, FallbackWarning) for x in w)
    assert float(tf.fit.detector_gain['gain'].sub(1).abs().max()) == 0.0
    tf = _with_gain(_tomo(T, _truth()))
    tf.fit.ray_weight = torch.as_tensor(~((pixel == 0) & (view >= DETECTOR_GAIN_MIN_VIEWS - 1))).float()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        tf.detector_gain_step()
    assert any(issubclass(x.category, FallbackWarning) for x in w)
    assert float(tf.fit.detector_gain['s'][0]) == 0.0


def test_host_storage_matches_default():
    """With the transmission in host storage (t_storage 'host'), the gain step and the loss are those of the default
    storage."""
    m = _model_transmission()
    T = m * torch.exp(_drift(m.shape[0]))[:, None]
    a = _with_gain(_tomo(T, _truth()))
    b = _with_gain(_tomo(T, _truth(), t_storage='host', t_prefetch=False))
    for tf in (a, b):
        tf.detector_gain_step()
    assert torch.equal(a.fit.detector_gain['gain'], b.fit.detector_gain['gain'])
    assert a.data_loss() == b.data_loss()


def test_grouped_rays_match_one_ray_per_pixel():
    """With transmission averaging (FitB.set_group) and alike rays in each pixel, the gain step and the loss are those of
    one ray per pixel."""
    G = 4
    m = _model_transmission()
    T = m * torch.exp(_drift(m.shape[0]))[:, None]
    one = _with_gain(_tomo(T, _truth()))
    one.sync()
    M, g = _model()
    P = T.shape[0]
    grp = FitB(M, T.float(), g, one.fit.W[:, :1].clone(), torch.zeros(M.J, M.K), eps=one.fit.eps.clone(), chunk=400)
    grp.set_group(G)
    grp.W, grp.eps = one.fit.W.repeat_interleave(G, 0), one.fit.eps.repeat_interleave(G, 0)
    view, pixel, tile, nv = _layout(P)
    grp.set_detector_gain(view, pixel, nv, N * N, tile=tile)
    a, b = one.fit.detector_gain_step(), grp.detector_gain_step()
    assert torch.allclose(one.fit.detector_gain['gain'], grp.detector_gain['gain'], rtol=1e-6, atol=1e-8)
    assert grp.data_loss() == pytest.approx(one.fit.data_loss(), rel=1e-6)


def test_levels_with_mean_zero_in_each_series():
    """With series given, the pattern levels have mean 0 within each rotation series, and a drift whose levels already
    have mean 0 in each series is recovered at the true volume as without the option."""
    m = _model_transmission()
    view, pixel, tile, nv = _layout(m.shape[0])
    series = np.arange(nv) // VIEWS
    rect = np.zeros((N, N)); rect[RECT] = 1
    alpha = DRIFT * np.tile(np.linspace(-1, 1, VIEWS), nv // VIEWS)     # mean 0 in each series
    ell = torch.as_tensor(alpha[view] * rect.ravel()[pixel])
    T = m * torch.exp(ell)[:, None]
    tf = _tomo(T, _truth())
    tf.fit.set_detector_gain(view, pixel, nv, N * N, tile=tile, series=series, pattern_prior=False)
    for _ in range(2):
        tf.detector_gain_step()
    dg = tf.fit.detector_gain
    assert float((dg['gain'].log() - ell).abs().max()) < GAIN_TOL
    for k in range(nv // VIEWS):
        assert abs(float(dg['a'][torch.as_tensor(series == k)].mean())) < 1e-12
    with pytest.raises(ValueError):
        tf.fit.set_detector_gain(view, pixel, nv, N * N, tile=tile, series=series[:-1])


def test_the_prior_bounds_pixels_with_few_data():
    """A row of the detector is in the likelihood only in the views where the drift passes through zero. These views say
    almost nothing about its pattern values. Without the prior the values follow the noise, and the gain of these pixels
    in the other views is far off. With the prior the gain stays within the size of the drift. The other pixels' gains
    are at least as close to the truth as without the prior."""
    m = _model_transmission()
    ell = _drift(m.shape[0], tiles=False)
    view, pixel, tile, nv = _layout(m.shape[0])
    few = pixel // N == N - 1
    near_zero = np.argsort(np.abs(DRIFT * np.linspace(-1, 1, nv)))[:FEW_VIEWS]
    weight = torch.as_tensor(FEW_COUNTS * (~few | np.isin(view, near_zero)))
    counts = FEW_COUNTS * DOSE
    noisy = torch.poisson(m * torch.exp(ell)[:, None] * counts, generator=torch.Generator().manual_seed(5)) / counts
    error = {}
    for prior in (False, True):
        tf = _tomo(noisy, _truth())
        tf.fit.ray_weight = weight.float()
        _with_gain(tf, prior=prior)
        drops = [tf.detector_gain_step() for _ in range(3)]
        dg = tf.fit.detector_gain
        off = dg['a'][dg['view']] * dg['s'][dg['pixel']] - ell
        error[prior] = [float((off[torch.as_tensor(rows)] ** 2).mean().sqrt()) for rows in (few, ~few)]
        assert (drops[-1]['pattern_width'] > 0) == prior and (drops[-1]['pattern_prior'] > 0) == prior
    assert error[True][0] < DRIFT and error[False][0] > 2 * error[True][0]
    assert error[True][1] <= error[False][1]


def test_recovers_the_levels_behind_the_sample():
    """At the true volume, the gain step recovers a brightness behind the sample that drifts against the air beside it. The levels' mean over the
    views stays 0, so a brightness that is the same in every view is left to the volume."""
    m = _model_transmission()
    ell = _drift(m.shape[0])
    view, pixel, tile, nv = _layout(m.shape[0])
    behind = (m.mean(1) < 0.98 * m.mean(1).max()).double()
    level = DRIFT * np.cos(np.arange(nv))
    level = torch.as_tensor(level - level.mean())[torch.as_tensor(view)]
    fits = []
    for same in (0.0, 0.05):
        T = m * torch.exp(ell + (level + same) * behind)[:, None]
        tf = _tomo(T, _truth())
        tf.fit.set_detector_gain(view, pixel, nv, N * N, tile=tile, pattern_prior=False, behind=behind)
        for _ in range(4):
            tf.detector_gain_step()
        fits.append(tf.fit.detector_gain)
    assert float((fits[0]['gain'].log() - ell - level * behind).abs().max()) < GAIN_TOL
    for dg in fits:
        assert float(dg['b'].mean(0).abs().max()) < 1e-10
        assert abs(float(dg['a'].mean())) < 1e-10
    with pytest.raises(ValueError, match='behind'):
        tf.fit.set_detector_gain(view, pixel, nv, N * N, behind=behind[1:])
