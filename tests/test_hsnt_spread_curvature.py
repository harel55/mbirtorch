"""The volume step's curvature through the rays' strain spread (TomoFit.spread_curvature, _spread_blocks, _moment_fwd,
_moment_back), its line search with the spread refreshed at every trial (spread_trials), and its damping from the gain
ratio (damp_rule 'gain')."""
import math

import pytest
import torch

from mbirtorch.hsnt.strain.tomo import DAMP_ACCEPT, DAMP_MIN, DAMP_REJECT, DAMP_TRIES, GAIN_NEUTRAL, _gain_factor
from test_hsnt_spread_gradient import _fit

STEP = 1e-2                               # the finite difference's step, relative to the state
CURVATURE_TOL = 5e-3                      # the curvature against the gradients' difference, relative
CURVATURE_GAP = 5.0                       # the curvature without the spread's part misses by this factor more
ADJOINT_TOL = 1e-5                        # two inner products that an adjoint pair makes equal, relative to their size
EIGEN_TOL = 1e-4                          # a ray's smallest eigenvalue may be this far below zero, relative to its largest
STATE_TOL = 1e-6                          # a remembered data loss against a recomputed one, relative
STEPS = 6                                 # the volume steps of the tests that follow a short fit
MODEL_TOL = 1e-4                          # a number of the step's quadratic model against its recomputed value, relative
LOW_FILL = 0.9                            # the factor on the volume fractions in the test whose step is held at a bound
BOUND_ROOM = 1.02                         # that test's upper bound, relative to the largest volume fraction
PENALTY = 1e30                            # the loss added to every moved state, in the test that turns all tries down
MODEL_CURVATURE_FACTOR = 100.0            # the factor on the model's data curvature, in the test whose model predicts a rise


def _anisotropic(tf):
    """Gives the fit's material elastic anisotropy (Hybrid2.set_dec), and makes the ray maps and the spread again."""
    M = tf.fit.M
    ne = len(M.mats[0]['ns'])
    M.set_dec(0, torch.linspace(0.8, 1.3, ne), torch.linspace(-0.1, 0.06, ne))
    tf.sync(); tf.refresh_spread()


def _zero_residual(tf):
    """Sets the data to the model at the fit's current state. The Gauss-Newton curvature is then the loss's curvature."""
    fit = tf.fit
    tf.sync(); tf.refresh_spread()
    with torch.no_grad():
        fit.T = torch.cat([fit.mean(c)[0] for c in fit.chunks()])


def _gradient(tf):
    """The data loss's gradient (gV, gE) at the fit's current state, with the part through the spread."""
    fit, R = tf.fit, tf.R
    cache = fit._state(fit.g)
    Gs, ss = [], []
    with torch.no_grad():
        for sl in fit.chunks():
            Gs.append(fit.ray_system(sl, cache, spread=ss)[0])
        G = torch.cat(Gs)
        sV, sE = tf._spread_chain(torch.cat(ss), G)
        G = G.float()
        bW, bU = tf._back(G[:, :R], G[:, R:2 * R], G[:, 2 * R:] if tf.anisotropic else None)
    return bW + (tf.E * bU).sum(-1) + sV, tf.V[..., None] * bU + sE


def _blocks(tf, spread):
    """The rays' Fisher blocks at the fit's current state, with or without the spread's part, in double precision."""
    fit = tf.fit
    cache = fit._state(fit.g)
    out, parts = [], ([] if spread else None)
    with torch.no_grad():
        for sl in fit.chunks():
            F = fit.ray_system(sl, cache, spread_fisher=parts)[1]
            out.append(tf._spread_blocks(sl, F, *parts.pop()) if spread else F)
    return torch.cat(out)


def _directions(tf, kind):
    """A change (dV, dE) of the volumes: 'strain' scales the strain's variation, and 'random' changes every voxel that
    holds material."""
    V, E = tf.V, tf.E
    if kind == 'strain':
        return torch.zeros_like(V), E.clone()
    gen = torch.Generator().manual_seed(5)
    inside = (V > 0).to(V.dtype)
    return (V.abs().max() * torch.randn(V.shape, generator=gen).to(V.device) * inside,
            E.abs().max() * torch.randn(E.shape, generator=gen).to(E.device) * inside[..., None])


@pytest.mark.parametrize('anisotropic', [False, True])
@pytest.mark.parametrize('kind', ['strain', 'random'])
def test_curvature_with_spread_matches_the_gradient_difference(kind, anisotropic):
    """On data that the model fits exactly, the curvature with the spread's part matches the difference of the
    gradients at two nearby states. The curvature without that part misses by much more."""
    tf = _fit()
    if anisotropic:
        _anisotropic(tf)
    _zero_residual(tf)
    V0, E0 = tf.V.clone(), tf.E.clone()
    dV, dE = _directions(tf, kind)

    def gradient(h):
        tf.V, tf.E = V0 + h * dV, E0 + h * dE
        tf.sync(); tf.refresh_spread()
        return _gradient(tf)
    (pV, pE), (mV, mE) = gradient(STEP), gradient(-STEP)
    fV, fE = (pV - mV) / (2 * STEP), (pE - mE) / (2 * STEP)
    tf.V, tf.E = V0, E0; tf.sync(); tf.refresh_spread()
    error = {}
    for spread in (True, False):
        hV, hE = tf._data_curvature(_blocks(tf, spread).float(), V0, E0, dV.clone(), dE.clone())
        error[spread] = math.sqrt(float(((hV - fV) ** 2).sum() + ((hE - fE) ** 2).sum())
                                  / float((fV ** 2).sum() + (fE ** 2).sum()))
    assert error[True] < CURVATURE_TOL, error
    assert error[False] > CURVATURE_GAP * error[True], error


def test_moment_projections_are_adjoint():
    """_moment_back is the adjoint of _moment_fwd."""
    tf = _fit()
    gen = torch.Generator().manual_seed(7)
    dev = tf.V.device
    xV = torch.randn(tf.V.shape, generator=gen).to(dev); xE = torch.randn(tf.E.shape, generator=gen).to(dev)
    y = torch.randn(tf.fit.W.shape, generator=gen).to(dev)
    with torch.no_grad():
        z = tf._moment_fwd(tf.V, tf.E, xV, xE)
        gV, gE = tf._moment_back(tf.V, tf.E, y)
    lhs, rhs = float((z.double() * y).sum()), float((gV.double() * xV).sum() + (gE.double() * xE).sum())
    assert abs(lhs - rhs) < ADJOINT_TOL * float(z.norm() * y.norm()), (lhs, rhs)


@pytest.mark.parametrize('anisotropic', [False, True])
def test_spread_blocks_are_symmetric_and_positive_semidefinite(anisotropic):
    """Each ray's Fisher block with the spread's part is symmetric, and it has no negative eigenvalue beyond rounding.
    A ray without material gets no part through its spread."""
    tf = _fit()
    if anisotropic:
        _anisotropic(tf)
    Fx = _blocks(tf, True)
    nc = Fx.shape[1] - tf.R
    assert nc == (3 if anisotropic else 2) * tf.R
    top = Fx.abs().amax((1, 2))
    assert bool(((Fx - Fx.transpose(1, 2)).abs().amax((1, 2)) <= ADJOINT_TOL * top).all())
    ev = torch.linalg.eigvalsh(Fx)
    assert bool((ev[:, 0] >= -EIGEN_TOL * ev[:, -1]).all()), float(ev[:, 0].min())
    empty = tf.fit.W[:, 0] <= 0
    assert bool(empty.any()) and float(Fx[empty][:, nc:].abs().max()) == 0.0
    assert float(Fx[~empty][:, nc:, nc:].abs().max()) > 0.0


def test_curvature_operator_is_symmetric():
    """The curvature with the spread's part gives the same inner product either way round."""
    tf = _fit()
    Fx = _blocks(tf, True).float()
    V, E = tf.V, tf.E
    gen = torch.Generator().manual_seed(11)
    vecs = [(torch.randn(V.shape, generator=gen).to(V.device), 1e-3 * torch.randn(E.shape, generator=gen).to(E.device))
            for _ in range(2)]
    prods = [tf._data_curvature(Fx, V, E, a.clone(), b.clone()) for a, b in vecs]
    ab = float((vecs[0][0].double() * prods[1][0]).sum() + (vecs[0][1].double() * prods[1][1]).sum())
    ba = float((vecs[1][0].double() * prods[0][0]).sum() + (vecs[1][1].double() * prods[0][1]).sum())
    aa = float((vecs[0][0].double() * prods[0][0]).sum() + (vecs[0][1].double() * prods[0][1]).sum())
    bb = float((vecs[1][0].double() * prods[1][0]).sum() + (vecs[1][1].double() * prods[1][1]).sum())
    assert aa > 0 and bb > 0
    assert abs(ab - ba) < ADJOINT_TOL * math.sqrt(aa * bb), (ab, ba)


def test_new_options_are_off_by_default():
    """By default the volume step takes none of the new paths, and its damping follows the fixed rule."""
    tf = _fit()
    assert tf.spread_curvature is False and tf.spread_trials is None and tf.damp_rule == 'fixed'

    def unused(*args, **kwargs):
        raise AssertionError('the default volume step used a path of spread_curvature')
    tf._moment_fwd = tf._spread_blocks = unused
    shapes = []
    curvature = tf._data_curvature
    tf._data_curvature = lambda Ffull, *args: (shapes.append(Ffull.shape[1]), curvature(Ffull, *args))[1]
    damp = tf.damp
    tf.volume_step()
    assert set(shapes) == {2 * tf.R}
    assert tf.damp == max(damp / DAMP_ACCEPT, DAMP_MIN)
    assert 'spread_check' in tf.last_line and 'gain_ratio' not in tf.last_line


def test_spread_curvature_reaches_the_step():
    """With spread_curvature, the volume step's curvature uses the blocks with the spread's part, its trials refresh
    the spread, and the step lowers the loss."""
    tf = _fit()
    tf.spread_curvature = True
    shapes = []
    curvature = tf._data_curvature
    tf._data_curvature = lambda Ffull, *args: (shapes.append(Ffull.shape[1]), curvature(Ffull, *args))[1]
    l0 = tf.loss()
    tf.volume_step()
    assert set(shapes) == {3 * tf.R}
    assert 'spread_check' not in tf.last_line
    assert tf.loss() < l0


def _state_is_current(tf):
    """True when the fit's ray maps, its spread and its remembered data loss are those of its volumes."""
    fit = tf.fit
    W, eps, sd, kept = fit.W.clone(), fit.eps.clone(), fit.eps_sd.clone(), fit.recall_data_loss()
    tf.sync(); tf.refresh_spread()
    fresh = tf.data_loss(tf.V, tf.E)
    return (kept is not None and abs(kept - fresh) < STATE_TOL * abs(fresh) and torch.allclose(fit.W, W)
            and torch.allclose(fit.eps, eps) and torch.allclose(fit.eps_sd, sd))


def test_spread_trials_leave_the_fit_at_the_accepted_state():
    """With spread_trials, every accepted step leaves the fit's ray maps, its spread and its remembered data loss at
    the accepted volumes, whether or not the accepted trial was the last one tried."""
    tf = _fit()
    tf.spread_trials = True
    tf.log_tries = True
    last = set()
    for _ in range(STEPS):
        l0 = tf.loss()
        tf.volume_step()
        trials, accepted = tf.last_tries[-1]['trials'], tf.last_tries[-1]['accepted']
        last.add(trials[-1]['alpha'] == accepted['alpha'])
        assert 'spread_check' not in tf.last_line
        assert _state_is_current(tf)
        assert tf.loss() < l0
    assert last == {True, False}                 # both orders of the accepted trial occurred


def test_spread_trials_return_to_the_start_when_every_try_is_turned_down():
    """With spread_trials, a volume step whose tries all raise the loss leaves the volumes, the ray maps, the spread
    and the remembered data loss as they were, and it raises the damping at every try."""
    tf = _fit()
    tf.spread_trials = True
    V0, E0, damp = tf.V, tf.E, tf.damp
    sd0, d0 = tf.fit.eps_sd.clone(), tf.data_loss()
    prior = tf.prior
    tf.prior = lambda V, E, mask=None: prior(V, E, mask) + (0.0 if V is V0 else PENALTY)
    out = tf.volume_step()
    assert math.isnan(out[0]) and out[1] == 0.0
    assert tf.V is V0 and tf.E is E0
    assert torch.allclose(tf.fit.eps_sd, sd0)
    assert abs(tf.fit.recall_data_loss() - d0) < STATE_TOL * abs(d0)
    assert math.isclose(tf.damp, damp * DAMP_REJECT ** DAMP_TRIES)
    tf.prior = prior
    assert _state_is_current(tf)


def test_gain_factor():
    """The gain rule keeps the damping at GAIN_NEUTRAL and without a ratio, lowers it for a step that the model
    predicted well, and raises it for a step that the model predicted poorly, within its two bounds."""
    assert _gain_factor(None) == 1.0
    assert _gain_factor(GAIN_NEUTRAL) == 1.0
    assert _gain_factor(1.0) == 1.0 / DAMP_ACCEPT
    assert _gain_factor(2.0) == 1.0 / DAMP_ACCEPT
    assert _gain_factor(-math.inf) == DAMP_REJECT
    assert _gain_factor(math.nan) == 1.0
    assert 1.0 / DAMP_ACCEPT < _gain_factor(0.75) < 1.0 < _gain_factor(0.25) < DAMP_REJECT


def test_gain_rule_sets_the_damping_from_the_gain_ratio():
    """With damp_rule 'gain', each accepted step multiplies the damping by the gain rule's factor for the step's gain
    ratio. A full step that raises the loss raises the damping, even though a shorter move is accepted."""
    tf = _fit()
    tf.spread_trials = True
    tf.damp_rule = 'gain'
    tf.log_tries = True
    ratios = []
    for _ in range(STEPS):
        damp = tf.damp
        tf.volume_step()
        ratio = tf.last_line['gain_ratio']
        ratios.append(ratio)
        tried = damp * DAMP_REJECT ** (len(tf.last_tries) - 1)
        assert tf.last_tries[-1]['accepted'] is not None
        assert tf.last_tries[-1]['gain']['ratio'] == ratio
        assert math.isclose(tf.damp, max(tried * _gain_factor(ratio), DAMP_MIN))
        if ratio < 0:
            assert tf.damp > tried
    assert ratios[0] < 0 and ratios[-1] > GAIN_NEUTRAL


def test_a_full_step_with_a_non_finite_loss_counts_as_the_worst():
    """With spread_trials, a full step whose data loss is not finite is not the accepted move. The gain rule takes it
    as the lowest gain ratio, so the accepted shorter move raises the damping by DAMP_REJECT."""
    tf = _fit()
    tf.spread_trials = True
    tf.damp_rule = 'gain'
    V0, damp = tf.V, tf.damp
    data_loss = tf.fit.data_loss
    broken = []

    def first_moved_state_fails():
        if tf.V is not V0 and not broken:        # the line search's first trial is the full step
            broken.append(True)
            return math.nan
        return data_loss()
    tf.fit.data_loss = first_moved_state_fails
    l0 = tf.loss()
    tf.volume_step()
    tf.fit.data_loss = data_loss
    assert broken and tf.last_line['gain_ratio'] == -math.inf
    assert tf.last_line['alpha'] != 1.0
    assert math.isclose(tf.damp, damp * DAMP_REJECT)
    assert tf.loss() < l0 and _state_is_current(tf)


def test_gain_factor_for_a_model_that_predicts_no_fall():
    """The gain rule raises the damping by DAMP_REJECT when the step's model predicts no fall of the loss at the full
    step. With a predicted fall, or without a finite prediction, the factor is the gain ratio's."""
    assert _gain_factor(None, 0.0) == DAMP_REJECT
    assert _gain_factor(None, -1.0) == DAMP_REJECT
    assert _gain_factor(1.0, -1.0) == DAMP_REJECT
    assert _gain_factor(None, math.nan) == 1.0
    assert _gain_factor(None, 1.0) == 1.0
    assert _gain_factor(1.0, 1.0) == 1.0 / DAMP_ACCEPT


def test_gain_rule_raises_the_damping_when_the_model_predicts_a_rise():
    """With damp_rule 'gain', an accepted move multiplies the damping by DAMP_REJECT when the step's model predicts
    no fall of the loss at the full step. The step then has no gain ratio. The test takes a step that follows steps
    with high gain ratios, so the gain ratio alone would lower the damping."""
    tf = _fit()
    tf.spread_trials = True
    tf.damp_rule = 'gain'
    tf.log_tries = True
    for _ in range(STEPS):
        tf.volume_step()
    assert tf.last_line['gain_ratio'] > GAIN_NEUTRAL
    damp = tf.damp
    loss, curvature = tf.loss, tf._data_curvature
    state = dict(armed=False, scaled=0)

    # The step takes its starting loss after its solve and before its model. So the first curvature product after
    # that loss is the model's. The test multiplies that product, and the model's curvature then exceeds twice its
    # slope.
    def loss_then_arm(*args, **kwargs):
        state['armed'] = state['scaled'] == 0
        return loss(*args, **kwargs)

    def inflated(*args):
        out = curvature(*args)
        if state['armed']:
            state['armed'] = False
            state['scaled'] += 1
            out = tuple(MODEL_CURVATURE_FACTOR * o for o in out)
        return out
    l0 = loss()
    tf.loss, tf._data_curvature = loss_then_arm, inflated
    tf.volume_step()
    tf.loss, tf._data_curvature = loss, curvature
    assert state['scaled'] == 1 and len(tf.last_tries) == 1
    gain = tf.last_tries[0]['gain']
    assert gain['predicted'] <= 0 and gain['ratio'] is None and tf.last_line['gain_ratio'] is None
    assert tf.last_tries[0]['accepted'] is not None and tf.loss() < l0
    assert math.isclose(tf.damp, damp * DAMP_REJECT)
    assert _state_is_current(tf)


def test_gain_rule_needs_trials_with_the_spread_refreshed():
    """damp_rule 'gain' with edge_spread and trials that hold the spread is an error."""
    tf = _fit()
    tf.damp_rule = 'gain'
    with pytest.raises(ValueError, match='spread_trials'):
        tf.volume_step()


def test_gain_rule_needs_the_spread_in_the_gradient():
    """damp_rule 'gain' with edge_spread and a gradient without the spread's part is an error."""
    tf = _fit()
    tf.spread_trials = True
    tf.spread_gradient = False
    tf.damp_rule = 'gain'
    with pytest.raises(ValueError, match='spread_gradient'):
        tf.volume_step()


def test_gain_rule_refuses_hard_equilibrium():
    """damp_rule 'gain' with hard_equilibrium is an error."""
    tf = _fit()
    tf.spread_trials = True
    tf.damp_rule = 'gain'
    tf.hard_equilibrium = True
    tf.elastic = [(1.0, 0.3)]
    with pytest.raises(ValueError, match='hard_equilibrium'):
        tf.volume_step()


def test_unknown_damp_rule_is_an_error():
    """A damp_rule other than 'fixed' and 'gain' is an error."""
    tf = _fit()
    tf.damp_rule = 'other'
    with pytest.raises(ValueError, match='damp_rule'):
        tf.volume_step()


@pytest.mark.parametrize('clamp', [False, True])
def test_gain_record_holds_the_model_at_the_trial_move(clamp):
    """log_tries records the quadratic model at the move of the full step's trial. The predicted fall is the slope
    less half the curvature, and the gain ratio is the loss's fall at the full step over it. The slope is the Newton
    decrement's sum over the move, so it is the decrement when the trial clamps no voxel. With spread_curvature
    the record holds the spread's part of the curvature and the rays' own information on their spread."""
    tf = _fit()
    tf.spread_curvature = True
    tf.log_tries = True
    if clamp:                                    # the step raises the volume fractions, and the bound stops most of it
        tf.V = LOW_FILL * tf.V
        tf.sync(); tf.refresh_spread()
        tf.v_max = BOUND_ROOM * float(tf.V.max())
    else:
        tf.hold_volume = True                    # no step in the volume fractions, so no voxel passes a bound
    seen = {}
    parts = tf._try_parts

    def keep(V, xV, xE, dec_V, dec_E):
        seen.setdefault('first', (V.clone(), xV.clone(), dec_V.clone(), float(dec_E.double().sum())))
        return parts(V, xV, xE, dec_V, dec_E)
    tf._try_parts = keep
    tf.volume_step()
    rec = tf.last_tries[0]
    gain = rec['gain']
    assert (rec['clamped']['voxels'] > 0) == clamp
    assert math.isclose(gain['predicted'], gain['slope'] - 0.5 * gain['curvature'], rel_tol=MODEL_TOL)
    full = [t for t in rec['trials'] if t['alpha'] == 1.0 and t['beta'] == 0.0][0]
    assert math.isclose(gain['ratio'], (rec['loss'] - full['loss']) / gain['predicted'], rel_tol=MODEL_TOL)
    V, xV, dec_V, dec_E = seen['first']
    move = (V + xV).clamp(0, tf.v_max) - V
    share = torch.where(xV != 0, move / torch.where(xV != 0, xV, torch.ones_like(xV)), torch.zeros_like(xV))
    slope = float((dec_V.double() * share).sum()) + dec_E
    assert math.isclose(gain['slope'], slope, rel_tol=MODEL_TOL)
    assert math.isclose(gain['slope'], rec['decrement'], rel_tol=MODEL_TOL) != clamp
    assert 0 < gain['spread_curvature'] < gain['curvature']
    spread = rec['spread']
    assert spread['information'] > 0 and spread['newton_gain'] > 0 and 0 <= spread['beyond'] <= 1


def test_spread_record_with_the_rays_own_information():
    """_spread_state_record's information, newton_gain and beyond follow from each ray's pull on its spread and its
    own information on it."""
    tf = _fit()
    sd = tf.fit.eps_sd.double()
    gen = torch.Generator().manual_seed(3)
    gs = torch.randn(sd.shape, generator=gen, dtype=torch.float64).to(sd.device)
    # Each ray's Newton step is half its spread or twice its spread, in turn.
    rel = torch.where(torch.arange(sd.shape[0], device=sd.device)[:, None] % 2 == 0, 0.5, 2.0).to(sd.dtype)
    live = sd > 0
    own = torch.where(live, gs.abs() / (rel * sd).clamp_min(torch.finfo(sd.dtype).tiny), torch.zeros_like(sd))
    rec = tf._spread_state_record(gs, own)
    pull = (gs.abs() * sd)[live]
    assert math.isclose(rec['information'], float((pull / rel[live]).sum()), rel_tol=MODEL_TOL)
    assert math.isclose(rec['newton_gain'], float((pull * rel[live] / 2).sum()), rel_tol=MODEL_TOL)
    assert math.isclose(rec['beyond'], float(pull[rel[live] > 1].sum() / pull.sum()), rel_tol=MODEL_TOL)
    assert 'information' not in tf._spread_state_record(gs)


def test_volume_step_passes_the_spread_arguments_only_when_used():
    """Without the spread in the gradient, the volume step calls the fit's ray_system without the spread's arguments,
    so a stand-in for the fit needs none of them."""
    tf = _fit()
    tf.spread_gradient = False
    ray_system = tf.fit.ray_system
    calls = []

    def plain(sl, cache, deviance=None):
        calls.append(sl)
        return ray_system(sl, cache, deviance=deviance)
    tf.fit.ray_system = plain
    tf.volume_step()
    assert calls
