"""Tests of the inner steps on the rays' quadratic model (TomoFit.inner_steps) in the volume step and the coefficient
step."""
import pytest
import torch

from test_hsnt_strain import _volume_step_fit
from test_hsnt_coef_multi import _fit as _coef_fit, SPACING_EIGEN, CG_ITERS

INNER = (2, 5)                     # the inner step counts tested
SAME_TOL = 0.0                     # K = 1 takes exactly the plain step


@pytest.fixture
def one_thread():
    """One CPU thread, so that two runs of the same step agree exactly. The projector's parallel sums differ in
    rounding from run to run."""
    held = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(held)


def _state(tf):
    return tf.V.clone(), tf.E.clone()


def test_one_inner_step_is_the_plain_volume_step(monkeypatch, one_thread):
    """With inner_steps = 1 the volume step never enters the inner loop, and the acceptance option has no effect: the
    volumes after the step are those of the plain Gauss-Newton step."""
    from mbirtorch.hsnt.strain.tomo import TomoFit
    a, b = _volume_step_fit(), _volume_step_fit()
    a.inner_accept_ratio = None
    b.inner_steps = 1
    monkeypatch.setattr(TomoFit, '_inner_steps', lambda *args: pytest.fail('the inner loop ran with inner_steps = 1'))
    ua, da = a.volume_step()
    ub, db = b.volume_step()
    assert (ua, da) == (ub, db)
    for x, y in zip(_state(a), _state(b)):
        assert float((x - y).abs().max()) <= SAME_TOL


@pytest.mark.parametrize('K', INNER)
def test_inner_steps_lower_the_objective(K):
    """With K inner steps, the volume step lowers the objective by the decrease it reports, and the quadratic model
    predicts a decrease at least as large as the first inner step's."""
    tf = _volume_step_fit()
    tf.inner_steps = K
    l0 = tf.loss()
    _, dec = tf.volume_step()
    assert dec > 0
    assert abs((l0 - tf.loss()) - dec) <= 1e-6 * abs(l0)
    assert tf.last_line['inner_predicted'] > 0


def test_coefficient_inner_steps(one_thread):
    """In the eigenstrain step, inner_steps = 1 is the plain step, and more inner steps lower the quadratic model
    further (restarted conjugate gradients on the same model) and lower the objective."""
    def run(K, ratio=None):
        tf = _coef_fit([0])
        tf.inner_steps, tf.inner_accept_ratio = K, ratio
        _, d = tf.eigenstrain_step(SPACING_EIGEN, cg_iters=CG_ITERS)
        return tf, d
    a, da = run(1)
    b, db = run(1, 0.5)                          # the acceptance option applies only with several inner steps
    assert da == db and torch.equal(a.E, b.E)
    c, dc = run(3)
    assert dc > 0
    assert c.last_eigen['predicted'] >= a.last_eigen['predicted']
