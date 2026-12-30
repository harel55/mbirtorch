"""Tests of the strain step in equilibrium (mbirtorch.hsnt.strain.balanced_strain) on a small simulated ball. They need a CUDA device."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain import balanced_strain
from mbirtorch.hsnt.strain.balanced_strain import BalancedStrain, drop_specks, parabola_minimum
from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced
from mbirtorch.hsnt.strain.tomo import DetectorSubRays, TomoFit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

DEV = torch.device('cuda')
N, BINS, DOSE = 16, 80, 1e6
ANGLES = np.linspace(0, np.pi, 12, endpoint=False)
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25), (1.0, -0.7, 0.5)), ((1, 2, 0), (1, 1, 1), (0.0, 0.4, -0.3), (1.5, -1.0, 0.5)),
          ((2, 0, 1), (1, 1, 1), (0.2, 0.1, 0.0), (-1.0, 0.5, 0.8))]
STRAIN = 1e-3                                            # the size of the true strain
WEAK = 1.0                                               # a scale of the smoothness prior that leaves the strain free


def ball(radius):
    p = (torch.arange(8 * N, dtype=torch.float32, device=DEV) + 0.5) / 8 - N / 2
    inside = (p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2 < radius ** 2).float()
    return inside.reshape(N, 8, N, 8, N, 8).mean((1, 3, 5))


def fit_of(V):
    """Returns a TomoFit of the ball V without data and without strain."""
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1, device=DEV, dtype=torch.float32)
    g, sl = torch.zeros(M.n_global, dtype=torch.float64, device=DEV), M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 1, [0.4, -0.3, 0.1], False, 2, sub_rays=False)
    P = sum(base.counts)
    fit = FitB(M, torch.ones(P, M.K, device=DEV), g, torch.ones(P, 1, device=DEV), torch.zeros(M.J, M.K, device=DEV), eps=torch.zeros(P, 1, device=DEV), chunk=4096)
    tf = TomoFit(fit, base, V[..., None].clone(), torch.zeros(N, N, N, 1, 6, device=DEV), weights=torch.as_tensor(base.strain_weights(), device=DEV), elastic=[(211e9, 0.29)])
    tf.set_transmission_average(2)
    tf.proj = FastTraced(tf.proj, cut=V)
    tf.edge_spread = tf.edge_skew = True
    tf.sync()
    return tf


def scene(smooth_sd=WEAK, **options):
    """Returns a BalancedStrain whose fit holds noise-free data of a smooth strain in equilibrium, and that strain (6, n, n, n). The fit's own strain
    is zero."""
    tf = fit_of(ball(0.34 * N))
    strain = BalancedStrain(tf, smooth_sd, **options)
    strain.start()
    x = (torch.arange(N, dtype=torch.float64, device=DEV) - (N - 1) / 2) / N
    y, x, z = torch.meshgrid(x, x, x, indexing='ij')
    rough = torch.stack([4 * x * y, 6 * z * z - 3 * x, 3 * y + 2 * x * z, 5 * x * x - y, 4 * y * z + x, 3 * z - 5 * x * y])
    true, _ = strain.balance.project(STRAIN * rough * strain.held, 1e-10, 2000)
    strain._set(true)
    tf.refresh_spread()
    fit = tf.fit
    cache = fit._state(fit.g)
    with torch.no_grad():
        fit.T = torch.cat([fit.group_mean(fit.mean(s, fit.g, None, fit.f, None, cache)[0]) for s in fit.chunks()])
    strain._set(torch.zeros_like(true))
    tf.refresh_spread()
    return strain, true


def off(strain, true):
    """The error of the fit's strain over the size of the true one."""
    return float((strain._parts(strain.tf.E) - true).norm() / true.norm())


def leftover(strain):
    """The strain's distance from the equilibrium over its size."""
    x = strain._parts(strain.tf.E)
    return float((strain.balance.project(x, 1e-10, 2000)[0] - x).norm() / x.norm())


def test_the_steps_find_the_true_strain_and_stay_in_equilibrium():
    strain, true = scene(smooth_sd=3e-4)               # the prior of a real fit. It fills in what the few rays near the surface leave open
    first = float(strain.tf.data_loss())
    errors = [1.0]
    for _ in range(4):
        strain.step()
        assert strain.last['decrease'] > 0
        errors.append(off(strain, true))
    assert float(strain.tf.data_loss()) < 2e-3 * first
    assert all(b < a for a, b in zip(errors, errors[1:])) and errors[-1] < 0.3
    assert leftover(strain) < 1e-5


def test_a_step_does_what_its_model_promises():
    strain, true = scene()
    strain._set(0.95 * true)                             # close enough for the model to hold
    strain.step()
    assert abs(strain.last['decrease'] / strain.last['promised'] - 1) < 0.1
    assert strain.last['length'] == pytest.approx(1.0, abs=0.05)


def test_the_prior_costs_nothing_for_a_linear_strain_and_its_gradient_is_right():
    strain, true = scene(smooth_sd=3e-4)
    x = torch.arange(N, dtype=torch.float64, device=DEV)
    assert strain.prior(STRAIN * (x[:, None, None] + 2 * x[None, :, None] - x[None, None, :]).expand(6, N, N, N)) < 1e-6
    step = 1e-6 * torch.randn(6, N, N, N, dtype=torch.float64, device=DEV, generator=torch.Generator(DEV).manual_seed(0))
    y = true + 1e2 * step                                # differences of every size around the prior's scale
    slope = float((strain._prior_gradient(y) * step).sum())
    assert (strain.prior(y + 0.5 * step) - strain.prior(y - 0.5 * step)) == pytest.approx(slope, rel=1e-3)


def test_the_prior_smooths():
    rough = []
    for sd in (WEAK, 1e-6):
        strain, true = scene(smooth_sd=sd)
        strain.step()
        rough.append(sum(float(strain._differences(strain._parts(strain.tf.E), k).pow(2).sum()) for k in range(3)))
    assert rough[1] < 0.5 * rough[0]


@pytest.mark.parametrize('microstrain', [0.0, 5e-4])
def test_the_amplitude_comes_back(microstrain):
    strain, true = scene(microstrain=microstrain, full_every=3)
    short = []
    for share in (0.9, 0.98, 0.99, 1.01, 0.98):
        strain._set(share * true)
        assert strain.refit_amplitude() == pytest.approx(1 / share, rel=2e-3)
        short.append(strain.last_amplitude['short'])
        assert off(strain, true) < 3e-3
    assert not short[0] and any(short)


def test_the_strain_follows_the_body():
    strain, true = scene()
    strain._set(true)
    before = strain.count
    strain.tf.V = ball(0.30 * N)[..., None]
    strain.refresh_body()
    assert strain.count < before
    assert not strain._parts(strain.tf.E)[~strain.held].any()
    assert leftover(strain) < 1e-5
    assert off(strain, true) < 0.8                       # it is still the same field


def test_other_fits_are_refused():
    tf = fit_of(ball(0.34 * N))
    tf.proj = tf.proj.base
    with pytest.raises(TypeError, match='FastTraced'):
        BalancedStrain(tf, WEAK)


def test_specks_and_parabolas():
    fill = torch.zeros(12, 12, 12)
    fill[1:6, 1:6, 1:6], fill[9, 9, 9] = 1.0, 0.9
    out = drop_specks(fill)
    assert out[9, 9, 9] == 0 and float(out.sum()) == 125
    assert torch.equal(drop_specks(fill * (fill < 1)), fill * (fill < 1))        # nothing solid: unchanged
    assert parabola_minimum([(x, 2 * (x - 0.3) ** 2 + 1) for x in (-1.0, 0.0, 1.0)]) == pytest.approx(0.3)
    assert parabola_minimum([(x, -x * x) for x in (-1.0, 0.0, 1.0)]) is None
    assert balanced_strain.PROBE < balanced_strain.MOST_CHANGE
