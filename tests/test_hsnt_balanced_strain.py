"""Tests of the strain step in equilibrium (mbirtorch.hsnt.strain.balanced_strain) on a small simulated ball. They need a CUDA device."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain import balanced_strain
from mbirtorch.hsnt.strain.balanced_strain import BalancedStrain, drop_specks, parabola_minimum, strain_box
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
    rough = strain._parts(rough.permute(1, 2, 3, 0)[..., None, :])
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


def test_a_centred_prior_costs_nothing_at_its_centre_and_its_gradient_is_right():
    strain, _ = scene(3e-4)
    strain.start()
    y = strain._parts(strain.tf.E) + STRAIN * torch.randn(strain.held.shape, dtype=torch.float64, device='cuda', generator=torch.Generator('cuda').manual_seed(1)) * strain.held
    strain._set(y)
    y = strain._parts(strain.tf.E)
    before = strain.prior(y)
    strain.recentre(width=0)
    assert before > 0 and strain.prior(y) < 1e-9 * before
    step = 0.1 * STRAIN * torch.randn(y.shape, dtype=torch.float64, device='cuda', generator=torch.Generator('cuda').manual_seed(2)) * strain.held
    away = y + 3 * step
    slope = float((strain._prior_gradient(away) * step).sum())
    assert (strain.prior(away + 0.01 * step) - strain.prior(away - 0.01 * step)) / 0.02 == pytest.approx(slope, rel=1e-3)


@pytest.mark.parametrize('width', [0, 0.5])
def test_a_centred_prior_biases_less(width):
    """A strong prior flattens the strain. Once it is centred on that first result, the steps come closer to the true strain."""
    strain, true = scene(3e-6)
    strain.start()
    for _ in range(4):
        strain.step()
    first = off(strain, true)
    strain.recentre(width)
    for _ in range(4):
        strain.step()
    assert off(strain, true) < 0.9 * first


def test_a_smoothed_centre_keeps_slow_patterns_and_leaves_out_fast_ones():
    """A linear strain costs nothing. A strain with the same curvature everywhere costs nothing once the prior is centred on it. A strain that alternates
    from voxel to voxel still costs almost as much as without a centre."""
    strain, _ = scene(3e-4)
    at = torch.arange(strain.held.shape[1], dtype=torch.float64, device=DEV)[:, None, None]

    def costs(pattern):
        strain._centre = None
        strain._set(1e-2 * STRAIN * pattern * strain.held)
        x = strain._parts(strain.tf.E)
        before = strain.prior(x)
        strain.recentre(width=2)
        return before, strain.prior(x)
    bent = costs(at ** 2)
    assert costs(at)[1] < 1e-6 * bent[0] and bent[1] < 1e-6 * bent[0]
    before, after = costs((-1.0) ** at)
    assert after > 0.8 * before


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


def test_the_box_changes_no_strain(monkeypatch):
    """The step finds the same strain on the box around the body as on the whole grid."""
    found, sides = [], []
    monkeypatch.setattr(balanced_strain, 'BOX_STEP', 2)
    for margin in (1, N):                                                      # no box has the second margin, so the solve takes the whole grid
        monkeypatch.setattr(balanced_strain, 'BOX_MARGIN', margin)
        strain, true = scene(smooth_sd=1e-3)
        strain.step()
        found.append(strain.tf.E.double())
        sides.append(strain.held.shape[1])
        assert strain._whole(strain._parts(strain.tf.E)).equal(strain.tf.E)
    assert sides[0] < sides[1] == N
    assert float((found[0] - found[1]).norm() / found[1].norm()) < 1e-3


def test_strain_box():
    held = torch.zeros(40, 40, 40, dtype=torch.bool, device=DEV)
    assert strain_box(held) == (slice(0, 40),) * 3
    held[10:20, 12:25, 5:15] = True
    box = strain_box(held)
    assert len({s.stop - s.start for s in box}) == 1 and box[0].stop - box[0].start < 40
    assert held[box].sum() == held.sum() and all(s.start <= a - 4 and s.stop >= b + 4 for s, a, b in zip(box, (10, 12, 5), (20, 25, 15)))
    held[0] = True
    assert strain_box(held) == (slice(0, 40),) * 3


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
    fill = torch.zeros(24, 24, 24)
    fill[8:16, 8:16, 8:16] = 1.0
    noisy = torch.where(fill > 0, fill, torch.full_like(fill, 0.1))              # faint voxels that link the body to the grid's edge
    out = drop_specks(noisy)
    near = balanced_strain.REACH
    assert torch.equal(out[8 - near:16 + near, 8 - near:16 + near, 8 - near:16 + near], noisy[8 - near:16 + near, 8 - near:16 + near, 8 - near:16 + near])
    assert int((out > 0).sum()) == (8 + 2 * near) ** 3
    assert parabola_minimum([(x, 2 * (x - 0.3) ** 2 + 1) for x in (-1.0, 0.0, 1.0)]) == pytest.approx(0.3)
    assert parabola_minimum([(x, -x * x) for x in (-1.0, 0.0, 1.0)]) is None
    assert balanced_strain.PROBE < balanced_strain.MOST_CHANGE
