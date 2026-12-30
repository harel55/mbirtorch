"""Tests of the step on the pulse and the metal's own spread of strain (mbirtorch.hsnt.strain.pulse), and of the crystallites' broadening
(mbirtorch.hsnt.strain.crystallites)."""
import types

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain import pulse
from mbirtorch.hsnt.strain.crystallites import Crystallites
from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.nvrtc_spectra import FastSpectra
from mbirtorch.hsnt.strain.pulse import PULSE, ZERO, PulseStep, bounded_step

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
A0 = 2.8665                                                    # Angstrom
RANGE, STEP, DOSE = (2.6, 4.4), 0.00176, 2.5e6                 # Angstrom, Angstrom, counts per bin
PIXELS = 12
TRUE = [0.0, 0.0006, 0.0, 0.00005, 3.2, 0.0041, 0.0002, 0.0]
WIDE = [0.0, 0.0013, 0.0, 0.0004, 1.5, 0.0039, 0.0, 0.0]
MICRO, LITTLE, SIZE = 1.0e-3, 0.6e-3, 900.0                    # strain, strain and angstrom
PATH_SPREAD = 2e-4                                             # the spread of the strain along a ray


def small_model(device, dtype=torch.float32):
    lam = np.arange(*RANGE, STEP)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (A0 * 0.99, A0 * 1.01))], smooth_degree=3, n_contam=0, device=device, dtype=dtype)
    ns = M.mats[0]['ns'].cpu().numpy()
    s, g = M.slices[0], torch.zeros(M.n_global, dtype=torch.float64, device=device)
    heights = np.array([12, 6, 24, 12, 24, 8, 48, 6] + [24] * 8)[:len(ns)] / np.sqrt(ns)
    g[s['a']] = A0
    g[s['h'][0]:s['h'][1]] = torch.as_tensor(0.04 * heights / heights[0])
    g[s['c'][0]] = 0.02
    g[M.res_sl[0]:M.res_sl[0] + 8] = torch.tensor(TRUE, dtype=torch.float64)
    return M, g


def small_fit(crystallites=None, **options):
    """Returns a PulseStep whose strain holds only what the step needs. The rays pass 3 to 55 voxels of iron, and the data are the model's own at TRUE,
    MICRO and the crystallites."""
    M, g = small_model('cuda')
    W = torch.linspace(3, 55, PIXELS, dtype=torch.float32, device='cuda')[:, None]
    fit = FitB(M, torch.ones(PIXELS, M.K, device='cuda'), g, W, torch.zeros(0, M.K, device='cuda'), eps=torch.zeros_like(W))
    fast = FastSpectra(fit)
    tf = types.SimpleNamespace(fit=fit, fast=fast, R=1, _mark_synced=lambda: None, _sync_if_needed=lambda: None)
    strain = types.SimpleNamespace(tf=tf, microstrain=MICRO, crystallites=crystallites)

    def refresh_spread():
        fit.eps_sd = torch.full_like(fit.W, (PATH_SPREAD ** 2 + strain.microstrain ** 2) ** 0.5)
    tf.refresh_spread = refresh_spread
    refresh_spread()
    fast.own_spread = lambda: strain.microstrain
    if crystallites is not None:
        fast.set_second_spread(lambda spacing, form: strain.crystallites.laws(spacing))
    fit.data_loss = lambda g=None: fast.data_loss(g)
    fit.T = fast.model(torch.arange(PIXELS, device='cuda'))
    return PulseStep(strain, **options)


def start_wrong(p, kernel=WIDE):
    fit = p.fit
    fit.g = fit.g.clone()
    fit.g[fit.M.res_sl[0]:fit.M.res_sl[0] + 8] = torch.tensor(kernel, dtype=torch.float64, device='cuda')
    p.strain.microstrain = LITTLE
    p.tf.refresh_spread()
    return p


def loss(p, g=None):
    return float(p.fit.data_loss(p.fit.g if g is None else g)) + float(p.fit.penalties(p.fit.g if g is None else g))


@GPU
def test_the_gradient_is_that_of_the_loss():
    p = start_wrong(small_fit(Crystallites(SIZE)))
    H, g, metal, data = p._system()
    assert data == pytest.approx(float(p.fit.data_loss()), rel=1e-6)
    k = len(metal)
    for place, (q, x) in enumerate(p._pulse().items()):
        ends = [loss(p, p._with_pulse(p.fit.g, {q: x + s * pulse.CHANGE})) for s in (1, -1)]
        assert float(g[k + place]) == pytest.approx((ends[0] - ends[1]) / (2 * pulse.CHANGE), rel=0.05), q
    x = p._spread()
    for i in range(2):
        ends = []
        for s in (1, -1):
            p._set_spread([v + s * 0.01 * (j == i) for j, v in enumerate(x)])
            p.tf.refresh_spread()
            ends.append(loss(p))
        p._set_spread(x)
        p.tf.refresh_spread()
        assert float(g[k + len(p.places) + i]) == pytest.approx((ends[0] - ends[1]) / 0.02, rel=0.02)


@GPU
def test_steps_find_the_pulse_and_the_spread():
    p = start_wrong(small_fit())
    now = [loss(p)]
    for _ in range(12):
        fell = p.step()
        now.append(loss(p))
        assert now[-1] <= now[-2] and fell == pytest.approx(now[-2] - now[-1], abs=1e-5 * now[-2] + 1e-2)
    value, true = p.values(), {name: TRUE[q] for name, q in PULSE.items()}
    assert now[-1] < 1e-3 * now[0]
    assert value['microstrain'] == pytest.approx(MICRO, rel=0.02) and value['axis_zero'] == pytest.approx(TRUE[ZERO], abs=2e-5)
    assert value['gauss'] == pytest.approx(true['gauss'], rel=0.15) and value['tail'] == pytest.approx(true['tail'], rel=0.05)
    first = p.fit.M.res_sl[0]
    for q in p.places:                                                    # the fit's other steps hold the pulse
        assert float(p.fit.M.lb[first + q]) == float(p.fit.M.ub[first + q]) == float(p.fit.g[first + q])


@GPU
def test_steps_find_the_crystallites():
    p = small_fit(Crystallites(SIZE), hold_pulse=True)
    kernel = p.fit.g[p.fit.M.res_sl[0]:][:6].clone()
    p.strain.crystallites = Crystallites(400.0)
    start_wrong(p, TRUE)
    for _ in range(12):
        p.step()
    assert torch.equal(p.fit.g[p.fit.M.res_sl[0]:][:6], kernel)
    assert p.values()['crystallites'] == pytest.approx(SIZE, rel=0.05) and p.values()['microstrain'] == pytest.approx(MICRO, rel=0.05)
    assert p.last['error']['gauss'] == 0 and p.last['error']['crystallites'] > 0


@GPU
def test_search_brings_a_dead_tail_back():
    p = start_wrong(small_fit(), [0.0, 0.0010, 0.0, 0.0004, 9.0, 0.0, 0.0, 0.0])
    assert p.tail_died()
    for _ in range(4):
        p.step()
    before = loss(p)
    fell = p.search()
    assert loss(p) == pytest.approx(before - fell, abs=1e-3 * before) and fell > 0.95 * before and not p.tail_died()


@GPU
def test_equations_without_a_solution_leave_the_fit_as_it_is(monkeypatch):
    p = start_wrong(small_fit())
    H, *rest = p._system()
    H[0, 1] = H[1, 0] = float('nan')
    monkeypatch.setattr(p, '_system', lambda: (H, *rest))
    g, spread = p.fit.g.clone(), p.fit.eps_sd.clone()
    with pytest.warns(UserWarning, match='no finite solution'):
        assert p.step() == 0.0
    assert torch.equal(p.fit.g, g) and torch.equal(p.fit.eps_sd, spread) and p.strain.microstrain == pytest.approx(LITTLE)


def test_bounded_step_is_exact():
    """The slope at the step pushes every held unknown against its bound, and it is zero for the others."""
    rng = np.random.default_rng(0)
    for n in (1, 3, 12, 40):
        for _ in range(20):
            B = rng.standard_normal((n, n + 2)) * 10.0 ** rng.uniform(-3, 3, (n, 1))
            H, g = B @ B.T, 10.0 ** rng.uniform(-3, 3, n) * rng.standard_normal(n)
            wide = np.abs(np.linalg.solve(H, g)) * rng.uniform(0, 2, n) + 1e-12
            low, high = -wide * (rng.random(n) > 0.2), wide * (rng.random(n) > 0.2)
            d = bounded_step(H, g, low, high)
            slope, size = (g + H @ d) / np.sqrt(np.diagonal(H)), np.abs(g / np.sqrt(np.diagonal(H))).max()
            at_low, at_high = d <= low + 1e-9 * wide, d >= high - 1e-9 * wide
            assert (d >= low - 1e-9 * wide).all() and (d <= high + 1e-9 * wide).all()
            assert (np.abs(slope[~at_low & ~at_high]) < 1e-5 * size).all()
            assert (slope[at_low & ~at_high] > -1e-5 * size).all() and (slope[at_high & ~at_low] < 1e-5 * size).all()


def test_the_axis_zero_acts_like_bins_at_shorter_wavelengths():
    M, g = small_model('cpu', torch.float64)
    late = 0.0007
    g[M.res_sl[0] + ZERO] = late
    made = M.band(g)
    g[M.res_sl[0] + ZERO] = 0.0
    M.lam_lo, M.lam_hi = M.lam_lo - late, M.lam_hi - late
    assert torch.allclose(made, M.band(g), atol=1e-12)


def test_the_crystallites_laws():
    """Their sum comes close to the Lorentzian, and the derivatives are right."""
    size, spacing = Crystallites(SIZE), np.array([2.0, 1.2])
    laws = size.laws(spacing)
    half = size.half_width(spacing)
    for r in range(2):
        for x in (0.3, 1.0, 3.0, 10.0, 50.0):
            share, variance = laws[0, r].T
            beyond = float((share * 0.5 * torch.erfc(torch.as_tensor(x * half[r] / np.sqrt(2 * variance))).numpy()).sum())
            assert beyond == pytest.approx(0.5 - np.arctan(x) / np.pi, rel=0.15)
    up, down = (Crystallites(SIZE * np.exp(s * 1e-4)).laws(spacing)[0] for s in (1, -1))
    assert np.allclose(laws[1], (up - down) / 2e-4, rtol=1e-6, atol=1e-20)
    assert size.one_width(0.0, 2.0) == pytest.approx(2 * half[0]) and size.one_width(1.0, 2.0) == pytest.approx(1.0, rel=1e-2)
