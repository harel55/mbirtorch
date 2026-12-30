"""Tests of the parameters that follow a volume step (mbirtorch.hsnt.strain.followers), on a small fit with noise-free data."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.followers import GlobalFollowers
from mbirtorch.hsnt.strain.model import FitB, Hybrid2

VIEWS, SIDE, BINS, DOSE = 10, 8, 80, 1e4
PIXELS = SIDE * SIDE
RAYS = VIEWS * PIXELS
KINDS = ['none', 'gain', 'behind']


def scene(gain):
    """Returns a fit at its data's own parameters. Every view sees a disk of its own size and strain. gain is one of KINDS."""
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1, device='cpu', dtype=torch.float64)
    g, sl = torch.zeros(M.n_global, dtype=torch.float64), M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    make = torch.Generator().manual_seed(0)
    x = (torch.arange(SIDE, dtype=torch.float64) + 0.5) / SIDE * 2 - 1
    r2 = (x[:, None] ** 2 + x[None, :] ** 2).reshape(-1)
    W = torch.cat([(3 + 0.1 * v) * (0.9 - r2).clamp_min(0).sqrt() for v in range(VIEWS)])[:, None]
    eps = 1e-3 * (torch.rand(RAYS, 1, generator=make, dtype=torch.float64) - 0.5) * (W > 0)
    fit = FitB(M, torch.ones(RAYS, M.K, dtype=torch.float64), g, W, torch.zeros(M.J, M.K, dtype=torch.float64), eps=eps, chunk=300)
    if gain != 'none':
        view, pixel = np.divmod(np.arange(RAYS), PIXELS)
        fit.set_detector_gain(view, pixel, VIEWS, PIXELS, tile=np.arange(PIXELS) % SIDE // (SIDE // 2),
                              series=(np.arange(VIEWS) >= VIEWS // 2).astype(int), behind=(W[:, 0] > 0.5) if gain == 'behind' else None)
        dg = fit.detector_gain
        centre = lambda y: y - y.mean(0)
        dg.update(started=True, a=centre(torch.randn(VIEWS, generator=make, dtype=torch.float64)), s=0.02 * centre(torch.randn(PIXELS, generator=make, dtype=torch.float64)))
    with torch.no_grad():
        fit.T = torch.cat([fit.mean(s)[0] for s in fit.chunks()])
    if gain != 'none':                                   # the data are the model's times the gain
        log = dg['a'][dg['view']] * dg['s'][dg['pixel']]
        dg['gain'] = torch.exp(log)
        fit.T = fit.T * dg['gain'][:, None]
    return fit


def some_step(f, seed=1):
    """A small step of the followers f that keeps the sizes and the means that the gain's own step keeps."""
    make = torch.Generator().manual_seed(seed)
    step, c, a, b, s = (torch.randn(k, generator=make, dtype=torch.float64) for k in f.sizes)
    if f.dg is not None:
        a = a - (a @ f.dg['a']) / f.dg['a'].square().sum() * f.dg['a']
        s = s - s.mean()
        if len(b):
            b = b.view(2, VIEWS // 2, -1)
            b = (b - b.mean(1, keepdim=True)).reshape(-1)
    spread = f.kept['H'].diagonal().clamp_min(1e-30).rsqrt()
    return torch.cat([0.3 * spread * step * f.live[:f.n], 1e-4 * c, 1e-3 * a, 1e-4 * b, 1e-4 * s])


@pytest.mark.parametrize('gain', KINDS)
def test_the_gradient_is_the_objective_s(gain):
    fit = scene(gain)
    if gain != 'none':
        fit.detector_gain['width'] = 0.03                # the pattern's prior takes part
    f = GlobalFollowers(fit)
    f.install(f.state(some_step(f, 2)))                  # away from the data's own parameters
    f = GlobalFollowers(fit)
    u, start = 1e-2 * some_step(f, 3), f.state()
    ends = []
    for sign in (1, -1):
        f.install(f.state(sign * u))
        ends.append(fit.data_loss() + f.penalty())
        f.install(start)
    assert ends[0] - ends[1] == pytest.approx(2 * float(f.gradient @ u), rel=1e-3)


@pytest.mark.parametrize('gain', KINDS)
def test_one_step_brings_the_parameters_back(gain):
    fit = scene(gain)
    f = GlobalFollowers(fit)
    f.install(f.state(some_step(f)))
    off = GlobalFollowers(fit)
    before = fit.data_loss()
    off.install(off.state(-off.solve(off.gradient)))
    assert fit.data_loss() < 0.02 * before


@pytest.mark.parametrize('gain', KINDS)
def test_the_cross_products_are_the_gradients_changes(gain):
    fit = scene(gain)
    f = GlobalFollowers(fit)
    make = torch.Generator().manual_seed(4)
    W, eps = fit.W, fit.eps
    seen = W[:, 0] > 0.5
    z = torch.stack([1e-3 * torch.randn(RAYS, generator=make, dtype=torch.float64), 1e-5 * torch.randn(RAYS, generator=make, dtype=torch.float64)], 1) * seen[:, None]
    slopes = []
    for sign in (1, -1):                                 # the rays' path, and the path times the strain
        fit.W = W + sign * z[:, :1]
        fit.eps = torch.where(seen[:, None], (W * eps + sign * z[:, 1:]) / fit.W.clamp_min(0.1), eps)
        slopes.append(GlobalFollowers(fit).gradient)
    fit.W, fit.eps = W, eps
    want, got = (slopes[0] - slopes[1]) / 2, f.cross(z)
    assert float((want - got)[:f.n].norm() / got[:f.n].norm()) < 1e-2
    if gain != 'none':
        assert float((want - got)[f.n:].norm() / got[f.n:].norm()) < 1e-2
    u = some_step(f)
    assert float(f.cross(z) @ u) == pytest.approx(float((f.cross_t(u) * z).sum()), rel=1e-9)


@pytest.mark.parametrize('gain', KINDS)
def test_kept_curvatures_change_no_gradient(gain):
    fit = scene(gain)
    first = GlobalFollowers(fit)
    first.install(first.state(some_step(first)))
    new, kept = GlobalFollowers(fit), GlobalFollowers(fit, first.kept)
    assert new.fresh and not kept.fresh
    assert torch.allclose(new.gradient, kept.gradient, rtol=1e-8, atol=1e-8 * float(new.gradient.abs().max()))
    assert torch.allclose(new.system[1], kept.system[1]) and new.system[2] == pytest.approx(kept.system[2])
    assert kept.kept is first.kept
    fit.detector_gain = None if gain != 'none' else fit.detector_gain
    assert GlobalFollowers(fit, first.kept).fresh == (gain != 'none')      # other parameters: not used


def test_a_step_keeps_the_gain_s_sizes_and_means():
    fit = scene('behind')
    f = GlobalFollowers(fit)
    f.install(f.state(some_step(f)))
    f = GlobalFollowers(fit)
    before = float(f.dg['a'].norm()), f.dg['b'].view(2, VIEWS // 2, -1).mean(1)
    f.install(f.state(-f.solve(f.gradient)))
    assert float(f.dg['a'].norm()) == pytest.approx(before[0])
    assert float((f.dg['b'].view(2, VIEWS // 2, -1).mean(1) - before[1]).abs().max()) < 1e-2 * float(f.dg['b'].abs().max())


def test_a_parameter_at_its_bound_stays():
    fit = scene('none')
    f = GlobalFollowers(fit)
    f.install(f.state(some_step(f)))
    f = GlobalFollowers(fit)
    i = int((f.gradient.abs() * f.live).argmax())
    at = int(f.index[i])
    (fit.M.lb if float(f.gradient[i]) > 0 else fit.M.ub)[at] = fit.g[at]
    held = GlobalFollowers(fit)
    step = held.solve(held.gradient)
    assert step[i] == 0 and float(step.abs().max()) > 0
