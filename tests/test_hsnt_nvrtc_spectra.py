"""Tests of the compiled passes over the spectra (mbirtorch.hsnt.strain.nvrtc_spectra) against the package's own passes in double
precision, on a small likelihood with joined bins, texture, elastic anisotropy, spread and skewed edges, averaged rays, a detector gain and
a ray mask. They need a CUDA device."""
import gc
import math

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.model import MODEL_FLOOR, FitB, Hybrid2
from mbirtorch.hsnt.strain.nvrtc_spectra import FastSpectra, unsupported

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

LOSS_TOL = 1e-6                # relative
TOL = 2e-5                     # the largest difference over the largest value
GRADIENT_TOL = 1e-3            # a global parameter's gradient, in the parameter's standard deviations: it is near zero at the optimum
SHORT = (1.9, 4.3)             # Angstrom: the range for the global parameters, whose reference needs much memory
SCENES = [dict(), dict(texture=2.0, seed=1), dict(spread=0.0, seed=2), dict(spread=6.0, seed=3), dict(group=1, gain=False, masked=0.0, seed=4),
          dict(anisotropic=False, texture=0.0, seed=5)]
A0 = 2.8665                    # Angstrom
VOXEL = 0.044                  # cm
STEP = 0.00176                 # Angstrom: the measured bins' spacing
RANGE = (1.35, 6.35)           # Angstrom: the measured range
JOIN, NEAR = 16, 0.03          # bins joined away from the edges, and the relative distance from an edge within which none are joined
DOSE = 250.0                   # counts per measured bin
NCOEF = 39


def joined_axis(span=RANGE):
    """Returns the measured wavelengths, their doses, the first measured bin of each joined bin, and the joined bins' wavelengths and doses."""
    lam = np.arange(*span, STEP)
    dose = DOSE * np.exp(-0.5 * ((lam - 2.6) / 1.4) ** 2)
    edges = 2 * A0 / np.sqrt([2, 4, 6, 8, 10, 12, 14, 16])
    close = (np.abs(lam[:, None] / edges[None, :] - 1) < NEAR).any(1)
    starts, i = [], 0
    while i < len(lam):
        starts.append(i)
        j = i + 1
        while j < min(i + JOIN, len(lam)) and not close[i] and not close[j]:
            j += 1
        i = min(i + 2, len(lam)) if close[i] else j
    starts = np.array(starts)
    ends = np.r_[starts[1:], len(lam)]
    joined = np.array([lam[a:b].mean() for a, b in zip(starts, ends)])
    total = np.array([dose[a:b].sum() for a, b in zip(starts, ends)])
    return lam, dose, starts, joined, total


def make(pixels=256, group=4, dtype=torch.float32, seed=0, texture=0.3, spread=1.0, gain=True, masked=0.1, anisotropic=True, device='cuda', views=8,
         T=None, span=RANGE):
    """Returns a FitB whose data are its own model at slightly different paths and strains, with Poisson noise. T replaces the data."""
    lam_m, dose_m, starts, lam, dose = joined_axis(span)
    M = Hybrid2(lam, dose, [('bcc', (A0 * 0.99, A0 * 1.01))], n_contam=0, device=device, dtype=dtype, shape_model='cubic468', texture_basis=NCOEF,
                rebin=dict(lam=lam_m, dose_per_bin=dose_m, starts=starts))
    gen = torch.Generator().manual_seed(seed)
    f64 = dict(dtype=torch.float64)
    rand = lambda *s: torch.rand(*s, generator=gen, **f64)
    randn = lambda *s: torch.randn(*s, generator=gen, **f64)
    ns = M.mats[0]['ns'].cpu().numpy()
    if anisotropic:
        M.set_dec(0, 0.85 + 0.3 * rand(len(ns)), 0.05 * randn(len(ns)))
    g = torch.zeros(M.n_global, **f64)
    sl = M.slices[0]
    g[sl['a']] = A0
    h = np.array([12, 6, 24, 12, 24, 8, 48, 6] + [24] * 8)[:len(ns)] * (2 * A0 / np.sqrt(ns) / 2)
    g[sl['h'][0]:sl['h'][1]] = torch.as_tensor(0.041 * h / h[0])
    g[sl['c'][0]], g[sl['c'][0] + 1] = 0.006, 0.02
    g[sl['s'][0]:sl['s'][1]] = 1e-3 * randn(sl['s'][1] - sl['s'][0])
    g[sl['x'][0]:sl['x'][1]] = torch.eye(NCOEF, **f64).reshape(-1)
    r0 = M.res_sl[0]
    g[r0:r0 + 6] = torch.tensor([0.002, 0.0005, 0.001, 0.0008, 1.0, 0.01], **f64)
    u = randn(views, 3)
    M.view_dirs = (u / u.norm(dim=1, keepdim=True)).numpy()
    P = pixels * group
    mean_path = 60 * rand(pixels)
    mean_path[:4] = torch.tensor([0.0, 1e-3, 0.02, 0.5], **f64)
    W = (mean_path[:, None] + 1.5 * randn(pixels, group)).clamp_min(0).reshape(P, 1)
    eps = torch.cat([1.2e-3 * randn(P, 1), 6e-4 * randn(P, 1)], 1)
    sd = spread * 4e-4 * (0.1 + rand(P, 1)) * (1 + 6 * (rand(P, 1) > 0.98))
    k3 = (2 * rand(P, 1) - 1) * sd ** 3
    Q = texture * randn(P, NCOEF)
    out = []
    for scale in (1.0, 0.0):                                                                 # the state, and the truth behind the data
        fit = FitB(M, torch.ones(pixels, M.K, dtype=dtype, device=device), g.to(device), (W * (1 if scale else 1.004)).to(device, dtype),
                   torch.zeros(0, M.K, dtype=dtype, device=device), eps=(eps + (0 if scale else 5e-5)).to(device, dtype), chunk=1024)
        fit.ray_view = torch.arange(pixels, device=device) * views // pixels
        fit.set_group(group)
        fit.eps_sd, fit.eps_k3 = sd.to(device, dtype), k3.to(device, dtype)
        fit.tex_Q = [Q.to(device, dtype)]
        if gain:
            fit.set_detector_gain(torch.arange(pixels) * views // pixels, torch.arange(pixels) % (pixels // views), views, pixels // views)
            fit.detector_gain['gain'] = torch.exp(0.02 * randn(pixels)).to(device) if scale else fit.detector_gain['gain']
        if masked:
            fit.ray_weight = (torch.rand(pixels, generator=torch.Generator().manual_seed(seed + 1)) > masked).to(device, dtype)
        out.append(fit)
        if not scale:
            continue
    fit, truth = out
    if T is None:
        with torch.no_grad():
            m = torch.cat([truth.group_mean(truth.mean(c)[0]) for c in truth.chunks()])
        d = M.d.double()
        T = torch.poisson(m.double() * d, generator=torch.Generator(device=device).manual_seed(seed)) / d
    fit.T = T.to(dtype)
    return fit


def reference(fit):
    """Returns the deviance, the gradient and the Fisher information of all rays from the package's own passes."""
    cache = fit._state(fit.g)
    G, F, devs = [], [], []
    for c in fit.chunks():
        a, b = fit.ray_system(c, cache, deviance=devs)
        G.append(a); F.append(b)
    return float(sum(float(x) for x in devs)), torch.cat(G), torch.cat(F)


def texture_reference(fit):
    """Returns the gradient (rays, 3) and the Fisher information (rays, 3, 3) with respect to the rays' texture terms, made as TomoFit._texture_system
    makes them."""
    M, cache = fit.M, fit._state(fit.g)
    a, B = [], []
    for sl in fit.chunks():
        m, E, _, _, s = fit.mean(sl, cache=cache)
        mm = m.clamp_min(MODEL_FLOOR)
        r, w = fit.residual(sl, fit.T_chunk(sl), mm), fit.weight(sl, mm)
        tq = fit._views(sl)
        terms = M.edge_terms(fit.g, fit.eps[sl], 0, fit._sd(sl))
        fac = M.texture_factor_rays(fit.g, 0, tq.views, tq.Q[0])
        d = torch.stack([-s * M.apply_band(E * (fit.W[sl][:, :1] * fit.texture_curve(sl, 0, fit.eps[sl], terms, fac, order=o)), cache[1])
                         for o in range(3)], 2)
        a.append(torch.einsum('pk,pkr->pr', r, d))
        B.append(torch.einsum('pk,pkr,pks->prs', w, d, d))
    return torch.cat(a), torch.cat(B)


def joint_reference(fit, idx):
    """Returns what FastSpectra.joint_system gives, from the package's Jacobians, with the parameters that a pixel's rays share taken at the pixel."""
    cache, dmu, dRb = fit.global_derivatives(idx)
    G, out = fit.group, {k: [] for k in ('F', 'G', 'K', 'Cg', 'th', 'fi')}
    Hg, gg = 0.0, 0.0
    for sl in fit.chunks():
        J, m = fit.ray_jacobian(sl, cache)[:2]
        Jg = fit.global_jacobian(sl, cache, idx, dmu, dRb)[0]                                   # (parameters, rays, bins)
        mm, T = m.clamp_min(MODEL_FLOOR), fit.T_chunk(sl)
        w, r = fit.weight(sl, mm), fit.residual(sl, T, mm)                                      # each ray's share of its pixel's
        pixel = lambda x: x.view(-1, G, *x.shape[1:])
        mean = pixel(m).mean(1)
        Jp = torch.stack([pixel(x).mean(1) for x in Jg])                                        # (parameters, pixels, bins)
        wp, rp = pixel(w).sum(1), pixel(r).sum(1)
        out['F'].append(torch.einsum('pk,pka,pkb->pab', w, J, J)); out['G'].append(torch.einsum('pk,pka->pa', r, J))
        rows = lambda x: x.repeat_interleave(G, 0)
        out['K'].append(torch.einsum('pk,pka->pa', w * rows(mean), J))
        out['Cg'].append(torch.einsum('pk,pka,npk->pan', w, J, torch.stack([rows(x) for x in Jp])))
        out['th'].append(torch.einsum('pk,npk->pn', wp * mean, Jp)); out['fi'].append((wp * mean * mean).sum(1))
        Hg = Hg + torch.einsum('pk,apk,bpk->ab', wp, Jp, Jp).double()
        gg = gg + torch.einsum('pk,npk->n', rp, Jp).double()
    return dict({k: torch.cat(v) for k, v in out.items()}, Hg=Hg, gg=gg)


@pytest.fixture(autouse=True)
def free_memory():
    yield
    gc.collect()
    torch.cuda.empty_cache()


def pair(pixels=128, **kw):
    """Returns the same state as a double precision FitB and as FastSpectra over a single precision one."""
    slow = make(pixels=pixels, dtype=torch.float64, **kw)
    now = make(pixels=pixels, dtype=torch.float32, T=slow.T, **kw)
    now.g.copy_(slow.g)
    for name in ('W', 'eps', 'eps_sd', 'eps_k3'):
        getattr(slow, name).copy_(getattr(now, name).double())
    slow.tex_Q[0].copy_(now.tex_Q[0].double())
    slow.T = now.T.double()
    return slow, FastSpectra(now)


def near(x, ref, tol=TOL):
    assert x.shape == ref.shape
    assert float((x.double() - ref.double()).abs().max()) <= tol * float(ref.abs().max())


@pytest.mark.parametrize('scene', SCENES)
def test_the_rays_systems(scene):
    """The loss, the rays' gradients and Fisher information for the strain and the texture, and the gain's sums."""
    slow, fast = pair(**scene)
    L, G, F = reference(slow)
    s = fast.ray_system(with_gain=slow.detector_gain is not None)
    assert abs(fast.data_loss() - L) < LOSS_TOL * L and abs(s['loss'] - L) < LOSS_TOL * L
    near(s['G'], G)
    near(s['F'], F)
    a, B = texture_reference(slow)
    t = fast.ray_system(texture=True)
    near(t['G'], a)
    near(t['F'], B)
    if slow.detector_gain is not None:
        (Y, seen), (counts, model) = slow._gain_sums(), fast.gain_sums()
        near(counts, Y)
        near(model, seen)
        near(s['by_log_gain'], slow._row_weight() * (slow.detector_gain['gain'] * seen - Y))


@pytest.mark.parametrize('scene', SCENES)
def test_the_global_parameters_system(scene):
    """joint_system gives what the package's Jacobians give, each parameter in its own unit."""
    slow, fast = pair(pixels=64, span=SHORT, **scene)
    M = slow.M
    x0, x1 = M.slices[0]['x']
    idx = [i for i in range(M.n_global) if float(M.ub[i]) > float(M.lb[i]) and not x0 <= i < x1]
    ref, got = joint_reference(slow, idx), fast.joint_system(idx)
    size = ref['Hg'].diagonal().clamp_min(torch.finfo(torch.float64).tiny).sqrt()
    unit = dict(Hg=1 / (size[:, None] * size), Cg=1 / size, th=1 / size)
    assert float(((got['gg'] - ref['gg']) / size).abs().max()) < GRADIENT_TOL
    for k in ref.keys() - {'gg'}:
        near(got[k] * unit.get(k, 1.0), ref[k] * unit.get(k, 1.0))
    alone = fast.joint_system(idx, rays=False)
    assert torch.equal(alone['Hg'], got['Hg']) and torch.equal(alone['gg'], got['gg'])


def test_a_strain_of_every_edge_is_a_strain_of_the_ray():
    """Without anisotropy, put_moves with the same strain for every edge gives what that strain gives on the ray. The first
    column is the derivative with respect to the path at a fixed sum of the ray's strain. The edges' own strain is no part of that sum."""
    _, fast = pair(anisotropic=False, seed=6)
    fit = fast.fit
    more = 2e-4 * torch.randn(fit.P, 1, device=fit.device, generator=torch.Generator(fit.device).manual_seed(0))
    plain = fast.ray_system()
    fast.put_moves(more.expand(-1, fast.edges))
    moved = fast.ray_system()
    fast.put_moves(None)
    fit.eps[:, :1] += more
    want = fast.ray_system()
    assert abs(moved['loss'] - want['loss']) < LOSS_TOL * want['loss'] < abs(moved['loss'] - plain['loss'])
    want['G'][:, :1] += more * want['G'][:, 1:2]
    near(moved['G'], want['G'])


@pytest.mark.parametrize('laws_of_the_part', [1, 2])
def test_the_metals_own_spread_is_not_scaled_by_alpha(laws_of_the_part):
    """An edge's elastic constant alpha scales the spread of the strain along a ray. It does not scale the metal's own spread, neither the second part nor the
    normal part that fit.eps_sd holds. With one alpha for all edges, a spread of the rays gives the same edges."""
    alpha, more, own = 1.3, 3e-4 ** 2, 2e-4
    _, fast = pair(seed=7)
    fit = fast.fit
    n = len(fit.M.mats[0]['ns'])
    fit.M.set_dec(0, np.full(n, alpha), np.zeros(n))
    fit.eps_k3 = None
    along = fit.eps_sd.clone()

    def laws(spacings, factors):
        out = np.zeros((2, len(spacings), laws_of_the_part, 2))
        out[0] = 1 / laws_of_the_part, more
        out[1, ..., 1] = 1.0
        return out

    def loss(spread, second=None, normal=0.0):
        fit.eps_sd = spread
        passes = FastSpectra(fit)
        passes.own_spread = lambda: normal
        if second is not None:
            passes.set_second_spread(second)
        return passes.data_loss()
    plain = loss(along)
    for got, square in ((loss(along, laws), more), (loss((along ** 2 + own ** 2).sqrt(), None, own), own ** 2)):
        want, scaled = loss((along ** 2 + square / alpha ** 2).sqrt()), loss((along ** 2 + square).sqrt())
        assert abs(got - want) < 0.01 * abs(want - plain)
        assert abs(scaled - want) > 0.05 * abs(want - plain)


def test_extinction_that_keeps_everything_changes_nothing():
    """set_extinction with a law that keeps all of the attenuation leaves the loss and the gradient as they are."""
    _, fast = pair(seed=8)
    plain = fast.ray_system()

    class All:
        def kept(self, wave, edges, per_plane, multiplicity):
            return torch.ones(len(edges), len(wave), dtype=torch.float64, device=wave.device), torch.zeros(len(edges), len(wave), dtype=torch.float64, device=wave.device)
    fast.set_extinction(All())
    got = fast.ray_system()
    assert abs(got['loss'] - plain['loss']) < LOSS_TOL * plain['loss']
    near(got['G'], plain['G'])


def test_what_the_passes_do_not_cover_is_refused():
    fit = make(pixels=16, dtype=torch.float64)
    assert 'single precision' in unsupported(fit)
    with pytest.raises(NotImplementedError):
        FastSpectra(fit)
