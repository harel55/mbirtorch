"""Checks the two-point model of each ray's strain along the beam (TomoFit.edge_mix, model.MixSpread). The model's
parameters must give the four moments they were made from. The rays' moments from the monomial projections must
equal the moments summed ray by ray in float64 from the traced projector's own matrix. The model's spectra must equal
the sharp-edge spectra averaged over the model's distribution by quadrature. Their closed-form strain and trace
derivatives, their lattice-parameter derivative and forward-mode differentiation through them must agree with central
differences. The edge terms must be the two points' edge terms, weighted. The points' window plans must split off the
far rays and the rays near the texture's floor, and change the spectra and their derivatives only by rounding."""
import math
import types
import warnings

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.model import (DIV_FLOOR, FallbackWarning, Hybrid2, MixSpread, RayTexture, _mix, _shifted,
                                         _twice, harmonics4, mix_parameters, spike_and_slab)
from mbirtorch.hsnt.strain.raytrace import RayTraced
from mbirtorch.hsnt.strain.tomo import EPS_W_MIN, NORMALS, MultiProjector, ray_moments

warnings.filterwarnings('ignore', message='.*[Ss]parse.*')

SEED = 4
DISTS = 400           # the parameter test's random distributions
POINTS = 7            # ... the values in each
PARAM_TOL = 1e-9      # ... and the moments' agreement, relative to the variance's powers
N = 12                # the moment test's grid side
ANGLES = np.array([0.0, 0.3, np.pi / 4, 1.2, np.pi / 2])
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25)),
          ((1, 2, 0), (1, -1, 1), (0.0, 0.4, -0.3), (1.5, -2.0, 0.5))]
OFFSETS = [0.4, -0.3]
RADIUS = 4.2          # ... the sphere's radius in voxels
MEAN_STRAIN = 1e-3    # ... the strain's common part, large against its variation so that the precision shows
FIELD = 1e-4          # ... the size of the strain's smooth variation
SPREAD_MIN = 0.01     # ... the rays compared see a standard deviation above this share of FIELD
MOMENT_TOL = 1e-8     # ... and the moments' agreement, relative to the variance's powers
FLOAT32_TOL = 1e-3    # ... and, for a projector without float64 matrices, relative to each moment's largest value (the
                      # third moment misses by 1.4e-4 on the laptop's processor)
BUILD_COLUMNS = 8     # ... that projector's matrix is built this many columns at a time, because its float32 sums
                      # lose precision as the columns grow (1e-4 of the largest value at 1024 columns)
LAM = (1.035, 6.027, 1420)         # the spectra tests' wavelength axis: first and last wavelength (Angstrom), bins
DOSE = 3838.0                      # ... the counts per bin, which only scale the loss
A_FE = 2.8665                      # ... the bcc lattice parameter (Angstrom)
A_RANGE = 0.02                     # ... the model's relative lattice-parameter range
HEIGHT = 0.3                       # ... each Bragg edge's height
KERNEL = [0.0, 0.00118, 0.00039, 0.00059, 0.0, 0.0002, 0.0, 0.0]   # ... the Ikeda-Carpenter kernel of a Ni cylinder
SPREADS = (1.5e-4, 3e-4, 8e-5)     # ... the test rays' standard deviations of strain
SKEWS = (0.8, -1.5, 2.5)           # ... their skewness
KURTS = (0.5, 2.0, 7.0)            # ... their excess kurtosis
MEANS = ((-8e-4, 2e-4), (5e-4, -1e-4), (1.2e-3, 3e-4))   # ... their mean strain along the beam and mean trace
SLOPES = (0.4, -0.7, 1.1)          # ... the slopes of their traces on their strains along the beam (extended mix)
WIDTH2 = (0.5, 0.0, 1.5)           # ... and their second points' Gaussian widths, as shares of the first points'
SLAB_C2 = (1e-8, 1e-8, 1e-8)       # the spike-and-slab test's variances
SLAB_K4 = (5e-15, -5e-17, 5e-15)   # ... fourth cumulants (excess kurtosis 50, -0.5 and 50)
SLAB_FAR = (True, True, False)     # ... and the rays beyond the reach
ALPHA = (0.9, 1.3)    # ... the range of the edges' factors on the strain (Hybrid2.set_dec)
BETA = 0.1            # ... and their factor on the trace
Z_MAX = 8.0           # the quadrature's range, in the Gaussian's standard deviations
Z_POINTS = 1601       # ... and its points
QUAD_TOL = 1e-4       # ... and the agreement with the model's spectra, relative to the largest Bragg part
FD_STEP = 1e-7        # the central differences' step in strain (and in Angstrom for the lattice parameter)
FD_TOL = 1e-5         # ... and their agreement, relative to the derivative's largest value
ROUTE_TOL = 1e-5      # the fit test: a one-point model's data loss against the Gaussian's (float32 spectra)
GAP_UE = 0.01         # ... the moments' mean against the fit's ray strain (micro-strain RMS)
CLOSED_TOL = 1e-4     # ... and the closed-form ray Jacobian against forward mode, relative to the largest value
PLAN_RAYS = 4000      # the plan tests' rays, in PLAN_VIEWS views taken in turn
PLAN_VIEWS = 8
PLAN_FAR = 2          # ... the rays moved far from the others
PLAN_FAR_STRAIN = 1e-2   # ... by this strain along the beam
PLAN_STRAIN = 1e-3    # ... the other rays' strain scale
PLAN_SPREAD = 2e-4    # ... the largest standard deviation of a ray's strain
PLAN_TOL = 1e-12      # ... the planned spectra and derivatives against the unplanned ones, relative to their largest
PLAN_AD_TOL = 1e-9    # ... and the floor case's derivatives against forward mode through the unplanned spectra
TEX_BASIS = 3         # the basis functions of the texture weights that test_twice_repeats_views repeats


def _moments(x, wt):
    """The central moments 2, 3 and 4 of the values x (rows, k) with the weights wt (rows, k)."""
    wt = wt / wt.sum(1, keepdim=True)
    m = (wt * x).sum(1, keepdim=True)
    return [(wt * (x - m) ** k).sum(1) for k in (2, 3, 4)]


def test_parameters_give_the_moments():
    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn(DISTS, POINTS, generator=gen, dtype=torch.float64) * FIELD
    wt = torch.rand(DISTS, POINTS, generator=gen, dtype=torch.float64) ** 3
    c2, c3, c4 = _moments(x, wt)
    live = torch.ones(DISTS, dtype=torch.bool)
    p, d1, d2, s, v, far = mix_parameters(c2, c3, c4 - 3 * c2 * c2, live)
    keep = ~far
    q = 1 - p
    got = [p * d1 + q * d2, p * d1 ** 2 + q * d2 ** 2 + s * s, p * d1 ** 3 + q * d2 ** 3,
           p * d1 ** 4 + q * d2 ** 4 + 6 * s * s * (p * d1 ** 2 + q * d2 ** 2) + 3 * s ** 4]
    want = [torch.zeros_like(c2), c2, c3, c4]
    for k, (a, b) in enumerate(zip(got, want)):
        err = float(((a - b).abs() / c2 ** ((k + 1) / 2))[keep].max())
        assert err < PARAM_TOL, (k, err)
    assert float(far.double().mean()) < 0.05
    assert bool(((v >= 0) & (v <= c2 * (1 + PARAM_TOL)) & (p > 0) & (p <= 1)).all())


def test_parameters_on_flat_and_far_rays():
    c2 = torch.tensor([1e-8, 1e-8, 0.0, 1e-8], dtype=torch.float64)
    k3 = torch.tensor([0.0, 1e-30, 0.0, 0.0], dtype=torch.float64)
    k4 = torch.tensor([0.0, 5e-16, 0.0, 0.0], dtype=torch.float64)
    live = torch.tensor([True, True, True, False])
    p, d1, d2, s, v, far = mix_parameters(c2, k3, k4, live)
    assert float(s[0]) == pytest.approx(1e-4) and float(v[0]) < PARAM_TOL * float(c2[0])   # a Gaussian ray stays one
    assert bool(far[1]) and float(p[1]) == 1.0 and float(s[1]) == pytest.approx(1e-4)  # a far point: the Gaussian
    assert float(s[2]) == 0.0 and float(s[3]) == 0.0 and not bool(far[3])


def _sphere(n, R):
    c = (n - 1) / 2
    ax = torch.arange(n, dtype=torch.float64) - c
    Y, X, Z = torch.meshgrid(ax, ax, ax, indexing='ij')
    r = (Y ** 2 + X ** 2 + Z ** 2).sqrt()
    return (R + 0.5 - r).clamp(0, 1).float(), (Y, X, Z)


def _ray_sums(proj, V, E, w_ray, columns=N ** 3):
    """Each ray's mean and central moments 2, 3 and 4 of the strain along the beam, its projected volume fraction, and
    the products (rays, voxels) of proj's matrix with V and of the rays' strains at each voxel, all summed in
    float64 from proj's matrix. The matrix is built from the projections of unit volumes, columns at a time."""
    I = torch.eye(N ** 3).reshape(N, N, N, N ** 3)
    A = torch.cat([proj.with_q(I[..., i:i + columns].shape[-1]).fwd(I[..., i:i + columns])
                   for i in range(0, N ** 3, columns)], 1).double()
    Av = A * V.reshape(-1).double()[None]
    b = w_ray.double() @ E[..., 0, :].reshape(-1, 6).double().T                      # each ray's strain at each voxel
    Wr = Av.sum(1)
    m = (Av * b).sum(1) / Wr.clamp_min(DIV_FLOOR)
    cm = [((Av * (b - m[:, None]) ** k).sum(1) / Wr.clamp_min(DIV_FLOOR)) for k in (2, 3, 4)]
    return m, cm, Wr, Av, b


def test_moments_match_ray_sums():
    V, (Y, X, Z) = _sphere(N, RADIUS)
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    rt = RayTraced(base, points=2, cut=V)
    gen = torch.Generator().manual_seed(SEED)
    E = torch.stack([MEAN_STRAIN + FIELD * (torch.sin(0.4 * Y + c) * torch.cos(0.3 * X - c) + 0.3 * Z / N)
                     + 0.3 * FIELD * torch.randn(N, N, N, generator=gen, dtype=torch.float64)
                     for c in range(6)], -1).float()[..., None, :]                   # (n, n, n, 1, 6)
    w = torch.as_tensor(base.strain_weights(), dtype=torch.float32)                  # (views, 6)
    per_view = sum(base.counts) // w.shape[0]
    assert per_view * w.shape[0] == sum(base.counts)
    w_ray = w.repeat_interleave(per_view, 0)
    fit = types.SimpleNamespace(W=rt.fwd(V[..., None]))
    tf = types.SimpleNamespace(V=V[..., None], E=E, R=1, C=6, w_ray=w_ray, proj=rt, fit=fit)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FallbackWarning)                              # the traced matrices: no fallback
        got = ray_moments(tf, trace=True)
    m, want, Wr, Av, b = _ray_sums(rt, V, E, w_ray)
    live = (Wr > EPS_W_MIN) & (want[0] > (SPREAD_MIN * FIELD) ** 2)                # rays that see a spread
    assert int(live.sum()) > live.numel() // 4
    c2 = want[0][live]
    assert float((got['mean'][:, 0][live] - m[live]).abs().max()) < MOMENT_TOL * float(c2.sqrt().min())
    for k, name in enumerate(('c2', 'c3', 'c4')):
        err = float(((got[name][:, 0][live] - want[k][live]).abs() / c2 ** ((k + 2) / 2)).max())
        assert err < MOMENT_TOL, (name, err)
    t = E[..., 0, :NORMALS].reshape(-1, NORMALS).double().sum(1)[None]              # each voxel's trace
    mt = (Av * t).sum(1) / Wr.clamp_min(DIV_FLOOR)
    cov = (Av * (b - m[:, None]) * (t - mt[:, None])).sum(1) / Wr.clamp_min(DIV_FLOOR)
    vt = (Av * (t - mt[:, None]) ** 2).sum(1) / Wr.clamp_min(DIV_FLOOR)
    bound = (vt[live] / c2).sqrt()
    err = float(((got['bt'][:, 0][live] - cov[live] / c2).abs() / bound).max())
    assert err < MOMENT_TOL, ('bt', err)
    assert float((got['r2'][:, 0][live] - cov[live] ** 2 / (c2 * vt[live])).abs().max()) < MOMENT_TOL
    plain = ray_moments(tf)
    assert 'bt' not in plain and torch.equal(plain['c4'], got['c4'])


def test_moments_without_float64_matrices():
    """A projector without float64 matrices gives the moments from its float32 projections, with a warning."""
    V, (Y, X, Z) = _sphere(N, RADIUS)
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    gen = torch.Generator().manual_seed(SEED)
    E = torch.stack([MEAN_STRAIN + FIELD * torch.sin(0.4 * Y + c) * torch.cos(0.3 * X - c)
                     + 0.3 * FIELD * torch.randn(N, N, N, generator=gen, dtype=torch.float64)
                     for c in range(6)], -1).float()[..., None, :]
    w = torch.as_tensor(base.strain_weights(), dtype=torch.float32)
    w_ray = w.repeat_interleave(sum(base.counts) // w.shape[0], 0)
    tf = types.SimpleNamespace(V=V[..., None], E=E, R=1, C=6, w_ray=w_ray, proj=base,
                               fit=types.SimpleNamespace(W=base.fwd(V[..., None])))
    with pytest.warns(FallbackWarning, match='float32'):
        got = ray_moments(tf)
    m, want, Wr, _, _ = _ray_sums(base, V, E, w_ray, BUILD_COLUMNS)
    live = got['live'][:, 0]
    assert bool(live.any()) and bool((Wr[live] > EPS_W_MIN).all())
    for k, name in enumerate(('c2', 'c3', 'c4')):
        ref = want[k][live]
        assert float((got[name][:, 0][live] - ref).abs().max()) < FLOAT32_TOL * float(ref.abs().max()), name


def _quadrature(M, g, eps, parts, bt=None):
    """The sharp-edge spectra (rays, K) averaged by quadrature over the distribution that parts gives: a list of
    (probability, offset, Gaussian width), each (rays, 1). With bt (rays, 1), each part's offset also moves the trace
    (eps's second column) by bt times the offset."""
    z = torch.linspace(-Z_MAX, Z_MAX, Z_POINTS, dtype=torch.float64)
    wz = torch.exp(-0.5 * z * z); wz = wz / wz.sum()
    ref = []
    for i in range(eps.shape[0]):
        out = 0
        for prob, off, width in parts:
            e_i = eps[i][None].repeat(len(z), 1)
            e_i[:, 0] += float(off[i, 0]) + float(width[i, 0]) * z
            if bt is not None:
                e_i[:, 1] += float(bt[i, 0]) * float(off[i, 0])
            out = out + float(prob[i, 0]) * (wz @ M.spectra(g, e_i)[:, 0])
        ref.append(out)
    return torch.stack(ref)


def _model(extended=False):
    """A bcc model with edge factors, the test rays' mean strains and traces, and their MixSpread. With extended, the
    mix also moves each ray's trace (SLOPES) and gives its second point its own width (WIDTH2)."""
    lam = np.linspace(*LAM[:2], LAM[2])
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (A_FE * (1 - A_RANGE), A_FE * (1 + A_RANGE)))], n_contam=2,
                device='cpu')
    M.dt = torch.float64
    g = torch.zeros(M.n_global, dtype=torch.float64)
    g[M.res_sl[0]:M.res_sl[1]] = torch.tensor(KERNEL, dtype=torch.float64)
    sl = M.slices[0]
    g[sl['a']] = A_FE
    g[sl['h'][0]:sl['h'][1]] = HEIGHT
    n_e = int(M.mats[0]['ns'].numel())
    M.set_dec(0, torch.linspace(*ALPHA, n_e, dtype=torch.float64), torch.full((n_e,), BETA, dtype=torch.float64))
    sd = torch.tensor(SPREADS, dtype=torch.float64)
    k3 = torch.tensor(SKEWS, dtype=torch.float64) * sd ** 3
    k4 = torch.tensor(KURTS, dtype=torch.float64) * sd ** 4
    p, d1, d2, s, _, far = mix_parameters(sd ** 2, k3, k4, torch.ones(len(SPREADS), dtype=torch.bool))
    assert not bool(far.any())
    p, d1, d2, s = p[:, None], d1[:, None], d2[:, None], s[:, None]
    if extended:
        bt = torch.tensor(SLOPES, dtype=torch.float64)[:, None]
        mix = MixSpread(p, d1, d2, s, bt, s * torch.tensor(WIDTH2, dtype=torch.float64)[:, None])
    else:
        mix = MixSpread(p, d1, d2, s)
    eps = torch.tensor(MEANS, dtype=torch.float64)
    return M, g, eps, mix


@pytest.mark.parametrize('extended', (False, True))
def test_spectra_are_the_model_distribution_s(extended):
    M, g, eps, mix = _model(extended)
    got = M.spectra(g, eps, sd=mix)[:, 0]
    ref = _quadrature(M, g, eps, [(mix.p, mix.d1, mix.s), (1 - mix.p, mix.d2, mix.s2)], mix.bt)
    assert float((got - ref).abs().max()) < QUAD_TOL * float(ref.abs().max())     # the smooth terms are zero
    if extended:
        plain = _quadrature(M, g, eps, [(mix.p, mix.d1, mix.s), (1 - mix.p, mix.d2, mix.s2)])
        assert float((got - plain).abs().max()) > QUAD_TOL * float(ref.abs().max())   # the trace's move shows


@pytest.mark.parametrize('extended', (False, True))
def test_derivatives_against_central_differences(extended):
    M, g, eps, mix = _model(extended)
    mu, de, dt = M.spectra_de(g, eps, 0, None, mix)
    assert torch.allclose(mu, M.spectra(g, eps, sd=mix)[:, 0], rtol=0, atol=1e-12 * float(mu.abs().max()))
    for col, d in ((0, de), (1, dt)):
        h = torch.zeros_like(eps); h[:, col] = FD_STEP
        fd = (M.spectra(g, eps + h, sd=mix) - M.spectra(g, eps - h, sd=mix))[:, 0] / (2 * FD_STEP)
        assert float((d - fd).abs().max()) < FD_TOL * float(d.abs().max()), col
        tg = torch.zeros_like(eps); tg[:, col] = 1
        _, jv = torch.func.jvp(lambda e_: M.spectra(g, e_, sd=mix), (eps,), (tg,))
        assert float((jv[:, 0] - fd).abs().max()) < FD_TOL * float(d.abs().max()), col
    mu_a, da = M.spectra_da(g, eps, 0, None, mix)
    assert torch.allclose(mu_a, mu, rtol=0, atol=1e-12 * float(mu.abs().max()))
    ia = M.slices[0]['a']
    ga, gb = g.clone(), g.clone(); ga[ia] += FD_STEP; gb[ia] -= FD_STEP
    fd = (M.spectra(ga, eps, sd=mix) - M.spectra(gb, eps, sd=mix))[:, 0] / (2 * FD_STEP)
    assert float((da - fd).abs().max()) < FD_TOL * float(da.abs().max())
    assert M.spectra_de(g, eps, 0, None, mix, with_sd=True)[3] is None


@pytest.mark.parametrize('extended', (False, True))
def test_edge_terms_are_weighted(extended):
    M, g, eps, mix = _model(extended)
    got = M.edge_terms(g, eps, 0, mix)
    a = M.edge_terms(g, _shifted(eps, mix.d1, 1, mix.bt), 0, mix.s)
    b = M.edge_terms(g, _shifted(eps, mix.d2, 1, mix.bt), 0, mix.s2)
    p = mix.p[:, 0, None, None]
    assert torch.allclose(got, p * a + (1 - p) * b, rtol=1e-12, atol=0)
    assert float((a - b).abs().max()) > 0


def test_spike_and_slab_gives_the_moments():
    c2 = torch.tensor(SLAB_C2, dtype=torch.float64)
    k4 = torch.tensor(SLAB_K4, dtype=torch.float64)
    far = torch.tensor(SLAB_FAR)
    gen = torch.Generator().manual_seed(SEED)
    p, d1, d2, s = (torch.rand(len(SLAB_FAR), generator=gen, dtype=torch.float64) for _ in range(4))   # any model
    q, e1, e2, s1, s2 = spike_and_slab(c2, k4, far, p, d1, d2, s)
    use = far & (k4 > 0)
    var = q * s1 ** 2 + (1 - q) * s2 ** 2
    k4_got = 3 * (q * s1 ** 4 + (1 - q) * s2 ** 4) - 3 * var ** 2
    assert torch.allclose(var[use], c2[use], rtol=PARAM_TOL, atol=0)
    assert torch.allclose(k4_got[use], k4[use], rtol=PARAM_TOL, atol=0)
    assert bool((s2[use] == 0).all() & (e1[use] == 0).all() & (e2[use] == 0).all())
    for a, b in ((q, p), (e1, d1), (e2, d2), (s1, s), (s2, s)):                     # the other rays keep their model
        assert torch.equal(a[~use], b[~use])


def test_fit_routes_through_the_model():
    from test_hsnt_spread_gradient import _fit                       # a small fit with the edge spread
    tf = _fit(); fit = tf.fit
    gauss = float(tf.data_loss(tf.V, tf.E))
    one = torch.ones_like(fit.eps_sd); nil = torch.zeros_like(fit.eps_sd)
    fit.eps_sd = fit.eps_sd.clone()                                  # a new spread, as each refresh makes
    fit.eps_mix = MixSpread(one, nil, nil, fit.eps_sd)               # one point: the Gaussian
    assert abs(float(tf.data_loss(tf.V, tf.E)) - gauss) < ROUTE_TOL * abs(gauss)
    tf.edge_mix = True
    tf.refresh_spread()
    assert tf.mix_stats['refreshes'] == 1 and tf.mix_stats['mean_gap_ue'] < GAP_UE
    mixed = float(tf.data_loss(tf.V, tf.E))
    assert math.isfinite(mixed) and mixed != gauss
    cache = fit._state(fit.g)
    sl = next(iter(fit.chunks()))
    fit.closed_form_strain = True
    closed = fit.ray_jacobian(sl, cache)[0]
    fit.closed_form_strain = False
    forward = fit.ray_jacobian(sl, cache)[0]
    assert float((closed - forward).abs().max()) < CLOSED_TOL * float(forward.abs().max())
    spread, blocks = [], []
    with pytest.warns(FallbackWarning, match='two-point model'):
        fit.ray_system(sl, cache, spread=spread, spread_fisher=blocks)
    assert spread == [None] and blocks == [None]
    tf.edge_mix_trace = True                                         # no anisotropy: the trace is not used
    with pytest.warns(FallbackWarning, match='no elastic anisotropy'):
        tf.refresh_spread()
    assert fit.eps_mix.bt is None and 'trace_r2' not in tf.mix_stats
    n_e = int(fit.M.mats[0]['ns'].numel())
    dev = fit.g.device
    fit.M.set_dec(0, torch.linspace(*ALPHA, n_e, dtype=torch.float64, device=dev),
                  torch.full((n_e,), BETA, dtype=torch.float64, device=dev))
    tf.sync(); tf.refresh_spread()
    assert tf.anisotropic and fit.eps.shape[1] == 2 and fit.eps_mix.bt is not None
    assert 0 <= tf.mix_stats['trace_r2'] <= 1
    traced = float(tf.data_loss(tf.V, tf.E))
    tf.edge_mix_trace = False; tf.refresh_spread()
    assert fit.eps_mix.bt is None and traced != float(tf.data_loss(tf.V, tf.E)) and math.isfinite(traced)
    tf.edge_mix_trace = True; tf.refresh_spread()
    cache = fit._state(fit.g)
    fit.closed_form_strain = True
    closed = fit.ray_jacobian(sl, cache)[0]
    fit.closed_form_strain = False
    forward = fit.ray_jacobian(sl, cache)[0]
    assert float((closed - forward).abs().max()) < CLOSED_TOL * float(forward.abs().max())
    tf.edge_mix_fallback = 'scale'; tf.refresh_spread()
    assert tf.mix_stats['fallback'] == 'scale' and math.isfinite(float(tf.data_loss(tf.V, tf.E)))
    tf.edge_mix_fallback = 'neither'
    with pytest.raises(ValueError, match='edge_mix_fallback'):
        tf.refresh_spread()
    tf.edge_mix_fallback = 'gauss'; tf.edge_mix = False; tf.refresh_spread()
    assert fit.eps_mix is None and fit.eps_sd is not None                 # off again: the Gaussian alone


def _plan_model(floor):
    """A small bcc model with a cubic4 texture and PLAN_RAYS rays with a MixSpread, after the lean_syncs test
    (test_hsnt_strain.py, _lean_fit). PLAN_FAR rays lie PLAN_FAR_STRAIN from the others. With floor, view 0's texture
    term reaches CUBIC4_FLOOR. Returns the model, its parameters, the rays' strains, views and mix."""
    lam = np.linspace(1.6, 4.4, 400)
    M = Hybrid2(lam, np.full_like(lam, 50.0), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=5,
                n_contam=1, device='cpu', dtype=torch.float64, shape_model='cubic4', texture_basis=1)
    gen = torch.Generator().manual_seed(SEED)
    g = torch.zeros(M.n_global, dtype=torch.float64)
    sl = M.slices[0]; ne = sl['h'][1] - sl['h'][0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3 + 0.1 * torch.rand(ne, generator=gen, dtype=torch.float64)
    g[sl['c'][0]] = 0.2
    g[M.res_sl[0]:M.res_sl[1]] = torch.tensor([0.0, 0.001, 0.002, 0.0, 0.1, 0.02, 0.0, 0.0], dtype=torch.float64)
    d = torch.randn(PLAN_VIEWS, 3, generator=gen, dtype=torch.float64)
    M.view_dirs = (d / d.norm(dim=1, keepdim=True)).numpy()
    if floor:   # the lean_syncs test's texture: its term is -3 in view 0 and small in the others
        Y = harmonics4(torch.as_tensor(M.view_dirs))
        target = torch.tensor([-3.0, 0.1, 0.2, -0.1, 0.0, 0.1, -0.2, 0.3], dtype=torch.float64)
        g[sl['x'][0]:sl['x'][1]] = torch.linalg.pinv(Y) @ target
    else:
        g[sl['x'][0]:sl['x'][1]] = 0.05 * torch.randn(sl['x'][1] - sl['x'][0], generator=gen, dtype=torch.float64)
    P = PLAN_RAYS
    views = torch.arange(P) % PLAN_VIEWS
    eps = PLAN_STRAIN * torch.randn(P, 1, generator=gen, dtype=torch.float64)
    eps[:PLAN_FAR] += PLAN_FAR_STRAIN
    sd = PLAN_SPREAD * (0.5 + 0.5 * torch.rand(P, generator=gen, dtype=torch.float64))
    k3 = torch.randn(P, generator=gen, dtype=torch.float64) * sd ** 3
    k4 = 3 * torch.rand(P, generator=gen, dtype=torch.float64) * sd ** 4
    p, d1, d2, s, _, _ = mix_parameters(sd ** 2, k3, k4, torch.ones(P, dtype=torch.bool))
    return M, g, eps, views, MixSpread(p[:, None], d1[:, None], d2[:, None], s[:, None])


def _unplanned(M, g, eps, views, mix, fn, *args):
    """The model's function fn ('spectra', 'spectra_da' or 'spectra_de') of each point without a plan, mixed as the
    MixSpread mixes them. args go between the strains and the views (the material for spectra_da and spectra_de)."""
    f = getattr(M, fn)
    (e1, s1), (e2, s2) = mix.points(eps, M.R)
    if fn == 'spectra':
        return _mix(mix.p, f(g, e1, views, None, s1, None), f(g, e2, views, None, s2, None))
    a, b = f(g, e1, *args, views, s1, None), f(g, e2, *args, views, s2, None)
    return None if a is None or b is None else tuple(_mix(mix.p[:, 0], x, y) for x, y in zip(a, b))


def _close(got, ref, tol):
    """Returns True when got is within tol times ref's largest absolute value of ref everywhere."""
    return float((got - ref).abs().max()) <= tol * float(ref.abs().max())


@pytest.mark.parametrize('floor', (False, True))
def test_point_plans_change_only_rounding(floor):
    """The point plans split off the far rays and, with floor, the rays of view 0, and the spectra stay the same."""
    M, g, eps, views, mix = _plan_model(floor)
    ref = _unplanned(M, g, eps, views, mix, 'spectra')
    assert M.mix_window_stats() is None
    got = M.spectra(g, eps, views, sd=mix)
    assert _close(got, ref, PLAN_TOL)
    st = M.mix_window_stats()
    assert st['calls'] == 1 and st['rays'] == 2 * PLAN_RAYS                # one plan over both points' rays
    assert st['beyond'] >= 2 * PLAN_FAR and st['bulk'] < st['wide']
    if floor:   # the floor rays are view 0's, at both points
        assert st['floor_calls'] == 1 and st['floor_call_rays'] == 2 * PLAN_RAYS
        assert st['floor_rays'] == 2 * int((views == 0).sum())
    else:
        assert st['floor_calls'] == 0 and st['floor_rays'] == 0
    assert M.mix_window_stats() is None                                     # reading the counts clears them


@pytest.mark.parametrize('floor', (False, True))
def test_point_plans_keep_the_derivatives(floor):
    """The planned closed-form derivatives equal the unplanned ones. With floor, the unplanned path gives none (it
    leaves those rays to forward mode), so they are compared with forward mode through the unplanned spectra."""
    M, g, eps, views, mix = _plan_model(floor)
    mu, de, _ = M.spectra_de(g, eps, 0, views, mix)
    mu_a, da = M.spectra_da(g, eps, 0, views, mix)
    ref_de, ref_da = (_unplanned(M, g, eps, views, mix, fn, 0) for fn in ('spectra_de', 'spectra_da'))
    if not floor:
        assert _close(mu, ref_de[0], PLAN_TOL) and _close(de, ref_de[1], PLAN_TOL)
        assert _close(mu_a, ref_da[0], PLAN_TOL) and _close(da, ref_da[1], PLAN_TOL)
        return
    assert ref_de is None and ref_da is None
    spec = lambda g_, e_: _unplanned(M, g_, e_, views, mix, 'spectra')[:, 0]
    _, jv = torch.func.jvp(lambda e_: spec(g, e_), (eps,), (torch.ones_like(eps),))
    assert _close(mu, spec(g, eps), PLAN_TOL) and _close(de, jv, PLAN_AD_TOL)
    ta = torch.zeros_like(g); ta[M.slices[0]['a']] = 1
    _, ja = torch.func.jvp(lambda g_: spec(g_, eps), (g,), (ta,))
    assert _close(mu_a, spec(g, eps), PLAN_TOL) and _close(da, ja, PLAN_AD_TOL)


def test_twice_repeats_views():
    """_twice repeats the views, and a RayTexture's views and basis weights, for both points of the mix."""
    v = torch.arange(PLAN_VIEWS)
    Q = torch.rand(PLAN_VIEWS, TEX_BASIS, dtype=torch.float64)
    assert _twice(None) is None and torch.equal(_twice(v), torch.cat([v, v]))
    t = _twice(RayTexture(v, [Q, None]))
    assert isinstance(t, RayTexture) and torch.equal(t.views, torch.cat([v, v]))
    assert torch.equal(t.Q[0], torch.cat([Q, Q])) and t.Q[1] is None
