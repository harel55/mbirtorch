"""Tests of the volume step with surface planes (mbirtorch.hsnt.strain.volume), on a small tilted ellipsoid with noise-free data."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.balanced_strain import BalancedStrain
from mbirtorch.hsnt.strain.geometry import directions_from_weights
from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced
from mbirtorch.hsnt.strain.placement import Placement
from mbirtorch.hsnt.strain.raytrace import cut_mask
from mbirtorch.hsnt.strain.tomo import DetectorSubRays, TomoFit
from mbirtorch.hsnt.strain.volume import VolumeStep

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

DEV = torch.device('cuda')
N, BINS, DOSE, CHIPS = 16, 60, 1e5, 2
ANGLES = np.linspace(0, np.pi, 12, endpoint=False)
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25), (1.0, -0.7, 0.5)), ((1, 2, 0), (1, 1, 1), (0.0, 0.4, -0.3), (1.5, -1.0, 0.5)),
          ((2, 0, 1), (1, 1, 1), (0.2, 0.1, 0.0), (-1.0, 0.5, 0.8))]


def ellipsoid(grow=0.0):
    """The volume fractions (n, n, n) of an ellipsoid with three different half axes, each longer by grow."""
    p = (torch.arange(8 * N, dtype=torch.float32, device=DEV) + 0.5) / 8 - N / 2
    y, x, z = p[:, None, None] - 0.7, p[None, :, None] + 0.4, p[None, None, :]
    a, b, c = 0.8 * y + 0.6 * x, 0.8 * x - 0.6 * y, z
    inside = (a ** 2 / (5.6 + grow) ** 2 + b ** 2 / (4.6 + grow) ** 2 + c ** 2 / (3.7 + grow) ** 2 < 1).float()
    return inside.reshape(N, 8, N, 8, N, 8).mean((1, 3, 5))


def scene(places=False, gain=False, textured=False):
    """Returns a VolumeStep whose fit is at the truth and holds noise-free data, with the true volume fractions. textured gives every voxel a texture and
    the metal elastic anisotropy, as the compiled passes need them."""
    V = ellipsoid()
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=0 if textured else 1, device=DEV, dtype=torch.float32,
                **(dict(shape_model='cubic468', texture_basis=39) if textured else {}))
    if textured:
        count = len(M.mats[0]['ns'])
        M.set_dec(0, np.linspace(0.85, 1.15, count), np.linspace(-0.05, 0.05, count))
    g, sl = torch.zeros(M.n_global, dtype=torch.float64, device=DEV), M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 1, [0.4, -0.3, 0.1], False, 2, sub_rays=False)
    P = sum(base.counts)
    fit = FitB(M, torch.ones(P, M.K, device=DEV), g, torch.ones(P, 1, device=DEV), torch.zeros(M.J, M.K, device=DEV), eps=torch.zeros(P, 1 + textured, device=DEV), chunk=4096)
    x = (torch.arange(N, dtype=torch.float32, device=DEV) - (N - 1) / 2) / N
    y, x, z = torch.meshgrid(x, x, x, indexing='ij')
    E = 1e-3 * torch.stack([4 * x * y, 6 * z * z - 3 * x, 3 * y + 2 * x * z, 5 * x * x - y, 4 * y * z + x, 3 * z - 5 * x * y], -1)[..., None, :]
    if textured:
        weights = base.strain_weights()
        M.view_dirs = directions_from_weights(np.asarray(weights))
        fit.ray_view = torch.arange(len(weights), device=DEV).repeat_interleave(P // len(weights))
    tf = TomoFit(fit, base, V[..., None].clone(), E, weights=torch.as_tensor(base.strain_weights(), device=DEV), elastic=[(211e9, 0.29)], density_smooth=True)
    tf.density_relative = True
    tf.set_density_rel(1.0)                              # a weak prior, so that the data decide
    tf.set_transmission_average(2)
    tf.proj = FastTraced(tf.proj, cut=V)
    if textured:
        tf.set_texture_voxels()
        tf.Tx = 0.2 * torch.randn(tf.Tx.shape, generator=torch.Generator().manual_seed(2)).to(tf.Tx)
    if places:
        tf.proj.set_chip_moves(np.zeros((len(MOUNTS), CHIPS, CHIPS, 2)))
    tf.edge_spread = tf.edge_skew = True
    if gain:
        view, pixel = np.divmod(np.arange(P), N * N)
        fit.set_detector_gain(view, pixel, sum(p.V for _, p in base.parts), N * N)
    strain = BalancedStrain(tf, 1.0)
    volume = VolumeStep(strain, placement=Placement(strain, chips='shared') if places else None)
    strain.start()
    tf.refresh_spread()
    cache = fit._state(fit.g)
    with torch.no_grad():
        fit.T = torch.cat([fit.group_mean(fit.mean(s, fit.g, None, fit.f, None, cache)[0]) for s in fit.chunks()])
    return volume, V


def start_from(volume, V):
    """Puts the volume fractions V into the fit."""
    volume.tf.V = V[..., None].clone()
    volume._use(volume.projector(volume.tf.V))


def objective(volume):
    tf = volume.tf
    return float(tf.data_loss()) + tf._dens_prior_value(tf.V) + float(tf.fit.penalties())


def off(volume, V):
    """The RMS error of the volume fractions, over the voxels that hold material in the truth. The data hold only the product of the fractions'
    common scale and the metal's attenuation, so the fractions are scaled to the truth first."""
    now = volume.tf.V[..., 0]
    now = now * (now * V).sum() / now.pow(2).sum()
    return float((now - V)[V > 0].pow(2).mean().sqrt())


def test_the_steps_find_the_true_volume():
    volume, V = scene()
    start_from(volume, 0.95 * ellipsoid(0.5))
    error, before = off(volume, V), objective(volume)
    for _ in range(20):
        now = objective(volume)
        _, fell = volume.step()
        assert fell >= 0
        assert objective(volume) <= now
    assert objective(volume) < 1e-3 * before
    assert off(volume, V) < 0.35 * error


def test_a_step_reports_what_it_left_in_the_fit():
    volume, V = scene()
    start_from(volume, 0.98 * ellipsoid(0.2))
    volume._use(volume.projector(volume.tf.V))
    before = objective(volume)
    _, fell = volume.step()
    assert before - objective(volume) == pytest.approx(fell, rel=1e-4)
    length, decrease, said = volume.last['trials'][0]
    assert 0.5 < decrease / said < 1.5                   # the model holds near the solution
    assert volume.last['limited'] >= 0 and volume.last['free'] > 0


def test_the_projector_cuts_the_surface_alone():
    volume, V = scene()
    dip = V.clone()
    dip[N // 2, N // 2, N // 2] = 0.9                    # an inner voxel with less material: a density, not a plane
    dip[N // 2 + 1, N // 2, N // 2] = 1.2
    proj = volume.projector(dip[..., None])
    cut = cut_mask(proj.cut)
    assert not cut[N // 2, N // 2, N // 2] and proj.cut[N // 2, N // 2, N // 2] == 1
    assert bool(proj.even[N // 2 + 1, N // 2, N // 2])
    assert bool(cut[(V > 0.2) & (V < 0.8)].all())
    assert bool(proj.support[V > 0].all()) and int(proj.support.sum()) > int((V > 0).sum())


def test_the_volume_stays_within_its_bounds_and_limits():
    volume, V = scene()
    start_from(volume, 0.95 * ellipsoid(0.5))
    tf = volume.tf
    for _ in range(3):
        old, limit = tf.V.clone(), None if volume._limit is None else volume._limit.clone()
        near = volume._surface(old)[1]
        volume.step()
        change = (tf.V - old)[..., 0].abs()
        assert float(tf.V.min()) >= 0 and float(tf.V.max()) <= tf.v_max
        if limit is not None:
            assert bool((change <= limit + 1e-6)[near].all())


def test_the_gain_follows():
    """A detector gain and a change of the spectrum that the fit does not know at the start come back with the volume."""
    volume, V = scene(gain=True)
    fit = volume.tf.fit
    dg = fit.detector_gain
    log = 0.02 * torch.randn(dg['c'].shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(DEV)
    fit.T = fit.T * torch.exp(log.reshape(-1)[dg['view']])[:, None].to(fit.T.dtype)
    volume.tf.detector_gain_step()
    start_from(volume, 0.95 * ellipsoid(0.3))
    before = objective(volume)
    dg['c'] = torch.zeros_like(log)
    dg['gain'] = torch.ones_like(dg['gain'])
    for _ in range(12):
        volume.step()
    assert objective(volume) < 0.02 * before
    assert float((dg['c'] - log).std()) < 0.2 * float(log.std())


def test_the_mounts_and_chips_follow():
    """The shifts and offsets come back with the volume. The same rounds end higher when the places take only steps of their own."""
    ends = []
    for follow in (True, False):
        volume, V = scene(places=True)
        place = volume.placement
        m = 0.1 * (2 * torch.rand(place.n, generator=torch.Generator().manual_seed(0), dtype=torch.float64) - 1).to(DEV)
        truth = place.state()
        place.install(place.after(truth, m))
        start_from(volume, 0.97 * ellipsoid(0.2))
        before = objective(volume)
        for _ in range(6):
            place.step()                                 # it makes the derivatives that the volume step needs
            if not follow:
                place.slopes = None
            volume.step()
        ends.append(objective(volume))
        if follow:
            assert max(abs(a - b) for x, y in zip(place.state()[0], truth[0]) for a, b in zip(x[3:], y[3:])) < 0.02
    assert ends[0] < 2e-3 * before
    assert ends[0] < 0.7 * ends[1]


def test_the_chips_stay_when_their_step_fails():
    """A chip slope that points the wrong way makes the first trial fail. The step is then taken without the chips."""
    volume, V = scene(places=True)
    place = volume.placement
    start_from(volume, 0.97 * ellipsoid(0.2))
    place.refresh()
    chips = torch.ones(place.n, device=DEV, dtype=torch.float64) - place.scans
    place.table = place.table * (1 - 1.9 * chips)        # the chips' derivatives with the wrong sign
    before = place.state()[1]
    _, fell = volume.step()
    assert fell > 0
    assert volume.last['chips_stayed'] and not place.chips_follow
    assert np.array_equal(place.state()[1], before)
    place.refresh()
    assert place.chips_follow


def test_the_density_prior_can_leave_the_surface_alone():
    """The prior's value, gradient and curvature leave out the pairs of a marked voxel. The others stay."""
    volume, V = scene()
    tf = volume.tf
    tf.set_density_rel(0.05)
    make = torch.Generator().manual_seed(4)
    V = V.double() + 0.05 * torch.rand(V.shape, generator=make, dtype=torch.float64).to(V.device)
    apart = torch.zeros(V.shape[:3], dtype=torch.bool, device=V.device)
    apart[N // 2] = True
    whole = tf._dens_prior_value(V)
    tf.density_apart = apart
    assert 0 < tf._dens_prior_value(V) < whole
    weights = tf._dens_wts(V)
    assert float(tf.dens_grad(V, weights)[N // 2].abs().max()) == 0 and float(tf.dens_diag(weights)[N // 2].max()) == 0
    step = 1e-5 * torch.randn(V.shape, generator=make, dtype=torch.float64).to(V.device)
    change = (tf._dens_prior_value(V + step) - tf._dens_prior_value(V - step)) / 2
    assert change == pytest.approx(float((tf.dens_grad(V, weights) * step).sum()), rel=1e-3)
    tf.density_apart = None
    assert tf._dens_prior_value(V) == whole
