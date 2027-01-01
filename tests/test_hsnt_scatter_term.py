"""Tests of the light of scattered neutrons: the Monte Carlo (mbirtorch.hsnt.strain.nvrtc_scatter) against two cases with a known answer, and the light's
place in a fit's model (mbirtorch.hsnt.strain.scatter_term)."""
import types

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain import compiled_fit, nvrtc_scatter, scatter_term
from mbirtorch.hsnt.strain.model import Hybrid2
from mbirtorch.hsnt.strain.scatter_term import AddedLight, ScatterTerm
from test_hsnt_volume import DEV, ellipsoid, objective, scene, start_from

SIDE, BINS = 8, 5
COEFFICIENTS = 39                     # of a texture with the degrees 4, 6 and 8
LAUNCHES = 6                          # of followed neutrons for each view
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')


# ---- the Monte Carlo
def plain_metal(bins, even, rest):
    """A metal without Bragg edges in the bins."""
    return dict(edges=np.array([1.0]), jumps=np.array([0.0]), response=np.array([[1.0, 0.0]]), rest=np.full(bins, rest), even=np.full(bins, even))


@GPU
def test_the_direct_beam():
    """Without collisions the light is the transmission of a slab, over the slab's own pixels."""
    n, wavelengths = 16, np.linspace(2.0, 3.0, 11)
    V = np.zeros((n, n, n))
    V[4:12, 5:9, 4:12] = 1.0                                                      # four voxels along the beam
    metal = plain_metal(len(wavelengths), 0.0, 0.2)
    metal['edges'] = np.array([1.99])
    light = nvrtc_scatter.ScatteredLight(V, None, wavelengths, 0.05, 2500.0, metal, rows=n)
    turn = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])           # the beam runs along x, the second axis
    image = light.view(turn, np.zeros(3), 0.0, 0.0, [5.0], [1], orders=(0, 0))[0].mean(-1)
    lit = image > 0.1                                                             # rounding puts a few neutrons just outside the slab
    assert int(lit.sum()) == 64
    assert torch.allclose(image[lit], torch.full((64,), float(np.exp(-0.8)), device=DEV), rtol=2e-2)


@GPU
def test_one_even_collision_in_a_small_sample():
    """A thin sample that scatters evenly sends the light of a point source to the detector."""
    n, distance, voxel, tau = 16, 1.0, 0.05, 0.01
    V = np.zeros((n, n, n))
    V[7:9, 7:9, 7:9] = 1.0
    wavelengths = np.linspace(2.0, 3.0, 11)
    metal = plain_metal(len(wavelengths), tau, tau)
    light = nvrtc_scatter.ScatteredLight(V, None, wavelengths, voxel, 1e9, metal, rows=n)
    image = light.view(np.eye(3), np.zeros(3), 0.0, 0.3, [distance], [1, 2, 3, 4], orders=(1, 1))[0].mean(-1).double().cpu().numpy()
    x = (np.arange(n) + 0.5 - n / 2) * voxel
    r2 = distance ** 2 + x[:, None] ** 2 + x[None, :] ** 2
    expected = 8 * tau * voxel ** 2 * distance / (4 * np.pi * r2 ** 1.5)          # eight voxels, each a point source
    assert np.allclose(image.sum(), expected.sum(), rtol=2e-2)
    assert np.abs(image / expected - 1).max() < 0.1


# ---- the light in the model
def term(data, texture=None):
    """A ScatterTerm of one view on a SIDE x SIDE detector whose fit holds only what the tests need."""
    part = types.SimpleNamespace(angles=np.zeros(1))
    proj = types.SimpleNamespace(_mp=types.SimpleNamespace(parts=[(None, part)], n=SIDE))
    fit = types.SimpleNamespace(_T=data.clone(), g=torch.zeros(3, dtype=torch.float64), device='cpu', M=types.SimpleNamespace(lam=torch.linspace(2.0, 4.0, BINS)))
    tf = types.SimpleNamespace(R=1, proj=proj, fit=fit, V=torch.ones(4, 4, 4, 1), fast=types.SimpleNamespace(added=None, extinction=None))
    tf.material_voxels = lambda V: V > 0
    if texture is not None:
        tf.Tx, tf._texture_coarse = texture, lambda Y: Y
    strain = types.SimpleNamespace(tf=tf, microstrain=0.0, centred=lambda: tf.E)
    return ScatterTerm(strain, [4.0], 0.044, 2500.0, 0.12)


def added(views=(2, 3), rows=4, distances=(4.0, 5.0), free=True):
    """An AddedLight with random light and random slopes, and the air mask that it was made with. Its float32 arithmetic is good to about 1e-6."""
    rng = torch.Generator().manual_seed(2)
    air = torch.rand(sum(views) * SIDE ** 2, generator=rng) > 0.5
    light = AddedLight(air, views, SIDE, rows, distances, free, 'cpu')
    table = lambda: 0.02 * torch.rand(sum(views) * rows ** 2, BINS, generator=rng)
    light.put(table(), table() if free else None)
    return light, air


def test_light_is_interpolated_between_the_squares():
    light, _ = added()
    squares = light.made.view(-1, light.rows, light.rows, BINS)
    whole = torch.nn.functional.interpolate(squares.permute(0, 3, 1, 2), size=(SIDE, SIDE), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).reshape(-1, BINS)
    pixels = torch.arange(len(whole))
    assert torch.allclose(light.light(pixels), whole, atol=1e-7)
    assert torch.allclose(light.light(pixels[5:9]), whole[5:9], atol=1e-7)


def test_the_air_is_found_in_parts(monkeypatch):
    """The pixels that see only air do not depend on how many pixels are read at a time, nor on the precision of the data."""
    views, side, bins = 3, 16, 5
    depth = torch.linspace(0, 2, side * side).repeat(views)
    data = torch.exp(-depth)[:, None].repeat(1, bins)
    data[7] = float('nan')
    whole = scatter_term.sees_air(data, views)
    assert whole.any() and not whole.all()
    monkeypatch.setattr(scatter_term, 'PIXELS_AT_ONCE', 100)
    assert torch.equal(scatter_term.sees_air(data, views), whole)
    assert torch.equal(scatter_term.sees_air(data.half(), views), whole)


def test_the_air_sets_the_level():
    light, air = added()
    whole = light.light(torch.arange(len(air))).view(-1, SIDE ** 2, BINS)
    for view, seen in enumerate(air.view(-1, SIDE ** 2)):
        share = light.share(torch.tensor([view * SIDE ** 2 + 3]))[0]
        assert torch.allclose(share, 1 / (1 + whole[view][seen].mean(0)), atol=1e-6)


@pytest.mark.parametrize('distances', [(4.0, 5.0), (4.0,)])
def test_slopes_are_the_models_derivatives(distances):
    """The model of the pixels changes with the strength of the light of each distance as slopes() says."""
    light, air = added(distances=distances)
    pixels, start = torch.arange(len(air)), light.at.clone()
    sent = 0.5 + 0.3 * torch.rand(len(air), BINS, generator=torch.Generator().manual_seed(5))
    model = lambda: (sent + light.light(pixels)) * light.share(pixels)
    made = light.slopes(pixels, model())
    assert made.shape == (len(air), len(distances), BINS)
    for k in range(len(distances)):
        ends = []
        for sign in (1, -1):
            at = start.clone()
            at[k] = -0.5 * (light.strength(start[k]) * (1 + sign * 0.1)).log()
            light.move(at)
            ends.append(model().double())
        size = float(light.strength(start[k]))
        assert torch.allclose(size * made[:, k].double(), (ends[0] - ends[1]) / 0.2, atol=2e-5)


def test_a_step_of_the_distance_is_bounded():
    light, _ = added(distances=(4.0,))
    step = lambda x: light.after(torch.tensor([x], dtype=torch.float64)).exp().item()
    assert step(-10.0) == pytest.approx(4.0 * scatter_term.DISTANCE_REACH) and step(10.0) == pytest.approx(4.0 / scatter_term.DISTANCE_REACH)
    assert step(0.01) == pytest.approx((4.0 ** -2 + 0.01) ** -0.5)
    light.least = torch.tensor([4.0], dtype=torch.float64).log()
    assert step(0.01) == pytest.approx(4.0)
    held, _ = added(free=False)
    assert held.unknowns == 0 and light.unknowns == 1 and added()[0].unknowns == 2


def test_the_strength_is_felt_where_the_light_is_weak():
    """The slopes do not fade with the light when the detector is far away, so a fit can come back from there."""
    sizes = []
    for distance in (4.0, 400.0):
        light, air = added(distances=(distance,))
        weak = light.made * (4.0 / distance) ** 2
        light.put(weak, -2 * weak)                                          # light that falls with the square of the distance
        pixels = torch.arange(len(air))
        sizes.append(float(light.slopes(pixels, 0.5 + light.light(pixels)).norm()))
    assert 0.5 < sizes[1] / sizes[0] < 2


def test_mean_texture_is_weighted_by_the_metal():
    texture = torch.zeros(4, 4, 4, 1, COEFFICIENTS)
    texture[:2] = 1.0
    t = term(torch.ones(SIDE * SIDE, BINS), texture)
    t.tf.V[:2] = 3.0
    assert torch.allclose(t.mean_texture(t.tf), torch.full((COEFFICIENTS,), 0.75, dtype=torch.float64))
    t = term(torch.ones(SIDE * SIDE, BINS))
    assert t.mean_texture(t.tf) is None


def test_texture_and_distance_count_in_how_far_the_fit_has_moved():
    t = term(torch.ones(SIDE * SIDE, BINS), torch.zeros(4, 4, 4, 1, COEFFICIENTS))
    t.tf.E = torch.zeros(4, 4, 4, 1, 6)
    since, far = t.state_now(), 5.0
    t.tf.E = t.tf.E + 5e-6
    assert t.moved(since) == pytest.approx(far, rel=1e-3)
    t.tf.Tx = t.tf.Tx + 0.1
    far += scatter_term.TEXTURE_UE * 0.1 * COEFFICIENTS ** 0.5
    assert t.moved(since) == pytest.approx(far, rel=1e-3)
    t.added.at = t.added.at + 0.1
    assert t.moved(since) == pytest.approx(far + 0.1 * scatter_term.DISTANCE_UE, rel=1e-3)
    assert t.moved(None) == float('inf')


def test_a_light_that_has_faded_no_longer_moves_the_fit():
    """A distance that grows without end takes the light away, and its change then counts for nothing."""
    t = term(torch.ones(SIDE * SIDE, BINS))
    t.tf.E = torch.zeros(4, 4, 4, 1, 6)
    t.added.at = t.added.at + 1.0
    since = t.state_now()
    t.added.at = t.added.at + 0.1
    assert t.moved(since) == pytest.approx(0.1 * scatter_term.DISTANCE_UE * np.exp(-2.0), rel=1e-3)
    t.added.at = t.added.at - 1.1                        # back to where the fit started
    assert t.moved(since) == pytest.approx(scatter_term.DISTANCE_UE, rel=1e-3)


def test_heights_are_those_of_a_sample_with_the_mean_texture_everywhere():
    lam = np.linspace(1.2, 4.4, 300)
    model = lambda nb: Hybrid2(lam, np.full_like(lam, 50.0), [('bcc', (2.83, 2.90))], smooth_degree=3, n_contam=1, device='cpu', dtype=torch.float64, shape_model='cubic468', texture_basis=nb)
    whole, voxels = model(1), model(COEFFICIENTS)
    directions = torch.randn(4, 3, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    whole.view_dirs = voxels.view_dirs = (directions / directions.norm(dim=1, keepdim=True)).numpy()
    texture = 0.05 * torch.randn(COEFFICIENTS, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    states = []
    for M, block in ((whole, texture), (voxels, torch.eye(COEFFICIENTS, dtype=torch.float64).reshape(-1))):
        g = torch.zeros(M.n_global, dtype=torch.float64)
        g[M.slices[0]['a']] = 2.8665
        g[slice(*M.slices[0]['x'])] = block
        states.append(g)
    t = term(torch.ones(SIDE * SIDE, BINS), torch.zeros(4, 4, 4, 1, COEFFICIENTS))
    t.tf.fit.M, t.tf.fit.g = voxels, states[1]
    expected = whole.texture_factor(states[0], 0)
    assert float((expected - 1).abs().max()) > 0.01
    for view in range(4):
        assert torch.allclose(t.heights(t.tf, view, texture), expected[view], atol=1e-12)


@GPU
def test_the_fit_finds_the_distance():
    """The data hold the light at one distance. The volume steps of a fit that starts from another one go there."""
    volume, V = scene(textured=True)
    tf, fit = volume.tf, volume.tf.fit
    assert compiled_fit.install(tf) is not None
    options = dict(voxel=0.2, flight=2500.0, absorption=0.1)
    true = ScatterTerm(volume.strain, [5.0], **options)
    said = true.refresh(1)
    assert said['mean'][0] > 1e-4 and not true.due(2)
    fit.T = torch.cat([tf.fast.model(torch.arange(i, min(i + 1024, len(fit._T)), device=DEV)) for i in range(0, len(fit._T), 1024)])
    start_from(volume, 0.99 * ellipsoid(0.05))
    light = ScatterTerm(volume.strain, [7.0], **options)
    before = None
    for it in range(1, 11):
        if light.due(it):
            light.refresh(it)
        before = objective(volume) if before is None else before
        volume.step()
    assert objective(volume) < 0.1 * before
    assert abs(np.log(light.added.distances()[0] / 5.0)) < 0.25 * np.log(7.0 / 5.0)
    with pytest.raises(RuntimeError, match='does not know the light'):
        fit.mean(slice(0, 4))


@GPU
def test_a_detector_inside_the_sample_is_moved_behind_it():
    volume, _ = scene(textured=True)
    assert compiled_fit.install(volume.tf) is not None
    light = ScatterTerm(volume.strain, [0.5], voxel=0.2, flight=2500.0, absorption=0.1)
    with pytest.warns(UserWarning, match='too small for this sample'):
        light.refresh(1)
    assert light.added.distances()[0] > 1.0 and torch.isfinite(light.light).all()


@GPU
def test_the_fit_finds_the_distance_of_followed_neutrons():
    """The data hold the light of the Monte Carlo at one distance. A fit with its own light goes there from another one."""
    volume, _ = scene(textured=True)
    tf, fit = volume.tf, volume.tf.fit
    assert compiled_fit.install(tf) is not None
    term = ScatterTerm(volume.strain, [5.0], voxel=0.2, flight=2500.0, absorption=0.1)
    M, full = fit.M, float(scatter_term.full_fraction(tf))
    strain, (texture,), _ = term.state_now()
    neutrons = nvrtc_scatter.ScatteredLight(tf.V[..., 0].double().cpu().numpy() / full, strain[..., 0, :], M.lamf.cpu().numpy(), term.voxel, term.flight, term.metal(tf, full, term.absorption[0]),
                                            term.strain.one_spread(), term.rows, fit.device)
    band, lights = M.band_matrix(M.band(fit.g), torch.float32), []
    for series, (_, part) in enumerate(tf.proj._mp.parts):
        turn, shift = (np.asarray(x) for x in tf.proj._transform(series))
        for angle in part.angles:
            view = len(lights)
            seeds = range(LAUNCHES * view, LAUNCHES * (view + 1))
            factor = term.heights(tf, view, texture).cpu().numpy()
            image = neutrons.view(turn, shift, float(tf.proj._mp.offsets[series]), float(angle), [5.0], seeds, factor=factor)[0]
            lights.append((image @ band.T).flatten(0, 1))
    term.added.put(torch.cat(lights), None)
    tf.fast.added = term.added
    fit.T = torch.cat([tf.fast.model(torch.arange(i, min(i + 1024, len(fit._T)), device=DEV)) for i in range(0, len(fit._T), 1024)])
    start_from(volume, 0.99 * ellipsoid(0.05))
    term.added.at = torch.tensor([6.0], dtype=torch.float64, device=DEV).log()
    for it in range(1, 9):
        if term.due(it):
            term.refresh(it)
        volume.step()
    assert abs(term.added.distances()[0] - 5.0) < 0.25
