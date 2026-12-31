"""Tests of the scattered neutrons' light as a sum over cells and directions (mbirtorch.hsnt.strain.scatter_cells), against a case with a known answer and
against the Monte Carlo (mbirtorch.hsnt.strain.nvrtc_scatter)."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.nvrtc_scatter import ScatteredLight
from mbirtorch.hsnt.strain.scatter_cells import CellLight

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
N, VOXEL, FLIGHT, SPREAD, SPAN = 32, 0.08, 2500.0, 1.2e-3, 1.2
WAVELENGTHS = np.arange(2.5, 4.3, 0.005)
KEYS = 8                                                       # different sets of directions
VIEW = np.eye(3), np.array([0.8, -1.2, 0.5]), 0.7, 0.4         # turn, shift, offset and angle
DISTANCE, LAUNCHES = 4.8, 40


def iron():
    """The metal of the tests, with three edges that see the strain in different ways."""
    edges, even = np.array([4.053, 2.866, 2.340]), np.full(len(WAVELENGTHS), 0.003)
    return dict(edges=edges, jumps=np.array([0.076, 0.014, 0.029]), response=np.array([[0.8, 0.15], [1.2, -0.1], [1.0, 0.0]]), rest=even + 0.0097 * WAVELENGTHS, even=even)


def body():
    """A box of metal that is turned against the voxels."""
    x = np.arange(N) - (N - 1) / 2
    P = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    c, s = np.cos(0.2), np.sin(0.2)
    return (np.abs(P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])).max(-1) < 6).astype(float)


def strain():
    """A strain of about 1000 microstrain that changes smoothly through the volume and has all six components."""
    x = np.arange(N) / N
    Y, X, Z = np.meshgrid(x, x, x, indexing='ij')
    waves = [np.sin(6 * Y + 2 * Z), np.cos(5 * X), np.sin(7 * Z + X), np.cos(6 * Y - 3 * X), np.sin(5 * X + 4 * Z), np.cos(7 * Y)]
    return 1e-3 * np.stack(waves, -1) + np.array([1e-3, -5e-4, 8e-4, 0, 3e-4, 0])


def texture():
    """Factors of the edges' heights in one view (edges, bins)."""
    return np.stack([1 + 0.3 * np.cos(2 * k + WAVELENGTHS) for k in range(3)])


def neutrons(E, factor=None, metal=None):
    """The light and its slope from two independent sets of followed neutrons."""
    light, out = ScatteredLight(body(), E, WAVELENGTHS, VOXEL, FLIGHT, metal or iron(), SPREAD, rows=16), []
    for first in (1000, 2000):
        at = light.view(*VIEW, [DISTANCE, DISTANCE / SPAN, DISTANCE * SPAN], range(first, first + LAUNCHES), factor=factor).double()
        out.append((at[0], (at[2] - at[1]) / (2 * np.log(SPAN))))
    return out


def ours(E, factor=None, metal=None, spread=SPREAD, V=None, key=0, **options):
    """The light and its slope from the cells."""
    light = CellLight(body() if V is None else V, E, WAVELENGTHS, VOXEL, FLIGHT, metal or iron(), spread, rows=16, **options)
    return light.view(*VIEW, DISTANCE, SPAN, key=key, factor=factor)


def error(made, halves, k):
    """The RMS error of made against the followed neutrons without their noise, over the RMS light. The product of the differences to the two halves has no noise on average."""
    a, b = halves[0][k], halves[1][k]
    return float((((made - a) * (made - b)).mean().clamp_min(0) / (a * b).mean()).sqrt())


def test_light_with_strain_and_texture_is_that_of_followed_neutrons():
    E, factor = strain(), texture()
    halves = neutrons(E, factor)
    light, slope = ours(E, factor)
    assert error(light, halves, 0) < 0.025
    assert error(slope, halves, 1) < 0.12
    assert abs(float(light.mean() / halves[0][0].mean()) - 1) < 0.02
    # neither the strain nor the texture may be left out
    assert min(error(ours(None, factor)[0], halves, 0), error(ours(E)[0], halves, 0)) > 0.1


@pytest.mark.parametrize('shear', [3, 4, 5])
def test_each_shear_moves_the_edges(shear):
    """An even shear in one plane of the volume, large enough that a wrong sign or a wrong plane changes the light by much more than its error."""
    E = np.zeros((N, N, N, 6))
    E[..., shear] = 4e-3
    halves = neutrons(E)
    assert error(ours(E)[0], halves, 0) < 0.03
    assert error(ours(-E)[0], halves, 0) > 0.05


def test_the_trace_moves_the_edges():
    """A metal whose edges see the trace of an uneven strain and hardly the strain along the flight."""
    metal, E = dict(iron(), response=np.array([[0.1, 0.9], [0.1, 0.9], [0.1, 0.9]])), strain()
    halves = neutrons(E, metal=metal)
    assert error(ours(E, metal=metal)[0], halves, 0) < 0.025
    assert error(ours(E, metal=dict(metal, response=metal['response'] * [1, 0]))[0], halves, 0) > 0.05


def test_a_metal_that_scatters_evenly():
    """Neutrons that scatter evenly after a first collision bring a good part of the light."""
    even = np.full(len(WAVELENGTHS), 0.05)
    metal = dict(iron(), even=even, rest=even + 0.0097 * WAVELENGTHS)
    assert error(ours(strain(), metal=metal)[0], neutrons(strain(), metal=metal), 0) < 0.02


def test_no_square_stands_out_in_a_strongly_strained_region():
    """A few voxels with a very different strain may not put much light on a single square. The light of different directions tells such squares."""
    E = 0.3 * strain()
    E[13:16, 13:16, 13:16, :3] += 3e-3
    lights = torch.stack([ours(E, spread=5e-4, key=k)[0] for k in range(KEYS)]).double()
    assert float((lights - lights.mean(0)).abs().max() / lights.pow(2).mean().sqrt()) < 2.0


def test_a_large_even_strain():
    """The wavelengths of the calculation follow the edges."""
    E = np.zeros((N, N, N, 6))
    E[..., :3] = 6e-3
    assert error(ours(E)[0], neutrons(E), 0) < 0.04


def test_voxels_far_from_the_sample_do_not_change_the_light():
    V = body()
    V[0, 0, 0] = V[-1, -1, -1] = 0.03
    assert torch.allclose(ours(strain(), V=V)[0], ours(strain())[0], atol=1e-3 * float(ours(strain())[0].max()))


def test_one_even_collision_in_a_small_sample():
    """A thin sample that scatters evenly sends the light of a point source to the detector."""
    n, distance, voxel, tau = 16, 1.0, 0.05, 0.01
    V = np.zeros((n, n, n))
    V[7:9, 7:9, 7:9] = 1.0
    wavelengths = np.linspace(2.0, 3.0, 11)
    metal = dict(edges=np.array([1.0]), jumps=np.array([0.0]), response=np.array([[1.0, 0.0]]), rest=np.full(11, tau), even=np.full(11, tau))
    light, _ = CellLight(V, None, wavelengths, voxel, 1e9, metal, SPREAD, rows=n).view(np.eye(3), np.zeros(3), 0.0, 0.0, distance, SPAN)
    x = (np.arange(n) + 0.5 - n / 2) * voxel
    r2 = distance ** 2 + x[:, None] ** 2 + x[None, :] ** 2
    expected = 8 * tau * voxel ** 2 * distance / (4 * np.pi * r2 ** 1.5)          # eight voxels, each a point source
    assert np.allclose(light.mean(-1).double().cpu().numpy(), expected, rtol=0.04)


def test_the_same_view_of_a_turned_sample():
    """Turning the mount by an angle gives the view at that angle, with the strain."""
    light = CellLight(body(), strain(), WAVELENGTHS, VOXEL, FLIGHT, iron(), SPREAD, rows=16)
    c, s = np.cos(0.5), np.sin(0.5)
    turned = light.view(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.zeros(3), 0.0, 0.2, DISTANCE, SPAN)[0]
    assert torch.allclose(turned, light.view(np.eye(3), np.zeros(3), 0.0, 0.7, DISTANCE, SPAN)[0], rtol=1e-2, atol=1e-6)


def test_no_spread_of_the_strain():
    light, slope = CellLight(body(), strain(), WAVELENGTHS, VOXEL, FLIGHT, iron(), 0.0, rows=16).view(*VIEW, DISTANCE, SPAN)
    assert torch.isfinite(light).all() and torch.isfinite(slope).all() and float(light.mean()) > 0


def test_what_the_light_needs():
    with pytest.raises(ValueError, match='multiple'):
        ours(None, cells=10)
    with pytest.raises(ValueError, match='no metal'):
        ours(None, V=np.zeros((N, N, N)))
    with pytest.raises(ValueError, match='behind the sample'):
        CellLight(body(), None, WAVELENGTHS, VOXEL, FLIGHT, iron(), SPREAD, rows=16).view(*VIEW, 0.5, SPAN)


def copper():
    """Another metal, with edges at other wavelengths and more even scattering."""
    edges, even = np.array([4.17, 3.61, 2.553]), np.full(len(WAVELENGTHS), 0.008)
    return dict(edges=edges, jumps=np.array([0.05, 0.03, 0.03]), response=np.array([[0.7, 0.2], [1.4, -0.2], [1.0, 0.0]]), rest=even + 0.03 * WAVELENGTHS, even=even)


def halves():
    """The body cut into two parts along a slanted plane, as volume fractions (N, N, N, 2)."""
    x = np.arange(N) - (N - 1) / 2
    Y, X, Z = np.meshgrid(x, x, x, indexing='ij')
    first = X + 0.4 * Y - 0.3 * Z > 0.7
    return np.stack([body() * first, body() * ~first], -1)


def light_of(V, E, metals, factor=None, spread=(SPREAD, SPREAD), key=0):
    return CellLight(V, E, WAVELENGTHS, VOXEL, FLIGHT, metals, list(spread), rows=16).view(*VIEW, DISTANCE, SPAN, key=key, factor=factor)


def apart(a, b):
    return float(((a - b) ** 2).mean().sqrt() / (b ** 2).mean().sqrt())


def test_a_metal_in_two_parts_scatters_as_one():
    """Both parts are of the same metal. The parts are separate metals for the calculation, whose cells and random directions then differ from those of the whole."""
    E, factor = strain(), texture()
    both = np.stack([E, E], -2)
    parts = [sum(x) / KEYS for x in zip(*(light_of(halves(), both, [iron(), iron()], [factor, factor], key=k) for k in range(KEYS)))]
    whole = [sum(x) / KEYS for x in zip(*(ours(E, factor, key=k) for k in range(KEYS)))]
    assert apart(parts[0], whole[0]) < 0.02 and apart(parts[1], whole[1]) < 0.06
    assert abs(float(parts[0].mean() / whole[0].mean()) - 1) < 0.01


def test_the_order_of_the_metals_does_not_matter():
    E, V = np.stack([strain(), -0.5 * strain()], -2), halves()
    spread, factor = (SPREAD, 0.5 * SPREAD), [texture(), 1.1 * texture()]
    one = [sum(x) / KEYS for x in zip(*(light_of(V, E, [iron(), copper()], factor, spread, k) for k in range(KEYS)))]
    other = [sum(x) / KEYS for x in zip(*(light_of(V[..., ::-1], E[..., ::-1, :], [copper(), iron()], factor[::-1], spread[::-1], k) for k in range(KEYS)))]
    assert apart(one[0], other[0]) < 0.02 and apart(one[1], other[1]) < 0.06
    alone = light_of(np.stack([V[..., 0], 0 * V[..., 0]], -1), E, [iron(), copper()], factor, spread)[0]
    assert float((alone - ours(E[..., 0, :], factor[0], V=V[..., 0])[0]).abs().max() / alone.max()) < 1e-3        # a metal that is not there


def test_one_even_collision_in_a_small_sample_of_two_metals():
    """Both metals scatter evenly and little, but they absorb much and differently. The light then is a sum over the voxels of what reaches them, scatters and leaves."""
    n, voxel, distance = 24, 0.1, 6.0
    x = np.arange(n) - (n - 1) / 2
    Y, X, Z = np.meshgrid(x, x, x, indexing='ij')
    inside = (np.abs(X) < 4) & (np.abs(Y) < 5) & (np.abs(Z) < 3)
    V = np.stack([inside & (Y < 1), inside & (Y >= 1)], -1).astype(float)
    wavelengths, small, takes = np.arange(3.0, 3.2, 0.01), (2e-4, 5e-4), (0.05, 0.15)
    metals = [dict(edges=np.array([2.0]), jumps=np.array([0.0]), response=np.array([[1.0, 0.0]]), rest=np.full(len(wavelengths), t), even=np.full(len(wavelengths), e)) for t, e in zip(takes, small)]
    light = CellLight(V, None, wavelengths, voxel, 1e9, metals, [SPREAD, SPREAD], rows=n, cells=24).view(np.eye(3), np.zeros(3), 0.0, 0.0, distance, 1.2)[0].mean(-1).cpu().numpy()
    y, kind = np.argwhere(V.sum(-1) > 0) - (n - 1) / 2, np.argwhere(V > 0)[:, 3]                   # the beam runs along the first axis, across the metals' interface
    ends = np.array([[-5, 5], [-4, 4], [-3, 3]], float)

    def optical(p, d, length):
        """The optical depth from p along d within length, by many small steps."""
        a = (np.arange(400) + 0.5) / 400 * length[..., None]
        q = p[..., None, :] + a[..., None] * d[..., None, :]
        hit = ((q > ends[:, 0]) & (q < ends[:, 1])).all(-1)
        return (hit * np.where(q[..., 0] < 1, takes[0], takes[1])).mean(-1) * length
    come = np.exp(-optical(y, np.broadcast_to([-1.0, 0, 0], y.shape), np.full(len(y), 12.0)))
    out = np.zeros((n, n))
    for i in range(0, n, 5):
        for j in range(0, n, 5):
            to = np.array([distance / voxel, x[j], x[i]]) - y
            r = np.linalg.norm(to, axis=1)
            leave = np.exp(-optical(y, to / r[:, None], np.full(len(y), 16.0)))
            out[i, j] = (np.array(small)[kind] * come * leave * to[:, 0] / r ** 3).sum() / (4 * np.pi)
    got = np.array([light[i, j] for i in range(0, n, 5) for j in range(0, n, 5)])
    want = np.array([out[i, j] for i in range(0, n, 5) for j in range(0, n, 5)])
    assert np.abs(got / want - 1).max() < 0.03
