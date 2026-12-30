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


def neutrons(E, factor):
    """The light and its slope from two independent sets of followed neutrons."""
    light, out = ScatteredLight(body(), E, WAVELENGTHS, VOXEL, FLIGHT, iron(), SPREAD, rows=16), []
    for first in (1000, 2000):
        near, far, at = 1 / SPAN, SPAN, light.view(*VIEW, [DISTANCE, DISTANCE / SPAN, DISTANCE * SPAN], range(first, first + LAUNCHES), factor=factor).double()
        out.append((at[0], (at[2] - at[1]) / np.log(far / near)))
    return out


def error(made, halves, k):
    """The RMS error of made against the followed neutrons without their noise, over the RMS light. The product of the differences to the two halves has no noise on average."""
    a, b = halves[0][k], halves[1][k]
    return float((((made - a) * (made - b)).mean().clamp_min(0) / (a * b).mean()).sqrt())


def test_light_with_strain_and_texture_is_that_of_followed_neutrons():
    E, factor = strain(), texture()
    halves = neutrons(E, factor)
    light, slope = CellLight(body(), E, WAVELENGTHS, VOXEL, FLIGHT, iron(), SPREAD, rows=16).view(*VIEW, DISTANCE, SPAN, factor=factor)
    assert error(light, halves, 0) < 0.05
    assert error(slope, halves, 1) < 0.15
    assert abs(float(light.mean() / halves[0][0].mean()) - 1) < 0.03
    # neither the strain nor the texture may be left out
    plain, _ = CellLight(body(), None, WAVELENGTHS, VOXEL, FLIGHT, iron(), SPREAD, rows=16).view(*VIEW, DISTANCE, SPAN, factor=factor)
    even, _ = CellLight(body(), E, WAVELENGTHS, VOXEL, FLIGHT, iron(), SPREAD, rows=16).view(*VIEW, DISTANCE, SPAN)
    assert min(error(plain, halves, 0), error(even, halves, 0)) > 0.1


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


def test_a_detector_inside_the_sample_is_refused():
    with pytest.raises(ValueError, match='behind the sample'):
        CellLight(body(), None, WAVELENGTHS, VOXEL, FLIGHT, iron(), SPREAD, rows=16).view(*VIEW, 0.5, SPAN)
