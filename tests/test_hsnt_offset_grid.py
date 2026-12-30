"""Tests of the strain fields with shears on the voxel edges (mbirtorch.hsnt.strain.offset_grid)."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced
from mbirtorch.hsnt.strain.offset_grid import SHEAR_AXES, OffsetRays, VolumeSlopes, edge_mean, edge_mean_T, from_centres, to_centres
from mbirtorch.hsnt.strain.raytrace import RayTraced
from mbirtorch.hsnt.strain.tomo import DetectorSubRays

N = 16
ANGLES = np.array([0.1, 0.9, 2.0, 2.9])
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25), (1.0, -0.7, 0.5)), ((1, 2, 0), (1, -1, 1), (0.0, 0.4, -0.3), (1.5, -1.0, 0.5))]
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
KINDS = [RayTraced] + ([FastTraced] if torch.cuda.is_available() else [])
PLACES = torch.arange(N, dtype=torch.float32) - (N - 1) / 2



def ball(dev):
    """The volume fractions of a ball, from eight samples along each side of a voxel."""
    p = (torch.arange(8 * N, dtype=torch.float32, device=dev) + 0.5) / 8 - N / 2
    inside = (p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2 < (0.36 * N) ** 2).float()
    return inside.reshape(N, 8, N, 8, N, 8).mean((1, 3, 5))


def rays(kind, V):
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 1, [0.4, -0.3], False, 2, sub_rays=True)
    proj = kind(base, cut=V)
    views = torch.as_tensor(proj.strain_weights(), dtype=torch.float32, device=V.device)
    count = proj.with_q(1).fwd(V[..., None]).shape[0]
    return OffsetRays(proj, views.repeat_interleave(count // len(views), 0))


def test_the_edge_means_are_adjoint_and_lie_between_the_right_voxels():
    x, y = torch.randn(5, 6, 7, dtype=torch.float64), torch.randn(5, 6, 7, dtype=torch.float64)
    for c, (a, b) in SHEAR_AXES.items():
        assert abs(float((edge_mean(x, c) * y).sum() - (x * edge_mean_T(y, c)).sum())) < 1e-12
        at = [2, 3, 4]
        want = 0
        for i in (0, 1):
            for j in (0, 1):
                k = list(at); k[a] += i; k[b] += j
                want = want + x[tuple(k)] / 4
        assert abs(float(edge_mean(x, c)[tuple(at)] - want)) < 1e-12


def test_a_linear_strain_survives_both_conversions():
    V = ball('cpu')
    E = torch.stack([PLACES[:, None, None] * (c + 1) - PLACES[None, :, None] + 0.5 * PLACES[None, None, :] for c in range(6)], -1)[..., None, :]
    full = torch.ones(N, N, N, 6, dtype=torch.bool)
    back = to_centres(from_centres(E, torch.ones_like(V)), full)
    inner = (slice(2, -2),) * 3
    assert float((back - E)[inner].abs().max()) < 1e-4
    c, (a, b) = 4, SHEAR_AXES[4]                                             # an edge lies half a voxel further along both axes of its shear
    moved = from_centres(E, V)[..., 0, c] - E[..., 0, c]
    assert float((moved[inner] - 0.5 * (c + 1 + 0.5))[V[inner] == 1].abs().median()) < 1e-4
    held = V[..., None].expand(-1, -1, -1, 6) > 0
    assert not to_centres(from_centres(E, V), held & False)[..., 3:].any()   # a voxel without a held edge gets no shear


@pytest.mark.parametrize('kind', KINDS)
def test_back_is_the_adjoint_of_fwd(kind):
    V = ball(DEV)
    R = rays(kind, V)
    make = torch.Generator(V.device).manual_seed(1)
    E = torch.randn(N, N, N, 1, 6, device=V.device, generator=make)
    W, U, trace = R.fwd(V[..., None], E)
    gU, gT = torch.randn(U.shape, device=V.device, generator=make), torch.randn(U.shape, device=V.device, generator=make)
    left = float((U.double() * gU).sum() + (trace.double() * gT).sum())
    right = float((R.back(V[..., None], gU, gT).double() * E).sum())
    assert abs(left - right) < 1e-5 * float((U.double() * gU).abs().sum())


@pytest.mark.parametrize('kind', KINDS)
def test_a_uniform_strain_gives_every_ray_that_strain(kind):
    V = ball(DEV)
    R = rays(kind, V)
    e = torch.tensor([3.0, -1.0, 2.0, 1.5, -2.5, 0.5], device=V.device)
    W, U, trace = R.fwd(V[..., None], e.expand(N, N, N, 1, 6))
    on = W[:, 0] > 0.05
    assert int(on.sum()) > 1000
    assert float((U / W.clamp_min(0.05) - (R.weights * e).sum(1, keepdim=True))[on].abs().max()) < 1e-3
    assert float((trace / W.clamp_min(0.05) - 4.0)[on].abs().max()) < 1e-3


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('c', list(SHEAR_AXES))
def test_a_shear_on_the_edges_is_seen_where_it_sits(kind, c):
    V = ball(DEV)
    R = rays(kind, V)
    x = PLACES.to(V.device)
    slope = x[:, None, None] + x[None, :, None] + x[None, None, :]
    E = torch.zeros(N, N, N, 1, 6, device=V.device)
    E[..., 0, c] = slope + 1.0                                               # the same field at the edges: half a voxel more along two axes
    W, U, _ = R.fwd(V[..., None], E)
    want = R.proj.with_q(1).fwd((V * slope)[..., None].contiguous())[:, 0]
    weight = R.weights[:, c]
    on = (W[:, 0] > 0.36 * N) & (weight.abs() > 0.3 * weight.abs().max())    # rays that pass well inside the ball and see this shear
    off = ((U[:, 0] / weight - want) / W[:, 0])[on]                          # the error of the ray's mean shear, whose slope is 1 per voxel
    assert int(on.sum()) > 500
    assert abs(float(off.mean())) < 0.01                                     # without the copy's move it is 1
    assert float(off.pow(2).mean().sqrt()) < 0.2                             # the partly filled voxels scatter it


def cut_block(face=0.5):
    """The volume fractions of a block along the grid's axes whose outer voxels are half full, but for one side whose voxels are filled by face."""
    V = torch.zeros(N, N, N, device=DEV)
    V[3:N - 3, 3:N - 3, 3:N - 3] = 0.5
    V[4:N - 4, 4:N - 4, 4:N - 4] = 1.0
    V[3, 4:N - 4, 4:N - 4] = face
    return V


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
@pytest.mark.parametrize('density', [1.0, 0.8])
def test_the_volume_slopes_are_the_rays_derivative(density):
    """The volume fractions are density times the cut value. A whole side of the block moves, so the planes keep their directions."""
    make = torch.Generator(DEV).manual_seed(2)
    x = PLACES.to(DEV)
    E = torch.stack([(c + 1) * x[:, None, None] - 2 * x[None, :, None] + c * x[None, None, :] + 3 for c in range(6)], -1)[..., None, :]
    V, h = cut_block(), 0.02
    side = torch.zeros_like(V); side[3, 4:N - 4, 4:N - 4] = 1.0
    slopes = VolumeSlopes(rays(FastTraced, V), density * V[..., None], E, torch.where((V > 0) & (V < 1), 1 / density, 0.0))
    up, down = (rays(FastTraced, cut_block(0.5 + s * h)).fwd(density * cut_block(0.5 + s * h)[..., None], E) for s in (1, -1))
    got = slopes.fwd(density * side)
    for a, b, d in zip(up, down, got):
        want = (a - b) / (2 * h)
        assert float((d - want).norm()) < 0.05 * float(want.norm())
    y = torch.randn(N, N, N, device=DEV, generator=make)
    out, gs = slopes.fwd(y), [torch.randn(got[0].shape, device=DEV, generator=make) for _ in range(3)]
    left = sum(float((a.double() * b).sum()) for a, b in zip(out, gs))
    size = sum(float((a.double() * b).abs().sum()) for a, b in zip(out, gs))
    assert abs(left - float((slopes.back(*gs).double() * y).sum())) < 1e-5 * size


def test_other_projectors_are_refused():
    base = DetectorSubRays(N, [(MOUNTS[0], ANGLES)], 1, [0.4], False, 2, sub_rays=True)
    with pytest.raises(TypeError, match='RayTraced'):
        OffsetRays(base, None)
