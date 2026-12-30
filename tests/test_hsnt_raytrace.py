"""Tests of the ray-traced projector (mbirtorch.hsnt.strain.raytrace): the plane cut's volume, the traced segments,
agreement with the package's projectors where their footprint is exact, the mount's rotation, the adjoint, the ray
layouts of DetectorSubRays and FineProjector, moves, shared matrices, rebuilds after a geometry change, and the plane
cuts' paths through a sphere. Also the cut volume's slope, the planes' areas and the tangent's entries."""
import math
import warnings

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain import tomo
from mbirtorch.hsnt.strain import raytrace
from mbirtorch.hsnt.strain.raytrace import (BLOCK_SHIFTS, BLOCK_WEIGHTS, RayTraced, _segments, block_fractions,
                                            block_gradient, block_values, cut_area, cut_mask, cut_slope, cut_volume,
                                            plane_cuts, plane_offsets)
from mbirtorch.hsnt.strain.tomo import DetectorSubRays, FineProjector, MultiProjector

warnings.filterwarnings('ignore', message='.*[Ss]parse.*')

N = 12                                   # the test volumes' side
ANGLES = np.array([0.0, 0.3, np.pi / 4, 1.2, np.pi / 2])
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25)),
          ((1, 2, 0), (1, -1, 1), (0.0, 0.4, -0.3), (1.5, -2.0, 0.5))]
OFFSETS = [0.4, -0.3]
SAMPLES = 40                             # midpoints per axis of the sampled volumes that check the cut volume
CUT_TOL = 2e-3                           # the sampled volumes' accuracy at that many midpoints
SLOPE_STEP = 1e-6                        # the finite differences' step in alpha that check the cut volume's slope
SLOPE_TOL = 1e-5                         # ... and their accuracy
TANGENT_STEP = 1e-4                      # the finite differences' step in a voxel's fraction that check the tangent
TANGENT_TOL = 1e-2                       # ... and their accuracy, relative to the largest entry (the rays are float32)
SLOPE_FILL = 0.05            # the change of a volume fraction over which slope_fill's tests average
SLOPE_FILL_TOL = 0.05        # ... and the largest relative error of the rays there
PLANES = 40                              # exact planes that check the plane cuts' normals
PLANE_CUTS_MIN = 50                      # ... the fewest cut voxels per plane, on average, that the check must see
NORMAL_MAX_DEG = 1e-4                    # ... the normals' largest error inside the grid (measured 1.5e-6)
NORMAL_EDGE_MEDIAN_DEG = 1e-4            # ... their error at the median in the grid's outermost layer (measured 0)
NORMAL_EDGE_MAX_DEG = 5.0                # ... and their largest error there (measured 1.4)
OFFSET_TOL = 1e-8                        # ... the planes' largest distance from the exact plane inside the grid, in
#                                          voxels (measured 3.6e-11)
BLOCK_TOL = 1e-12                        # the agreement of an exact plane's block with its volume fractions (float64)
CHUNK = 7                                # a chunk of plane fits smaller than the test sphere's cut voxels
CHUNK_TOL = 1e-10                        # ... and the chunked planes' agreement with one fit's (measured 1.6e-12)
STENCIL_SHAPE = (5, 6, 7)                # the grid of the block gradient's check against the written-out stencil
STENCIL_TOL = 1e-12                      # ... and their agreement (float64)
STENCIL_APART = 1e-3                     # ... and the least distance from plain central differences on that grid
CHIP_MOVE = 0.37             # the displacement of the detector's chips (pixels)
CHIP_TOL = 1e-5              # ... and the rays' largest error against a displaced mount, relative to the longest ray
COMPILED_TOL = 1e-6          # the compiled tracer's entries against the others (voxels, float32)
LAYER_ANGLE = 0.3            # the beam's angle to a partly filled layer (rad)
LAYER_TOL = 0.005            # the layer's path may miss its share of a full layer's path by this much


def _blob(n=N, sigma=2.5, centre=(1.0, -0.5, 0.7)):
    c = (n - 1) / 2
    ax = torch.arange(n, dtype=torch.float32) - c
    Y, X, Z = torch.meshgrid(ax, ax, ax, indexing='ij')
    return torch.exp(-((Y - centre[0]) ** 2 + (X - centre[1]) ** 2 + (Z - centre[2]) ** 2) / (2 * sigma ** 2))


def _sphere_fractions(n, R, sub=10):
    """The volume fraction (n, n, n) of a sphere of radius R about the grid's centre, from sub^3 midpoints per voxel."""
    c = (n - 1) / 2
    o = (torch.arange(sub, dtype=torch.float64) + 0.5) / sub - 0.5
    ax = torch.arange(n, dtype=torch.float64) - c
    p = (ax[:, None] + o[None, :]).reshape(-1)
    Y, X, Z = torch.meshgrid(p, p, p, indexing='ij')
    inside = (Y ** 2 + X ** 2 + Z ** 2 <= R * R).double()
    return inside.reshape(n, sub, n, sub, n, sub).mean((1, 3, 5)).float()


def _sampled_cut(m, alpha):
    g = (torch.arange(SAMPLES, dtype=torch.float64) + 0.5) / SAMPLES
    Z = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    return ((Z @ m.T) <= alpha[None]).double().mean(0)


def test_cut_volume_against_sampling():
    torch.manual_seed(1)
    m = torch.rand(40, 3, dtype=torch.float64)
    m[0] = torch.tensor([0.0, 0.0, 1.0]); m[1] = torch.tensor([1e-9, 0.3, 0.7]); m[2] = torch.tensor([1.0, 1.0, 1.0])
    m = m / m.sum(-1, keepdim=True)
    alpha = torch.rand(40, dtype=torch.float64)
    # A plane along the cube's faces (m[0]) is checked exactly below: the sampling is too coarse for it.
    assert torch.allclose(cut_volume(m[1:], alpha[1:]), _sampled_cut(m[1:], alpha[1:]), atol=CUT_TOL)
    assert abs(float(cut_volume(m[:1], torch.tensor([0.37], dtype=torch.float64))) - 0.37) < 1e-12
    assert abs(float(cut_volume(m[2:3], torch.tensor([0.5], dtype=torch.float64))) - 0.5) < 1e-12


def _plane_fractions(n, nrm, d):
    """The volume fractions (n, n, n) of the half space (x - c) . nrm <= d about the grid's centre c, by cut_volume."""
    ax = torch.arange(n, dtype=torch.float64) - (n - 1) / 2
    X = torch.stack(torch.meshgrid(ax, ax, ax, indexing='ij'), -1)
    s = nrm.abs().sum()
    return cut_volume((nrm.abs() / s).expand(n, n, n, 3), ((d - (X * nrm).sum(-1)) / s + 0.5).clamp(0, 1))


def test_block_gradient_is_the_block_stencil():
    """On a random grid the block's gradient equals the stencil written out voxel by voxel: the central difference
    along one axis, weighted by BLOCK_WEIGHTS across each other axis. This holds in the outermost layer too, with
    the grid continued by numpy's odd reflection, which is the straight line through the last two voxels."""
    rng = np.random.default_rng(2)
    V = rng.uniform(size=STENCIL_SHAPE)
    P = np.pad(V, 1, mode='reflect', reflect_type='odd')
    w = np.array(BLOCK_WEIGHTS) / np.sum(BLOCK_WEIGHTS)
    want = np.zeros(STENCIL_SHAPE + (3,))
    for i, j, k in np.ndindex(*STENCIL_SHAPE):
        c = (i + 1, j + 1, k + 1)                        # the voxel in the continued grid
        for ax in range(3):
            o1, o2 = (a for a in range(3) if a != ax)
            for a, b in np.ndindex(len(w), len(w)):
                hi, lo = list(c), list(c)
                hi[ax] += 1; lo[ax] -= 1
                for q in (hi, lo):
                    q[o1] += a - 1; q[o2] += b - 1
                want[i, j, k, ax] += w[a] * w[b] * (P[tuple(hi)] - P[tuple(lo)]) / 2
    got = block_gradient(torch.as_tensor(V)).numpy()
    assert got.shape == want.shape and np.abs(got - want).max() < STENCIL_TOL
    assert np.abs(got - np.stack(np.gradient(V), -1)).max() > STENCIL_APART, 'the check must tell the two apart'


def test_block_gradient_refuses_other_grids():
    """A grid that is not 3D, or that has one voxel along an axis, raises ValueError."""
    for shape in ((4, 4), (1, 4, 4), (4, 4, 4, 1)):
        with pytest.raises(ValueError):
            block_gradient(torch.zeros(shape, dtype=torch.float64))


def test_plane_cut_normals_of_exact_planes():
    """The cuts of an exact plane's volume fractions have the plane's normal inside the grid, and in its outermost
    layer at the median. The offsets put each cut on the plane."""
    torch.manual_seed(3)
    inner = torch.zeros(N, N, N, dtype=torch.bool)
    inner[1:-1, 1:-1, 1:-1] = True
    ax = torch.arange(N, dtype=torch.float64) - (N - 1) / 2
    X = torch.stack(torch.meshgrid(ax, ax, ax, indexing='ij'), -1)
    inside, layer, apart = [], [], []
    for _ in range(PLANES):
        true = torch.randn(3, dtype=torch.float64)
        true = true / true.norm()
        d = 2 * float(torch.rand(1)) - 1
        mask, nrm, off = plane_cuts(_plane_fractions(N, true, d))
        angles = torch.rad2deg(torch.acos((nrm @ true).clamp(-1, 1)))
        inside.append(angles[inner[mask]]); layer.append(angles[~inner[mask]])
        apart.append((off - (d - (X[mask] * true).sum(-1)))[inner[mask]].abs())
    inside, layer = torch.cat(inside), torch.cat(layer)
    assert len(inside) > PLANE_CUTS_MIN * PLANES and len(layer) > PLANE_CUTS_MIN * PLANES
    assert float(inside.max()) < NORMAL_MAX_DEG
    assert float(layer.median()) < NORMAL_EDGE_MEDIAN_DEG and float(layer.max()) < NORMAL_EDGE_MAX_DEG
    assert float(torch.cat(apart).max()) < OFFSET_TOL


def test_block_fractions_of_an_exact_plane_are_its_volume_fractions():
    """For an exact plane, block_fractions with the plane's normal and each voxel's offset gives the volume fractions
    that block_values reads from the grid, wherever the block voxel lies in the grid."""
    true = torch.tensor([0.48, -0.6, 0.64], dtype=torch.float64)
    d = 0.3
    V = _plane_fractions(N, true, d)
    mask = torch.zeros(N, N, N, dtype=torch.bool)
    mask[::3, 1::4, ::2] = True                          # voxels inside the grid and in its outermost layer
    idx = torch.nonzero(mask).double() - (N - 1) / 2
    block, inside = block_values(V, mask)
    got = block_fractions(true.expand(len(idx), 3), d - idx @ true)
    assert block.shape == (len(idx), len(BLOCK_SHIFTS)) and bool(inside.all(-1).any()) and not bool(inside.all())
    assert float((got - block)[inside].abs().max()) < BLOCK_TOL


def test_plane_offsets_hold_the_fractions():
    """plane_offsets puts each plane where its material side holds the given volume fraction."""
    torch.manual_seed(4)
    nrm = torch.randn(30, 3, dtype=torch.float64)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True)
    frac = torch.rand(30, dtype=torch.float64)
    off = plane_offsets(nrm, frac)
    s = nrm.abs().sum(-1)
    assert torch.allclose(cut_volume(nrm.abs() / s[:, None], off / s + 0.5), frac, atol=BLOCK_TOL)


@pytest.mark.parametrize('small', [1.0, 1e-3, 1e-9, 0.0])
def test_plane_offsets_at_faces_and_edges(small):
    """plane_offsets holds the volume fractions of planes whose normals lie near a face (one small entry) or near an axis
    (two small entries), from nearly empty to nearly full."""
    g = torch.Generator().manual_seed(0)
    nrm = torch.rand(4000, 3, dtype=torch.float64, generator=g) + 0.01
    nrm[:2000, 0] *= small
    nrm[2000:, :2] *= small
    nrm = nrm / nrm.norm(dim=1, keepdim=True)
    frac = 10 ** (-4 * torch.rand(4000, dtype=torch.float64, generator=g))
    frac[::2] = 1 - frac[::2]
    s = nrm.abs().sum(-1)
    got = cut_volume(nrm.abs() / s[:, None], plane_offsets(nrm, frac) / s + 0.5)
    assert float((got - frac).abs().max()) < 1e-9


def test_cut_mask_is_the_mask_of_plane_cuts():
    V = _sphere_fractions(N, 3.7)
    assert torch.equal(cut_mask(V), plane_cuts(V)[0])


def test_plane_cuts_in_chunks(monkeypatch):
    """Fitting the planes in chunks gives the planes of one fit, to rounding."""
    V = _sphere_fractions(N, 3.7)
    whole = plane_cuts(V)
    assert int(whole[0].sum()) > CHUNK
    monkeypatch.setattr(raytrace, 'CUT_FIT_CHUNK', CHUNK)
    part = plane_cuts(V)
    assert torch.equal(whole[0], part[0])
    assert float((whole[1] - part[1]).abs().max()) < CHUNK_TOL and float((whole[2] - part[2]).abs().max()) < CHUNK_TOL


def test_a_traced_projector_fits_its_planes_once(monkeypatch):
    """A traced projector with a cut finds its planes once, for all its series, copies and geometry changes."""
    V = _sphere_fractions(N, 4.2)
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return plane_cuts(*args, **kwargs)
    monkeypatch.setattr(raytrace, 'plane_cuts', counted)
    base = MultiProjector(N, [(m, ANGLES[:2]) for m in MOUNTS], 1, OFFSETS, False)
    rt = RayTraced(base, points=2, cut=V, with_tangent=True)
    x = torch.rand(N, N, N, 1)
    rt.fwd(x)
    rt.with_q(2).fwd(x.expand(N, N, N, 2).contiguous())
    rt.tangent().fwd(x)
    base.set_view_offsets(0, np.full(len(ANGLES[:2]), 0.1))
    rt.fwd(x)
    assert len(calls) == 1


def test_plane_cuts_hold_the_fractions_and_point_outward():
    V = _sphere_fractions(N, 3.7)
    mask, nrm, off = plane_cuts(V)
    assert mask.sum() > 50
    idx = torch.nonzero(mask).double()
    c = (N - 1) / 2
    radial = (idx - c) / (idx - c).norm(dim=-1, keepdim=True)
    assert float((nrm * radial).sum(-1).min()) > 0.9
    g = (torch.arange(SAMPLES, dtype=torch.float64) + 0.5) / SAMPLES - 0.5
    P = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    held = ((P @ nrm.T) <= off[None]).double().mean(0)
    assert torch.allclose(held, V[mask].double(), atol=CUT_TOL)


def test_segments_are_exact():
    D = np.ones(3) / math.sqrt(3)
    O = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)
    r, vox, t0, t1 = _segments(O, D, [0, 0, 0], [2, 2, 2])
    assert vox.tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    assert torch.allclose(t1 - t0, torch.full((3,), math.sqrt(3), dtype=torch.float64))
    O = torch.tensor([[0.2, 1.3, 7.0]], dtype=torch.float64)
    r, vox, t0, t1 = _segments(O, np.array([0.0, 0.0, 1.0]), [0, 0, 0], [3, 3, 3])
    assert vox.tolist() == [[0, 1, k] for k in range(4)] and torch.allclose(t1 - t0, torch.ones(4, dtype=torch.float64))


def test_matches_the_package_where_its_footprint_is_exact():
    """At views along the volume's axes, with the detector cells on the voxel columns, the package's footprint and the
    traced rays are both exact."""
    torch.manual_seed(2)
    vol = torch.zeros(N, N, N, 2)
    vol[3:-3, 3:-3, 3:-3] = torch.rand(N - 6, N - 6, N - 6, 2)          # the package rolls whole shifts around the edges
    for series in (((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0)), ((2, 0, 1), (-1, 1, -1), (2.0, -1.0, 3.0))):
        base = MultiProjector(N, [(series, np.array([0.0, np.pi / 2]))], 2, None, False)
        a, b = RayTraced(base, points=2).fwd(vol), base.fwd(vol)
        assert torch.allclose(a, b, atol=1e-4 * float(b.abs().max()))


def test_single_voxel_footprint_is_the_square_chord():
    """One voxel's traced footprint at an oblique view matches the exact mean chord of a unit square over each
    detector cell."""
    a = 0.3
    vol = torch.zeros(9, 9, 9, 1); vol[4, 4, 4] = 1.0
    base = MultiProjector(9, [(((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0)), np.array([a]))], 1, None, False)
    got = RayTraced(base, points=64).fwd(vol).reshape(9, 9)[4, 2:7].double()
    c, s = math.cos(a), math.sin(a)

    def F(u):                     # the integral from -inf to u of the square's chord (a trapezoid)
        p, q = (c - s) / 2, (c + s) / 2
        h = 1 / c
        if u <= -q:
            return 0.0
        if u <= -p:
            return h * (u + q) ** 2 / (2 * (q - p))
        if u <= p:
            return h * (q - p) / 2 + h * (u + p)
        if u <= q:
            return 1.0 - h * (q - u) ** 2 / (2 * (q - p))
        return 1.0
    want = torch.tensor([F(k + 0.5) - F(k - 0.5) for k in range(-2, 3)], dtype=torch.float64)
    assert torch.allclose(got, want, atol=2e-3)


def test_rotation_follows_the_package_convention():
    """A rotated mount's traced rays match the package's interpolated rotation on a smooth volume, and the opposite
    rotation does not."""
    n = 16
    vol = _blob(n, 2.0, (2.5, -2.0, 1.5))[..., None]        # off the centre, so the rotation moves it
    rot = (4.0, -6.0, 3.0)
    tr = ((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0), rot)
    base = MultiProjector(n, [(tr, ANGLES)], 1, None, False)
    b = base.fwd(vol)
    err = float((RayTraced(base, points=4).fwd(vol) - b).abs().max())
    wrong = MultiProjector(n, [(tr[:3] + (tuple(-v for v in rot),), ANGLES)], 1, None, False)
    err_wrong = float((RayTraced(wrong, points=4).fwd(vol) - b).abs().max())
    print(f'rotation: largest difference {err / float(b.max()):.3f} of the peak, opposite rotation {err_wrong / float(b.max()):.3f}')
    assert err < 0.05 * float(b.max()) and err_wrong > 3 * err


def test_directions_match_the_strain_weights():
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    rt = RayTraced(base)
    w = base.strain_weights()
    k = 0
    for s in range(2):
        for v in range(len(ANGLES)):
            D = rt.point_rays(s, v)[1]
            nx, ny, nz = D[1], D[0], D[2]
            assert np.allclose(w[k], [nx * nx, ny * ny, nz * nz, 2 * nx * ny, 2 * ny * nz, 2 * nx * nz], atol=1e-6)
            k += 1


def test_adjoint_with_rotation_and_cut():
    torch.manual_seed(3)
    V = _sphere_fractions(N, 4.2)
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 2, OFFSETS, False, 2, [np.linspace(-.2, .2, 5), None])
    rt = RayTraced(base, points=2, cut=V)
    x = torch.randn(N, N, N, 2) * (V > 0)[..., None]
    y = torch.randn(sum(base.counts), 2)
    lhs, rhs = float((rt.fwd(x) * y).sum()), float((x * rt.back(y)).sum())
    assert abs(lhs - rhs) < 1e-5 * abs(lhs)


@pytest.mark.parametrize('kind', ['detector', 'fine'])
def test_mean_rays_are_the_mean_of_the_sub_rays(kind):
    vol = _blob(2 * N if kind == 'fine' else N)[..., None]
    series = [(m[:3], ANGLES[:2]) for m in MOUNTS]       # no rotation: the package's rotation loses the edges' content
    make = (lambda on: FineProjector(N, series, 1, OFFSETS, False, 2, sub_rays=on)) if kind == 'fine' else \
        (lambda on: DetectorSubRays(N, series, 1, OFFSETS, False, 2, sub_rays=on))
    sub = RayTraced(make(True), points=8)               # enough points for the comparison with the package
    mean = sub.with_sub_rays(False)
    assert isinstance(mean, RayTraced) and not mean.base.sub_rays
    a = sub.fwd(vol).reshape(-1, 4).mean(1)
    assert torch.allclose(mean.fwd(vol)[:, 0], a, atol=1e-5 * float(a.abs().max()))
    b = make(True).fwd(vol)[:, 0]           # the package's projections, as a check of the scale and the ray order
    assert float((sub.fwd(vol)[:, 0] - b).abs().max()) < 0.05 * float(b.abs().max())


def test_a_whole_voxel_move_is_a_roll():
    vol = torch.zeros(N, N, N, 1)
    vol[3:-3, 3:-3, 3:-3] = torch.rand(N - 6, N - 6, N - 6, 1)          # nothing reaches the edges after the move
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    rt = RayTraced(base, points=2)
    moved = rt.moved((1.0, 0.0, -2.0))
    want = rt.fwd(torch.roll(vol, (1, -2), (0, 2)))
    assert torch.allclose(moved.fwd(vol), want, atol=1e-5 * float(want.abs().max()))


def test_copies_share_their_matrices_and_ops_agree():
    vol = torch.rand(N, N, N, 3)
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    rt = RayTraced(base, points=2)
    full = rt.with_q(3).fwd(vol)
    assert rt.with_q(3)._mats is rt._mats and rt.with_q(3).Q == 3
    per = torch.cat([rt.project_series(s, vol) for s in range(2)], 0)
    assert torch.allclose(full, per)
    v = len(ANGLES) + 2                                   # the second series' third view
    f, b = tomo._single_view_ops(rt, v, 3)
    rpv = rt.rays_per_view
    assert torch.allclose(f(vol), full[v * rpv:(v + 1) * rpv], atol=1e-5)
    y = torch.randn(rpv, 3)
    assert abs(float((f(vol) * y).sum()) - float((vol * b(y)).sum())) < 1e-4 * float((f(vol) * y).abs().sum())
    assert tomo._geometry_key(rt)[0] == 'traced'


def test_geometry_change_rebuilds_the_matrices():
    vol = _blob()[..., None]
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    rt = RayTraced(base, points=2)
    before, key = rt.fwd(vol), tomo._geometry_key(rt)
    rt.set_view_offsets(1, np.linspace(-0.3, 0.3, len(ANGLES)))
    after = rt.fwd(vol)
    assert not torch.allclose(before, after) and tomo._geometry_key(rt) != key
    assert torch.allclose(after, RayTraced(base, points=2).fwd(vol))


def test_plane_cuts_follow_a_sphere():
    """The plane cuts' pixel paths through a sphere are much closer to the exact chords than the voxel boxes'."""
    R = 4.6
    V = _sphere_fractions(N, R)
    base = MultiProjector(N, [(m, ANGLES[1:3]) for m in MOUNTS], 1, OFFSETS, False)
    box, cut = RayTraced(base, points=4, support=V > 0), RayTraced(base, points=4, cut=V)
    c = (N - 1) / 2
    exact = []
    for s in range(2):
        for v in range(2):
            X, D = cut.point_rays(s, v)
            q = X - c
            d2 = (q * q).sum(-1) - (q @ D) ** 2
            exact.append((2 * np.sqrt(np.clip(R * R - d2, 0, None))).reshape(-1, 16).mean(1))
    exact = torch.tensor(np.concatenate(exact), dtype=torch.float32)
    behind = exact > 0.5
    rms = lambda w: float(((w[:, 0] - exact)[behind] ** 2).mean().sqrt())   # noqa: E731
    e_box, e_cut = rms(box.fwd(V[..., None])), rms(cut.fwd(V[..., None]))
    assert e_cut < e_box / 3


def test_transmission_average_refuses_a_traced_projector():
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    fake = type('Fit', (), {})()
    fake.proj, fake.fit = RayTraced(base), None
    with pytest.raises(ValueError):
        tomo.TomoFit.set_transmission_average(fake, 2)


def test_cut_slope_is_the_cut_volume_derivative():
    torch.manual_seed(4)
    m = torch.rand(60, 3, dtype=torch.float64)
    m[0] = torch.tensor([0.0, 0.0, 1.0]); m[1] = torch.tensor([1e-9, 0.3, 0.7]); m[2] = torch.tensor([0.0, 0.5, 0.5])
    m = m / m.sum(-1, keepdim=True)
    alpha = 0.01 + 0.98 * torch.rand(60, dtype=torch.float64)
    fd = (cut_volume(m, alpha + SLOPE_STEP) - cut_volume(m, alpha - SLOPE_STEP)) / (2 * SLOPE_STEP)
    assert torch.allclose(cut_slope(m, alpha), fd, atol=SLOPE_TOL, rtol=SLOPE_TOL)
    third = torch.full((1, 3), 1 / 3, dtype=torch.float64)
    assert abs(float(cut_slope(third, torch.tensor([0.5], dtype=torch.float64))) - 2.25) < 1e-12


def test_cut_area_is_the_plane_area():
    """A face-parallel plane, a plane normal to a body diagonal and one normal to a face diagonal, each through the
    voxel's centre or near it: a unit square, a regular hexagon and a 1 x sqrt(2) rectangle."""
    nrm = torch.tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=torch.float64)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True)
    area = cut_area(nrm, torch.tensor([0.2, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(area, torch.tensor([1.0, 3 * math.sqrt(3) / 4, math.sqrt(2)], dtype=torch.float64))


def _lone_cut(n, j, w, a):
    """Volume fractions (n, n, n) that are 1 where w . index < w . j, a at voxel j, and 0 elsewhere. Voxel j is the only
    cut voxel, and its face neighbours are full or empty. A change of its fraction therefore moves only its own plane."""
    idx = torch.stack(torch.meshgrid(*[torch.arange(n)] * 3, indexing='ij'), -1)
    level = (idx * torch.tensor(w)).sum(-1)
    V = (level < sum(wi * ji for wi, ji in zip(w, j))).float()
    V[j] = a
    return V


@pytest.mark.parametrize('w,a', [((1, 1, 1), 0.08), ((1, 1, 1), 0.5), ((1, 1, 0), 0.3), ((1, 1, 0), 0.85),
                                 ((1, 0, 0), 0.4)])
def test_tangent_is_the_derivative_of_the_cut_rays(w, a):
    """At a lone cut voxel, the tangent's rays of a change of its fraction are the finite difference of the rays,
    with the cut made again at each fraction."""
    j = (5, 6, 5)
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    e = torch.zeros(N, N, N)
    e[j] = 1.0

    def rays(x):                                 # the rays of voxel j's material alone, with the cut at fraction x
        V = _lone_cut(N, j, w, x)
        return RayTraced(base, points=3, cut=V).fwd((V * e)[..., None])[:, 0]
    fd = (rays(a + TANGENT_STEP) - rays(a - TANGENT_STEP)) / (2 * TANGENT_STEP)
    tan = RayTraced(base, points=3, cut=_lone_cut(N, j, w, a), with_tangent=True).tangent().fwd(e[..., None])[:, 0]
    big = float(tan.abs().max())
    assert big > 0 and int((tan != 0).sum()) > 10
    assert float((tan - fd).abs().max()) < TANGENT_TOL * big


def _block_fractions(n):
    """Volume fractions (n, n, n) of a full block whose faces lie on the voxels' faces, so that no voxel has a plane."""
    V = torch.zeros(n, n, n)
    V[3:n - 3, 3:n - 3, 3:n - 3] = 1.0
    return V


@pytest.mark.parametrize('j,sign', [((2, 6, 6), 1), ((3, 6, 6), -1)])
def test_slope_fill_is_the_mean_change_from_empty_and_from_full(j, sign):
    """The tangent's rays of a change by slope_fill are the change of the rays with the cut made again. The even change is not."""
    V = _block_fractions(N)
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    seen = torch.ones_like(V).bool()
    d = torch.zeros_like(V)
    d[j] = sign * SLOPE_FILL
    rays = lambda x: RayTraced(base, points=3, cut=x, support=seen).fwd(x[..., None])                     # noqa: E731
    p = RayTraced(base, points=3, cut=V, support=seen, with_tangent=True, slope_fill=SLOPE_FILL)
    true, said, even = rays(V + d) - rays(V), p.tangent().fwd(d[..., None]), p.fwd(d[..., None])
    assert float((true - said).norm()) < SLOPE_FILL_TOL * float(true.norm())
    assert float((true - even).norm()) > 4 * SLOPE_FILL_TOL * float(true.norm())
    kept = RayTraced(base, points=3, cut=V, support=seen, with_tangent=True, slope_fill=SLOPE_FILL, even=d != 0)
    assert torch.allclose(kept.tangent().fwd(d[..., None]), even)


@pytest.mark.parametrize('group', [False, True])
def test_slope_fill_keeps_the_projection_and_the_adjoint(group):
    torch.manual_seed(6)
    V = _block_fractions(N)
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False, 2, sub_rays=group)
    kw = dict(points=2, cut=V, support=torch.ones_like(V).bool(), with_tangent=True, group_paths=group)
    p, q = RayTraced(base, slope_fill=SLOPE_FILL, **kw), RayTraced(base, **kw)
    x, y = torch.randn(N, N, N, 1), torch.randn(sum(base.counts), 1)
    assert torch.equal(p.fwd(x), q.fwd(x))
    t = p.tangent()
    assert not torch.allclose(t.fwd(x), q.tangent().fwd(x))
    assert float((t.fwd(x) * y).double().sum()) == pytest.approx(float((x * t.back(y)).double().sum()), rel=1e-4)
    assert p.moved((0.5, 0.0, 0.0), cut=V).slope_fill is None and p.with_q(2).slope_fill == SLOPE_FILL


@pytest.mark.parametrize('fill', [0.0, 0.5])
def test_slope_fill_must_leave_room_for_a_plane(fill):
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    with pytest.raises(ValueError, match='slope_fill'):
        RayTraced(base, cut=_block_fractions(N), slope_fill=fill)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='on_the_fly needs a CUDA device')
def test_slope_fill_on_the_fly_matches_the_stored_matrices():
    torch.manual_seed(7)
    V = _block_fractions(N).cuda()
    base = MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False)
    kw = dict(points=2, cut=V, support=torch.ones_like(V).bool(), with_tangent=True, slope_fill=SLOPE_FILL)
    p, q = RayTraced(base, **kw).tangent(), RayTraced(base, on_the_fly=True, **kw).tangent()
    x, y = torch.randn(N, N, N, 1, device='cuda'), torch.randn(sum(base.counts), 1, device='cuda')
    assert torch.allclose(p.fwd(x), q.fwd(x), atol=1e-4) and torch.allclose(p.back(y), q.back(y), atol=1e-4)


def test_tangent_adjoint_and_builds():
    torch.manual_seed(5)
    V = _sphere_fractions(N, 4.2)
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 2, OFFSETS, False, 2, [np.linspace(-.2, .2, 5), None])
    rt = RayTraced(base, points=2, cut=V, with_tangent=True)
    x = torch.randn(N, N, N, 2) * (V > 0)[..., None]
    y = torch.randn(sum(base.counts), 2)
    plain = rt.fwd(x)
    A0 = rt._mats[0][1]
    tg = rt.tangent()
    t_x = tg.fwd(x)
    assert rt._mats[0][1] is A0                                    # one tracing made both
    lhs, rhs = float((t_x * y).sum()), float((x * tg.back(y)).sum())
    assert abs(lhs - rhs) < 1e-5 * abs(lhs)
    assert not torch.allclose(t_x, plain) and torch.allclose(rt.fwd(x), plain)
    lazy = RayTraced(base, points=2, cut=V)                       # the tangent's matrices built at its first use
    assert torch.allclose(lazy.fwd(x), plain) and torch.allclose(lazy.tangent().fwd(x), t_x, atol=1e-5)
    assert rt.moved((0.5, 0.0, 0.0), cut=V).with_tangent and tg.with_q(1).fwd(x[..., :1]).shape[1] == 1
    u = torch.randn(N, N, N, 2) * (V > 0)[..., None]               # one split projection equals the three it replaces
    want = plain + tg.fwd(u) - rt.fwd(u)
    assert torch.allclose(rt.split_fwd(x, u), want, atol=1e-5) and torch.allclose(tg.split_fwd(x, u), want, atol=1e-5)
    b, d = rt.split_back(y)
    assert torch.allclose(b, rt.back(y), atol=1e-5) and torch.allclose(d, tg.back(y) - rt.back(y), atol=1e-5)
    bare = RayTraced(base, points=2)
    assert bare.tangent() is bare
    with pytest.raises(ValueError):
        bare.split_fwd(x, u)
    with pytest.raises(NotImplementedError):
        tg.view_ops(0, 2)


STRIP_TILT_DEG = 1.0    # the grazing plane's tilt from the beam
STRIP_STEP = 0.1        # ... its move (in voxels)
STRIP_TOL = 1e-2        # ... the tangent's relative error for that move (measured 1.6e-5; 0.49 for lone point rays)
STRIP_PATH_TOL = 1e-3   # ... and the rays' largest error (in voxels; measured 2.3e-5; 0.23 for lone point rays)
GROUP_MU = 0.4          # the attenuation per voxel that checks the grouped rays
GROUP_SHARE = 0.5       # ... and their transmission error over that of neighbouring point rays, at most
COARSE_VOXELS = 1.0      # one point ray's largest error in a ray's path through a box (voxels)
CUT_VOXELS_TOL = 1e-6   # the matrices traced through the cut voxels alone: their agreement (single precision)
GROUP_CHUNK = 2 ** 15   # plane crossings per chunk that split a view's point rays
FLY_N = 14              # the on-the-fly test: the grid's side
FLY_TOL = 5e-5          # ... and the largest difference from the stored matrices, as a share of the largest value (single
                        # precision, where a point ray crosses a plane at a shallow angle)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the on-the-fly projections need a CUDA device')
@pytest.mark.parametrize('with_cut', [False, True])
def test_on_the_fly_projections_equal_the_stored_ones(with_cut):
    """The projections, their adjoint, the tangent and the single-view functions found on the fly equal those of the
    stored matrices, for turned and shifted mounts, a moved volume and more volumes than one kernel call takes."""
    ang = np.linspace(0, np.pi, 5, endpoint=False)
    series = [('z', ang), (((2, 0, 1), (1, -1, 1), (0.3, -0.2, 0.4), (0.4, -0.7, 1.1)), ang + 0.1), ('y', ang)]
    mp = MultiProjector(FLY_N, series, 1, [0.2, -0.3, 0.0], ror_mask=False)
    x = torch.arange(FLY_N, dtype=torch.float32, device='cuda') - (FLY_N - 1) / 2
    r = (x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2).sqrt()
    c = (FLY_N / 2 - 1.6 - r).clamp(0, 1)
    g = torch.Generator(device='cuda').manual_seed(0)
    for Q in (1, 3, 6):
        kw = dict(points=3, cut=c if with_cut else None, with_tangent=with_cut)
        a, b = (RayTraced(mp, on_the_fly=fly, **kw).moved((0.5, 0.0, 0.5), kw['cut']).with_q(Q) for fly in (False, True))
        vols = torch.rand(FLY_N, FLY_N, FLY_N, Q, device='cuda', generator=g) * (c > 0)[..., None]
        rays = torch.rand(sum(mp.counts), Q, device='cuda', generator=g)
        pairs = [(a, b)] + ([(a.tangent(), b.tangent())] if with_cut else [])
        for p, q in pairs:
            for u, w in ((p.fwd(vols), q.fwd(vols)), (p.back(rays), q.back(rays))):
                assert (u - w).abs().max() < FLY_TOL * u.abs().max()
        (f0, b0), (f1, b1) = a.view_ops(7, Q), b.view_ops(7, Q)
        for u, w in ((f0(vols), f1(vols)), (b0(rays[:a.rays_per_view]), b1(rays[:a.rays_per_view]))):
            assert (u - w).abs().max() < FLY_TOL * u.abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the on-the-fly projections need a CUDA device')
def test_coarse_takes_fewer_point_rays_and_keeps_the_adjoint():
    """The coarse copy's rays equal those of a projector made with that many point rays where no voxel is cut. With a
    cut, its back is the adjoint of its fwd, its rays are near the full projector's, and the full projector is unchanged."""
    base = MultiProjector(FLY_N, [('z', np.linspace(0.1, np.pi, 5, endpoint=False))], 1, [0.2], ror_mask=False)
    g = torch.Generator(device='cuda').manual_seed(0)
    vol = torch.rand(FLY_N, FLY_N, FLY_N, 1, device='cuda', generator=g)
    few = RayTraced(base, points=4, on_the_fly=True).coarse(2).fwd(vol)
    assert torch.equal(few, RayTraced(base, points=2, on_the_fly=True).fwd(vol))
    V = _tilted_box(FLY_N, 4.2).cuda()
    p = RayTraced(base, points=4, cut=V, on_the_fly=True)
    before = p.fwd(V[..., None])
    c = p.coarse(1)
    x, y = vol * (V > 0)[..., None], torch.rand(sum(base.counts), 1, device='cuda', generator=g)
    a, b = float((c.fwd(x).double() * y).sum()), float((x.double() * c.back(y)).sum())
    assert abs(a - b) < FLY_TOL * abs(a)
    assert 0 < (c.fwd(V[..., None]) - before).abs().max() < COARSE_VOXELS
    assert torch.equal(p.fwd(V[..., None]), before)
    stored = RayTraced(base, points=2)
    assert stored.coarse(1) is stored


def _tilted_box(n, half):
    """The volume fractions of a box turned against the grid, roughly."""
    x = torch.arange(n, dtype=torch.float64) - (n - 1) / 2
    turn = torch.as_tensor(raytrace.rotation_matrix((3.0, -5.0, 7.0)), dtype=torch.float64)
    g = torch.stack(torch.meshgrid(x, x, x, indexing='ij'), -1) @ turn
    return (half + 0.5 - g.abs()).clamp(0, 1).prod(-1).float()


@pytest.mark.parametrize('layout', ['plain', 'sub_rays', 'means'])
def test_tracing_the_cut_voxels_alone_gives_the_same_matrices(layout, monkeypatch):
    """With on_the_fly, the matrices traced through the cut voxels alone equal those of point rays traced through the
    whole volume, for views along the grid's axes, turned mounts, a moved volume and every ray layout."""
    series = [(mount, ANGLES) for mount in MOUNTS]
    base = (MultiProjector(N, series, 1, OFFSETS, False) if layout == 'plain' else
            DetectorSubRays(N, series, 1, OFFSETS, False, 2, sub_rays=layout == 'sub_rays'))
    V = _tilted_box(N, 3.7)
    make = lambda: RayTraced(base, points=2, cut=V, with_tangent=True, on_the_fly=True).moved((0.5, 0.0, 0.5), V, V > 0)
    new = make()
    assert new._point_grid() is not None
    old = make()
    monkeypatch.setattr(old, '_point_grid', lambda: None)
    for s in range(len(MOUNTS)):
        for a, b in zip(new._entry(s, 'cpu'), old._entry(s, 'cpu')):
            assert a.values().numel() > PLANE_CUTS_MIN
            a, b = a.to_dense(), b.to_dense()
            assert (a - b).abs().max() < CUT_VOXELS_TOL * b.abs().max()


def _half_space(d):
    """The volume fractions of the material below a plane STRIP_TILT_DEG from the beam of the view at angle 0."""
    t = math.radians(STRIP_TILT_DEG)
    nrm = torch.tensor([math.sin(t), math.cos(t), math.sin(t)], dtype=torch.float64)
    return _plane_fractions(N, nrm / nrm.norm(), d).float()


def _grazing_rays(V, points):
    base = MultiProjector(N, [(((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0)), ANGLES[:1])], 1, None, False)
    return RayTraced(base, points=points, cut=V, with_tangent=True)


def test_a_grazing_plane_moves_the_rays_smoothly():
    """The tangent predicts the rays' change when a plane almost parallel to the beam moves by a real step, because each
    point ray stands for its strip of the detector cell."""
    V0, V1 = _half_space(0.2), _half_space(0.2 + STRIP_STEP)
    p0, p1 = _grazing_rays(V0, 4), _grazing_rays(V1, 4)
    real = p1.fwd(V1[..., None]) - p0.fwd(V0[..., None])
    model = p0.tangent().fwd((V1 - V0)[..., None])
    assert float((model - real).norm() / real.norm()) < STRIP_TOL


def test_a_grazing_plane_needs_few_point_rays():
    """At a plane almost parallel to the beam, the rays of 4 x 4 point rays are those of many point rays."""
    V = _half_space(0.2)
    few, many = (_grazing_rays(V, k).fwd(V[..., None]) for k in (4, 32))
    assert float((few - many).abs().max()) < STRIP_PATH_TOL


def _grouped(V, points=4, factor=2, **kw):
    base = DetectorSubRays.from_multi(MultiProjector(N, [(((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0)), ANGLES),
                                                         (((1, 2, 0), (1, 1, 1), (0.0, 0.0, 0.0)), ANGLES)], 1, None, False), factor)
    return RayTraced(base, points=points, cut=V, **kw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled tracer needs a GPU')
@pytest.mark.parametrize('with_cut', [False, True])
def test_the_compiled_tracer_builds_the_same_matrices(with_cut, monkeypatch):
    """The matrices from triton_raytrace.pieces have the entries of those traced view by view, with and without a cut, and group_paths
    joins the same point rays. The series' mount is turned, so that no ray runs along a face."""
    pytest.importorskip('triton')
    n, dev = 20, torch.device('cuda')
    x = torch.arange(n, dtype=torch.float64) - (n - 1) / 2
    r = torch.stack(torch.meshgrid(x, x, x, indexing='ij')).norm(dim=0)
    cut = (7.3 - r).clamp(-0.5, 0.5) + 0.5
    base = DetectorSubRays(n, [(((0, 1, 2), (1, 1, 1), (0.1, -0.2, 0.05), (1.0, -0.7, 0.5)), np.array([0.1, 0.9, 2.0]))], 1, [0.1], False, 2,
                           sub_rays=True)
    kw = dict(cut=cut.float(), with_tangent=True) if with_cut else dict(support=cut > 0)
    one, two = (RayTraced(base, group_paths=True, **kw) for _ in range(2))
    a = one._entry(0, dev)
    monkeypatch.setattr(RayTraced, '_compiled', lambda self, device: False)
    b = two._entry(0, dev)
    assert all(torch.equal(one._groups[k], two._groups[k]) for k in two._groups)
    for p, q in zip(a, b):
        assert (p is None) == (q is None)
        if p is not None:
            assert torch.equal(p.col_indices(), q.col_indices()) and torch.equal(p.crow_indices(), q.crow_indices())
            assert float((p.values() - q.values()).abs().max()) < COMPILED_TOL


def _planes_of(V, monkeypatch, compiled):
    """plane_cuts of V on the GPU, with or without the compiled kernels (nvrtc_raytrace)."""
    with monkeypatch.context() as m:
        if not compiled:
            m.setattr(raytrace, '_compiled_planes', lambda x: False)
        return raytrace.plane_cuts(V.cuda())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
@pytest.mark.parametrize('volume', ['sphere', 'rough', 'full'])
def test_the_compiled_kernels_find_the_same_planes(volume, monkeypatch):
    """The planes of the compiled kernels (nvrtc_raytrace) are those of raytrace's own operations: for a sphere, for a
    random volume that fills the grid to its sides, and for a full volume, which has none."""
    from mbirtorch.hsnt.strain import nvrtc
    if not nvrtc.available():
        pytest.skip('PyTorch has no run-time compiler')
    V = {'sphere': lambda: torch.as_tensor(_sphere_fractions(N, 0.35 * N)).float(), 'full': lambda: torch.ones(N, N, N),
         'rough': lambda: torch.rand(N, N + 2, N - 3, generator=torch.Generator().manual_seed(6))}[volume]()
    (mask, nrm, off), (mask_, nrm_, off_) = (_planes_of(V, monkeypatch, c) for c in (True, False))
    assert torch.equal(mask, mask_) and bool(mask.any()) == (volume != 'full')
    assert nrm.shape == nrm_.shape and off.shape == off_.shape and nrm.dtype == nrm_.dtype and off.dtype == off_.dtype
    if volume != 'full':
        assert float((nrm - nrm_).abs().max()) < COMPILED_TOL and float((off - off_).abs().max()) < COMPILED_TOL


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
def test_planes_without_the_run_time_compiler(monkeypatch):
    """Without PyTorch's run-time compiler the planes are the same, and a FallbackWarning says so once."""
    from mbirtorch.hsnt.strain import model, nvrtc
    V = torch.as_tensor(_sphere_fractions(N, 0.35 * N)).float()
    want = _planes_of(V, monkeypatch, False)
    monkeypatch.setattr(nvrtc, 'available', lambda: False)
    monkeypatch.setattr(model, '_PROCESS_WARNED', set())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        got = raytrace.plane_cuts(V.cuda())
    assert sum(issubclass(x.category, model.FallbackWarning) for x in w) == 1
    assert all(torch.equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize('make', [lambda mp: mp, lambda mp: DetectorSubRays.from_multi(mp, 2)])
def test_displaced_chips_see_the_sample_displaced(make):
    """A displacement of every chip is a move of the mount: along the channels it is a channel offset, and along the rows
    a shift along the rotation axis. A displacement of one chip changes only that chip's rays, by the same amount. The
    numpy and the torch point rays agree."""
    V = _blob()
    base = lambda **kw: make(MultiProjector(N, [(((0, 1, 2), (1, 1, 1), (0.0, 0.0, kw.get('row', 0.0))), ANGLES)], 1,
                                            [kw.get('channel', 0.0)], ror_mask=False))
    rays = lambda p: p.fwd(V[..., None].float())
    support = torch.ones(N, N, N, dtype=torch.bool)
    plain, moved = RayTraced(base(), support=support), RayTraced(base(), support=support)
    chips = np.zeros((1, 2, 2, 2))
    for axis, name in ((0, 'row'), (1, 'channel')):
        want = rays(RayTraced(base(**{name: -CHIP_MOVE}), support=support))
        chips[:] = 0; chips[..., axis] = CHIP_MOVE
        moved.set_chip_moves(chips)
        assert float((rays(moved) - want).abs().max()) < CHIP_TOL * float(want.max())
        chips[:] = 0; chips[0, 1, 0, axis] = CHIP_MOVE
        moved.set_chip_moves(chips)
        mine = torch.as_tensor(moved.chip_of_rays(0, 2) == 2).repeat(len(ANGLES))
        got, old = rays(moved).squeeze(-1), rays(plain).squeeze(-1)
        assert mine.numel() == got.numel() and torch.equal(got[~mine], old[~mine])
        assert float((got[mine] - want.squeeze(-1)[mine]).abs().max()) < CHIP_TOL * float(want.max())
    X, D = moved.point_rays(0, 1)
    Y, D_ = moved.point_rays(0, 1, 'cpu')
    assert np.abs(X - Y.numpy()).max() < 1e-12 and np.array_equal(D, D_)
    key = moved.geometry_key()
    moved.set_chip_moves(None)
    assert moved.geometry_key() != key and torch.equal(rays(moved), rays(plain))
    with pytest.raises(ValueError):
        moved.set_chip_moves(np.zeros((2, 2, 2)))


def test_paths_are_continuous_where_a_layer_empties_or_fills():
    """The top layer of a flat slab adds nearly no path when it is nearly empty, half of a full layer's path when it is
    half full, and nearly all of it when it is nearly full. LAYER_ANGLE turns the beam from the layer."""
    n, lo, hi = 16, 4, 12

    def path(fill):
        c = torch.zeros(n, n, n, dtype=torch.float64)
        c[lo:hi, lo:hi, lo:hi] = 1
        c[lo:hi, hi, lo:hi] = fill
        base = MultiProjector(n, [(((0, 1, 2), (1, 1, 1), (0., 0., 0.)), np.array([LAYER_ANGLE]))], 1, [0.], ror_mask=False)
        return float(RayTraced(base, cut=c.float(), support=c > 0).fwd(c[..., None].float()).double().sum())
    whole = path(1.0) - path(0.0)
    near = 2 * raytrace.CUT_MIN                      # just inside the range of the fills that are cut
    for fill in (near, 0.5, 1 - near):
        assert abs((path(fill) - path(0.0)) / whole - fill) < LAYER_TOL, fill


def test_grouped_rays_keep_the_mean_path_and_the_transmission():
    """At a grazing plane, rays that join point rays with near paths keep each pixel's mean path, and their mean
    transmission is much nearer to that of single point rays than neighbouring point rays' is."""
    V = _half_space(0.2)
    pixels = lambda p, f: p.fwd(V[..., None])[:, 0].double().reshape(-1, f * f)
    near, grouped = pixels(_grouped(V), 2), pixels(_grouped(V, group_paths=True), 2)
    fine = pixels(_grouped(V, points=1, factor=8), 8)
    assert torch.allclose(near.mean(1), grouped.mean(1), atol=1e-5)
    seen = lambda w: torch.exp(-GROUP_MU * w).mean(1)
    err = [float((seen(w) - seen(fine)).norm()) for w in (near, grouped)]
    assert err[1] < GROUP_SHARE * err[0], err


def test_grouped_rays_of_a_moved_copy(monkeypatch):
    """A moved copy joins the point rays that its projector joins, whichever is built first and whatever their chunks are."""
    V = _sphere_fractions(N, 4.2)
    inner = V * (torch.arange(N) < N // 2).float()              # a smaller box, so other chunks
    want = None
    for size in (2 ** 24, GROUP_CHUNK):
        monkeypatch.setattr(raytrace, 'TRACE_CHUNK', size)
        p = _grouped(V, group_paths=True, with_tangent=True)
        far = p.moved((0.5, 0.0, 0.5), cut=inner)
        got = far.fwd(inner[..., None]), p.fwd(V[..., None]), p.tangent().fwd(V[..., None])
        assert torch.equal(p.moved((0.0, 0.0, 0.0), cut=V).fwd(V[..., None]), got[1])
        assert want is None or all(torch.allclose(a, b, atol=1e-5) for a, b in zip(got, want))
        want = got


def test_grouped_rays_refuse_what_they_cannot_do():
    V = _sphere_fractions(N, 4.2)
    with pytest.raises(NotImplementedError):
        _grouped(V, group_paths=True, on_the_fly=True)
    with pytest.raises(ValueError):
        RayTraced(MultiProjector(N, [(m, ANGLES) for m in MOUNTS], 1, OFFSETS, False), cut=V, group_paths=True)


def test_point_rays_on_a_device():
    """The point rays that point_rays computes on a device equal its numpy ones, for a turned and shifted mount with view
    offsets and a moved volume."""
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 2, OFFSETS, False, 2, [np.linspace(-.2, .2, 5), None])
    rt = RayTraced(base, points=3).moved((0.5, 0.0, 0.5))
    for s in range(len(MOUNTS)):
        (X, D), (Y, E) = rt.point_rays(s, 3), rt.point_rays(s, 3, 'cpu')
        assert Y.dtype == torch.float64 and np.allclose(X, Y.numpy(), rtol=0, atol=1e-11) and np.array_equal(D, E)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_held_planes_keep_their_directions(device):
    """With the planes held, a step of one voxel's volume fraction leaves the directions of the neighbours' planes. A voxel that comes
    into the cut from full gets a plane of its own."""
    base = MultiProjector(N, [('x', np.linspace(0, np.pi, 5, endpoint=False))], 1, ror_mask=False)
    V = _sphere_fractions(N, 3.7).to(device).double()
    ref = RayTraced(base, cut=V)
    index, nrm, _ = ref._cut_planes(device)
    at = index[len(index) // 2]
    V2 = V.clone().reshape(-1)
    V2[at] += 0.05 if V2[at] < 0.5 else -0.05
    entering = torch.nonzero((V2 >= 1) & raytrace.boundary_voxels(V).reshape(-1))[0, 0]
    V2[entering] = 0.9
    V2 = V2.reshape(V.shape)
    free, held = RayTraced(base, cut=V2), RayTraced(base, cut=V2)
    held.hold_planes(ref)
    i2, n2, off = held._cut_planes(device)
    old = torch.isin(i2, index)
    assert torch.equal(i2[old], index) and torch.equal(n2[old], nrm)
    assert i2[~old].tolist() == [int(entering)]
    assert not torch.equal(free._cut_planes(device)[1][torch.isin(free._cut_planes(device)[0], index)], nrm)
    assert torch.allclose(raytrace.plane_offsets(n2, V2.reshape(-1)[i2]), off)
    on_cpu = held._cut_planes('cpu')
    assert torch.equal(on_cpu[1], n2.cpu())                  # the held planes serve every device
    with pytest.raises(RuntimeError, match='first projection'):
        held.hold_planes(ref)
    with pytest.raises(ValueError, match='cut'):
        RayTraced(base).hold_planes(ref)


def test_a_projector_held_at_its_own_cut_is_the_same():
    base = MultiProjector(N, [('x', np.linspace(0, np.pi, 5, endpoint=False))], 1, ror_mask=False)
    V = _sphere_fractions(N, 3.7).double()
    ref, held = RayTraced(base, cut=V), RayTraced(base, cut=V)
    held.hold_planes(ref)
    x = V[..., None].float().contiguous()
    assert torch.equal(ref.fwd(x), held.fwd(x))
