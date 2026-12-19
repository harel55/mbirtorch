"""Tests of the ray-traced projector (mbirtorch.hsnt.strain.raytrace): the plane cut's volume, the traced segments,
agreement with the package's projectors where their footprint is exact, the mount's rotation, the adjoint, the ray
layouts of DetectorSubRays and FineProjector, moves, shared matrices, rebuilds after a geometry change, and the plane
cuts' paths through a sphere."""
import math
import warnings

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain import tomo
from mbirtorch.hsnt.strain.raytrace import RayTraced, _segments, cut_volume, plane_cuts
from mbirtorch.hsnt.strain.tomo import DetectorSubRays, FineProjector, MultiProjector

warnings.filterwarnings('ignore', message='.*[Ss]parse.*')

N = 12                                   # the test volumes' side
ANGLES = np.array([0.0, 0.3, np.pi / 4, 1.2, np.pi / 2])
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25)),
          ((1, 2, 0), (1, -1, 1), (0.0, 0.4, -0.3), (1.5, -2.0, 0.5))]
OFFSETS = [0.4, -0.3]
SAMPLES = 40                             # midpoints per axis of the sampled volumes that check the cut volume
CUT_TOL = 2e-3                           # the sampled volumes' accuracy at that many midpoints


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
