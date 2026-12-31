"""Tests of the compiled projector without stored matrices (mbirtorch.hsnt.strain.nvrtc_trace) against RayTraced on small
 They need a CUDA device. A difference of two sets of rays is the largest one over the largest ray, and that of two
volumes is the largest one over the largest voxel."""
import itertools
import math
import warnings

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.geometry import rotation_matrix
from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced
from mbirtorch.hsnt.strain import nvrtc_trace, tomo
from mbirtorch.hsnt.strain.raytrace import RayTraced, cut_volume
from mbirtorch.hsnt.strain.tomo import DetectorSubRays, FineProjector, MultiProjector

warnings.filterwarnings('ignore', message='.*[Ss]parse.*')

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

DEV = torch.device('cuda')
SUB = 6                                  # samples per voxel axis for a body's volume fractions
SHEARS = ((0, 1), (1, 2), (0, 2))        # the pairs of axes along which the moved copies are moved
N = 18
FWD_TOL, BACK_TOL = 2e-6, 5e-6           # without a cut
CUT_TOL = 1e-5                           # with a cut, and for the single rays of group_paths
TANGENT_TOL = 1e-4                       # the derivative and the split projections
ADJOINT_TOL = 1e-5
GROUP_SHARE = 1e-5                       # the largest share of the point rays that may join another ray than RayTraced's
LONGEST = 4.0                            # the largest change of a voxel's entry that one point ray makes, in voxels
ANGLES = np.array([0.1, 0.9, math.pi / 4, 2.0, 2.9])
TILTED = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25), (1.0, -0.7, 0.5)),
          ((1, 2, 0), (1, -1, 1), (0.0, 0.4, -0.3), (1.5, -2.0, 0.5)),
          ((2, 0, 1), (-1, 1, -1), (1.2, -0.6, 0.1), (-3.0, 1.0, 2.0))]
STRAIGHT = [((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0)), ((2, 0, 1), (-1, 1, -1), (2.0, -1.0, 3.0))]
ALONG = np.array([0.0, math.pi / 4, math.pi / 2, 2.5, math.pi])          # views along the grid's axes and its diagonal



def base(kind='sub', n=N, mounts=TILTED, angles=ANGLES, factor=2):
    series, off = [(m, angles) for m in mounts], [0.4, -0.3, 0.15][:len(mounts)]
    k = len(angles)
    moves = [np.linspace(-.2, .2, k), None, np.linspace(.4, -.3, k)][:len(mounts)]
    if kind == 'multi':
        return MultiProjector(n, series, 1, off, False, moves)
    if kind.startswith('fine'):
        return FineProjector(n // factor, series, 1, off, False, factor, moves, sub_rays=kind == 'fine')
    return DetectorSubRays(n, series, 1, off, False, factor, moves, sub_rays=kind == 'sub')


def sampled(n, inside, dev):
    """The volume fractions (n, n, n) of the body where inside(points) holds, for points relative to the grid's middle."""
    p = (torch.arange(n * SUB, dtype=torch.float32, device=dev) + 0.5) / SUB - n / 2
    out = torch.empty(n, n, n, device=dev)
    for i in range(n):
        g = torch.stack(torch.meshgrid(p[i * SUB:(i + 1) * SUB], p, p, indexing='ij'), -1)
        out[i] = inside(g).float().reshape(SUB, n, SUB, n, SUB).mean((0, 2, 4))
    return out


def cube(n, dev, side, turn):
    """The volume fractions of a turned cube of the given side in voxels."""
    R = torch.as_tensor(rotation_matrix(turn), dtype=torch.float32, device=dev)
    half = 0.5 * side
    return sampled(n, lambda g: (g @ R).abs().amax(-1) < half, dev)


def sphere(n, dev, radius):
    """The volume fractions of a sphere about the grid's middle."""
    return sampled(n, lambda g: g.norm(dim=-1) < radius, dev)


def grown(V, by=1):
    """The voxels within by voxels of those with material."""
    return torch.nn.functional.max_pool3d((V > 0).float()[None, None], 2 * by + 1, 1, by)[0, 0] > 0


def edge_mean(V, axes):
    """The mean of V over the voxels that a cell moved by half a voxel along the two axes overlaps."""
    for a in axes:
        V = 0.5 * (V + torch.cat([V.narrow(a, 1, V.shape[a] - 1), V.narrow(a, V.shape[a] - 1, 1)], a))
    return V


def copies(p, cut):
    """The three copies of the projector p moved by half a voxel along two axes, each with its own cut."""
    return [p.moved([0.5 if a in axes else 0.0 for a in range(3)], cut=edge_mean(cut, axes)) for axes in SHEARS]


def half_filled(n):
    """A block along the grid's axes whose outer voxels are half full."""
    V = torch.zeros(n, n, n, device=DEV)
    V[4:n - 4, 4:n - 4, 4:n - 4] = 0.5
    V[5:n - 5, 5:n - 5, 5:n - 5] = 1.0
    return V


BODIES = dict(sphere=lambda n: sphere(n, DEV, 0.36 * n), cube=lambda n: cube(n, DEV, 0.6 * n, (3.0, -5.0, 7.0)), half=half_filled)


def numbers(*shape, seed=0, signed=False):
    g = torch.Generator(device='cuda').manual_seed(seed)
    return torch.randn(*shape, device=DEV, generator=g) if signed else torch.rand(*shape, device=DEV, generator=g)


def rel(a, b):
    assert a.shape == b.shape
    return float((a - b).abs().max() / b.abs().max())


def near(what, a, b, tol):
    d = rel(a, b)
    print(f'DIFF {what}: {d:.1e} (limit {tol:.0e})')
    assert d < tol, f'{what}: {d:.2e} is not below {tol:.0e}'


def adjoint(what, x, ax, y, aty):
    """<A x, y> = <x, A^T y>, relative to the sum of the absolute products."""
    p, q = (ax.double() * y).sum(), (x.double() * aty).sum()
    d = float((p - q).abs() / (ax.double() * y).abs().sum())
    print(f'ADJOINT {what}: {d:.1e}')
    assert d < ADJOINT_TOL, f'{what}: {d:.2e}'


def pair(b, **kw):
    return RayTraced(b, with_tangent=kw.get('cut') is not None, **kw), FastTraced(b, **kw)


def rays_of(p, Q):
    return numbers(sum(p.counts), Q, seed=5)


@pytest.mark.parametrize('kind', ['multi', 'sub', 'means', 'fine', 'finemeans'])
@pytest.mark.parametrize('points', [1, 2, 3, 4])
def test_uncut_projections(kind, points):
    p, q = pair(base(kind), points=points)
    X = numbers(N, N, N, 2)
    near('fwd', q.fwd(X), p.fwd(X), FWD_TOL)
    Y = rays_of(p, 2)
    near('back', q.back(Y), p.back(Y), BACK_TOL)
    adjoint(kind, X, q.fwd(X), Y, q.back(Y))


@pytest.mark.parametrize('points', [8, 9])
def test_many_point_rays(points):
    """More point rays per pixel than threads per block."""
    p, q = pair(base('sub', mounts=TILTED[:1], angles=ANGLES[:2]), points=points, cut=BODIES['cube'](N), group_paths=True)
    X, Y = numbers(N, N, N, 1) * (p.cut > 0)[..., None], rays_of(p, 1)
    near('fwd', q.fwd(X), p.fwd(X), CUT_TOL)
    near('back', q.back(Y), p.back(Y), CUT_TOL)


@pytest.mark.parametrize('Q', [1, 2, 3, 4, 5, 6])
def test_numbers_of_volumes(Q):
    p, q = pair(base('sub'), points=2, cut=BODIES['sphere'](N), group_paths=True)
    X, Y = numbers(N, N, N, Q), rays_of(p, Q)
    near('fwd', q.with_q(Q).fwd(X), p.with_q(Q).fwd(X), CUT_TOL)
    near('back', q.with_q(Q).back(Y), p.with_q(Q).back(Y), CUT_TOL)
    near('tangent', q.tangent().fwd(X), p.tangent().fwd(X), TANGENT_TOL)
    near('split_fwd', q.split_fwd(X, X.flip(0)), p.split_fwd(X, X.flip(0)), TANGENT_TOL)
    for a, b in zip(q.split_back(Y), p.split_back(Y)):
        near('split_back', a, b, TANGENT_TOL)


@pytest.mark.parametrize('n', [16, 32])
@pytest.mark.parametrize('body', list(BODIES))
@pytest.mark.parametrize('group', [False, True])
def test_cut_projections(body, group, n):
    """Tilted mounts, a support larger than the body, slope_fill with even voxels, and moved copies with their own cut."""
    cut = BODIES[body](n)
    even = numbers(n, n, n) > 0.7
    p, q = pair(base('sub', n), points=4, cut=cut, support=grown(cut), group_paths=group, slope_fill=0.05, even=even)
    X, Z = numbers(n, n, n, 2), numbers(n, n, n, 2, seed=1)
    Y = rays_of(p, 2)
    pairs = [('grid', p, q)] + [(f'copy {i}', a, b) for i, (a, b) in enumerate(zip(copies(p, cut), copies(q, cut)))]
    for name, a, b in pairs:
        fa, fb = a.fwd(X), b.fwd(X)
        pixel = lambda r: r.reshape(-1, 4, r.shape[-1]).sum(1)                                                # noqa: E731
        near(f'{name} pixel sums', pixel(fb), pixel(fa), CUT_TOL)
        far = ((fb - fa).abs().amax(1) > CUT_TOL * fa.abs().max()).sum()
        assert group or far == 0
        room = moved = 0
        if group:
            moved = moved_point_rays(p, q)
            room = moved * LONGEST / 16                         # what the back-projection may change by, for rays between 0 and 1
            print(f'GROUPS {name}: {moved} of {16 * len(fa)} point rays in another group, {int(far)} of {len(fa)} rays beyond {CUT_TOL}')
            assert int(far) <= 2 * moved and moved <= GROUP_SHARE * 16 * len(fa)
        near(f'{name} back', b.back(Y), a.back(Y), CUT_TOL + room / float(a.back(Y).max()))
        s, t = a.tangent(), b.tangent()
        if not moved:
            near(f'{name} fwd', fb, fa, CUT_TOL)
            near(f'{name} tangent', t.fwd(X), s.fwd(X), TANGENT_TOL)
            near(f'{name} split_fwd', b.split_fwd(X, Z), a.split_fwd(X, Z), TANGENT_TOL)
            near(f'{name} tangent back', t.back(Y), s.back(Y), TANGENT_TOL)
            for x, y in zip(b.split_back(Y), a.split_back(Y)):
                near(f'{name} split_back', x, y, TANGENT_TOL)
        seen = b.support[..., None]
        assert not (b.back(Y) * ~seen).any() and torch.equal(b.fwd(X), b.fwd(X * seen))
        adjoint(f'{name}', X, fb, Y, b.back(Y))
        adjoint(f'{name} tangent', X, t.fwd(X), Y, t.back(Y))
        u, d = b.split_back(Y)
        split = b.split_fwd(X, Z)
        adjoint(f'{name} split', torch.cat([X, Z], -1), split, Y, torch.cat([u, d], -1))


def moved_point_rays(p, q):
    """The number of point rays that the RayTraced p and the FastTraced q put into different rays."""
    lay, many = q._layout_, 0
    r = torch.arange(lay.side, device=DEV)
    ray, inner = r // lay.cell, r % lay.cell
    order = (((ray[:, None] * lay.cells + ray[None, :]) * lay.cell + inner[:, None]) * lay.cell + inner[None, :]).reshape(-1)
    shifts = torch.arange(0, 32, lay.bits, device=DEV)
    for s in range(len(p._views)):
        q._entry(s, DEV)
        codes = ((q._groups[s].reshape(-1, lay.words)[..., None] >> shifts) & (2 ** lay.bits - 1)).reshape(-1, lay.words * len(shifts))[:, :lay.point_rays]
        for v, mine in enumerate(codes.reshape(p._views[s], lay.pixels, -1)):
            theirs = (p._groups[s, v].to(DEV).reshape(lay.pixels, -1) % lay.rays)[:, order]
            many += int((theirs != mine).sum())
    return many


@pytest.mark.parametrize('points', [1, 2, 4])
@pytest.mark.parametrize('move', [(0.0, 0.0, 0.0), (0.5, 0.0, 0.5)])
@pytest.mark.parametrize('kind', ['multi', 'sub'])
def test_rays_along_the_axes(points, move, kind):
    """Views along the grid's axes and its diagonal, where rays run along the voxels' faces and through their edges."""
    b = (MultiProjector(N, [(m, ALONG) for m in STRAIGHT], 1, None, False) if kind == 'multi' else
         DetectorSubRays(N, [(m, ALONG) for m in STRAIGHT], 1, None, False, 2))
    X, Y = numbers(N, N, N, 2), None
    for cut in (None, BODIES['half'](N)):
        p, q = pair(b, points=points, cut=cut, move=move, support=None if cut is None else grown(cut))
        Y = rays_of(p, 2)
        near('fwd', q.fwd(X), p.fwd(X), FWD_TOL if cut is None else CUT_TOL)
        near('back', q.back(Y), p.back(Y), BACK_TOL if cut is None else CUT_TOL)
        adjoint('along the axes', X, q.fwd(X), Y, q.back(Y))


FREE, ON_FACES = (0.03, -0.2, 0.25), (1 / 16, 1 / 16, 1 / 16)            # mounts' shifts: with the second one, point rays lie on the voxels' faces


@pytest.mark.parametrize('shift', [FREE, ON_FACES])
@pytest.mark.parametrize('tilt', [1e-14, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1])
def test_beams_nearly_along_an_axis(tilt, shift):
    """The accuracy holds for a mount that is tilted by any small angle (in degrees), also when point rays run almost within the voxels' faces."""
    mounts = [((0, 1, 2), (1, 1, 1), shift, (tilt, -0.7 * tilt, 0.5 * tilt))]
    b = DetectorSubRays(N, [(m, np.array([0.0, 0.8, math.pi / 2])) for m in mounts], 1, [0.0], False, 2, sub_rays=True)
    p, q = pair(b, points=4)
    X, Y = numbers(N, N, N, 1), rays_of(p, 1)
    near('fwd', q.fwd(X), p.fwd(X), FWD_TOL)
    near('back', q.back(Y), p.back(Y), BACK_TOL)
    adjoint('small tilt', X, q.fwd(X), Y, q.back(Y))


@pytest.mark.parametrize('points, move', [(1, (0.5, 0.0, 0.5)), (4, (1 / 16, 0.0, 0.0))])
@pytest.mark.parametrize('angle', [float(np.float32(math.pi / 2)), 1.570796, math.radians(90.001)])
def test_a_quarter_turn_that_is_not_exact(angle, points, move):
    """A view angle of 90 degrees that is rounded, with point rays on the voxels' faces."""
    series = [((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0)), np.array([0.0, angle])]
    b = MultiProjector(N, [series], 1, [0.0], False) if points == 1 else DetectorSubRays(N, [series], 1, [0.0], False, 2, sub_rays=True)
    p, q = pair(b, points=points, move=move)
    X, Y = numbers(N, N, N, 1), rays_of(p, 1)
    near('fwd', q.fwd(X), p.fwd(X), FWD_TOL)
    near('back', q.back(Y), p.back(Y), BACK_TOL)
    adjoint('quarter turn', X, q.fwd(X), Y, q.back(Y))


@pytest.mark.parametrize('tilt', [1e-6, 1e-3, 0.01, 0.03, 0.1, 0.3, 1.0])
def test_small_tilts_with_a_cut(tilt):
    """Views along the axes, with mounts that have free shifts and small tilts (in degrees), a cut and groups."""
    n, r = 32, np.random.default_rng(4)
    cut = BODIES['cube'](n)
    for _ in range(4):
        turn = r.normal(size=3)
        mount = ((2, 0, 1), (-1, 1, 1), tuple(r.uniform(-1, 1, 3)), tuple(tilt * turn / np.linalg.norm(turn)))
        b = DetectorSubRays(n, [(mount, np.array([0.0, math.pi / 2]))], 1, [float(r.uniform(-1, 1))], False, 2, sub_rays=True)
        p, q = pair(b, points=4, cut=cut, group_paths=True)
        X, Y = numbers(n, n, n, 1), rays_of(p, 1)
        near('small tilt with a cut, fwd', q.fwd(X), p.fwd(X), CUT_TOL)
        near('small tilt with a cut, back', q.back(Y), p.back(Y), CUT_TOL)
        near('small tilt with a cut, tangent', q.tangent().fwd(X), p.tangent().fwd(X), TANGENT_TOL)
        near('small tilt with a cut, tangent back', q.tangent().back(Y), p.tangent().back(Y), TANGENT_TOL)
        for x, y in zip(q.split_back(Y), p.split_back(Y)):
            near('small tilt with a cut, split_back', x, y, TANGENT_TOL)
        adjoint('cut, small tilt', X, q.fwd(X), Y, q.back(Y))


NUDGE = 1e-9            # a move of RayTraced's planes (in voxels) that takes them off the strips' edges


@pytest.mark.parametrize('turn', [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.05, 0.0, 0.0)])
@pytest.mark.parametrize('body', ['half', 'copy'])
def test_planes_on_the_edge_between_two_rays(body, turn):
    """A plane that runs along the beam on the edge between two point rays' strips. One of the two rays must have the whole derivative. RayTraced's rounding decides
    there which one has it, and it sometimes gives it to both or to none. So RayTraced's planes are moved a little, and FastTraced's are not."""
    angles = np.linspace(0, math.pi, 8, endpoint=False)
    b = DetectorSubRays(N, [(((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0), turn), angles)], 1, [0.0], False, 2, sub_rays=True)
    move, cut = (0.0, 0.0, 0.0), half_filled(N)
    if body == 'copy':                                              # a cube of whole voxels, seen by a copy moved by half a voxel along two axes
        move, cut = (0.5, 0.0, 0.5), edge_mean((cut == 1).float(), (0, 2))
    p, q = pair(b, points=4, cut=cut, move=move)
    index, normals, offsets = q._cut_planes(DEV)
    p._planes = {name: (index, normals, offsets + NUDGE) for name in ('cuda', 'cuda:0')}
    X, Z, Y = numbers(N, N, N, 1), numbers(N, N, N, 1, seed=1), rays_of(p, 1)
    s, t = p.tangent(), q.tangent()
    near('edge, tangent', t.fwd(X), s.fwd(X), TANGENT_TOL)
    near('edge, tangent back', t.back(Y), s.back(Y), TANGENT_TOL)
    near('edge, split_fwd', q.split_fwd(X, Z), p.split_fwd(X, Z), TANGENT_TOL)
    for x, y in zip(q.split_back(Y), p.split_back(Y)):
        near('edge, split_back', x, y, TANGENT_TOL)
    adjoint('edge', X, t.fwd(X), Y, t.back(Y))
    total = t.back(torch.ones_like(Y)).reshape(-1)[index] / (4 * len(angles))          # 1 up to the spacing of the point rays, with 4 rays per pixel
    print(f'EDGE {body} {turn}: total {float(total.min()):.3f} to {float(total.max()):.3f}')
    assert float((total - 1).abs().max()) < 0.1


@pytest.mark.parametrize('Q', [1, 2, 3, 4])
def test_rays_that_start_anywhere_in_memory(Q):
    """back takes rays that are a piece of a longer tensor, whatever their address."""
    q = FastTraced(base('sub'), points=2, cut=BODIES['cube'](N))
    count = sum(q.counts)
    for start in (1, 2, 3):
        Y = numbers(count * Q + start, seed=2)[start:].view(count, Q)
        assert Y.is_contiguous() and torch.equal(q.back(Y), q.back(Y.clone()))


@pytest.mark.parametrize('group', [False, True])
def test_more_rays_per_pixel_than_threads(group):
    p, q = pair(base('sub', mounts=TILTED[:1], angles=ANGLES[:2], factor=9), points=1, cut=BODIES['cube'](N), group_paths=group)
    X, Y = numbers(N, N, N, 2), rays_of(p, 2)
    near('81 rays per pixel, fwd', q.fwd(X), p.fwd(X), CUT_TOL)
    near('81 rays per pixel, back', q.back(Y), p.back(Y), CUT_TOL)
    adjoint('81 rays per pixel', X, q.fwd(X), Y, q.back(Y))


def grouped(n=N, body='cube', **kw):
    cut = BODIES[body](n)
    return pair(base('sub', n), points=4, cut=cut, support=grown(cut), group_paths=True, **kw) + (cut,)


def test_combined_projections_are_sums_of_projections():
    p, q, cut = grouped()
    views = sum(q._views)
    for qin, qout in ((3, 2), (39, 3), (45, 3), (2, 6)):
        C, X = numbers(views, qout, qin, signed=True), numbers(N, N, N, qin)
        each = p.with_q(qin).fwd(X).reshape(views, -1, qin)
        got = q.combined_fwd(X, C)
        near(f'combined_fwd {qin} to {qout}', got, torch.einsum('vkj,vrj->vrk', C, each).reshape(-1, qout), CUT_TOL)
        Y = numbers(len(got), qout, signed=True)
        spread = torch.einsum('vkj,vrk->vrj', C, Y.reshape(views, -1, qout)).reshape(-1, qin).contiguous()
        near(f'combined_back {qout} to {qin}', q.combined_back(Y, C), p.with_q(qin).back(spread), CUT_TOL)
        adjoint('combined', X, got, Y, q.combined_back(Y, C))
    C, X = numbers(views, 2, 3), numbers(N, N, N, 3)
    each = p.tangent().fwd(X).reshape(views, -1, 3)
    near('combined tangent', q.tangent().combined_fwd(X, C), torch.einsum('vkj,vrj->vrk', C, each).reshape(-1, 2), TANGENT_TOL)
    with pytest.raises(ValueError):
        q.combined_fwd(X, C[:-1])


@pytest.mark.parametrize('block', [1, 2])
@pytest.mark.parametrize('share', [None, 1e-6])
def test_combined_projections_of_blocks(block, share, monkeypatch):
    """Inputs with one value per block of voxels give the same rays as the voxels' own inputs, and the back-projection is the adjoint, also when it takes
    the voxels in many lists."""
    if share is not None:
        monkeypatch.setattr(nvrtc_trace, 'VIEW_VOLUME_SHARE', share)
    p, q, cut = grouped()
    m, views = N // block, sum(q._views)
    X, v, C = numbers(m, m, m, 39), numbers(N, N, N), numbers(views, 3, 39, signed=True)
    fine = X.repeat_interleave(block, 0).repeat_interleave(block, 1).repeat_interleave(block, 2) * v[..., None]
    got = q.combined_fwd(X, C, density=v, block=block)
    near('blocks, fwd', got, q.combined_fwd(fine, C), CUT_TOL)
    Y = numbers(len(got), 3, signed=True)
    whole = (q.combined_back(Y, C) * v[..., None]).reshape(m, block, m, block, m, block, 39).sum((1, 3, 5))
    near('blocks, back', q.combined_back(Y, C, density=v, block=block), whole, CUT_TOL)
    adjoint('blocks', X, got, Y, q.combined_back(Y, C, density=v, block=block))
    near('one entry for every view', q.combined_fwd(X, C[:1], density=v, block=block), q.combined_fwd(X, C[:1].expand(views, 3, 39), density=v, block=block), CUT_TOL)
    with pytest.raises(ValueError):
        q.combined_fwd(X, C, density=v[1:], block=block)


@pytest.mark.parametrize('most', [2, 3, 32])
def test_back_with_several_threads_per_voxel(most, monkeypatch):
    """The volumes do not depend on the number of threads that share a voxel's views."""
    q = grouped()[1]
    y, C = numbers(sum(q.counts), 2, signed=True), numbers(sum(q._views), 2, 5, signed=True)
    runs = lambda: [q.back(y), *q.split_back(y), q.combined_back(y, C)]                                    # noqa: E731
    monkeypatch.setattr(nvrtc_trace, 'MOST_PARTS', 1)
    alone = runs()
    monkeypatch.setattr(nvrtc_trace, 'MOST_PARTS', most)
    for what, a, b in zip(('back', 'split_back, plain', 'split_back, derivative', 'combined_back'), runs(), alone):
        near(f'{what} with up to {most} threads per voxel', a, b, BACK_TOL)


def test_moments_are_the_projections_of_the_powers():
    p, q, cut = grouped()
    views = sum(q._views)
    e, w = 1e-3 * numbers(N, N, N, 6, signed=True), numbers(views, 6)
    got = q.moments(cut, e, w)
    for order in range(4):
        want = []
        for v in range(views):
            s = (e * w[v]).sum(-1)
            want.append(p.view_ops(v, 1)[0]((cut * s ** order)[..., None]))
        near(f'moment {order}', got[:, order:order + 1], torch.cat(want), CUT_TOL)


def test_moment_slopes_are_the_derivatives_of_the_moments():
    """The slopes are the projections of the powers' derivatives, and the back-projection is their adjoint."""
    p, q, cut = grouped()
    views = sum(q._views)
    e, d, w = 1e-3 * numbers(N, N, N, 6, signed=True), 1e-3 * numbers(N, N, N, 6, seed=1, signed=True), numbers(views, 6)
    got = q.moment_slopes_fwd(cut, e, d, w)
    for order in range(1, 4):
        want = []
        for v in range(views):
            s, t = (e * w[v]).sum(-1), (d * w[v]).sum(-1)
            want.append(p.view_ops(v, 1)[0]((cut * order * s ** (order - 1) * t)[..., None]))
        near(f'slope {order}', got[:, order - 1:order], torch.cat(want), CUT_TOL)
    y = rays_of(q, 3) / got.abs().amax(0).to(got.dtype)
    ahead, behind = (got.double() * y.double()).sum(), (d.double() * q.moment_slopes_back(y, cut, e, w).double()).sum()
    assert abs(float(ahead - behind)) < CUT_TOL * float((got.double() * y.double()).abs().sum())


def test_single_views_and_series():
    p, q, _ = grouped()
    X = numbers(N, N, N, 3)
    whole, rpv = q.fwd(X), q.rays_per_view
    assert torch.equal(torch.cat([q.project_series(s, X) for s in range(3)]), whole)
    Y, total = rays_of(q, 3), torch.zeros(N, N, N, 3, device=DEV)
    for v in range(sum(q._views)):
        f, b = tomo._single_view_ops(q, v, 3)
        assert torch.equal(f(X), whole[v * rpv:(v + 1) * rpv])
        total += b(Y[v * rpv:(v + 1) * rpv])
    near('sum of single views', total, q.back(Y), 1e-6)
    with pytest.raises(NotImplementedError):
        q.tangent().view_ops(0, 1)


def test_a_change_of_the_geometry_is_seen():
    p, q, cut = grouped()
    X, key = numbers(N, N, N, 1), tomo._geometry_key(q)
    before, far = q.fwd(X), q.moved((0.5, 0.0, 0.5), cut=cut)
    far_before, held = far.fwd(X), dict(q._groups)
    p.base.set_mount(1, shift=(0.2, 0.1, 0.0), rot=(1.0, 1.0, -1.0), offset=0.2)
    p.base.set_view_offsets(0, np.linspace(-0.3, 0.3, len(ANGLES)))
    assert tomo._geometry_key(q) != key and not torch.allclose(q.fwd(X), before)
    near('fwd', q.fwd(X), p.fwd(X), CUT_TOL)
    near('moved copy', far.fwd(X), p.moved((0.5, 0.0, 0.5), cut=cut).fwd(X), CUT_TOL)
    assert not torch.allclose(far.fwd(X), far_before) and all(q._groups[s] is not held[s] for s in (0, 1))


def test_copies_share_and_keep_their_kind():
    _, q, cut = grouped(slope_fill=0.05)
    assert all(isinstance(x, FastTraced) for x in (q.with_q(3), q.tangent(), q.coarse(2), q.moved((0.5, 0, 0), cut=cut), q.with_sub_rays(True)))
    assert q.with_q(3).Q == 3 and q.with_q(3)._tables is q._tables and q.tangent()._groups is q._groups
    assert q.traced and q.matrix_entries() == {} and q.moved((0.5, 0, 0), cut=cut).slope_fill is None
    assert tomo._geometry_key(q.coarse(2)) != tomo._geometry_key(q)
    X = numbers(N, N, N, 1)
    assert torch.equal(q.fwd(X), q.fwd(X))
    assert q.fwd(X.double()).dtype == torch.float64 and q.back(rays_of(q, 1).double()).dtype == torch.float64
    uncut = FastTraced(q.base, points=2)
    assert uncut.tangent() is uncut
    with pytest.raises(ValueError):
        uncut.split_fwd(X, X)
    with pytest.raises(RuntimeError):
        q.fwd(X.cpu())


@pytest.mark.parametrize('points', [1, 2, 3])
def test_coarse(points):
    """Without groups the coarse copy is the projector with fewer point rays. With groups, its back is the adjoint of its fwd, and its rays through the
    material are nearer to the full projector's than those of neighbouring point rays."""
    b, cut = base('sub'), BODIES['cube'](N)
    X = numbers(N, N, N, 2)
    few = FastTraced(b, points=4, cut=cut).coarse(points)
    assert torch.equal(few.fwd(X), FastTraced(b, points=points, cut=cut).fwd(X))
    q = FastTraced(b, points=4, cut=cut, group_paths=True)
    Y = rays_of(q, 2)
    for r in [q] + copies(q, cut):
        c = r.coarse(points)
        adjoint(f'coarse {points}', X, c.fwd(X), Y, c.back(Y))
        t = c.tangent()
        adjoint(f'coarse tangent {points}', X, t.fwd(X), Y, t.back(Y))
        V = r.cut[..., None]
        full = r.fwd(V)
        beside = FastTraced(b, points=points, cut=r.cut, move=r.move).fwd(V)
        off, other = (float((x - full).norm() / full.norm()) for x in (c.fwd(V), beside))
        print(f'COARSE {points}: the paths differ by {off:.4f} (neighbouring point rays joined: {other:.4f})')
        assert off < other
    assert q.coarse(4) is q


def test_strange_values_do_not_break_the_projection():
    """Values that are not numbers stay in the rays that meet them, and an empty support gives zeros."""
    _, q, cut = grouped()
    X = cut[..., None].clone()
    X[N // 2, N // 2, N // 2] = -float('nan')
    out = q.fwd(X)
    assert bool(torch.isnan(out).any()) and not bool(torch.isnan(out).all())
    none = FastTraced(q.base, points=2, support=torch.zeros(N, N, N, device=DEV))
    assert not none.fwd(X[..., :1].nan_to_num()).any() and not none.back(rays_of(q, 1)).any()


def test_the_planes_are_found_once(monkeypatch):
    """The planes are found once for a projector and its copies, whatever name the device has."""
    from mbirtorch.hsnt.strain import raytrace
    calls, plain = [], raytrace.plane_cuts
    monkeypatch.setattr(raytrace, 'plane_cuts', lambda *a: calls.append(1) or plain(*a))
    q = FastTraced(base('sub'), points=2, cut=BODIES['sphere'](N), group_paths=True)
    X = numbers(N, N, N, 1)
    q._entry(0, 'cuda')
    q._cut_planes(torch.device('cuda'))
    q.fwd(X), q.tangent().fwd(X), q.with_q(2).back(rays_of(q, 2)), q.coarse(1).fwd(X)
    assert len(calls) == 1


def test_a_replaced_point_rays_is_refused(monkeypatch):
    """A replacement of RayTraced.point_rays would have no effect here, so it is refused."""
    monkeypatch.setattr(RayTraced, 'point_rays', lambda self, s, v, device=None: None)
    with pytest.raises(NotImplementedError):
        FastTraced(base('sub'))


@pytest.mark.parametrize('kind', ['multi', 'sub', 'fine'])
@pytest.mark.parametrize('with_cut', [False, True])
def test_displaced_chips(kind, with_cut):
    """Displaced chips give RayTraced's rays. With kind 'fine' a detector pixel is two voxels wide, so the displacements must count in pixels."""
    b = base(kind)
    n = b.n
    cut = BODIES['sphere'](n) if with_cut else None
    p, q = pair(b, points=2, cut=cut)
    X = numbers(n, n, n, 1)
    plain = q.fwd(X)
    moves = np.random.default_rng(3).uniform(-0.4, 0.4, (3, 3, 3, 2))
    q.set_chip_moves(moves)
    assert p._chip_moves(0) is not None and np.array_equal(p._chip_moves(1), moves[1])
    near('chips fwd', q.fwd(X), p.fwd(X), CUT_TOL if with_cut else FWD_TOL)
    Y = numbers(*plain.shape, seed=5)
    near('chips back', q.back(Y), p.back(Y), CUT_TOL if with_cut else BACK_TOL)
    assert rel(q.fwd(X), plain) > 1e-2
    q.set_chip_moves(None)
    assert torch.equal(q.fwd(X), plain)
