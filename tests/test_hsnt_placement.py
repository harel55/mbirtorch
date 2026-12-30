"""Tests of the steps on the mounts and the detector's chips (mbirtorch.hsnt.strain.placement), on a small ellipsoid with noise-free data."""
import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.balanced_strain import BalancedStrain
from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced
from mbirtorch.hsnt.strain.placement import OFFSET, ROW_SHIFT, Placement, PlacementFollowers
from mbirtorch.hsnt.strain.tomo import MOUNT_FD, MOUNT_MAX_STEP, DetectorSubRays, TomoFit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

DEV = torch.device('cuda')
N, BINS, DOSE, CHIPS = 16, 60, 1e5, 2
ANGLES = np.linspace(0, np.pi, 12, endpoint=False)
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25), (1.0, -0.7, 0.5)), ((1, 2, 0), (1, 1, 1), (0.0, 0.4, -0.3), (1.5, -1.0, 0.5)),
          ((2, 0, 1), (1, 1, 1), (0.2, 0.1, 0.0), (-1.0, 0.5, 0.8))]
CHIP_PLACES = np.array([[[0.2, -0.1], [-0.15, 0.05]], [[0.1, 0.2], [-0.15, -0.15]]])      # their mean is zero


def scene(chips='shared'):
    """Returns a Placement at the true places. The fit holds noise-free data of an ellipsoid with three different axes and a smooth strain."""
    p = (torch.arange(8 * N, dtype=torch.float32, device=DEV) + 0.5) / 8 - N / 2
    inside = ((p[:, None, None] - 0.7) ** 2 / 5.6 ** 2 + (p[None, :, None] + 0.4) ** 2 / 4.6 ** 2 + p[None, None, :] ** 2 / 3.7 ** 2 < 1).float()
    V = inside.reshape(N, 8, N, 8, N, 8).mean((1, 3, 5))
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1, device=DEV, dtype=torch.float32)
    g, sl = torch.zeros(M.n_global, dtype=torch.float64, device=DEV), M.slices[0]
    g[sl['a']] = 2.8665; g[sl['h'][0]:sl['h'][1]] = 0.3; g[sl['c'][0]] = 0.2
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 1, [0.4, -0.3, 0.1], False, 2, sub_rays=False)
    P = sum(base.counts)
    fit = FitB(M, torch.ones(P, M.K, device=DEV), g, torch.ones(P, 1, device=DEV), torch.zeros(M.J, M.K, device=DEV), eps=torch.zeros(P, 1, device=DEV), chunk=4096)
    x = (torch.arange(N, dtype=torch.float32, device=DEV) - (N - 1) / 2) / N
    y, x, z = torch.meshgrid(x, x, x, indexing='ij')
    E = 1e-3 * torch.stack([4 * x * y, 6 * z * z - 3 * x, 3 * y + 2 * x * z, 5 * x * x - y, 4 * y * z + x, 3 * z - 5 * x * y], -1)[..., None, :]
    tf = TomoFit(fit, base, V[..., None].clone(), E, weights=torch.as_tensor(base.strain_weights(), device=DEV), elastic=[(211e9, 0.29)])
    tf.set_transmission_average(2)
    tf.proj = FastTraced(tf.proj, cut=V)
    if chips is not None:
        tf.proj.set_chip_moves(np.broadcast_to(CHIP_PLACES, (len(MOUNTS),) + CHIP_PLACES.shape).copy())
    strain = BalancedStrain(tf, 1.0)
    strain.start()
    cache = fit._state(fit.g)
    with torch.no_grad():
        fit.T = torch.cat([fit.group_mean(fit.mean(s, fit.g, None, fit.f, None, cache)[0]) for s in fit.chunks()])
    tf.sync()
    return Placement(strain, chips=chips)


def away(place, size=0.15, seed=0):
    """Moves the places off the truth by about size (degrees, voxels, pixels). Returns the true state and the move."""
    truth = place.state()
    m = size * (2 * torch.rand(place.n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) - 1).to(DEV)
    place.install(place.after(truth, m))
    place.tf.sync()
    return truth, m


def worst(place, truth):
    now = place.state()
    out = max(abs(a - b) for x, y in zip(now[0], truth[0]) for a, b in zip(x, y))
    return out if now[1] is None else max(out, float(np.abs(now[1] - truth[1]).max()))


def change(place, state):
    """The derivative of the rays' sums between state(1) and state(-1), which lie MOUNT_FD apart on either side."""
    ends = []
    for sign in (1, -1):
        place.install(state(sign))
        ends.append(place._ray_sums())
    return ends[0] - ends[1]


def far(got, want):
    """The largest relative error among the rays' sums."""
    return max(float((want - got)[:, a].norm() / want[:, a].norm()) for a in range(want.shape[1]))


def test_the_mounts_derivatives_are_the_rays_changes():
    """The differences take the same steps as refresh does, because a pixel's few point rays make the rays' sums rough on smaller scales."""
    place = scene()
    place.refresh()
    start = place.state()
    for i, (s, k) in enumerate(place.names):
        if not np.isscalar(k):
            continue
        h = MOUNT_FD[0] if k < 3 else MOUNT_FD[1] if k == ROW_SHIFT else MOUNT_FD[2]
        e = torch.zeros(place.n, device=DEV, dtype=torch.float64)
        e[i] = 1.0
        want = change(place, lambda sign: place.after(start, sign * h * e)) / (2 * h)
        assert far(place.rays(e), want) < (0.05 if k in (3, 4) else 1e-6), (s, k)
    place.install(start)


@pytest.mark.parametrize('chips', ['shared', 'series'])
def test_a_chip_s_move_is_the_shadow_s_opposite_move(chips):
    place = scene(chips)
    place.refresh()
    start = place.state()
    parts = []                                               # (series, chip, axis): the derivative with respect to that chip's own place
    for s in range(len(MOUNTS)):
        for c in range(CHIPS ** 2):
            for axis in range(2):
                h = MOUNT_FD[1] if axis == 0 else MOUNT_FD[2]

                def moved(sign):
                    moves = start[1].copy()
                    moves[s, c // CHIPS, c % CHIPS, axis] += sign * h
                    return start[0], moves
                parts.append(change(place, moved) / (2 * h))
    place.install(start)
    assert place.n == 3 + 2 * 6 + 2 * (CHIPS ** 2 - 1) * (1 if chips == 'shared' else len(MOUNTS))
    for i in range(place.n - 2 * (CHIPS ** 2 - 1), place.n):
        e = torch.zeros(place.n, device=DEV, dtype=torch.float64)
        e[i] = 1.0
        places = (place.after(start, e)[1] - start[1])
        assert np.abs(places.mean((1, 2))).max() < 1e-12     # the chips' mean stays
        want = sum(float(x) * d for x, d in zip(places.reshape(-1), parts))
        assert far(place.rays(e), want) < 1e-6


def test_back_is_the_adjoint_and_the_curvature_follows():
    place = scene()
    place.refresh()
    make = torch.Generator(DEV).manual_seed(0)
    m, w = (torch.randn(place.n, device=DEV, dtype=torch.float64, generator=make) for _ in range(2))
    z = place.rays(m)
    y = torch.randn(z.shape, device=DEV, dtype=torch.float64, generator=make)
    assert float((z * y).sum()) == pytest.approx(float(m @ place.back(y)), rel=1e-9)
    F = torch.einsum('pa,pb->pab', y, y)
    assert float(w @ place.curvature(F) @ m) == pytest.approx(float((torch.einsum('pab,pb->pa', F, z) * place.rays(w)).sum()), rel=1e-9)


@pytest.mark.parametrize('chips', ['shared', None])
def test_the_steps_bring_the_places_back(chips):
    place = scene(chips)
    truth, _ = away(place)
    before = float(place.tf.data_loss())
    for _ in range(9):
        out = place.step()
        assert out['decrease'] >= 0 and len(out['error']) == place.n
    assert float(place.tf.data_loss()) < 1e-6 * before
    assert worst(place, truth) < 0.01


def test_a_step_at_the_best_places_stays():
    place = scene()
    truth = place.state()
    place.step()
    assert worst(place, truth) < 1e-3


def test_the_followers_are_the_joint_solution():
    """With the volume held, the followers' best step is the plain step. With a change of the rays, the reduced system is the joint one's."""
    place = scene()
    away(place)
    F, G = place.strain._ray_system()
    place.refresh()
    curve = lambda z: torch.einsum('pab,pb->pa', F.double(), z)
    follow = PlacementFollowers(place, curve, G)
    root = place.factor(place.curvature(F), 1e-2)
    plain = -torch.cholesky_solve(place.back(G)[:, None], root)[:, 0]
    assert torch.allclose(follow.best(torch.zeros_like(G).double()), plain, rtol=1e-6)
    z = torch.randn(G.shape, device=DEV, dtype=torch.float64, generator=torch.Generator(DEV).manual_seed(1)) * (place._ray_sums()[:, :1] > 0) * 1e-3
    m = follow.best(z)

    def model(z, m):                                         # the joint quadratic model, with the damping of the unknowns
        both = z + place.rays(m)
        extra = root @ root.T - place.curvature(F)
        return float((G.double() * both).sum() + 0.5 * (both * curve(both)).sum() + 0.5 * m @ extra @ m)
    reduced = float((follow.gradient * z).sum() + 0.5 * (z * follow.reduce(z)).sum()) - follow.own
    assert model(z, m) == pytest.approx(reduced, rel=1e-5)
    other = m + 0.01
    assert model(z, other) - model(z, m) == pytest.approx(follow.short(z, other), rel=1e-4)


def test_steps_are_capped_and_wrong_inputs_refused():
    place = scene()
    m = place.capped(10.0 * torch.ones(place.n, device=DEV, dtype=torch.float64))
    assert float(m.abs().max()) <= max(MOUNT_MAX_STEP) + 1e-12
    assert place.names[0] == (0, OFFSET)
    with pytest.raises(ValueError, match='chips'):
        Placement(place.strain, chips='all')
    place.tf.proj.set_chip_moves(None)
    with pytest.raises(ValueError, match='set_chip_moves'):
        Placement(place.strain, chips='shared')
