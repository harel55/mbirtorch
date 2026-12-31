"""Tests of the compiled projection onto the strains in equilibrium (mbirtorch.hsnt.strain.nvrtc_balance). They need a CUDA device.

The forces here are written with differences of whole arrays, and on a small grid the projection is compared with a dense solution made from them."""
import gc

import pytest
import torch

from mbirtorch.hsnt.strain.nvrtc_balance import FastBalance

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

DEV = torch.device('cuda')
NU = 0.29
LAM, MU = NU / ((1 + NU) * (1 - 2 * NU)), 1 / (2 * (1 + NU))
AXIS = (1, 0, 2)                                             # the array axis of x, y and z
EDGES = ((0, 1), (1, 2), (0, 2))                             # the directions of the shears xy, yz and zx
COUNT = torch.tensor([1.0, 1, 1, 2, 2, 2], dtype=torch.float64, device=DEV)[:, None, None, None]      # each shear stands for two entries


def body(n, seed=0, least=0.05):
    """Returns the fills (4, n, n, n) of a ball with random partly filled voxels at its surface and of its edges."""
    grid = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float64, device=DEV) - (n - 1) / 2] * 3, indexing='ij'))
    depth = 0.36 * n - grid.pow(2).sum(0).sqrt()
    rough = torch.rand(n, n, n, dtype=torch.float64, device=DEV, generator=torch.Generator(DEV).manual_seed(seed))
    v = torch.where(depth > 1, torch.ones_like(depth), torch.where(depth > 0, rough, torch.zeros_like(depth)))
    v = torch.where(v < least, torch.zeros_like(v), v)
    return torch.stack([v] + [edge_mean(v, *(AXIS[a] for a in e)) for e in EDGES])


def edge_mean(v, a, b):
    """Returns the mean of the four voxels around each edge between voxels i and i + 1 along the array axes a and b."""
    w = (v + v.roll(-1, a)) / 2
    return (w + w.roll(-1, b)) / 2


def stress(e):
    s = 2 * MU * e
    s[:3] += LAM * e[:3].sum(0)
    return s


def forces(e, fill):
    """Returns the forces (3, n, n, n) of the strain e on the faces between each voxel and the next one along x, y and z."""
    s = stress(e) * torch.cat([fill[:1]] * 3 + [fill[1:]])
    f = [s[a].roll(-1, AXIS[a]) - s[a] for a in range(3)]
    for c, (a, b) in enumerate(EDGES):
        f[a] = f[a] + s[3 + c] - s[3 + c].roll(1, AXIS[b])
        f[b] = f[b] + s[3 + c] - s[3 + c].roll(1, AXIS[a])
    return torch.stack(f)


def strain(n, fill, seed, dtype=torch.float64):
    """Returns a random strain at the locations with material."""
    x = torch.randn(6, n, n, n, dtype=dtype, device=DEV, generator=torch.Generator(DEV).manual_seed(seed))
    return x * (torch.cat([fill[:1]] * 3 + [fill[1:]]) > 0)


def weights(fill, seed=None):
    """Returns the metric's weights: the fills, or with seed the fills times random numbers that the three normal strains of a voxel share."""
    w = torch.cat([fill[:1]] * 3 + [fill[1:]])
    if seed is not None:
        w = w * (0.5 + torch.rand(4, *fill.shape[1:], dtype=torch.float64, device=DEV, generator=torch.Generator(DEV).manual_seed(seed)))[[0, 0, 0, 1, 2, 3]]
    return torch.where(w > 0, w, torch.ones_like(w))


def inner(x, y, w):
    """The metric's product of two strains."""
    return float((w * COUNT * x * stress(y)).sum())


@pytest.mark.parametrize('seed', [None, 5])
def test_projection_equals_the_dense_solution(seed):
    n = 6
    fill = body(n)
    w = weights(fill, seed)
    y = strain(n, fill, 1)
    got, info = FastBalance(fill, NU, None if seed is None else w).project(y, 1e-12, 500)
    on = (torch.cat([fill[:1]] * 3 + [fill[1:]]) > 0).reshape(-1).nonzero()[:, 0]
    units = torch.zeros(len(on), 6, n, n, n, dtype=torch.float64, device=DEV)
    units.reshape(len(on), -1)[torch.arange(len(on)), on] = 1
    G = torch.stack([forces(u, fill).reshape(-1) for u in units], 1)                    # (faces, locations)
    M = torch.stack([(w * COUNT * stress(u)).reshape(-1)[on] for u in units], 1)        # the metric
    step = torch.linalg.solve(M, G.T)
    K = G @ step
    z = torch.linalg.pinv(K, rcond=1e-10, hermitian=True) @ (G @ y.reshape(-1)[on])
    want = y.reshape(-1)[on] - step @ z
    assert float((got.reshape(-1)[on] - want).abs().max()) < 1e-8 * float(y.abs().max())
    assert info['rel_residual'] < 1e-10


@pytest.mark.parametrize('n', [16, 21])
def test_projection_has_no_forces_and_takes_the_nearest_strain(n):
    fill = body(n, 2)
    w = weights(fill, 3)
    solver = FastBalance(fill, NU, w)
    x, y = strain(n, fill, 4), strain(n, fill, 5)
    (px, info), (py, _) = solver.project(x, 1e-10, 2000), solver.project(y, 1e-10, 2000)
    assert float(forces(px, fill).norm()) < 1e-8 * float(forces(x, fill).norm())
    assert 0 < info['iters'] < 200
    size = inner(x, x, w)
    assert abs(inner(x - px, py, w)) < 1e-8 * size                       # what was taken away is normal to every strain in equilibrium
    assert inner(px, px, w) > 0.05 * size                                # so the projection is not zero
    again, _ = solver.project(px, 1e-10, 2000)
    assert float((again - px).abs().max()) < 1e-7 * float(px.abs().max())


def test_a_strain_without_forces_stays():
    n = 16
    fill = torch.ones(4, n, n, n, dtype=torch.float64, device=DEV)
    even = torch.arange(1.0, 7.0, dtype=torch.float64, device=DEV)[:, None, None, None].expand(6, n, n, n)
    got, _ = FastBalance(fill, NU).project(even, 1e-10, 100)
    assert float((got - even).abs().max()) < 1e-9


def test_single_precision_and_no_material():
    n = 16
    fill = body(n)
    solver = FastBalance(fill, NU)
    y = strain(n, fill, 6, torch.float32)
    got, _ = solver.project(y, 1e-6, 500)
    want, _ = solver.project(y.double(), 1e-10, 2000)
    assert got.dtype == torch.float32
    assert float((got - want).abs().max()) < 1e-4 * float(y.abs().max())
    empty, info = FastBalance(torch.zeros_like(fill), NU).project(y, 1e-6, 10)
    assert not empty.any() and info['iters'] == 0


def test_wrong_inputs_are_refused():
    fill = body(8)
    with pytest.raises(ValueError, match='CUDA'):
        FastBalance(fill.cpu(), NU)
    with pytest.raises(ValueError, match='double precision'):
        FastBalance(fill.float(), NU)
    with pytest.raises(ValueError, match='shape'):
        FastBalance(fill, NU).project(torch.zeros(6, 4, 4, 4, device=DEV), 1e-6, 10)


def test_an_old_solver_may_be_deleted_at_any_time():
    """Python deletes objects that hold each other at a time of its own choice. That time may be while the next solver records its iteration."""
    n = 16
    fill = body(n)
    y = strain(n, fill, 1)
    old = FastBalance(fill, NU, None)
    want, _ = old.project(y, 1e-10, 200)
    old.itself = old                                     # only the garbage collection can delete it now
    new = FastBalance(fill, NU, None)
    iterate, held = new._iterate, [old]
    old = None

    def interrupted():
        held.clear()
        if gc.isenabled():                               # Python would be free to collect here
            gc.collect()
        return iterate()
    new._iterate = interrupted
    got, _ = new.project(y, 1e-10, 200)
    assert not held and gc.isenabled()
    assert torch.allclose(got, want, atol=1e-9 * float(y.abs().max()))
