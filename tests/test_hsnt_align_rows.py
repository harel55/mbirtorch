"""Tests of ``tomo.align_rows``, which lines the series' detector rows up with the volume grid."""

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.tomo import MultiProjector, align_rows, frame_displacement

# Three rotation series as the Fe cube's measured mounts: (perm, signs, shift, rotation in degrees).
MOUNTS = (((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
          ((1, 2, 0), (1, 1, 1), (0.542, -7.617, 6.519), (-0.149, 1.857, -0.804)),
          ((2, 0, 1), (-1, 1, -1), (4.452, 0.487, 5.947), (-1.943, 0.241, -0.504)))
ANGLES = np.linspace(0, np.pi, 6, endpoint=False)
N = 12                     # the volume side of the projection test
ROW_TOL = 1e-9             # how close to a whole number an aligned row offset must be


@pytest.mark.parametrize("factor", [1, 2])
def test_every_series_rows_are_whole_after_alignment(factor):
    series, t = align_rows([(m, ANGLES) for m in MOUNTS], factor=factor)
    for (tr, _), m in zip(series, MOUNTS):
        row = factor * tr[2][2]
        assert abs(row - round(row)) < ROW_TOL
        assert tr[0] == m[0] and tr[1] == m[1] and tr[3] == m[3]       # only the shift changes
    assert np.all(np.abs(t) <= 0.5 / factor + ROW_TOL)                 # the smallest move that does it


def test_the_shift_change_moves_the_sample_by_t():
    """Without rotations and with a whole-voxel t, projecting the volume with the changed shifts gives the same rays
    as projecting the volume rolled by t with the original shifts."""
    mounts = [(m[0], m[1], tuple(float(round(v)) for v in m[2])) for m in MOUNTS]
    t = (1, -2, 3)
    moved = [((m[0], m[1], tuple(s + d for s, d in zip(m[2], frame_displacement(m, t))), (0.0, 0.0, 0.0)), ANGLES)
             for m in mounts]
    g = torch.Generator().manual_seed(0)
    v = torch.rand(N, N, N, 1, generator=g)
    a = MultiProjector(N, moved, 1, ror_mask=False).fwd(v)
    b = MultiProjector(N, [(m, ANGLES) for m in mounts], 1, ror_mask=False).fwd(torch.roll(v, t, (0, 1, 2)))
    assert torch.allclose(a, b, atol=1e-5)


SMOOTH_TOL = 0.05          # the relative ray difference allowed when the mounts rotate (trilinear resampling)


def test_the_shift_change_follows_the_mount_rotation():
    """With rotated mounts, a smooth blob rolled by t gives nearly the same rays as the changed shifts."""
    mounts = (((1, 2, 0), (1, 1, 1), (0.0, 0.0, 0.0), (0.0, 8.0, 0.0)),
              ((2, 0, 1), (-1, 1, -1), (0.0, 0.0, 0.0), (-8.0, 0.0, 3.0)))
    n, t = 24, (2, -3, 4)
    g = np.arange(n) - (n - 1) / 2
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    v = torch.tensor(np.exp(-((X - 2) ** 2 + (Y + 1) ** 2 + Z ** 2) / 18.0), dtype=torch.float32)[..., None]
    moved = [((m[0], m[1], tuple(float(d) for d in frame_displacement(m, t)), m[3]), ANGLES) for m in mounts]
    a = MultiProjector(n, moved, 1, ror_mask=False).fwd(v)
    b = MultiProjector(n, [(m, ANGLES) for m in mounts], 1, ror_mask=False).fwd(torch.roll(v, t, (0, 1, 2)))
    assert float((a - b).norm() / b.norm()) < SMOOTH_TOL
