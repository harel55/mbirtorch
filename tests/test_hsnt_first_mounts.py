"""Tests of the search for the scans' starting places (mbirtorch.hsnt.strain.first_mounts), on a small body whose images the traced projector makes."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from mbirtorch.hsnt.strain.first_mounts import FRAME_TURN, ScanImages, attenuation_images, centre_of_mass, find_mounts
from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced
from mbirtorch.hsnt.strain.tomo import DetectorSubRays

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
N, CHIPS = 32, (2, 2)
ANGLES = np.linspace(0, np.pi, 24, endpoint=False)
CHIP_MOVES = 0.3 * np.array([[[1, -1], [-1, 1]], [[1, 1], [-1, -1]]], float)
BAD = 7                                     # a view of the second scan whose image is wrong


def body(device):
    """A box with three different sides that lacks a corner, about a place off the middle. It has no symmetry that could hide a turn."""
    x = (torch.arange(4 * N, dtype=torch.float32, device=device) + 0.5) / 4 - N / 2
    a, b, c = x[:, None, None] - 1.0, x[None, :, None] + 0.8, x[None, None, :] - 0.4
    inside = (a.abs() < 9) & (b.abs() < 7) & (c.abs() < 8) & ~((a > 0) & (b > 0) & (c > 0))
    return inside.float().reshape(N, 4, N, 4, N, 4).mean((1, 3, 5))


@GPU
def test_the_scans_chips_and_a_bad_view_are_found():
    turn = Rotation.from_rotvec(FRAME_TURN, degrees=True)
    # The frame turns about the volume's axes. The first scan's axes are the volume's, so its own rotation is this turn.
    mounts = [((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0), tuple(turn.as_rotvec(degrees=True))),
              ((1, 2, 0), (1, 1, 1), (0.7, -0.4, 0.3), (0.9, -0.5, 1.2)), ((2, 0, 1), (1, -1, -1), (-0.5, 0.6, -0.2), (-0.7, 0.3, 0.8))]
    offsets = [0.4, -0.6, 0.2]
    proj = FastTraced(DetectorSubRays(N, [(m, ANGLES) for m in mounts], 1, offsets, False, 2), points=4)
    proj.set_chip_moves(np.repeat(CHIP_MOVES[None], 3, 0))
    seen = proj.fwd(body('cuda')[..., None])[:, 0].reshape(3, len(ANGLES), N, N, -1).mean(-1)
    paths = 0.1 * seen.cpu().numpy() + 1e-3 * np.random.default_rng(0).standard_normal((3, len(ANGLES), N, N))
    paths[1, BAD] = paths[1, BAD].T * 1.5
    first = find_mounts([ScanImages(p, ANGLES, m[0], m[1]) for p, m in zip(paths, mounts)], chips=CHIPS)
    assert first.settled and first.bad_views == [[], [BAD], []]
    for got, true, offset, true_offset in zip(first.mounts, mounts, first.offsets, offsets):
        apart = Rotation.from_rotvec(got[3], degrees=True) * Rotation.from_rotvec(true[3], degrees=True).inv()
        assert np.degrees(apart.magnitude()) < 0.3
        assert np.abs(np.subtract(got[2], true[2])).max() < 0.1 and abs(offset - true_offset) < 0.1
    assert np.abs(first.chip_moves - CHIP_MOVES).max() < 0.1


def test_the_centre_of_mass():
    """A small spot that turns about an axis off the detector's middle, a view without data and one with the spot in a wrong place."""
    n, offset, place = 41, 1.5, np.array([6.0, -3.0, 4.0])
    r, c = np.mgrid[:n, :n] - (n - 1) / 2
    at = offset - place[0] * np.sin(ANGLES) + place[1] * np.cos(ANGLES)
    p = np.stack([np.exp(-((r - place[2]) ** 2 + (c - a) ** 2) / 8) for a in at])
    p[3] = np.nan
    p[5] = np.roll(p[5], 7, 1)
    got_offset, got, odd = centre_of_mass(p, ANGLES)
    assert got_offset == pytest.approx(offset, abs=0.02) and np.allclose(got, place, atol=0.02) and odd == {3, 5}


def test_attenuation_images():
    T = np.exp(-np.arange(12.0).reshape(1, 2, 2, 3) / 10)
    assert np.allclose(attenuation_images(T)[0], [[0.1, 0.4], [0.7, 1.0]])
