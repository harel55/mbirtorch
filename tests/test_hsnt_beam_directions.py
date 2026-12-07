"""Checks the strain's beam directions (geometry.series_weights) against the projector itself."""
import numpy as np
import torch

from mbirtorch.hsnt.strain.geometry import beam_directions, directions_from_weights, series_weights
from mbirtorch.hsnt.strain.tomo import MultiProjector

N = 64                     # grid side
STEP = 16                  # how far each blob is moved from the centre, in voxels
BLOB_SD = 2.0              # the blob's standard deviation, in voxels (smooth, so its centroid projects exactly)
TOL_DEG = 0.1              # the largest angle allowed between the two directions
MOUNT = ((2, 0, 1), (1, -1, 1), (0.0, 0.0, 0.0), (3.0, -2.0, 4.0))     # permuted, flipped and rotated
ANGLES = np.radians([0.0, 17.0, 46.0, 90.0, 133.0, 171.0])


def _blob(centre):
    ax = torch.arange(N, dtype=torch.float32) - torch.tensor(centre, dtype=torch.float32)[:, None]
    g = [torch.exp(-0.5 * (a / BLOB_SD) ** 2) for a in ax]
    return (g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :])[..., None]


def _centroids(proj, vol):
    s = proj.fwd(vol).reshape(-1, N, N).double()                    # (views, detector rows, channels)
    i = torch.arange(N, dtype=torch.float64)
    m = s.sum((1, 2))
    return torch.stack([(s.sum(2) * i).sum(1) / m, (s.sum(1) * i).sum(1) / m], 1).numpy()     # (views, 2)


def test_beam_directions_exact_and_unit():
    nd = beam_directions(ANGLES)
    assert np.allclose(np.linalg.norm(nd, axis=1), 1.0)


def test_beam_directions_match_projector():
    """The beam is the direction along which moving the sample does not move its projection. The test moves a blob
    along each sample axis, finds the detector motion of each move, and takes the beam as the direction both detector
    motions are blind to. It compares that with the direction in series_weights, which includes the mount's rotation."""
    proj = MultiProjector(N, [(MOUNT, ANGLES)], 1, ror_mask=False)
    c = (N - 1) / 2
    c0 = _centroids(proj, _blob((c, c, c)))
    J = np.stack([(_centroids(proj, _blob(tuple(c + STEP * (k == d) for d in range(3)))) - c0) / STEP
                  for k in range(3)], 2)                             # (views, 2, sample dims rows y, cols x, slices z)
    beam = np.cross(J[:, 0], J[:, 1])
    beam = beam[:, [1, 0, 2]] / np.linalg.norm(beam, axis=1, keepdims=True)    # to (x, y, z)
    model = directions_from_weights(series_weights([(MOUNT, ANGLES)]))
    assert np.allclose(model, directions_from_weights(proj.strain_weights()))
    err = np.degrees(np.arccos(np.clip(np.abs((beam * model).sum(1)), 0, 1)))
    assert err.max() < TOL_DEG, err
