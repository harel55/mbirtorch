"""Each ray's own dose (FitB.set_ray_dose) and the strain weights that follow the mounts (TomoFit.refresh_weights)."""
import numpy as np
import torch

from mbirtorch.hsnt.strain.geometry import series_weights
from test_hsnt_detector_gain import MOUNTS, N, _model, _truth, _tomo

RATIOS = (1.07, 0.93)                     # the two series' doses relative to the model's
NOISE = 0.02                              # the relative noise put on the flat transmission, so the deviance is not 0
TOL = 1e-6                                # relative


def test_ray_dose_weights_each_series():
    """The data loss with each series at its own dose equals the sum of each series' loss at the model's dose, times
    that series' dose ratio."""
    tf0 = _tomo(None, _truth())
    P, K = tf0.fit.P, tf0.fit.M.K
    T = (1 + NOISE * torch.randn(P, K, generator=torch.Generator().manual_seed(1))).clamp_min(0.5)
    counts = tf0.proj.counts
    series = torch.cat([torch.full((c,), k) for k, c in enumerate(counts)])
    parts = []
    for k in range(len(counts)):
        tf = _tomo(T, _truth())
        tf.fit.set_ray_mask(series == k)
        parts.append(tf.data_loss(tf.V, tf.E))
    tf = _tomo(T, _truth())
    tf.fit.set_ray_dose(torch.tensor(RATIOS, dtype=torch.float64)[series])
    want = sum(r * l for r, l in zip(RATIOS, parts))
    assert abs(tf.data_loss(tf.V, tf.E) - want) < TOL * abs(want)


def test_refresh_weights_follows_mounts():
    """After a series' mount turns, the rays' strain weights are the projector's, with the new rotation."""
    tf = _tomo(None, _truth())
    tf.proj.set_mount(1, rot=(2.0, -1.0, 3.0))
    tf.refresh_weights()
    rays_per_view = tf.w_ray.shape[0] // tf.proj.V
    want = torch.as_tensor(tf.proj.strain_weights(), dtype=tf.w_ray.dtype).repeat_interleave(rays_per_view, 0)
    assert torch.allclose(tf.w_ray, want)
    turned = series_weights([(m if k != 1 else (tf.proj.parts[1][0]), a) for k, (m, a) in enumerate(MOUNTS)])
    assert np.allclose(tf.proj.strain_weights(), turned)
