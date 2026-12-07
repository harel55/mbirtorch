"""The volume step's gradient through the rays' strain spread (TomoFit._spread_chain, FitB.ray_system's spread
gradient, the closed-form spread slope of Hybrid2._strain_slopes)."""
import numpy as np
import torch

from mbirtorch.hsnt.strain.geometry import series_weights
from mbirtorch.hsnt.strain.model import FitB, Hybrid2
from mbirtorch.hsnt.strain.tomo import MultiProjector, TomoFit

N = 10                                    # the grid's side
ANGLES = np.linspace(0, np.pi, 5, endpoint=False)
MOUNTS = [('x', ANGLES), ('y', ANGLES), ('z', ANGLES)]
BINS = 80
DOSE = 200.0
STRAIN_SD = 3e-3                          # the true strain's spread between voxels
START = 0.3                               # the strain starts at this fraction of the truth
STEP = 1e-3                               # the finite difference's step, relative to the state
CLOSED_TOL = 1e-4                         # closed form against forward mode, relative to the largest value
FD_TOL = 0.02                             # the gradient against the finite difference, relative


def _fit():
    pr = MultiProjector(N, MOUNTS, 2, channel_offsets=[0.0, 0.3, -0.2], ror_mask=False)
    dev = pr.fwd(torch.zeros(N, N, N, 2)).device
    lam = np.linspace(2.0, 4.4, BINS)
    M = Hybrid2(lam, np.full_like(lam, DOSE), [('bcc', (2.8665 * 0.99, 2.8665 * 1.01))], smooth_degree=3, n_contam=1,
                device=dev)
    g = torch.zeros(M.n_global, dtype=torch.float64, device=dev); s = M.slices[0]
    g[s['a']] = 2.8665; g[s['h'][0]:s['h'][1]] = 0.3; g[s['c'][0]] = 0.2
    g[M.res_sl[0]:M.res_sl[1]] = torch.tensor([0.0, 0.001, 0.002, 0.0, 0.1, 0.02, 0.0, 0.0], dtype=torch.float64,
                                              device=dev)
    P = sum(pr.counts); kw = dict(device=dev)
    V = torch.zeros(N, N, N, 1, device=dev); V[2:8, 2:8, 2:8] = 0.05
    E = STRAIN_SD * torch.randn(N, N, N, 1, 6, generator=torch.Generator().manual_seed(3)).to(dev) * (V[..., None] > 0)
    fit = FitB(M, torch.ones(P, M.K, **kw), g, torch.ones(P, 1, **kw), torch.zeros(1, M.K, **kw),
               eps=torch.zeros(P, 1, **kw), chunk=256)
    tf = TomoFit(fit, pr, V.clone(), E.clone(), weights=series_weights(MOUNTS))
    tf.sync(); tf.edge_spread = True; tf.refresh_spread()
    with torch.no_grad():
        fit.T = torch.cat([fit.mean(c)[0] for c in fit.chunks()])                  # noiseless data at the truth
    tf.E = START * E; tf.sync(); tf.refresh_spread()
    return tf


def test_spread_jacobian_closed_matches_forward_mode():
    tf = _fit(); fit = tf.fit
    cache = fit._state(fit.g)
    sl = next(iter(fit.chunks()))
    fit.closed_form_strain = True
    closed = fit.ray_jacobian(sl, cache, with_sd=True)[2]
    fit.closed_form_strain = False
    forward = fit.ray_jacobian(sl, cache, with_sd=True)[2]
    assert closed is not None and forward is not None
    assert float((closed - forward).abs().max()) < CLOSED_TOL * float(forward.abs().max())


def _gradient(tf, spread):
    """The data loss's gradient (gV, gE), with or without the part through the spread."""
    fit, R = tf.fit, tf.R
    cache = fit._state(fit.g)
    Gs, ss = [], ([] if spread else None)
    with torch.no_grad():
        for sl in fit.chunks():
            Gs.append(fit.ray_system(sl, cache, spread=ss)[0])
        G = torch.cat(Gs)
        sV = sE = 0.0
        if spread:
            sV, sE = tf._spread_chain(torch.cat(ss), G)
        bW, bU = tf._back(G[:, :R].float(), G[:, R:2 * R].float())
    return bW + (tf.E * bU).sum(-1) + sV, tf.V[..., None] * bU + sE


def test_volume_gradient_includes_spread():
    """The gradient with the spread's part matches the finite difference of the data loss with the spread refreshed,
    and the gradient without it does not."""
    tf = _fit()
    V0, E0 = tf.V.clone(), tf.E.clone()
    gen = torch.Generator().manual_seed(5)
    inside = (V0 > 0).to(V0.dtype)
    dV = STEP * V0.abs().max() * torch.randn(V0.shape, generator=gen).to(V0.device) * inside
    dE = STEP * E0.abs().max() * torch.randn(E0.shape, generator=gen).to(E0.device) * inside[..., None]

    def loss(h):
        tf.V, tf.E = V0 + h * dV, E0 + h * dE
        tf.sync(); tf.refresh_spread()
        return tf.data_loss(tf.V, tf.E)
    fd = (loss(1.0) - loss(-1.0)) / 2
    tf.V, tf.E = V0, E0; tf.sync(); tf.refresh_spread()
    dots = {}
    for spread in (True, False):
        gV, gE = _gradient(tf, spread)
        dots[spread] = float((gV * dV).sum() + (gE * dE).sum())
    assert abs(dots[True] - fd) < FD_TOL * abs(fd), (dots, fd)
    assert abs(dots[False] - fd) > 5 * abs(dots[True] - fd), (dots, fd)
