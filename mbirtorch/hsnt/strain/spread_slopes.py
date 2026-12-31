"""How the spread and the skew of the strain along the rays change with the strain.

The strain varies along a ray, so the metal blurs each Bragg edge. BalancedStrain.refresh_spread gives the fit each ray's variance of the strain
(fit.eps_sd squared) and its third central moment (fit.eps_k3). A strain step that holds both can raise the loss once they follow the new strain.
SpreadSlopes gives a step their derivatives.

    slopes = SpreadSlopes(strain)            # strain is a BalancedStrain whose rays have a spread
    change = slopes.fwd(d)                   # the changes of the variance and the third moment for the change d of the strain
    g = slopes.back(y)                       # the gradient with respect to the strain from that with respect to the two numbers of each ray"""
import torch

from . import tomo
from .offset_grid import to_centres, to_centres_T


class SpreadSlopes:
    """The derivatives of each ray's variance and third central moment of the strain, at the present strain and volume fractions of the BalancedStrain part."""

    def __init__(self, part):
        tf = part.tf
        self.part, self.proj = part, tf.proj
        self.density, self.strain = tf.V[..., :1], part.centred()[..., 0, :]
        weights = tf.w_ray[::tf.proj.rays_per_view]
        at = tf.proj.moments(self.density[..., 0].contiguous(), self.strain.contiguous(), weights).double()
        self.live = at[:, 0] > tomo.EPS_W_MIN
        self.path = at[:, 0].clamp_min(tomo.EPS_W_MIN)
        self.mean, self.square = at[:, 1] / self.path, at[:, 2] / self.path
        variance = (self.square - self.mean ** 2).clamp_min(0)
        self.varies = self.live & (variance > 0)
        self.limit = None
        if tf.fit.eps_k3 is not None:                                          # TomoFit._set_spread limits the third moment to a multiple of the spread cubed
            third = at[:, 3] / self.path - 3 * self.mean * self.square + 2 * self.mean ** 3
            limited = third.abs() > tomo.EDGE_SKEW_MAX * variance ** 1.5
            self.limit = torch.where(limited, third.sign() * tomo.EDGE_SKEW_MAX * 1.5 * variance.sqrt(), torch.zeros_like(third))
            self.limited = limited
        self.weights = weights

    def fwd(self, d):
        """Returns the changes (rays, 2) of the variance and of the third moment for the change d (6, m, m, m) of the strain."""
        e = to_centres(self.part._whole(d)[self.part.box], self._held())[..., 0, :]
        whole = torch.zeros_like(self.strain)
        whole[self.part.box] = e
        rays = self.proj.moment_slopes_fwd(self.density[..., 0].contiguous(), self.strain.contiguous(), whole, self.weights)
        first, second, third = (rays.double() / self.path[:, None]).unbind(1)
        variance = (second - 2 * self.mean * first) * self.varies
        if self.limit is None:
            return torch.stack([variance, torch.zeros_like(variance)], 1)
        free = third - 3 * self.mean * second + (6 * self.mean ** 2 - 3 * self.square) * first
        return torch.stack([variance, torch.where(self.limited, self.limit * variance, free) * self.live], 1)

    def back(self, y):
        """Returns the gradient (6, m, m, m) with respect to the strain from y (rays, 2), that with respect to the variance and the third moment. It is
        the adjoint of fwd."""
        variance, third = y.double().unbind(1)
        if self.limit is None:
            third = torch.zeros_like(third)
        else:
            third = third * self.live
            variance = variance + torch.where(self.limited, third * self.limit, torch.zeros_like(third))
            third = torch.where(self.limited, torch.zeros_like(third), third)
        variance = variance * self.varies
        rays = torch.stack([(6 * self.mean ** 2 - 3 * self.square) * third - 2 * self.mean * variance, variance - 3 * self.mean * third, third], 1) / self.path[:, None]
        out = self.proj.moment_slopes_back(rays.to(self.strain.dtype), self.density[..., 0].contiguous(), self.strain.contiguous(), self.weights)
        box = self.part.box
        return to_centres_T(out[box][..., None, :], self._held())[..., 0, :].double().permute(3, 0, 1, 2)

    def _held(self):
        return self.part.held.permute(1, 2, 3, 0)
