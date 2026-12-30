"""Finds how many detector pixels next to the shadow's edge a tomographic strain fit must leave out, from the fit's own misfit.

Neutrons are refracted next to a sample's faces, and every blur of the image mixes metal and air there. The voxel model describes neither. How far this
reaches depends on the sample, its place and the detector. So the fit starts with all rays. Once it has come to rest, it looks at every pixel, and asks how
much its own path and its own strain would have to change over the counting error. A ring of pixels at one distance from the edge is left out when the typical
square of this is well above that of the pixels far from the edge.

    outline = OutlineMask(strain)
    ...
    if outline.widths is None and settled.at_rest():
        outline.find()

The rays next to the edge also tell where the detector's chips lie along its rows. Once some of them are left out, the chips must stay where they are."""
import numpy as np
import torch
from scipy import ndimage

from . import compiled_fit

BEHIND_SHARE = 0.02       # a pixel lies behind the sample when its mean attenuation is above this share of its view's largest
LEAST_T = 1e-6            # the smallest transmission taken into the logarithm
PIXELS_AT_ONCE = 65536    # the pixels whose attenuation is computed at a time
MOST = 7                  # the most pixels on each side of the edge that are left out
FAR = 8                   # pixels at least this far from the edge show the fit's usual misfit
FAR_PERCENT = 75          # where too few pixels lie that far, those beyond this percentile of the distances do
EXCESS = 2.0              # a ring is left out when its misfit is above this many times the usual one
LEAST_PIXELS = 100        # a ring with fewer pixels in all views together says nothing


def behind_sample(T, side):
    """Returns which pixels lie behind the sample (views, side, side), as an array of True and False. T (views x side x side, bins) holds the
    transmissions."""
    attenuation = torch.cat([-torch.log(T[k:k + PIXELS_AT_ONCE].float().clamp_min(LEAST_T)).mean(1).cpu() for k in range(0, len(T), PIXELS_AT_ONCE)])
    attenuation = attenuation.numpy().reshape(-1, side, side)
    return attenuation > BEHIND_SHARE * attenuation.max((1, 2), keepdims=True)


def rings(behind):
    """Returns each pixel's distance from the shadow's edge: 1, 2, ... behind the sample and -1, -2, ... beside it. behind (views, rows, channels) says
    which pixels lie behind the sample. In a view without an edge, every pixel is farther away than the view is wide."""
    out = np.empty(behind.shape, int)
    for v, b in enumerate(behind):
        if b.all() or not b.any():
            out[v] = (1 if b.any() else -1) * sum(b.shape)
        else:
            out[v] = np.where(b, ndimage.distance_transform_cdt(b, 'taxicab'), -ndimage.distance_transform_cdt(~b, 'taxicab'))
    return out


def ring_widths(square, ring):
    """Returns how many pixels to leave out behind the sample and beside it, and a dictionary with each ring's misfit over the usual one. square holds each
    pixel's misfit (NaN: not in the likelihood), and ring its distance from the edge as rings() gives it."""
    square, ring, found, table = np.asarray(square).ravel(), np.asarray(ring).ravel(), [], {}
    known = np.isfinite(square)
    for side in (1, -1):
        here = known & (side * ring > 0)
        far = here & (side * ring >= FAR)
        if far.sum() < LEAST_PIXELS and here.any():      # a narrow shadow, or a narrow rim of air
            far = here & (side * ring >= np.percentile(side * ring[here], FAR_PERCENT))
        usual, width = np.median(square[far]) if far.any() else np.nan, 0
        for d in range(MOST, 0, -1):
            at = known & (ring == side * d)
            table[side * d] = float(np.median(square[at]) / usual) if at.sum() >= LEAST_PIXELS else float('nan')
            if table[side * d] > EXCESS and width == 0:
                width = d
        found.append(width)
    return found[0], found[1], table


class OutlineMask:
    """The pixels next to the shadow's edge that the BalancedStrain strain's fit leaves out. The fit needs the compiled passes (compiled_fit.install) and
    square views. Make it before the fit's transmissions are changed in any way. The attribute widths is None until find() sets it to the numbers of pixels
    left out behind the sample and beside it."""

    def __init__(self, strain):
        self.tf, fit = strain.tf, strain.tf.fit
        if compiled_fit.passes(self.tf) is None:
            raise ValueError('OutlineMask needs a fit with the compiled passes (compiled_fit.install)')
        self.ring = rings(behind_sample(fit.T, round((self.tf.proj.rays_per_view // fit.group) ** 0.5)))
        self.widths, self.misfit = None, {}

    def _misfit(self):
        """Returns each pixel's misfit: the larger of the squares of the changes of its path and of its strain that its data ask for, each over its
        counting error. Pixels outside the likelihood get NaN."""
        fit, system = self.tf.fit, self.tf.fast.ray_system()
        G = system['G'].double().reshape(-1, fit.group, 3).sum(1)[:, :2]
        F = system['F'].double().diagonal(dim1=1, dim2=2).reshape(-1, fit.group, 3).sum(1)[:, :2]
        square = torch.where(F > 0, G ** 2 / F.clamp_min(1e-300), torch.zeros_like(G)).max(1).values
        return square.where(F[:, 0] > 0, torch.full_like(square, float('nan'))).cpu().numpy()

    @torch.no_grad()
    def find(self):
        """Chooses the pixels and takes them out of the likelihood, for the fit's present state. Returns widths. The attribute misfit then holds each
        ring's misfit over the usual one."""
        tf, fit = self.tf, self.tf.fit
        tf.refresh_spread()
        tf._sync_if_needed()
        inside, outside, self.misfit = ring_widths(self._misfit(), self.ring)
        self.widths = inside, outside
        keep = torch.as_tensor(((self.ring > inside) | (self.ring < -outside)).reshape(-1), device=fit.device)
        fit.set_ray_mask(keep if fit.ray_weight is None else fit.ray_weight[::fit.group] * keep)
        fit._data_memo = None
        return self.widths
