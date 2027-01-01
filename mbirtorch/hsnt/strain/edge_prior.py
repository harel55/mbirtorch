"""A smoothness prior of the strain that finds sharp edges in the strain by itself, and smooths less there.

The ordinary prior (BalancedStrain.prior) charges each second difference of each strain component alone. An edge is hard to tell from noise in a
single difference, so that prior also blurs a true edge, such as the one between a pressed-in rod and the metal around it. EdgePrior looks at all six
components and at all neighbouring places together. BalancedStrain uses it when find_edges is True."""
import torch

from mbirtorch.hsnt.strain import tomo
from mbirtorch.hsnt.strain.offset_grid import edge_mean, edge_mean_T
from mbirtorch.qggmrf import b_tilde_by_definition

COMPONENTS = 6
NEIGHBOURS = 3             # the roughness at a place is taken over a cube of this many voxels a side
EDGE_Q = 0.0               # the potential's exponent for a large roughness. With 0, an edge costs the same however high it is
EDGE_TURN = 3.0            # a place counts as an edge when its roughness is above this many times the metal's median
TURN_STEPS = 20            # the strain steps after which that level stays. A level that follows the strain for ever keeps a fit from settling


class EdgePrior:
    """The part of the smoothness prior that finds edges, for one BalancedStrain. Every method takes that BalancedStrain as strain and the strain x
    (6, m, m, m) of its box.

    The roughness at a place is the root mean square of the strain's second differences along one axis, over all components and the neighbours. Well
    below the turning level it costs what the ordinary prior costs. The level follows from the metal's own median, so it needs no setting for a sample.
    It is the attribute level, in units of the prior's scale, and None until update has seen a strain with some roughness. The other methods need it."""

    def __init__(self):
        self.level, self.steps = None, 0

    def update(self, strain, x):
        """Sets the turning level from x. Call it once before each strain step."""
        self.steps += 1
        if self.steps > TURN_STEPS:
            return
        own = []
        for k in range(3):
            rough, count = self._roughness(strain, x, k)
            own.append(rough[count > 0.5 * COMPONENTS])                         # the places where at least half of the differences exist
        own = torch.cat(own)
        self.level = (EDGE_TURN * float(own.median()) / strain._scale if len(own) else 0.0) or None

    def prior(self, strain, x):
        """Returns the prior at x."""
        total = 0.0
        for k in range(3):
            rough, count = self._roughness(strain, x, k)
            total += float((count * tomo.TomoFit._qggmrf_rho(rough, strain._scale, EDGE_Q, self.level)).sum())
        return strain._cell * total

    def bounds(self, strain, x):
        """Returns the curvatures of the differences along each axis, in the form of BalancedStrain._bounds."""
        out = []
        for k in range(3):
            curvature = 2 * b_tilde_by_definition(self._roughness(strain, x, k)[0], strain._scale, tomo.QGGMRF_P, EDGE_Q, self.level)
            out.append(strain._cell * self._spread(curvature, k, strain._smooth[k].shape[k + 1]))
        return out

    def _roughness(self, strain, x, k):
        """Returns the roughness along the axis k at every voxel, and the number of differences that it is taken over."""
        differences, there = strain._differences(x, k), strain._smooth[k].to(x.dtype)
        count = self._gather(there, k).clamp_min(0)
        square = self._gather(differences ** 2, k).clamp_min(0)
        return torch.where(count > 0, square / torch.where(count > 0, count, torch.ones_like(count)), torch.zeros_like(count)).sqrt(), count

    @staticmethod
    def _gather(y, k):
        """Sums the values y of all components' differences along the axis k around each voxel. Every value is shared out, so their sum stays."""
        pad = [0] * 6
        pad[2 * (2 - k)] = pad[2 * (2 - k) + 1] = (max(y.shape[1:]) - y.shape[k + 1]) // 2
        y = torch.nn.functional.pad(y, pad)                                     # each difference at the middle of its places
        return _mean_around(sum(y[c] if c < 3 else edge_mean_T(y[c], c) for c in range(COMPONENTS)))

    @staticmethod
    def _spread(y, k, size):
        """Returns the adjoint of _gather at the values y (m, m, m), for size differences along the axis k."""
        y = _mean_around(y)
        return torch.stack([y if c < 3 else edge_mean(y, c) for c in range(COMPONENTS)]).narrow(k + 1, (y.shape[k] - size) // 2, size)


def _mean_around(y):
    """Returns the mean of y (m, m, m) over the neighbours of each voxel. What lies outside counts as zero."""
    return torch.nn.functional.avg_pool3d(y[None, None], NEIGHBOURS, stride=1, padding=NEIGHBOURS // 2)[0, 0]
