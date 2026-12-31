"""Tells when a tomographic strain fit has come to rest.

Some steps must wait for this: the choice of the pixels that the fit leaves out next to the shadow's edge (outline.OutlineMask), and the strain that the
Bragg edges do not share (family_strain.FamilyStrain). One small step of the strain is no sign of rest, because the steps go up and down. The scans and the
detector's chips must be at rest too, because a scan in a wrong place looks like an error of the model next to the edge."""
import warnings

import numpy as np
import torch
from scipy.spatial.transform import Rotation

STEPS = 3                 # the strain's last steps that count
REST_SHARE = 0.03         # at rest: their median is below this share of the strain's own size
LEFT_SHARE = 0.02         # the fit can end once the strain has less than about this share of its own size to go (left)
REST_DEG, REST_PX = 0.05, 0.03      # no scan and no chip may have moved by more than this between the last two placement steps
SPAN, COPY_EVERY = 10, 5  # left() compares net changes over this many iterations, and it does so every COPY_EVERY iterations
MOST_RATE = 0.8           # the largest ratio of two such changes that left() goes on with. Near the end, both are the same small unrest
COPY_UNIT = 1e3           # the strain's copies in half precision hold the strain times this
NORMAL = 3                # the strain's first components are the normal strains, and the others are shears
LATEST = 20               # a fit that is not at rest after this many iterations is taken as it is


class Settled:
    """Watches the steps of the BalancedStrain strain and of the Placement placement. Without a placement, the scans and chips do not count.
    strain may also be the JointStrain of several metals.

        settled = Settled(strain, placement)
        for it in range(1, iterations + 1):
            ...                                    # the fit's steps
            settled.after(move, placed)            # move is the strain's RMS change over the whole iteration
            if settled.at_rest():
                ...
            if settled.finished():
                break"""

    def __init__(self, strain, placement=None, latest=LATEST):
        self.strain, self.placement, self.latest = strain, placement, latest
        self.moves, self.places = [], []
        self.changes = {}
        self.copies, self.net = {}, []           # the strain some iterations ago, and its net changes over SPAN iterations (those of the last two spans)

    def after(self, move, placed=False):
        """Records an iteration. move is the strain's RMS change over the whole iteration, and placed says whether the placement took a step."""
        self.moves.append(float(move))
        if placed and self.placement is not None:
            self.places.append(self.placement.state())
        it = len(self.moves)
        if it % COPY_EVERY == 0:
            if it - SPAN in self.copies:
                self.changes[it] = self._change(self.copies.pop(it - SPAN))
            self.copies[it] = [(COPY_UNIT * E).to(torch.float16).cpu() for E in self._strains()]
            self.net = [self.changes[k] for k in (it - SPAN, it) if k in self.changes]

    def size(self):
        """Returns the size of the fit's strain: the root of the mean variance of its components over the metal. A voxel counts by the square of its fill (_mean)."""
        squares = []
        for part in self._parts():
            E = part._parts(part.tf.E)
            for c in range(len(E)):
                x = E[c][part.held[c]]
                squares.append(self._mean(part, c, (x - self._mean(part, c, x)) ** 2))
        return float(torch.stack(squares).nan_to_num().mean().sqrt())

    def _parts(self):
        return getattr(self.strain, 'parts', [self.strain])

    @staticmethod
    def _mean(part, c, x):
        """Returns the mean of x over the locations that hold the strain's component c. Each location counts by the square of its fill, because the rays see the
        strain times the fill. The strain of a nearly empty voxel is hardly measured, and it can change for as long as the fit runs."""
        w = (part.weight[c][part.held[c]] / (1 if c < NORMAL else 2)).double() ** 2          # weight counts each shear strain twice
        return (w * x.double()).sum() / w.sum()

    def _strains(self):
        return [part.tf.E for part in self._parts()]

    def _change(self, old):
        """Returns the RMS change of the strain over the metal since the copy old. A voxel counts by the square of its fill (_mean)."""
        squares = []
        for part, one in zip(self._parts(), old):
            new, was = part._parts(part.tf.E), part._parts(one.to(part.tf.E.device).to(part.tf.E.dtype) / COPY_UNIT)
            squares += [self._mean(part, c, (new[c] - was[c])[part.held[c]] ** 2) for c in range(len(new))]
        return float(torch.stack(squares).nan_to_num().mean().sqrt())

    def left(self):
        """Returns about how far the strain still has to go (an RMS). It compares the strain's net changes over the last two spans of SPAN iterations and goes on with
        their ratio. Single steps do not tell this, because most of them go up and down. It returns infinity before there are two spans."""
        if len(self.net) < 2:
            return np.inf
        before, now = self.net[-2:]
        rate = min(now / before, MOST_RATE) if before > 0 else MOST_RATE
        return now * rate / (1 - rate)

    def displaced(self):
        """Returns the largest turn (degrees) and the largest shift (voxels or detector pixels) of the scans and chips between the last two placement
        steps. It returns infinities before there are two."""
        if self.placement is None:
            return 0.0, 0.0
        if len(self.places) < 2:
            return np.inf, np.inf
        (before, old), (now, new) = self.places[-2:]
        turn = push = 0.0
        for a, b in zip(before, now):
            turned = Rotation.from_rotvec(a[:3], degrees=True) * Rotation.from_rotvec(b[:3], degrees=True).inv()
            turn, push = max(turn, float(np.degrees(turned.magnitude()))), max(push, float(np.abs(np.subtract(a[3:], b[3:])).max()))
        return turn, push if old is None else max(push, float(np.abs(new - old).max()))

    def _below(self, share):
        """Returns whether the scans and chips are at rest and the strain's last steps are below this share of its size."""
        last, (turn, push) = self.moves[-STEPS:], self.displaced()
        return turn < REST_DEG and push < REST_PX and len(last) == STEPS and min(last) > 0 and float(np.median(last)) < share * self.size()

    def at_rest(self):
        """Returns whether the fit is at rest. After the last allowed iteration it returns True for any fit, with a warning when the fit still moves."""
        if self._below(REST_SHARE):
            return True
        if len(self.moves) < self.latest:
            return False
        warnings.warn(f'The strain fit has not come to rest after {len(self.moves)} iterations. The steps that wait for this now run all the same, and they take '
                      'the error that is still in the strain and in the places of the scans for a property of the sample. Check that the data loss still falls.')
        return True

    def finished(self):
        """Returns whether the strain has stopped to change in a way that matters. The fit can then end."""
        return self._below(REST_SHARE) and self.left() < LEFT_SHARE * self.size()
