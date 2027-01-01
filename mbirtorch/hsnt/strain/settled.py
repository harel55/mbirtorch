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
MOST_RATE = 0.96          # the largest ratio of two such changes that left() goes on with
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
        self.copy, self.changes = None, []       # the strain when it was last looked at, and its changes since the time before, for the last two spans
        self.net = None                          # its net change over the last span, and the share of the span before that it repeats (_net)

    def after(self, move, placed=False):
        """Records an iteration. move is the strain's RMS change over the whole iteration, and placed says whether the placement took a step."""
        self.moves.append(float(move))
        if placed and self.placement is not None:
            self.places.append(self.placement.state())
        it = len(self.moves)
        if it % COPY_EVERY == 0:
            new = [E.detach().float().cpu() for E in self._strains()]
            if self.copy is not None:
                keep = 2 * SPAN // COPY_EVERY
                self.changes = (self.changes + [[self._short(a - b) for a, b in zip(new, self.copy)]])[-keep:]
                if len(self.changes) == keep:
                    self.net = self._net(self.changes[:keep // 2], self.changes[keep // 2:])
            self.copy = new

    def restart(self):
        """Forgets the strain's earlier changes. Call it when the objective has changed, for example after BalancedStrain.recentre."""
        self.moves, self.copy, self.changes, self.net = [], None, [], None

    @staticmethod
    def _short(x):
        """Returns x in half precision in units of its largest entry, and that unit."""
        unit = float(x.abs().max()) or 1.0
        return (x / unit).to(torch.float16), unit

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

    def _net(self, first, second):
        """Returns the RMS of the strain's net change over the metal in the changes second, and the share of the net change in first that it repeats. The share is
        near one when the strain creeps on in one direction, and it is about zero or below when the strain only goes to and fro. A voxel counts by the square of
        its fill (_mean)."""
        now, along, before = [], [], []
        for r, part in enumerate(self._parts()):
            E = part.tf.E
            old, new = (part._parts(sum(unit * x.to(E.device).to(E.dtype) for x, unit in (change[r] for change in span))) for span in (first, second))
            for c in range(len(new)):
                a, b = old[c][part.held[c]], new[c][part.held[c]]
                for out, x in ((now, b ** 2), (along, a * b), (before, a ** 2)):
                    out.append(self._mean(part, c, x))
        now, along, before = (float(torch.stack(x).nan_to_num().mean()) for x in (now, along, before))
        return now ** 0.5, along / before if before > 0 else 0.0

    def left(self):
        """Returns about how far the strain still has to go (an RMS). It takes the strain's net change over the last span of SPAN iterations and the share of the
        span before that it repeats, and goes on with this share. Single steps do not tell this, because most of them go up and down. It returns infinity before
        there are two spans."""
        if self.net is None:
            return np.inf
        now, rate = self.net[0], min(max(self.net[1], 0.0), MOST_RATE)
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
        """Returns whether the strain has stopped to change in a way that matters. The fit can then end. Neither the strain's net change over the last span nor
        what is left to go may exceed LEFT_SHARE of the strain's size."""
        return self._below(REST_SHARE) and self.net is not None and max(self.net[0], self.left()) < LEFT_SHARE * self.size()
