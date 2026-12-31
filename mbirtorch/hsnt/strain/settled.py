"""Tells when a tomographic strain fit has come to rest.

Some steps must wait for this: the choice of the pixels that the fit leaves out next to the shadow's edge (outline.OutlineMask), and the strain that the
Bragg edges do not share (family_strain.FamilyStrain). One small step of the strain is no sign of rest, because the steps go up and down. The scans and the
detector's chips must be at rest too, because a scan in a wrong place looks like an error of the model next to the edge."""
import warnings

import numpy as np
import torch
from scipy.spatial.transform import Rotation

STEPS = 3                 # the strain's last steps that count
REST_SHARE = 0.03         # at rest: their median is below this share of the strain's own size ...
END_SHARE = 0.0075        # ... and below this one, the fit can end
REST_DEG, REST_PX = 0.05, 0.03      # no scan and no chip may have moved by more than this between the last two placement steps
RATE_STEPS = 8            # the strain's last steps from which left() takes how fast they shrink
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

    def after(self, move, placed=False):
        """Records an iteration. move is the strain's RMS change over the whole iteration, and placed says whether the placement took a step."""
        self.moves.append(float(move))
        if placed and self.placement is not None:
            self.places.append(self.placement.state())

    def size(self):
        """Returns the size of the fit's strain: the root of the mean variance of its components over the metal."""
        squares = [E[c][held[c]].var() for E, held in ((part._parts(part.tf.E), part.held) for part in getattr(self.strain, 'parts', [self.strain])) for c in range(len(E))]
        return float(torch.stack(squares).nan_to_num().mean().sqrt())

    def left(self):
        """Returns about how far the strain still has to go (an RMS), if its steps keep shrinking as the last ones did and all go the same way. Steps that go up and
        down leave less. It returns infinity while the steps do not shrink and before there are enough of them."""
        last = np.array(self.moves[-RATE_STEPS:])
        if len(last) < RATE_STEPS or not last.min() > 0:
            return np.inf
        rate = float(np.exp(np.polyfit(np.arange(len(last)), np.log(last), 1)[0]))
        return float(np.median(last[-STEPS:])) * rate / (1 - rate) if rate < 1 else np.inf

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
        return self._below(END_SHARE)
