"""Runs all steps of a tomographic strain fit of one metal in the right order, until the strain has settled.

The fit finds the volume fractions, the strain, the texture and the metal's spectrum. It also finds everything that must be known about this sample and this
measurement: the instrument's pulse, the metal's own spread of strain, the places of the scans and of the detector's chips, the detector's gain and
distance, the strain that the Bragg edges do not share, and the pixels next to the shadow's edge that the model does not describe. Nothing of this has to
be calibrated before.

    tf = TomoFit(...)                    # with a FastTraced projector, a texture per voxel and the edges' spread
    fit = StrainFit(tf, light=dict(distances=[6.0], voxel=0.044, flight=2500.0, absorption=0.121), chips='shared')
    fit.run()
    strain = fit.strain.centred()"""
import math
import time
import warnings

import torch

from . import compiled_fit
from .balanced_strain import SOLID_FILL, BalancedStrain
from .crystallites import Crystallites
from .family_strain import FamilyStrain
from .outline import OutlineMask
from .placement import Placement
from .pulse import PulseStep
from .scatter_term import ScatterTerm
from .settled import Settled
from .volume import VolumeStep

ITERATIONS = 200            # the most iterations of a fit. A fit that needs more has not settled, and run() says so
SMOOTH_SD = 3e-4            # the scale of the strain's smoothness prior (BalancedStrain)
MICROSTRAIN = 850e-6        # the metal's own spread of strain at the start
CRYSTALLITES = 4000.0       # the size of the metal's crystallites at the start (angstrom)
STRAIN_ITERS = 20           # the most conjugate-gradient iterations of one step of the strain. The next iterations of the fit go on from there
STRAIN_FROM = 2             # the strain and the volume fractions move from this iteration on. The first one settles the texture, the gain and the spectrum
PLACES_FROM = 2             # ... and the scans and chips from this one on
TEXTURE_EVERY, PLACES_EVERY, GLOBALS_EVERY = 3, 3, 5        # iterations from one of these steps to the next
PULSE_EVERY, FAMILIES_EVERY = 2, 2
SEARCH_PAUSE = 5            # the pulse's steps from one search for a new tail to the next
REST_ITERATIONS = 2         # the fit ends once it has been settled for this many iterations in a row
GLOBAL_DAMPING = 1e-3       # the damping of the first step on the spectrum


class StrainFit:
    """The fit of the TomoFit tf by all steps. tf holds one cubic metal with elastic anisotropy and a texture in every voxel, and its projector is a
    FastTraced (nvrtc_trace). It needs a CUDA GPU.

    light holds the arguments of scatter_term.ScatterTerm after the strain: the start for the distance from the sample to the detector, the voxels' width,
    the flight path and the metal's absorption. None leaves the scattered neutrons out of the model. chips says how the detector's chips move, as in
    placement.Placement, and None holds them. smooth_sd, microstrain and crystallites are as in BalancedStrain. The attributes strain, volume, placement,
    pulse, light, families and outline hold the parts of the fit, and rows holds a dictionary for each iteration."""

    def __init__(self, tf, light=None, chips='shared', smooth_sd=SMOOTH_SD, microstrain=MICROSTRAIN, crystallites=CRYSTALLITES):
        if compiled_fit.install(tf) is None:
            raise ValueError('StrainFit needs a fit that the compiled passes cover. The warning above says what they do not cover')
        self.tf, self.rows, self._damping, self._settled_for = tf, [], GLOBAL_DAMPING, 0
        self.strain = BalancedStrain(tf, smooth_sd, microstrain=microstrain, crystallites=None if crystallites is None else Crystallites(crystallites))
        self.placement = Placement(self.strain, chips=chips)
        self.volume = VolumeStep(self.strain, placement=self.placement)
        self.outline = OutlineMask(self.strain)
        self.light = None if light is None else ScatterTerm(self.strain, **light)
        self.families = FamilyStrain(self.strain)
        self.pulse = PulseStep(self.strain)
        self.settled = Settled(self.strain, self.placement)
        self._families_on, self._pulse_steps, self._searched, self._searched_at_rest = False, 0, 0, False

    def objective(self):
        """Returns the data loss plus the priors of the volume fractions, the strain and the spectrum."""
        tf = self.tf
        return float(tf.data_loss()) + tf._dens_prior_value(tf.V) + float(tf.fit.penalties()) + self.strain.prior(self.strain._parts(tf.E))

    def _pulse_step(self):
        """Moves the pulse, and looks for a new tail when the present one has died, and once after the outline has been found."""
        fell = self.pulse.step()
        self._pulse_steps += 1
        at_rest = self.outline.widths is not None
        if (at_rest and not self._searched_at_rest) or (self.pulse.tail_died() and self._pulse_steps - self._searched >= SEARCH_PAUSE):
            self._searched, self._searched_at_rest = self._pulse_steps, at_rest
            fell += self.pulse.search()
        return fell

    def _find_outline(self):
        """Leaves out the pixels next to the shadow's edge. They were what told the chips' places along the rows, so the chips stay from here on."""
        if any(self.outline.find()) and self.placement.chips is not None:
            self.placement = Placement(self.strain, chips=None)
            self.volume.placement = self.settled.placement = self.placement
            self.settled.places.clear()

    def _change(self, old):
        """Returns the RMS change of the strain since it was old, over the voxels that are more than half full."""
        solid = self.tf.V[..., 0] > SOLID_FILL * self.tf.V.max()
        return float((self.tf.E - old.to(self.tf.E.device))[..., 0, :][solid].double().pow(2).mean().sqrt())

    def iterate(self, last=False):
        """Runs one iteration. last says that no other one follows, so that no step is left out. Returns a dictionary with the strain's change over the whole
        iteration (move, an RMS) and the seconds that each step took."""
        it, tf, seconds, old = len(self.rows) + 1, self.tf, {}, self.tf.E.to('cpu', copy=True)      # old would take the GPU's memory from the steps
        clock = [time.time()]

        def took(name):
            torch.cuda.synchronize()
            now = time.time()
            seconds[name], clock[0] = now - clock[0], now

        def due(every):
            return (it - 1) % every == 0 or last
        if self.light is not None and self.light.due(it):
            self.light.refresh(it)
            took('light')
        moving = it >= STRAIN_FROM
        if moving:
            if it == STRAIN_FROM:
                self.strain.start()
            self.volume.step()
            self.strain.refresh_body()
            took('volume')
            self.strain.step(STRAIN_ITERS)
            self.strain.refit_amplitude()
            took('strain')
        if due(TEXTURE_EVERY):
            tf.texture_step()
            took('texture')
        if tf.fit.detector_gain is not None:
            tf.detector_gain_step()
            took('gain')
        if due(GLOBALS_EVERY):
            _, self._damping = tf.fit.global_step(self._damping)
            took('spectrum')
        if moving and it % PULSE_EVERY == 0:
            self._pulse_step()
            took('pulse')
        if moving and (self.outline.widths is None or not self._families_on) and self.settled.at_rest():
            if self.outline.widths is None:
                self._find_outline()
            self._families_on = True
            took('outline')
        if self._families_on and it % FAMILIES_EVERY == 0:
            self.families.step()
            took('families')
        placed = it >= PLACES_FROM and due(PLACES_EVERY)
        if placed:
            self.placement.step()
            took('places')
        move = self._change(old)
        self.settled.after(move, placed)
        done = self.outline.widths is not None and self.settled.finished() and (self.light is None or self.light.settled())
        self._settled_for = self._settled_for + 1 if done else 0
        self.rows.append(dict(it=it, move=move, left=self.settled.left(), seconds=seconds, data_loss=float(tf.data_loss()), **self.pulse.values(),
                              distances=None if self.light is None else self.light.added.distances()))
        return self.rows[-1]

    def run(self, iterations=ITERATIONS, report=None, recentres=0):
        """Runs the fit until the strain has settled, for at most this many iterations. report is a function that takes each iteration's dictionary, for
        example print. recentres says how often the strain's smoothness prior is centred on the settled strain, after which the fit runs on until it has settled
        again (BalancedStrain.recentre). Returns whether the strain has settled."""
        while len(self.rows) < iterations:
            row = self.iterate(last=len(self.rows) == iterations - 1)
            if report is not None:
                report(row)
            if not math.isfinite(row['data_loss']):
                raise FloatingPointError(f"the data loss of iteration {row['it']} is not a number")
            if self._settled_for >= REST_ITERATIONS:
                if not recentres:
                    return True
                recentres -= 1
                self.strain.recentre()
                self.settled.restart()
                self._settled_for = 0
        warnings.warn(f'The strain fit ends after {iterations} iterations although it has not settled. Its strain still moves by {self.rows[-1]["move"]:.1e} in one iteration. '
                      'Allow more iterations.')
        return False
