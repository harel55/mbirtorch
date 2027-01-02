"""A tomographic strain fit of a sample of several metals, as strain_fit.StrainFit is one for a single metal.

Every metal has its own volume fractions, strain, texture and spectrum. The metals share the pulse, the places of the scans and the force balance (several_metals).
Each iteration moves them in turn.

    fits = split(tf, texture={})             # tf is a TomoFit of all metals
    ...                                      # each fit gets its FastTraced projector with a cut
    link(fits)
    fit = SeveralMetalsFit(fits, moduli)
    settled = fit.run(report=print)"""
import math
import time
import warnings

import torch

from .crystallites import Crystallites
from .family_strain import FamilyStrain
from .outline import OutlineMask
from .settled import Settled
from .scatter_term import ScatterTerm
from .several_metals import JointPlacement, JointPulse, JointStrain, JointVolume, gain_step
from .strain_fit import (CRYSTALLITES, FAMILIES_EVERY, GLOBAL_DAMPING, GLOBALS_EVERY, ITERATIONS, MICROSTRAIN, PLACES_EVERY, PLACES_FROM, PULSE_EVERY, REST_ITERATIONS, SEARCH_PAUSE,
                         SMOOTH_SD, STRAIN_FROM, STRAIN_ITERS, TEXTURE_EVERY)



class SeveralMetalsFit:
    """The steps of a strain fit of several metals. fits holds their linked TomoFits (several_metals.link), and moduli their Young's moduli.

    A fit whose TomoFits have a texture moves it. places says whether the scans' places move, and chips how the detector's chips do (placement.Placement). families gives
    each metal the strain that its Bragg edges do not share (family_strain.FamilyStrain). It is off by default, because it takes a part of the strain of a sample
    that has no such strain. light holds the arguments of scatter_term.ScatterTerm after the strain, with the metals' absorptions as a list, and None leaves the
    scattered neutrons out of the model. each_scan is an option of outline.OutlineMask. smooth_sd, microstrain and crystallites are as in BalancedStrain.

    hold_volumes keeps the volume fractions as they are. Pieces of one metal need it (pieces.split_pieces), because the rays do not tell them apart.

    The attributes strain, volume, placement, pulse, light, families and outline hold the parts of the fit, and rows holds a dictionary for each iteration."""

    def __init__(self, fits, moduli, places=True, chips=None, families=False, light=None, each_scan=True, smooth_sd=SMOOTH_SD, microstrain=MICROSTRAIN, crystallites=CRYSTALLITES, hold_volumes=False):
        if not all(tf.edge_spread for tf in fits):
            raise ValueError('SeveralMetalsFit needs fits with the spread of the strain along the rays. Set edge_spread of each TomoFit to True first')
        self.fits, self.rows, self._damping, self._settled_for = fits, [], [GLOBAL_DAMPING] * len(fits), 0
        self.hold_volumes = hold_volumes
        if not hold_volumes and any(getattr(tf, 'is_piece', False) for tf in fits):
            raise ValueError('pieces of one metal need hold_volumes=True, because the rays do not tell them apart')
        self.strain = JointStrain(fits, smooth_sd, moduli, microstrain=[microstrain] * len(fits), crystallites=[None if crystallites is None else Crystallites(crystallites) for _ in fits])
        self.placement = JointPlacement(self.strain, chips=chips) if places else None
        self.volume, self.pulse = JointVolume(self.strain, placement=self.placement), JointPulse(self.strain)
        self.outline = OutlineMask(self.strain, each_scan=each_scan)
        self.light = None if light is None else ScatterTerm(self.strain, **light)
        self.families = [FamilyStrain(part) for part in self.strain.parts] if families else []
        self.settled = Settled(self.strain, self.placement)
        self._pulse_steps, self._searched, self._searched_at_rest = 0, 0, False
        self.textured = all(getattr(tf, 'Tx', None) is not None for tf in fits)

    def _pulse_step(self):
        """Moves the pulse, and looks for a new tail when the present one has died, and once after the outline has been found."""
        self.pulse.step()
        self._pulse_steps += 1
        at_rest = self.outline.widths is not None
        if (at_rest and not self._searched_at_rest) or (self.pulse.tail_died() and self._pulse_steps - self._searched >= SEARCH_PAUSE):
            self._searched, self._searched_at_rest = self._pulse_steps, at_rest
            self.pulse.search()

    def _find_outline(self):
        """Leaves out the pixels next to the shadow's edge. The chips stay from here on, as in strain_fit.StrainFit."""
        self.outline.find()
        if self.placement is not None and self.placement.chips is not None:
            self.placement = JointPlacement(self.strain, chips=None)
            self.volume.placement = self.settled.placement = self.placement
            self.settled.places.clear()

    def _state(self):
        return torch.stack([tf.E[..., 0, :] for tf in self.fits])

    def iterate(self, last=False):
        """Runs one iteration. last says that no other one follows, so that no step is left out. Returns a dictionary with the strain's change over the whole
        iteration (move, an RMS), what is left to go (Settled.left), the seconds that each step took, and the largest GPU memory
        during each step in bytes."""
        it, seconds, memory, old = len(self.rows) + 1, {}, {}, self._state().to('cpu', copy=True)
        clock = [time.time()]
        torch.cuda.reset_peak_memory_stats()

        def took(name):
            torch.cuda.synchronize()
            now = time.time()
            seconds[name], clock[0] = now - clock[0], now
            memory[name] = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()

        def due(every):
            return (it - 1) % every == 0 or last
        moving, strain = it >= STRAIN_FROM, self.strain
        if self.light is not None and self.light.due(it):
            self.light.refresh(it)
            took('light')
        if moving:
            if it == STRAIN_FROM:
                strain.start()
            if not self.hold_volumes:
                self.volume.step()
            strain.refresh_body()
            took('volume')
            strain.step(STRAIN_ITERS)
            took('strain')
        if self.textured and due(TEXTURE_EVERY):
            for tf in self.fits:
                tf.texture_step()
            took('texture')
        if self.fits[0].fit.detector_gain is not None:
            gain_step(self.fits)
            took('gain')
        if due(GLOBALS_EVERY):
            for r, tf in enumerate(self.fits):
                _, self._damping[r] = tf.fit.global_step(self._damping[r])
            took('spectrum')
        if moving and it % PULSE_EVERY == 0:
            self._pulse_step()
            took('pulse')
        if moving and self.outline.widths is None and self.settled.at_rest():
            self._find_outline()
            took('outline')
        if self.families and self.outline.widths is not None and it % FAMILIES_EVERY == 0:
            for one in self.families:
                one.step()
            took('families')
        placed = self.placement is not None and it >= PLACES_FROM and due(PLACES_EVERY)
        if placed:
            self.placement.step()
            took('places')
        move = float((self._state() - old.to(strain.held.device)).double().pow(2).sum() / strain.count) ** 0.5
        self.settled.after(move, placed)
        done = self.outline.widths is not None and self.settled.finished() and (self.light is None or self.light.settled())
        self._settled_for = self._settled_for + 1 if done else 0
        self.rows.append(dict(it=it, move=move, left=self.settled.left(), seconds=seconds, memory=memory, data_loss=strain.data_loss(), microstrain=[p.microstrain for p in strain.parts],
                              crystallites=[None if p.crystallites is None else p.crystallites.size for p in strain.parts], lattice=[float(tf.fit.g[tf.fit.M.slices[0]['a']]) for tf in self.fits],
                              distances=None if self.light is None else self.light.added.distances(), pulse=self.fits[0].fit.g[slice(*self.fits[0].fit.M.res_sl)].tolist()))
        return self.rows[-1]

    def run(self, iterations=ITERATIONS, report=None):
        """Runs the fit until the strain has settled, for at most this many iterations. report is a function that takes each iteration's dictionary, for
        example print. Returns whether the strain has settled."""
        while len(self.rows) < iterations:
            row = self.iterate(last=len(self.rows) == iterations - 1)
            if report is not None:
                report(row)
            if not math.isfinite(row['data_loss']):
                raise FloatingPointError(f"the data loss of iteration {row['it']} is not a number")
            if self._settled_for >= REST_ITERATIONS:
                return True
        warnings.warn(f'The strain fit ends after {iterations} iterations although it has not settled. Its strain still moves by {self.rows[-1]["move"]:.1e} in one iteration. '
                      'Allow more iterations.')
        return False
