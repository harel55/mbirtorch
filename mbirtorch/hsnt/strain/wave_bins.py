"""Chooses the wavelength bins that a strain fit takes, and joins those that say nothing about the strain.

    keep = VENUS.good_bins(wavelengths)
    starts = joined_bins(wavelengths[keep], [('bcc', 2.866)])
    T = join(T[..., keep], starts)
    rebin = dict(lam=wavelengths[keep], dose_per_bin=dose[keep], starts=starts)        # tells the model (model.Hybrid2) which bins were joined"""
from typing import NamedTuple

import numpy as np

from .bragg import reflections

SPEED = 3956.034            # a neutron's wavelength in angstrom times its speed in metres per second
MOST_JOINED = 16            # the most measured bins that are joined
EDGE_WIDTH = 0.03           # angstrom: bins this near a Bragg edge stay on their own
GAP = 1.5                   # a step between two bins above this many times the usual one is a gap, and no bins are joined across it


class Instrument(NamedTuple):
    """What a pulsed neutron instrument does to the wavelength axis of all its data. flight_path is in metres. The fast neutrons of each later proton pulse
    disturb the data for flash seconds. Below the wavelength shortest (angstrom) the instrument does not measure well."""
    flight_path: float
    pulses_per_second: float
    flash: float
    shortest: float

    def good_bins(self, wavelengths):
        """Returns which of the bins (their wavelengths in angstrom) a fit can take, as an array of True and False."""
        wavelengths = np.asarray(wavelengths, float)
        per_second = SPEED / self.flight_path                    # the wavelength of a neutron that flies for a second
        since = wavelengths / per_second % (1 / self.pulses_per_second)          # the time since the last proton pulse
        first = wavelengths < per_second / self.pulses_per_second                # no later pulse has come yet
        return (wavelengths >= self.shortest) & (first | (since > self.flash))


VENUS = Instrument(flight_path=25.0, pulses_per_second=60.0, flash=1.3e-3, shortest=1.25)      # at the Spallation Neutron Source


def joined_bins(wavelengths, lattices, most=MOST_JOINED, width=EDGE_WIDTH):
    """Returns the first bin of each group of bins to join. Bins within width of a Bragg edge stay on their own, and the others form groups of at most
    this many. wavelengths holds the bins that are kept, and lattices the metals' lattices as (name, lattice parameter in angstrom), for example
    ('bcc', 2.866)."""
    wavelengths = np.asarray(wavelengths, float)
    near = np.zeros(len(wavelengths), bool)
    for name, a in lattices:
        edges = reflections(name, a, wavelengths[0] - width, wavelengths[-1] + width)[1]
        near |= (np.abs(wavelengths[:, None] - edges) <= width).any(1)
    step = np.diff(wavelengths)
    new = np.r_[True, step > GAP * np.median(step)] | near | np.r_[False, near[:-1]]           # where a run of bins starts
    runs = np.nonzero(new)[0]
    return np.concatenate([np.arange(a, b, most) for a, b in zip(runs, np.r_[runs[1:], len(wavelengths)])])


def join(x, starts):
    """Returns the mean of x over each group of bins, along its last axis. starts is what joined_bins returned."""
    x = np.asarray(x, float)
    return np.add.reduceat(x, starts, axis=-1) / np.diff(np.r_[starts, x.shape[-1]])
