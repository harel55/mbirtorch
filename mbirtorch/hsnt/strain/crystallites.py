"""The broadening that a finite crystallite size gives a Bragg edge (Scherrer 1918, Bertaut 1949, Warren and Averbach 1950).

A Bragg edge is the sum of a powder's diffraction line over the scattering vector. So its shape follows from the line's Fourier transform A(L) over the
length L along the scattering vector. For small L, crystallites of any shape give

    A(L) = 1 - L / D,

with D the mean length of the columns of lattice cells along the scattering vector, weighted by their area. For an exponential distribution of these
lengths A(L) = exp(-L / D) holds for all L. The line is then a Lorentzian in 1 / d with the half width 1 / (2 pi D). Relative to the edge, this is
d / (2 pi D), as if the metal held a spread of strain that grows with the spacing d of the lattice planes. Its tails depend on D alone, and they are heavy:
the share of the metal beyond a strain e is d / (2 pi^2 D e). The spread of strain of the grains (the microstrain) comes on top.

A fit takes a sum of a few normal laws that stands for the Lorentzian up to REACH half widths. SHARES and WIDTHS hold their shares and their widths over
the half width, from a least-squares fit to the share of the metal beyond each strain."""
import math
from typing import NamedTuple

import numpy as np

REACH = 100.0                         # the sum of normal laws is fitted to the Lorentzian up to this many half widths
SHARES = (0.4356, 0.3537, 0.1393, 0.0505, 0.0208)
WIDTHS = (0.7712, 2.0984, 6.1528, 18.9037, 92.8352)
LEAST_SIZE, MOST_SIZE = 20.0, 1e6     # the sizes that a fit may take (angstrom)


class Crystallites(NamedTuple):
    """A metal's crystallites, as a Bragg edge sees them, for BalancedStrain.crystallites. size is D in angstrom."""
    size: float

    def half_width(self, spacing):
        """Returns the Lorentzian's half width relative to the edge, for the spacing d of the lattice planes in angstrom."""
        return np.asarray(spacing, float) / (2 * np.pi * self.size)

    def laws(self, spacing):
        """Returns the sum of normal laws that stands for the Lorentzian of each spacing (reflections,), as an array (2, reflections, laws, 2). Its first
        part holds each normal law's share of the metal and its variance. The second one holds their derivatives with respect to the logarithm of the size."""
        half = np.atleast_1d(self.half_width(spacing))
        out = np.zeros((2, len(half), len(SHARES), 2))
        out[0, ..., 0] = np.array(SHARES) / np.sum(SHARES)
        out[0, ..., 1] = np.square(np.multiply.outer(half, WIDTHS))
        out[1, ..., 1] = -2 * out[0, ..., 1]
        return out

    def one_width(self, normal, spacing):
        """Returns the standard deviation of the one normal law that comes closest to these crystallites and a normal spread of strain together. Its
        Fourier transform equals theirs where it has fallen to exp(-1/2)."""
        half = float(self.half_width(spacing))
        return half + math.sqrt(half ** 2 + normal ** 2)
