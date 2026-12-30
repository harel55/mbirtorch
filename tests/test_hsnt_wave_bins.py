"""Tests of the choice of a strain fit's wavelength bins (mbirtorch.hsnt.strain.wave_bins)."""
import numpy as np

from mbirtorch.hsnt.strain.bragg import reflections
from mbirtorch.hsnt.strain.wave_bins import EDGE_WIDTH, MOST_JOINED, VENUS, join, joined_bins

WAVES = np.arange(0.9, 6.0, 0.00252)


def test_the_bins_of_the_flash_are_left_out():
    good = VENUS.good_bins(WAVES)
    pulse = 3956.034 / 25.0 / 60.0                     # 2.637 angstrom
    flash = 3956.034 / 25.0 * 1.3e-3
    for wave, use in ((1.2, False), (1.3, True), (pulse - 0.01, True), (pulse + 0.01, False), (pulse + flash + 0.01, True), (2 * pulse + 0.01, False), (2 * pulse + flash + 0.01, True)):
        assert good[np.argmin(np.abs(WAVES - wave))] == use, wave


def test_bins_far_from_an_edge_are_joined():
    kept = WAVES[VENUS.good_bins(WAVES)]
    starts = joined_bins(kept, [('bcc', 2.866)])
    sizes = np.diff(np.r_[starts, len(kept)])
    assert starts[0] == 0 and sizes.min() == 1 and sizes.max() == MOST_JOINED
    edges = reflections('bcc', 2.866, kept[0], kept[-1])[1]
    for start, size in zip(starts, sizes):
        group = kept[start:start + size]
        assert size == 1 or np.abs(group[:, None] - edges).min() > EDGE_WIDTH
        assert group[-1] - group[0] < (size - 0.9) * 0.00252          # no group reaches across a gap
    assert np.allclose(join(kept, starts) * sizes, [kept[s:s + n].sum() for s, n in zip(starts, sizes)])
