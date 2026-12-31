"""Tests of the rule that tells when a strain fit is at rest (mbirtorch.hsnt.strain.settled), and of the pixels left out next to the shadow's edge
(mbirtorch.hsnt.strain.outline)."""
import types

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain import compiled_fit
from mbirtorch.hsnt.strain.outline import EXCESS, OutlineMask, ring_widths, rings
from mbirtorch.hsnt.strain.settled import COPY_EVERY, LEFT_SHARE, REST_DEG, SPAN, Settled
from test_hsnt_volume import DEV, N, scene

SD = 1e-3


def strain_of_size(sd):
    make = torch.Generator().manual_seed(0)
    E = sd * torch.randn(12, 12, 12, 1, 6, generator=make, dtype=torch.float64) + 5 * sd            # a common strain does not count
    parts = lambda E: E[..., 0, :].double().movedim(-1, 0)                                           # as BalancedStrain._parts without a cube around the body
    return types.SimpleNamespace(tf=types.SimpleNamespace(E=E), _parts=parts, held=torch.ones(6, 12, 12, 12, dtype=torch.bool), weight=torch.ones(6, 12, 12, 12))


class Places:
    """Stands for a Placement whose scan turns by the given angles, one after the other."""

    def __init__(self, turns, chip=0.0):
        self.turns, self.chip = iter(turns), chip

    def state(self):
        turn = next(self.turns)
        return [[0.0] * 7, [turn, 0, 0, 1.0, 2.0, 3.0, 0.5]], np.full((2, 2, 2, 2), self.chip * turn)


def test_the_strain_must_be_at_rest():
    s = Settled(strain_of_size(SD), latest=100)
    assert s.size() == pytest.approx(SD, rel=0.05)
    for share, rest in ((0.2, False), (0.02, False), (0.02, True), (0.001, True)):
        s.after(share * SD)
        assert s.at_rest() == rest
    assert not s.finished()                              # the strain's net change is not known yet
    s.after(0.0)                                         # a refused step is no sign of rest
    assert not s.at_rest() and not s.finished()


@pytest.mark.parametrize('rate', [0.995, 0.985, 0.95, 0.9])
def test_left_tells_how_far_the_strain_has_to_go(rate):
    """The strain goes to its end by steps that shrink by rate, and each iteration also throws it to and fro by much more."""
    strain = strain_of_size(SD)
    s, end = Settled(strain, latest=1000), strain.tf.E.clone()
    make = torch.Generator().manual_seed(1)
    way, unrest = torch.randn(end.shape, generator=make, dtype=end.dtype), torch.randn(end.shape, generator=make, dtype=end.dtype)
    ended = None
    for it in range(1, 1000):
        far = 0.3 * SD * rate ** it
        strain.tf.E = end + far * way + 0.002 * SD * (-1) ** it * unrest
        s.after(0.004 * SD)
        if it > 2 * SPAN and it % COPY_EVERY == 0 and far > 0.01 * SD:
            assert s.left() == pytest.approx(far, rel=0.3)
        if s.finished():
            ended = far
            break
    assert ended is not None and ended < 1.5 * LEFT_SHARE * SD


def test_a_strain_that_only_goes_to_and_fro_has_nothing_left_to_go():
    """Each net change is as large as the one before, but it does not go on in the same direction."""
    strain = strain_of_size(SD)
    s, end, make = Settled(strain, latest=1000), strain.tf.E.clone(), torch.Generator().manual_seed(1)
    for it in range(1, 3 * SPAN + 1):
        strain.tf.E = end + 0.005 * SD * torch.randn(end.shape, generator=make, dtype=end.dtype)
        s.after(0.007 * SD)
    assert s.left() < 0.001 * SD and s.finished()


def test_nearly_empty_voxels_do_not_keep_a_fit_going():
    """The strain of voxels that hold little metal goes on changing. The fit can end, because the rays do not see it. In full voxels, the same change keeps it going."""
    for fill, ended in ((0.02, True), (1.0, False)):
        strain = strain_of_size(SD)
        strain.weight[:, :3] = fill
        s, E, make = Settled(strain, latest=1000), strain.tf.E.clone(), torch.Generator().manual_seed(1)
        for it in range(1, 31):
            E = E.clone()
            E[:3] += 0.05 * SD * torch.randn(E[:3].shape, generator=make, dtype=E.dtype)
            strain.tf.E = E
            s.after(0.004 * SD)
        assert s.finished() == ended


def test_the_scans_and_chips_must_be_at_rest():
    s = Settled(strain_of_size(SD), Places([0.0, 1.0, 1.0 + 0.5 * REST_DEG]), latest=100)
    for placed, rest in ((True, False), (False, False), (True, False), (True, True)):
        s.after(0.001 * SD, placed)
        assert s.at_rest() == rest
    s = Settled(strain_of_size(SD), Places([1.0, 1.0 + 0.5 * REST_DEG], chip=4.0), latest=100)
    for _ in range(3):
        s.after(0.001 * SD, len(s.moves) < 2)
    assert s.displaced()[1] == pytest.approx(2.0 * REST_DEG) and not s.at_rest()


def test_a_fit_that_never_rests_is_taken_as_it_is():
    s = Settled(strain_of_size(SD), latest=4)
    for _ in range(3):
        s.after(SD)
        assert not s.at_rest()
    s.after(SD)
    with pytest.warns(UserWarning, match='not come to rest'):
        assert s.at_rest()
    assert not s.finished()


def test_rings():
    behind = np.zeros((3, 9, 9), bool)
    behind[0, 3:6, 2:7], behind[1] = True, True
    r = rings(behind)
    assert r[0, 4, 4] == 2 and r[0, 3, 4] == 1 and r[0, 2, 4] == -1 and r[0, 0, 0] == -5
    assert (r[1] > 9).all() and (r[2] < -9).all()


def test_ring_widths():
    """The widest ring with a large misfit sets the width on its own side."""
    ring = np.repeat(np.r_[-20:0, 1:21], 200)
    square = np.random.default_rng(0).chisquare(1, len(ring))
    square[(ring > 0) & (ring <= 3)] *= 5 * EXCESS
    square[ring == -2] *= 5 * EXCESS
    square[:50] = np.nan
    inside, outside, table = ring_widths(square, ring)
    assert (inside, outside) == (3, 2) and table[1] > EXCESS > table[4] and table[-1] < EXCESS


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
def test_the_mask_leaves_out_where_the_model_is_wrong():
    """Data with a blurred shadow's edge: the pixels next to it leave the likelihood, and those outside an earlier mask stay out."""
    volume, _ = scene(textured=True)
    tf = volume.tf
    compiled_fit.install(tf)
    tf.fast.own_spread = lambda: 0.0
    before = torch.ones(len(tf.fit.T), device=DEV)
    before[:N] = 0
    tf.fit.set_ray_mask(before)
    outline = OutlineMask(volume.strain)
    noise = torch.randn(tf.fit.T.shape, generator=torch.Generator().manual_seed(1)).to(DEV) * (tf.fit.T / 1e5).sqrt()
    wrong = torch.as_tensor((outline.ring == 1).reshape(-1), device=DEV)
    tf.fit.T = tf.fit.T * torch.where(wrong, 0.98, 1.0)[:, None] + noise
    assert outline.find() == (1, 0) and outline.widths == (1, 0)
    assert torch.equal(tf.fit.ray_weight[::tf.fit.group] > 0, (before > 0) & ~wrong)
    assert outline.misfit[1] > 10 * EXCESS and outline.misfit[2] < EXCESS


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')
def test_the_mask_can_judge_each_scan_by_itself():
    """Data with a wrong edge in one scan only: that scan loses its pixels next to the edge, and the others keep theirs."""
    volume, _ = scene(textured=True)
    tf = volume.tf
    compiled_fit.install(tf)
    tf.fast.own_spread = lambda: 0.0
    outline = OutlineMask(volume.strain, each_scan=True)
    views = [len(angles) for _, angles in tf.proj.series]
    noise = torch.randn(tf.fit.T.shape, generator=torch.Generator().manual_seed(1)).to(DEV) * (tf.fit.T / 1e5).sqrt()
    wrong = outline.ring == 1
    wrong[views[0]:] = False
    wrong = torch.as_tensor(wrong.reshape(-1), device=DEV)
    tf.fit.T = tf.fit.T * torch.where(wrong, 0.98, 1.0)[:, None] + noise
    assert len(views) > 1 and outline.find() == [(1, 0)] + [(0, 0)] * (len(views) - 1)
    assert torch.equal(tf.fit.ray_weight[::tf.fit.group] > 0, ~wrong)
