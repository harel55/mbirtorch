"""Tests of fits with separate pieces of one metal. The fits need a CUDA device."""
import math

import pytest
import torch

from mbirtorch.hsnt.strain.pieces import cylinder, split_pieces, voxel_strain
from mbirtorch.hsnt.strain.several_metals import link, split
from mbirtorch.hsnt.strain.several_metals_fit import SeveralMetalsFit
from tests import test_hsnt_several_metals as metals

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')


def test_a_cylinder_has_its_volume_and_the_pieces_add_up():
    volume = torch.ones(24, 24, 24)
    volume[:, :, :4] = 0.3
    pieces = cylinder(volume, 5.0, (0, 0, 2.0), (11.5, 11.5, 0))
    assert torch.allclose(pieces.sum(-1), volume)
    assert float(pieces[:, :, 10, 1].sum()) == pytest.approx(math.pi * 25, rel=0.01)
    assert float(pieces[:, :, 2, 1].sum()) == pytest.approx(0.3 * math.pi * 25, rel=0.01)


def test_a_tilted_cylinder_goes_through_its_point():
    axis, point = torch.tensor([1.0, 1.0, 1.0]), torch.tensor([13.0, 10.0, 11.0])
    inside = cylinder(torch.ones(24, 24, 24), 3.0, axis, point)[..., 1]
    for step in (-5, 0, 5):
        at = (point + step * axis).long().tolist()
        assert float(inside[tuple(at)]) == 1
    assert float(inside[13, 10, 18]) == 0


def same_metal(monkeypatch):
    """Returns the joint fit of a shell and a core of the same metal, whose strain jumps between them, the true strain, and a fit of the whole sample."""
    for name in ('METALS', 'MODULI', 'RATIOS'):
        monkeypatch.setattr(metals, name, [getattr(metals, name)[0]] * 2)
    monkeypatch.setattr(metals, 'N', metals.LARGER)
    strain, true = metals.joint_fit(axes=metals.UNEVEN)
    whole = split(strain.fits[0])[0]
    whole.V = sum(tf.V for tf in strain.fits)
    return strain, true, whole


@needs_gpu
def test_pieces_keep_their_volumes_and_find_the_jump(monkeypatch):
    """The fit comes nearer to the true strain than any map with one strain in a voxel can."""
    strain, true, whole = same_metal(monkeypatch)
    given = torch.cat([tf.V for tf in strain.fits], -1)
    fits = split_pieces(whole, given)
    for tf, old in zip(fits, strain.fits):
        tf.proj = old.proj
        tf.edge_spread = tf.edge_skew = True
        tf.sync()
    link(fits)
    fit = SeveralMetalsFit(fits, metals.MODULI, places=False, crystallites=1e5, microstrain=1e-6, hold_volumes=True)
    fit.run(iterations=15)
    part = fit.strain
    fill = torch.stack([w / share for w, share in zip(part.stiffness, part.shares)])
    size = lambda x: float((x ** 2 * fill).sum() ** 0.5)
    best = (true * fill).sum(0) / fill.sum(0).clamp_min(1e-12)
    assert torch.equal(torch.cat([tf.V for tf in fits], -1), given)
    assert size(part._state() - true) < 0.6 * size((best - true) * (fill > 0))


@needs_gpu
def test_the_voxels_strain_is_the_mean_of_its_pieces(monkeypatch):
    strain, _, whole = same_metal(monkeypatch)
    fits = split_pieces(whole, torch.cat([tf.V for tf in strain.fits], -1))
    for tf, value in zip(fits, (1e-4, 3e-4)):
        tf.E = torch.full_like(tf.E, value)
    mean, share = voxel_strain(fits)[..., 0], fits[1].V[..., 0] / whole.V[..., 0].clamp_min(1e-9)
    body = whole.V[..., 0] > 0.01
    assert torch.allclose(mean[body], (1e-4 + 2e-4 * share)[body].double(), atol=1e-9)
    assert float(mean[~body & (whole.V[..., 0] == 0)].abs().max()) == 0


@needs_gpu
def test_pieces_of_another_grid_are_refused(monkeypatch):
    _, _, whole = same_metal(monkeypatch)
    with pytest.raises(ValueError, match='shape'):
        split_pieces(whole, torch.ones(4, 4, 4, 2))
