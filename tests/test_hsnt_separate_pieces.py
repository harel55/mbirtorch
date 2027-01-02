"""Tests of fits with separate pieces of one metal. The fits need a CUDA device."""
import math

import pytest
import torch

from mbirtorch.hsnt.strain.offset_grid import SHEAR_AXES
from mbirtorch.hsnt.strain.pieces import cylinder, piece_cuts, split_pieces, trace_pieces, voxel_strain
from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced, join_groups
from mbirtorch.hsnt.strain.raytrace import boundary_voxels
from mbirtorch.hsnt.strain.scatter_term import ScatterTerm
from mbirtorch.hsnt.strain.several_metals import JointStrain, link, split
from mbirtorch.hsnt.strain.several_metals_fit import SeveralMetalsFit
from mbirtorch.hsnt.strain.tomo import DetectorSubRays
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
def test_the_paths_of_the_pieces_add_up_to_the_samples():
    """A tilted rod goes through a turned block, so the joint meets the block's surface. The paths also add up after a scan has moved."""
    n = 32
    fine = (torch.arange(4 * n, dtype=torch.float64, device='cuda') + 0.5) / 4 - n / 2
    x, y, z = torch.meshgrid(fine, fine, fine, indexing='ij')
    block = ((0.9 * x + 0.4 * y).abs() < 9) & ((0.9 * y - 0.4 * x).abs() < 9) & ((z + 0.1 * x).abs() < 9)
    whole = torch.nn.functional.avg_pool3d(block.double()[None, None], 4)[0, 0]
    whole = whole * (1 + 0.01 * torch.randn(whole.shape, generator=torch.Generator('cuda').manual_seed(0), device='cuda', dtype=torch.float64))
    pieces = cylinder(whole, 4.3, (1.0, 0.9, 1.1), (15.3, 15.8, 15.5))
    base = DetectorSubRays(n, [(m, metals.ANGLES) for m in metals.MOUNTS], 1, [0.4, -0.3, 0.1], False, 2, sub_rays=False)
    fill = whole.clamp(0, 1)
    own = lambda v: torch.where(boundary_voxels(v.clamp(0, 1)), v.clamp(0, 1), (v >= 0.5).double())
    paths = lambda proj, v: proj.with_q(1).fwd(v[..., None].float().contiguous())[:, 0].double()
    sample = FastTraced(base, cut=own(fill))
    loose = [FastTraced(base, cut=own(v)) for v in pieces.unbind(-1)]
    tight = []
    for cut, planes in piece_cuts(pieces, 1.0):
        tight.append(FastTraced(base, cut=cut))
        tight[-1].give_planes(*planes)
    off = lambda projectors: float((sum(paths(p, v) for p, v in zip(projectors, pieces.unbind(-1))) - paths(sample, whole)).abs().max())
    assert off(loose) > 0.1 and off(tight) < 1e-3
    for proj in [sample, *tight]:
        proj.set_mount(0, shift=(0.3, -0.2, 0.1))
    assert off(tight) < 1e-3
    sample = FastTraced(DetectorSubRays(n, [(m, metals.ANGLES) for m in metals.MOUNTS], 1, [0.4, -0.3, 0.1], False, 2, sub_rays=False), cut=own(fill))
    assert off([p._rewrap(sample.base) for p in tight]) < 1e-3
    # the point rays of a pixel join the same rays as in the whole sample
    base = DetectorSubRays(n, [(m, metals.ANGLES) for m in metals.MOUNTS], 1, [0.4, -0.3, 0.1], False, 2, sub_rays=True)
    sample, tight = FastTraced(base, cut=own(fill), group_paths=True), []
    for cut, planes in piece_cuts(pieces, 1.0):
        tight.append(FastTraced(base, cut=cut, group_paths=True))
        tight[-1].give_planes(*planes)
    join_groups(tight, [1.0, 1.0])
    assert off(tight) < 1e-3


@needs_gpu
def test_pieces_keep_their_volumes_and_find_the_jump(monkeypatch):
    """The fit comes nearer to the true strain than any map with one strain in a voxel can."""
    strain, true, whole = same_metal(monkeypatch)
    given = torch.cat([tf.V for tf in strain.fits], -1)
    fits = split_pieces(whole, given)
    for tf in fits:
        tf.proj = strain.fits[0].proj.base
    trace_pieces(fits)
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
def test_the_voxels_strain_is_the_mean_of_its_pieces_at_the_centers(monkeypatch):
    """Each piece has a strain that grows evenly in space, in all components. A fit keeps the shears half a voxel away from the centers."""
    strain, _, whole = same_metal(monkeypatch)
    n, share = metals.N, strain.fits[1].V[..., 0] / whole.V[..., 0].clamp_min(1e-9)
    index = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float64, device='cuda')] * 3, indexing='ij'), -1)
    slopes = torch.tensor([3e-6, -2e-6, 5e-6], dtype=torch.float64, device='cuda')
    at = lambda shift: (index + torch.tensor(shift, dtype=torch.float64, device='cuda')) @ slopes
    half = [(0, 0, 0)] * 3 + [tuple(0.5 * (a in SHEAR_AXES[c]) for a in range(3)) for c in (3, 4, 5)]
    for part, factor in zip(strain.parts, (1.0, -2.0)):
        part._set(torch.stack([factor * at(h) for h in half])[(slice(None), *part.box)] * part.held)
    mean, right = voxel_strain(strain), (1 - 3 * share.double()) * at((0, 0, 0))
    inside = (torch.nn.functional.avg_pool3d(whole.V[None, None, ..., 0], 3, stride=1, padding=1)[0, 0] > 0.999) & ((share < 1e-6) | (share > 0.3) & (share < 0.7) | (share > 1 - 1e-6))
    near_joint = (torch.nn.functional.max_pool3d(share[None, None], 3, stride=1, padding=1) + torch.nn.functional.max_pool3d(-share[None, None], 3, stride=1, padding=1))[0, 0] > 1e-6
    for c in range(6):
        assert torch.allclose(mean[..., c][inside & ~near_joint], right[inside & ~near_joint], atol=1e-9)
        assert float((mean[..., c] - right)[inside & near_joint].abs().max()) < (1e-9 if c < 3 else 3 * float(slopes.abs().sum()))


@needs_gpu
def test_wrong_pieces_and_free_volumes_are_refused(monkeypatch):
    strain, _, whole = same_metal(monkeypatch)
    given = torch.cat([tf.V for tf in strain.fits], -1)
    with pytest.raises(ValueError, match='sum'):
        split_pieces(whole, 1.1 * given)
    fits = split_pieces(whole, given)
    for tf, old in zip(fits, strain.fits):
        tf.proj, tf.edge_spread, tf.edge_skew = old.proj, True, True
        tf.sync()
    link(fits)
    with pytest.raises(ValueError, match='hold_volumes'):
        SeveralMetalsFit(fits, metals.MODULI)


@needs_gpu
def test_pieces_of_another_grid_are_refused(monkeypatch):
    _, _, whole = same_metal(monkeypatch)
    with pytest.raises(ValueError, match='shape'):
        split_pieces(whole, torch.ones(4, 4, 4, 2))


@needs_gpu
def test_pieces_with_the_same_strain_match_the_data_as_the_whole_sample_does(monkeypatch):
    """The division into pieces changes neither the model of the transmission nor the scattered light."""
    strain, _, whole = same_metal(monkeypatch)
    given = torch.cat([tf.V for tf in strain.fits], -1)
    groups = [split_pieces(whole, given, texture={}), split_pieces(whole, whole.V.contiguous(), texture={})]
    n = metals.N
    at = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float64, device='cuda') / n] * 3, indexing='ij'), -1)
    waves = 5e-4 * torch.stack([torch.sin(4 * at @ torch.tensor([1.0, c, -0.5 * c], dtype=torch.float64, device='cuda') + c) for c in range(6)], -1)
    seen = []
    for fits in groups:
        for tf in fits:
            tf.proj = strain.fits[0].proj.base
        trace_pieces(fits)
        link(fits)
        for tf in fits:
            tf.E = waves[..., None, :].to(tf.E.dtype).contiguous()
            tf.Tx = tf.Tx + 0.05
            tf.sync()
        joint = JointStrain(fits, 4e-5, metals.MODULI[:len(fits)], microstrain=[8e-4] * len(fits), crystallites=[None] * len(fits))
        dark = fits[0].data_loss()
        light = ScatterTerm(joint, distances=[1.0], voxel=0.05, flight=1500.0, absorption=[0.121] * len(fits))
        light.refresh(1)
        seen.append((dark, fits[0].data_loss(), light.light))
    (dark, lit, light), (dark_whole, lit_whole, light_whole) = seen
    assert dark == pytest.approx(dark_whole, rel=1e-6) and lit == pytest.approx(lit_whole, rel=1e-6)
    assert abs(lit - dark) > 1e-3 * dark and float((light - light_whole).abs().max()) < 1e-3 * float(light_whole.max())


@needs_gpu
def test_the_whole_fit_keeps_the_planes_of_the_pieces(monkeypatch):
    """A tilted rod meets the sample's surface. SeveralMetalsFit makes projectors of its own, and the pieces still match the data as the whole sample does."""
    strain, _, whole = same_metal(monkeypatch)
    middle = (0.5 * metals.N,) * 3
    seen = []
    for given in (whole.V.contiguous(), cylinder(whole.V[..., 0], 0.15 * metals.N, (1.0, 0.9, 1.1), middle)):
        fits = split_pieces(whole, given.to(whole.V.dtype), texture={})
        for tf in fits:
            tf.proj = strain.fits[0].proj.base
            tf.set_transmission_average(2)
        trace_pieces(fits, group_paths=True)
        link(fits)
        fit = SeveralMetalsFit(fits, metals.MODULI[:len(fits)], crystallites=1e5, microstrain=1e-6, hold_volumes=True)
        assert len(fits) == 1 or all(tf.proj.given_planes() is not None for tf in fits)
        seen.append(fit.strain.data_loss())
    assert seen[1] == pytest.approx(seen[0], rel=1e-6)
