"""Tests of the strain that the Bragg edges do not share (mbirtorch.hsnt.strain.family_strain), on the volume step's small tilted ellipsoid."""
import pytest
import torch

from mbirtorch.hsnt.strain import compiled_fit
from mbirtorch.hsnt.strain.family_strain import FamilyStrain
from test_hsnt_volume import DEV, scene

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

SIZE = 200.0      # microstrain


def make(with_truth=True):
    """Returns a FamilyStrain whose fit is at the truth and starts it from zero, with its true unknowns. The data hold this strain."""
    volume, _ = scene(textured=True)
    compiled_fit.install(volume.tf)
    volume.tf.fast.own_spread = lambda: 0.0
    f = FamilyStrain(volume.strain)
    place = (torch.arange(f.cells[0], dtype=torch.float32, device=DEV) + 0.5) / f.cells[0]
    a, b, c = torch.meshgrid(place, place, place, indexing='ij')
    truth = SIZE * torch.stack([torch.cos(k + 2 * a * (k % 3) + 3 * b * (k % 2) + c) for k in range(len(f.x))])
    if with_truth:
        f.x = truth
        f.tf.refresh_spread()
        f.tf.fit.T = f.tf.fast.model(torch.arange(f.tf.fit._T.shape[0], device=DEV))
        f.tf.fit._data_memo = None
        f.x = torch.zeros_like(truth)
        f.tf.refresh_spread()
    return f, truth


def test_the_rays_map_and_its_transpose():
    f, x = make(False)
    y = torch.randn(f.tf.fit.P, 1, device=DEV, generator=torch.Generator(DEV).manual_seed(1))
    assert float((f._rays(x) * y).double().sum()) == pytest.approx(float((x * f._back(y)).double().sum()), rel=1e-4)


def test_a_strain_that_does_not_depend_on_the_place():
    """Every edge then shows its harmonic of degree 6 times the same function of the view's direction."""
    f, _ = make(False)
    f.x = torch.zeros_like(f.x)
    f.x[2] = 50.0
    seen, path = f.by_edge(), f.tf.fit.W[:, 0]
    rays = path > 1.0
    want = 50e-6 * f._coefficients()[:, 0, 2].repeat_interleave(f.tf.proj.rays_per_view)[:, None] * f.crystal
    assert torch.allclose(seen[rays], want[rays], atol=1e-8)


def test_the_gradient_is_that_of_the_loss():
    """At a state far from the truth and at one near it, where the data are fitted well."""
    f, truth = make()
    for share in (0.3, 0.95):
        f.x = share * truth
        f.tf.refresh_spread()
        change = torch.randn(truth.shape, device=DEV, generator=torch.Generator(DEV).manual_seed(2))
        slope = 1e-6 * float((f.tf.fast.ray_system(own=f.columns)['G'][:, :1].double() * f._rays(change)).sum())
        ends = []
        for h in (3.0, -3.0):
            f.x = share * truth + h * change
            f.refresh()
            ends.append(f.tf.fast.data_loss())
        assert (ends[0] - ends[1]) / 6 == pytest.approx(slope, rel=0.02)


def test_steps_find_the_strain():
    """The rays' strains come out right although the start knows nothing about them. The fit's own strain takes its steps in between."""
    f, truth = make()
    f.x = truth
    want = f.by_edge()
    f.x = torch.zeros_like(truth)
    f.tf.refresh_spread()
    before, live = float(f.tf.data_loss()), f.tf.fit.W[:, 0] > 1.0
    for _ in range(3):
        assert f.step() > 0 and f.last['decrease'] > 0
        f.strain.step()
    assert float(f.tf.data_loss()) < 0.01 * before
    assert float((f.by_edge() - want)[live].pow(2).mean().sqrt()) < 0.1 * float(want[live].pow(2).mean().sqrt())
    assert f.size > 20 and set(f.summary()) == {int(n) for n in f.tf.fit.M.mats[0]['ns'].tolist()}


def test_without_such_a_strain_the_prior_shrinks():
    f, _ = make(False)
    for _ in range(6):
        f.step()
    assert f.size < 1.0 and max(f.summary().values()) < 1.0


def test_what_the_fit_needs():
    volume, _ = scene()
    with pytest.raises(ValueError, match='compiled passes'):
        FamilyStrain(volume.strain)
