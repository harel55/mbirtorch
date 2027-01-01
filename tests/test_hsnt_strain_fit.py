"""Tests of the class that runs a whole strain fit (mbirtorch.hsnt.strain.strain_fit), on the volume step's small tilted ellipsoid."""
import pytest
import torch

from mbirtorch.hsnt.strain.strain_fit import CRYSTALLITES, STRAIN_ITERS, StrainFit
from test_hsnt_volume import DEV, ellipsoid, off, scene, start_from

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

COUNTS = 1e5
LATEST = 6           # the fit is taken to be at rest after this many iterations, so that the steps that wait for it run


def test_all_steps_run_and_the_loss_falls():
    """From a body that is too large and without any strain, with counting noise in the data."""
    volume, V = scene(places=True, gain=True, textured=True)
    tf = volume.tf
    tf.fit.T = tf.fit.T + torch.randn(tf.fit.T.shape, generator=torch.Generator().manual_seed(1)).to(DEV) * (tf.fit.T / COUNTS).sqrt()
    tf.E = torch.zeros_like(tf.E)
    start_from(volume, ellipsoid(0.2))
    fit, seen = StrainFit(tf, microstrain=1e-4, crystallites=None), []
    before = off(fit.volume, V)
    fit.settled.latest = LATEST
    with pytest.warns(UserWarning, match='not come to rest'):
        assert not fit.run(8, seen.append)                       # not settled after so few iterations
    ran = set().union(*(row['seconds'] for row in seen))
    assert ran == {'volume', 'strain', 'texture', 'gain', 'spectrum', 'pulse', 'places', 'outline', 'families'}
    assert seen[0]['move'] == 0 and all(b['data_loss'] < a['data_loss'] for a, b in zip(seen, seen[1:]))
    assert seen[-1]['data_loss'] < 0.02 * seen[0]['data_loss']
    assert off(fit.volume, V) < 0.5 * before
    old = tf.E.clone()
    row = fit.iterate()
    assert row['move'] == pytest.approx(float((tf.E - old)[..., 0, :][tf.V[..., 0] > 0.5 * tf.V.max()].double().pow(2).mean().sqrt()))
    assert 0 < fit.joint.last['iters'] <= STRAIN_ITERS
    assert fit.outline.widths is not None and fit._families_on and len(fit.rows) == 9


def test_a_fit_with_the_scattered_light():
    volume, _ = scene(textured=True)
    start_from(volume, ellipsoid(0.1))
    fit, seen = StrainFit(volume.tf, light=dict(distances=[5.0], voxel=0.2, flight=2500.0, absorption=0.1), chips=None, microstrain=1e-4), []
    assert fit.strain.crystallites.size == CRYSTALLITES
    fit.run(3, seen.append)
    assert 'light' in seen[0]['seconds'] and 'light' not in seen[1]['seconds']
    assert seen[-1]['distances'] != [5.0] and seen[-1]['data_loss'] < seen[0]['data_loss']


def test_what_the_fit_needs():
    volume, _ = scene()
    with pytest.warns(UserWarning), pytest.raises(ValueError, match='compiled passes'):
        StrainFit(volume.tf)
