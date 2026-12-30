"""Tests of the compiled passes inside a tomographic fit (mbirtorch.hsnt.strain.compiled_fit) against the package's own passes, on the volume step's
small tilted ellipsoid with texture and elastic anisotropy."""
import pytest
import torch

from mbirtorch.hsnt.strain import compiled_fit
from mbirtorch.hsnt.strain.followers import GlobalFollowers
from test_hsnt_volume import DEV, ellipsoid, objective, scene, start_from

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

LOSS_TOL, TOL = 1e-5, 1e-3     # relative, and the largest difference over the largest value: both sides work in single precision


def near(x, ref, tol=TOL):
    assert x.shape == ref.shape
    assert float((x.double() - ref.double()).abs().max()) <= tol * float(ref.double().abs().max())


def pair(**options):
    """Returns the same scene twice, a little off its best state: with the package's own passes and with the compiled ones."""
    out = []
    for compiled in (False, True):
        volume, _ = scene(textured=True, gain=True, **options)
        if compiled:
            assert compiled_fit.install(volume.tf) is not None
            volume.tf.fast.own_spread = lambda: 0.0
        fit, dg = volume.tf.fit, volume.tf.fit.detector_gain
        make = torch.Generator().manual_seed(4)
        level, slope, pattern = (0.02 * torch.randn(n, generator=make, dtype=torch.float64).to(DEV) for n in (dg['c'].numel(), dg['a'].numel(), dg['s'].numel()))
        gain = torch.exp(level[dg['view']] + (1 + 10 * slope[dg['view']]) * pattern[dg['pixel']])
        fit.T = fit.T * gain[:, None].to(fit.T.dtype)
        volume.tf.detector_gain_step()
        if compiled:
            dg.update({k: v.clone() if torch.is_tensor(v) else v for k, v in out[0].tf.fit.detector_gain.items()})
        volume.tf.E = 0.9 * volume.tf.E
        start_from(volume, 0.97 * ellipsoid(0.2))
        out.append(volume)
    return out


def test_the_steps_get_the_same_systems():
    """The data loss, and the systems of the strain, texture and global steps."""
    slow, fast = pair()
    assert fast.tf.data_loss() == pytest.approx(float(slow.tf.data_loss()), rel=LOSS_TOL)
    trial = 1.01 * slow.tf.V
    assert fast.tf.data_loss(trial) == pytest.approx(float(slow.tf.data_loss(trial)), rel=LOSS_TOL)
    for x, ref in zip(fast.strain._ray_system(), slow.strain._ray_system()):
        near(x, ref)
    (g, A, At, fisher), (g0, A0, At0, fisher0) = fast.tf._texture_system(), slow.tf._texture_system()
    near(g, g0)
    x = torch.randn(slow.tf.Tx.shape, generator=torch.Generator().manual_seed(3)).to(slow.tf.Tx)
    near(At(fisher(A(x))), At0(fisher0(A0(x))))
    idx = compiled_fit.free_globals(slow.tf.fit)
    slow.tf.fit.fisher_rays = 0
    (g, H), (g0, H0) = fast.tf.fit.global_system(idx), slow.tf.fit.global_system(idx)
    size = H0.diagonal().clamp_min(1.0).sqrt()               # some parameters have no information
    near(g / size, g0 / size, 5e-3)
    more = (H0 - H) / size / size[:, None]                                 # the package's own information is an upper bound of the pixels' exact one
    assert float(torch.linalg.eigvalsh(more)[0]) > -5e-3 and float(more.abs().max()) < 0.2


def test_the_pixels_followers():
    """Their gradient is that of the package's own followers, the two maps are adjoint, and a short step lowers the objective."""
    slow, fast = pair()
    ref, block = GlobalFollowers(slow.tf.fit), compiled_fit.followers(fast.tf)
    assert isinstance(block, compiled_fit.PixelFollowers) and block.sizes == ref.sizes
    n = block.n
    size = ref.kept['H'].diagonal().clamp_min(1.0).sqrt()
    near(block.gradient[:n] / size, ref.gradient[:n] / size, 5e-3)
    near(block.gradient[n:], ref.gradient[n:], 5e-3)
    make = torch.Generator(DEV).manual_seed(1)
    z = torch.randn(fast.tf.fit.P, 3, device=DEV, generator=make, dtype=torch.float64)
    u = torch.randn(len(block.gradient), device=DEV, generator=make, dtype=torch.float64)
    assert float(block.cross(z) @ u) == pytest.approx(float((z * block.cross_t(u)).sum()), rel=1e-4)
    before, start = objective(fast), block.state()
    block.install(block.state(-0.01 * block.solve(block.gradient)))
    fast.tf.fit._data_memo = None
    lower = objective(fast)
    assert lower < before
    block.install(start)
    fast.tf.fit._data_memo = None
    assert objective(fast) == pytest.approx(before, rel=1e-9)


def test_the_steps_lower_the_objective():
    """Rounds of all steps with the compiled passes, whose steps are not refused."""
    volume = pair()[1]
    tf, before = volume.tf, objective(volume)
    for _ in range(6):
        now = objective(volume)
        volume.step()
        volume.strain.refresh_body()
        volume.strain.step()
        tf.texture_step()
        tf.fit.global_step()
        assert objective(volume) < now and volume.strain.last['length'] > 0.5
    assert objective(volume) < 0.01 * before


def test_what_is_not_covered():
    """A fit that the passes do not cover keeps the package's own, with a warning."""
    volume, _ = scene()
    with pytest.warns(UserWarning, match="package's own passes"):
        assert compiled_fit.install(volume.tf) is None
    assert compiled_fit.passes(volume.tf) is None
    assert isinstance(compiled_fit.followers(volume.tf), GlobalFollowers)
