"""Tests of the eigenstrain fit's surface options: the stiffness rule near the surface (TomoFit.eigen_min_fill,
TomoFit.eigen_stiffness) and the cubic eigenstrain basis (CoarseBasis kind 'cubic', TomoFit.eigen_basis)."""
import itertools

import pytest
import torch

from test_hsnt_coef_multi import (BLOCKS, CG_ITERS, FD_TOL, FILL, N, SAME_TOL, SMOOTH_SD, SOLVE_REL,
                                  _fit, _objective)

LOW_FILL, HIGH_FILL = 0.3, 0.7          # the partly filled layers' volume fractions, relative to FILL
LOW_MIN_FILL = 0.2                      # a minimum fill below the low layer, so that it gets stiffness
SPACING = 3                             # the eigenstrain grid's spacing, in voxels
BASIS_SIDE = 9                          # the brute-force basis tests' volume side, in voxels
BASIS_TOL = 1e-10                       # relative tolerance of the basis's exact identities
FD_STEP = 0.1                           # the finite-difference step, relative to the Newton step: the objective is
                                        # summed in single precision, and its rounding swamps smaller steps' differences
STEP_SOLVE_TOL = 1e-8                   # the elastic solves' tolerance in the step test: soft voxels (the ramp) make the
                                        # default tolerance's errors show in the finite difference


def _partial_fit():
    """A one-material fit whose block has a layer at LOW_FILL and a layer at HIGH_FILL of the full volume fraction."""
    tf = _fit([0])
    y, x, z = BLOCKS[0]
    with torch.no_grad():
        tf.V[y.start, x, z, 0] = LOW_FILL * FILL
        tf.V[y.stop - 1, x, z, 0] = HIGH_FILL * FILL
    return tf


def test_cubic_basis_adjoint_and_constants():
    """The cubic basis's adjoint is its transpose, and equal coefficients give a uniform eigenstrain."""
    from mbirtorch.hsnt.strain.eigenstrain import CoarseBasis
    gen = torch.Generator().manual_seed(0)
    for n, s in ((BASIS_SIDE, 2), (N, SPACING), (N, 4)):
        B = CoarseBasis(n, s, kind='cubic')
        c = torch.randn(B.shape(), generator=gen, dtype=torch.float64)
        g = torch.randn(n, n, n, 6, generator=gen, dtype=torch.float64)
        a, b = float((B.apply(c) * g).sum()), float((c * B.adjoint(g)).sum())
        assert abs(a - b) < BASIS_TOL * abs(a)
        assert torch.allclose(B.apply(torch.ones(B.shape(), dtype=torch.float64)), torch.ones(n, n, n, 6, dtype=torch.float64))


def test_cubic_basis_column_norms_match_brute_force():
    """For a map local to each coefficient's support, the cubic basis's probed column norms equal each column's norm."""
    from mbirtorch.hsnt.strain.eigenstrain import CoarseBasis
    basis = CoarseBasis(BASIS_SIDE, 2, kind='cubic')
    w = torch.linspace(0.5, 2.0, BASIS_SIDE ** 3, dtype=torch.float64).reshape((BASIS_SIDE,) * 3 + (1,))
    fn = lambda c: w * basis.apply(c)
    got = basis.column_norms(fn)
    want = torch.zeros(basis.shape(), dtype=torch.float64)
    for idx in itertools.product(*(range(k) for k in basis.shape())):
        e = torch.zeros(basis.shape(), dtype=torch.float64); e[idx] = 1
        want[idx] = (fn(e) ** 2).sum()
    assert torch.allclose(got, want, rtol=BASIS_TOL, atol=1e-12)


def test_default_stiffness_rule_unchanged():
    """Without the new attributes, the weights are the fill clipped to [0, 1] on the own voxels above EIGEN_MIN_FILL."""
    from mbirtorch.hsnt.strain.tomo import EIGEN_MIN_FILL
    tf = _partial_fit()
    own = tf.material_voxels()
    w = tf._stiffness_weights(own)[0]
    v = tf.V[..., 0].double()
    fill = v / v[own[..., 0]].median()
    want = fill.clamp(0, 1) * (own[..., 0] & (fill > EIGEN_MIN_FILL))
    assert torch.allclose(w.double(), want)
    assert float(w[BLOCKS[0][0].start].abs().max()) == 0.0       # the low layer has no stiffness


def test_lower_min_fill_and_ramp():
    """A lower minimum fill gives the low layer stiffness, and the ramp rises from 0 at the minimum fill to 1."""
    tf = _partial_fit()
    own = tf.material_voxels()
    y, x, z = BLOCKS[0]
    tf.eigen_min_fill = LOW_MIN_FILL
    w = tf._stiffness_weights(own)[0]
    assert torch.allclose(w[y.start, x, z], torch.full_like(w[y.start, x, z], LOW_FILL))
    tf.eigen_stiffness = 'ramp'
    w = tf._stiffness_weights(own)[0]
    ramp = lambda f: (f - LOW_MIN_FILL) / (1 - LOW_MIN_FILL)
    assert torch.allclose(w[y.start, x, z].double(), torch.full_like(w[y.start, x, z].double(), ramp(LOW_FILL)))
    assert torch.allclose(w[y.stop - 1, x, z].double(), torch.full_like(w[y.stop - 1, x, z].double(), ramp(HIGH_FILL)))
    assert float(w.max()) == pytest.approx(1.0)


OPTIONS = [dict(eigen_min_fill=LOW_MIN_FILL), dict(eigen_min_fill=LOW_MIN_FILL, eigen_stiffness='ramp'),
           dict(eigen_basis='cubic'), dict(eigen_min_fill=LOW_MIN_FILL, eigen_stiffness='ramp', eigen_basis='cubic')]


@pytest.mark.parametrize('options', OPTIONS, ids=lambda o: '-'.join(f'{k}={v}' for k, v in o.items()))
def test_options_adjoint(options):
    """With each option, the map from the coefficients to the strain and its transpose agree to the solves' tolerance."""
    from mbirtorch.hsnt.strain.tomo import EIGEN_SOLVE_TOL
    tf = _partial_fit()
    for k, v in options.items():
        setattr(tf, k, v)
    st = tf._eigen_state(SPACING)
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(tuple(st['c'].shape), generator=gen, dtype=torch.float64)
    y = torch.randn(st['A'](x).shape, generator=gen, dtype=torch.float64)
    a, b = float((st['A'](x) * y).sum()), float((x * st['At'](y)).sum())
    assert abs(a - b) < SOLVE_REL * EIGEN_SOLVE_TOL * abs(a), (a, b)


@pytest.mark.parametrize('options', OPTIONS, ids=lambda o: '-'.join(f'{k}={v}' for k, v in o.items()))
def test_options_step_descends_and_gradient(options, monkeypatch):
    """With each option, a coefficient step lowers the objective, and the step's predicted first-order change matches
    a finite difference of the objective along the step."""
    from mbirtorch.hsnt.strain import tomo
    monkeypatch.setattr(tomo, 'EIGEN_SOLVE_TOL', STEP_SOLVE_TOL)
    tf = _partial_fit()
    for k, v in options.items():
        setattr(tf, k, v)
    tf.eigen_smooth_sd = SMOOTH_SD
    st = tf._eigen_state(SPACING)
    with torch.no_grad():
        tf.E = st['A'](st['c']).to(tf.E.dtype).contiguous()
        st['Jc'] = None
        tf.sync()
    c0 = st['c'].clone()
    _, decrease = tf.eigenstrain_step(SPACING, cg_iters=CG_ITERS)
    alpha, dec = tf.last_eigen['alpha'], tf.last_eigen['decrement']
    c1 = st['c']
    obj = _objective(tf, st, 'eigen')
    l0 = obj(c0)
    assert decrease > 0 and alpha > 0
    assert obj(c1) < l0
    x = (c1 - c0) / alpha
    fd = (obj(c0 + FD_STEP * x) - obj(c0 - FD_STEP * x)) / (2 * FD_STEP)
    assert abs(fd - (-dec)) < FD_TOL * abs(dec), (fd, -dec)
