"""Tests of the bonded multi-material coefficient models (TomoFit.bonded): one elastic body or one stress function over
the union of two materials that share a face, their stiffness derivatives, and TomoFit.stiffness_step."""
import numpy as np
import pytest
import torch

N = 12                                     # the volume's side, in voxels
SPACING_EIGEN = 3                          # the eigenstrain grid's spacing, in voxels
SPACING_STRESSFN = 4                       # the stress function's spacing, in voxels
ANGLES = np.linspace(0, np.pi, 5, endpoint=False)
MOUNTS = [('x', ANGLES), (((2, 0, 1), (-1, 1, -1), (3.0, -0.5, 0.25)), ANGLES)]
PHASES = [('bcc', 2.8665), ('fcc', 3.524)]          # each material's lattice type and lattice parameter (angstrom)
LATTICE_RANGE = 0.01                                 # each lattice parameter's bounds, relative
BLOCKS = [(slice(2, 6), slice(2, 10), slice(2, 10)),  # the two materials' voxels, which share the face at index 6
          (slice(6, 10), slice(2, 10), slice(2, 10))]
FILL = 0.05                                          # the volume fraction in each block
YOUNG = 200e9                                        # the first material's Young's modulus (Pa)
CONTRAST = 3.0                                       # the second material's Young's modulus over the first's
POISSON = (0.29, 0.33)                               # the materials' Poisson's ratios
START_RATIO = 1.5                                    # test (c): the wrong starting stiffness ratio
STRAIN_SD = 1e-4                                     # the random starting strain's standard deviation
COEF_SD = 1e-3                                       # the true coefficients' standard deviation (test (c))
INIT_CG_ITERS = 2                                    # iterations of the least-squares start (kept short)
SOLVE_REL = 10                                       # maps with elastic solves agree to this many times the solves' tolerance
SAME_TOL = 1e-8                                      # relative tolerance for maps that should agree to rounding
TIGHT_TOL = 1e-9                                     # the elastic solves' tolerance in the finite-difference checks
FD_STEP = 1e-3                                       # the finite-difference step in a stiffness parameter
FD_TOL = 1e-4                                        # relative tolerance of the finite-difference derivatives
STIFFNESS_STEPS = 8                                  # test (c): stiffness steps allowed
RATIO_TOL = 1e-2                                     # test (c): the recovered ratio's relative error
KNOWN_OFF = 0.5                                      # the known-material test's start: this share below the true ratio
POISSON_OFF = 0.04                                   # ... and this much above the true Poisson's ratio
POISSON_TOL = 2e-3                                   # the recovered Poisson's ratio's error


def _fit(materials, elastic, seed=0, bonded=True):
    """A TomoFit on the CPU with the given materials (indices into PHASES), material k in BLOCKS[k] (or, for one
    material, the union of the blocks), flat data and a random strain."""
    from mbirtorch.hsnt.strain.model import Hybrid2, FitB
    from mbirtorch.hsnt.strain.tomo import MultiProjector, TomoFit
    pr = MultiProjector(N, MOUNTS, 2, ror_mask=False)
    lam = np.linspace(2.0, 4.4, 60)
    lat = [(PHASES[r][0], (PHASES[r][1] * (1 - LATTICE_RANGE), PHASES[r][1] * (1 + LATTICE_RANGE))) for r in materials]
    M = Hybrid2(lam, np.full_like(lam, 50.0), lat, smooth_degree=3, n_contam=1, device='cpu')
    g = torch.zeros(M.n_global, dtype=torch.float64)
    for k, r in enumerate(materials):
        sl = M.slices[k]
        g[sl['a']] = PHASES[r][1]; g[sl['h'][0]:sl['h'][1]] = 0.3
    g[M.slices[0]['c'][0]] = 0.2
    P = sum(pr.counts)
    gen = torch.Generator().manual_seed(seed)
    fit = FitB(M, 1 + 0.1 * torch.rand(P, M.K, generator=gen), g, torch.ones(P, 1), torch.zeros(1, M.K),
               eps=torch.zeros(P, 1), chunk=512)
    R = len(materials)
    V = torch.zeros(N, N, N, R)
    for k in range(R):
        for blk in (BLOCKS if R == 1 else [BLOCKS[k]]):
            V[blk + (k,)] = FILL
    E = STRAIN_SD * torch.randn(N, N, N, R, 6, generator=gen)
    w = 2 * torch.rand(pr.V, 6, generator=gen) - 1
    tf = TomoFit(fit, pr, V, E, weights=w, elastic=elastic)
    tf.eigen_init_cg_iters = INIT_CG_ITERS
    tf.bonded = bonded
    return tf


def _state(tf, kind):
    if kind == 'eigen':
        return tf._eigen_state(SPACING_EIGEN)
    tf.stressfn_step(SPACING_STRESSFN, cg_iters=0)
    return tf._stressfn


def _rel(a, b):
    return float((a - b).norm()) / max(float(b.norm()), 1e-300)


@pytest.mark.parametrize('kind', ['eigen', 'stressfn'])
def test_bonded_equal_stiffness_is_one_body(kind):
    """(a) Two bonded materials of equal stiffness give the one-material model of their union: the eigenstrain with the
    same coefficients in both blocks (to the elastic solves' tolerance), and the stress function's strain and surface
    traction (to rounding)."""
    from mbirtorch.hsnt.strain.tomo import EIGEN_SOLVE_TOL
    same = [(YOUNG, POISSON[0])] * 2
    st2 = _state(_fit([0, 1], same), kind)
    st1 = _state(_fit([0], same[:1]), kind)
    gen = torch.Generator().manual_seed(1)
    c1 = STRAIN_SD * torch.randn(st1['c'].shape, generator=gen, dtype=torch.float64)
    E1 = st1['A'](c1)[..., 0, :]
    if kind == 'eigen':
        E2 = st2['A'](c1.expand(2, *c1.shape[1:]).contiguous())
        tol = SOLVE_REL * EIGEN_SOLVE_TOL
    else:
        E2 = st2['A'](c1)
        tol = SAME_TOL
        assert _rel(st2['P'](c1), st1['P'](c1)) < SAME_TOL
    for k in range(2):
        mask = torch.zeros(N, N, N, 1, dtype=torch.float64); mask[BLOCKS[k]] = 1
        assert float((E1 * mask).norm()) > 0
        assert _rel(E2[..., k, :] * mask, E1 * mask) < tol


@pytest.mark.parametrize('kind', ['eigen', 'stressfn'])
def test_bonded_maps_adjoint(kind):
    """(b) The bonded maps from coefficients to strain (and, for the stress function, to the outer traction) agree with
    their transposes."""
    from mbirtorch.hsnt.strain.tomo import EIGEN_SOLVE_TOL
    tf = _fit([0, 1], [(YOUNG, POISSON[0]), (CONTRAST * YOUNG, POISSON[1])])
    st = _state(tf, kind)
    gen = torch.Generator().manual_seed(3)
    shape = tuple(st['c'].shape)
    pairs = [(st['A'], st['At'], SOLVE_REL * EIGEN_SOLVE_TOL if kind == 'eigen' else SAME_TOL)]
    if kind == 'stressfn':
        pairs.append((st['P'], st['Pt'], SAME_TOL))
    for f, ft, tol in pairs:
        x = torch.randn(shape, generator=gen, dtype=torch.float64)
        y = torch.randn(f(x).shape, generator=gen, dtype=torch.float64)
        a, b = float((f(x) * y).sum()), float((x * ft(y)).sum())
        assert abs(a - b) < tol * abs(a), (a, b)


def _fills():
    f = torch.zeros(2, N, N, N, dtype=torch.float64)
    for k in range(2):
        f[(k,) + BLOCKS[k]] = 1.0
    return f


@pytest.mark.parametrize('kind', ['eigen', 'stressfn'])
@pytest.mark.parametrize('param', ['ratio', 'poisson0', 'poisson1'])
def test_bonded_stiffness_derivative(kind, param):
    """(b) dparams matches a central finite difference of the strain in the stiffness ratio and in each Poisson's ratio."""
    from mbirtorch.hsnt.strain.eigenstrain import BondedEigenstrainMap, lame, lame_dnu
    from mbirtorch.hsnt.strain.stressfn import BondedStressFunctionMap
    f = _fills()
    ratios, nus = [1.0, CONTRAST], list(POISSON)
    gen = torch.Generator().manual_seed(4)
    if kind == 'eigen':
        make = lambda rs, ns: BondedEigenstrainMap(f, rs, ns, tol=TIGHT_TOL)
        x = COEF_SD * torch.randn(2, N, N, N, 6, generator=gen, dtype=torch.float64)
    else:
        make = lambda rs, ns: BondedStressFunctionMap(f, SPACING_STRESSFN, rs, ns)
        x = COEF_SD * torch.randn(make(ratios, nus).shape(), generator=gen, dtype=torch.float64)
    dlam, dmu = [0.0, 0.0], [0.0, 0.0]
    if param == 'ratio':
        r = 1; dlam[r], dmu[r] = lame(nus[r])
        shift = lambda h: ([1.0, CONTRAST + h], nus)
    else:
        r = int(param[-1]); dl, dm = lame_dnu(nus[r]); dlam[r], dmu[r] = ratios[r] * dl, ratios[r] * dm
        shift = lambda h: (ratios, [v + (h if k == r else 0.0) for k, v in enumerate(nus)])
    got = make(ratios, nus).dparams(x, dlam, dmu)
    fd = (make(*shift(FD_STEP)).apply(x) - make(*shift(-FD_STEP)).apply(x)) / (2 * FD_STEP)
    assert float(got.norm()) > 0
    assert _rel(got, fd) < FD_TOL


@pytest.mark.parametrize('kind', ['eigen', 'stressfn'])
def test_stiffness_step_recovers_ratio(kind):
    """(c) With in-model, noise-free data made at a known truth (stiffness contrast CONTRAST), the stiffness step
    started from START_RATIO with the true coefficients recovers the true ratio."""
    truth = [(YOUNG, POISSON[0]), (CONTRAST * YOUNG, POISSON[1])]
    tf = _fit([0, 1], truth)
    st = _state(tf, kind)
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        st['c'] = COEF_SD * torch.randn(st['c'].shape, generator=gen, dtype=torch.float64)
        tf.E = st['A'](st['c']).to(tf.E.dtype).contiguous(); tf.sync()
        fit = tf.fit
        W_, eps_ = tf.rays(tf.V, tf.E); cache_ = fit._state(fit.g)
        fit.T = torch.cat([fit.mean(sl, W=W_[sl], eps=eps_[sl], cache=cache_, eps_all=eps_)[0].to(fit.T.dtype)
                           for sl in fit.chunks()])
        tf.sync()
    tf.elastic = [truth[0], (START_RATIO * YOUNG, POISSON[1])]
    spacing = SPACING_EIGEN if kind == 'eigen' else SPACING_STRESSFN
    for _ in range(STIFFNESS_STEPS):
        out = tf.stiffness_step(spacing, kind=kind)
        if abs(out['ratios'][1] / CONTRAST - 1) < RATIO_TOL:
            break
    assert abs(tf._stiffness()[0][1] / CONTRAST - 1) < RATIO_TOL, out


def test_stiffness_step_needs_bonded(capsys):
    """The stiffness step does nothing for separate bodies, and it warns once."""
    tf = _fit([0, 1], [(YOUNG, POISSON[0]), (CONTRAST * YOUNG, POISSON[1])], bonded=False)
    assert tf.stiffness_step(SPACING_EIGEN) is None and tf.stiffness_step(SPACING_EIGEN) is None
    assert capsys.readouterr().out.count('WARNING') == 1


def _truth_data(tf, st, coef_sd):
    """Sets the coefficients to random ones of SD coef_sd (zero for coef_sd 0) and the data to the model's prediction."""
    gen = torch.Generator().manual_seed(6)
    with torch.no_grad():
        st['c'] = coef_sd * torch.randn(st['c'].shape, generator=gen, dtype=torch.float64)
        tf.E = st['A'](st['c']).to(tf.E.dtype).contiguous(); tf.sync()
        fit = tf.fit
        W_, eps_ = tf.rays(tf.V, tf.E); cache_ = fit._state(fit.g)
        fit.T = torch.cat([fit.mean(sl, W=W_[sl], eps=eps_[sl], cache=cache_, eps_all=eps_)[0].to(fit.T.dtype)
                           for sl in fit.chunks()])
        tf.sync()


@pytest.mark.parametrize('with_data', [True, False])
def test_known_material_prior(with_data):
    """A known material started KNOWN_OFF away from its table: with in-model data made at the table's values (the
    truth) the stiffness steps return it to the truth, and with no data information (zero coefficients, so the data do
    not depend on the stiffness) the prior alone brings it to the table."""
    truth = [(YOUNG, POISSON[0]), (CONTRAST * YOUNG, POISSON[1])]
    tf = _fit([0, 1], truth)
    tf.stiffness_known = [True, True]
    st = _state(tf, 'stressfn')
    _truth_data(tf, st, COEF_SD if with_data else 0.0)
    tf.stiffness_step(SPACING_STRESSFN, kind='stressfn', poisson=True)      # records the table (the truth)
    tf.elastic = [truth[0], ((1 - KNOWN_OFF) * CONTRAST * YOUNG, POISSON[1] + POISSON_OFF)]
    for _ in range(STIFFNESS_STEPS):
        tf.stiffness_step(SPACING_STRESSFN, kind='stressfn', poisson=True)
    ratios, nus = tf._stiffness()
    assert abs(ratios[1] / CONTRAST - 1) < RATIO_TOL, (ratios, nus)
    assert abs(nus[1] - POISSON[1]) < POISSON_TOL, (ratios, nus)
