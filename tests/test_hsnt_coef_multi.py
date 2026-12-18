"""Tests of the eigenstrain and stress-function coefficient steps (TomoFit.eigenstrain_step, TomoFit.stressfn_step) with
two materials in separate bodies."""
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
ELASTIC = [(211e9, 0.29), (200e9, 0.31)]             # each material's Young's modulus and Poisson's ratio
BLOCKS = [(slice(2, 6), slice(2, 10), slice(2, 10)),  # each material's voxels; a one-voxel gap keeps them apart
          (slice(7, 10), slice(3, 10), slice(2, 9))]
FILL = 0.05                                          # the volume fraction in each block
PARTIAL_FILL = 0.7                                   # a partly filled layer's volume fraction, relative to FILL (above EIGEN_MIN_FILL)
STRAIN_SD = 1e-4                                     # the random starting strain's standard deviation
SMOOTH_SD = 1e-3                                     # the coefficients' smoothness prior, when a test turns it on
CG_ITERS = 8                                         # conjugate-gradient iterations of each coefficient step
FD_STEP = 1e-2                                       # the finite-difference step, relative to the Newton step
SAME_TOL = 1e-8                                      # relative tolerance for maps that should agree to rounding
SOLVE_REL = 10                                       # maps with elastic solves agree to this many times the solves' tolerance
INIT_CG_ITERS = 2                                    # iterations of the eigenstrain's least-squares start (kept short)
FD_TOL = 1e-3                                        # relative tolerance of the finite-difference derivative
EXACT_FIT_TOL = 1e-5                                 # relative change of the coefficients allowed at an exact fit
DECREASE_TOL = 1e-6                                  # the step's reported decrease vs the objective, relative (no elastic
                                                     # solves; with them, SOLVE_REL x tomo.EIGEN_SOLVE_TOL)


def _fit(materials, seed=0):
    """A TomoFit on the CPU in single precision with the given materials (indices into PHASES), each in its own block of
    BLOCKS, with flat data and a random strain."""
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
    kw = dict(dtype=torch.float32)                # the strain package's tomography runs in single precision
    fit = FitB(M, 1 + 0.1 * torch.rand(P, M.K, generator=gen, **kw), g, torch.ones(P, 1, **kw), torch.zeros(1, M.K, **kw),
               eps=torch.zeros(P, 1, **kw), chunk=512)
    R = len(materials)
    V = torch.zeros(N, N, N, R, **kw)
    for k, r in enumerate(materials):
        V[BLOCKS[r] + (k,)] = FILL
    E = STRAIN_SD * torch.randn(N, N, N, R, 6, generator=gen, **kw)
    w = 2 * torch.rand(pr.V, 6, generator=gen, **kw) - 1
    # No traction prior: _objective below has none (traction is on by default since 2026-12-04).
    tf = TomoFit(fit, pr, V, E, weights=w, elastic=[ELASTIC[r] for r in materials], traction=False)
    tf.eigen_init_cg_iters = INIT_CG_ITERS
    return tf


def _stressfn_ops(tf):
    """Builds the stress-function state with a zero-iteration step, and returns it."""
    tf.stressfn_step(SPACING_STRESSFN, cg_iters=0)
    return tf._stressfn


def _rel(a, b):
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-300)


def test_eigen_blocks_match_single_material():
    """Each material's strain under the two-material eigenstrain map equals the one-material map of that block alone,
    to the elastic solves' tolerance."""
    from mbirtorch.hsnt.strain.tomo import EIGEN_SOLVE_TOL
    tf2 = _fit([0, 1])
    st2 = tf2._eigen_state(SPACING_EIGEN)
    gen = torch.Generator().manual_seed(1)
    c = STRAIN_SD * torch.randn(st2['c'].shape, generator=gen, dtype=torch.float64)
    E2 = st2['A'](c)
    assert E2.shape == (N, N, N, 2, 6)
    for r in range(2):
        tf1 = _fit([r])
        E1 = tf1.eigen_strain(c[r], SPACING_EIGEN)
        assert float(E1.abs().max()) > 0
        assert float((E2[..., r, :] - E1).norm() / E1.norm()) < SOLVE_REL * EIGEN_SOLVE_TOL


@pytest.mark.parametrize('match', [False, True])
def test_stressfn_blocks_match_single_material(match):
    """Each material's strain and surface traction under the two-material stress function equal the one-material
    ones of that block alone. With stressfn_match, each block uses its own fill weights: one face layer of each block
    is partly filled, so the weights differ from one there."""
    def build(materials):
        tf = _fit(materials)
        tf.stressfn_match = match
        with torch.no_grad():
            for k, r in enumerate(materials):
                sl = BLOCKS[r]
                tf.V[(slice(sl[0].start, sl[0].start + 1),) + sl[1:] + (k,)] *= PARTIAL_FILL
        return _stressfn_ops(tf)
    st2 = build([0, 1])
    gen = torch.Generator().manual_seed(2)
    c = STRAIN_SD * torch.randn(st2['c'].shape, generator=gen, dtype=torch.float64)
    E2, T2 = st2['A'](c), st2['P'](c)
    for r in range(2):
        st1 = build([r])
        E1, T1 = st1['A'](c[r][None]), st1['P'](c[r][None])
        assert _rel(E2[..., r, :], E1[..., 0, :]) < SAME_TOL
        assert float(T1.abs().max()) > 0
        assert _rel(T2[..., r, :], T1[..., 0, :]) < SAME_TOL
        if match:                                 # the map holds 1 / w, which is above one in the partly filled layer
            assert not torch.equal(st1['maps'][0].body, (st1['maps'][0].body > 0).to(st1['maps'][0].body.dtype))


@pytest.mark.parametrize('kind', ['eigen', 'stressfn'])
def test_stacked_maps_adjoint(kind):
    """The two-material maps from coefficients to strain (and to traction, and the smoothness prior's differences) and
    their transposes agree. The eigenstrain map agrees to its elastic solves' tolerance."""
    from mbirtorch.hsnt.strain.tomo import TomoFit, EIGEN_SOLVE_TOL
    tf = _fit([0, 1])
    st = tf._eigen_state(SPACING_EIGEN) if kind == 'eigen' else _stressfn_ops(tf)
    gen = torch.Generator().manual_seed(3)
    shape = tuple(st['c'].shape)
    pairs = [(st['A'], st['At'], SOLVE_REL * EIGEN_SOLVE_TOL if kind == 'eigen' else SAME_TOL)]
    if kind == 'stressfn':
        pairs.append((st['P'], st['Pt'], SAME_TOL))
    pairs.append(TomoFit._block_differences(shape) + (SAME_TOL,))
    for f, ft, tol in pairs:
        x = torch.randn(shape, generator=gen, dtype=torch.float64)
        y = torch.randn(f(x).shape, generator=gen, dtype=torch.float64)
        a, b = float((f(x) * y).sum()), float((x * ft(y)).sum())
        assert abs(a - b) < tol * abs(a), (a, b)


def _objective(tf, st, kind):
    """The coefficient step's objective as a function of the coefficients: the data deviance, the smoothness prior and
    (stress function) the traction penalty, with the step's own weights. The step's damping is not part of it."""
    from mbirtorch.hsnt.strain import tomo
    from mbirtorch.hsnt.strain.tomo import TomoFit
    scale = tf.voxel_scale ** 3
    rho_q = scale * 0.5 / SMOOTH_SD ** 2
    rho_p = scale * 0.5 / tomo.STRESSFN_TRACTION_SD ** 2
    Q = TomoFit._block_differences(tuple(st['c'].shape))[0]

    def obj(c):
        out = float(tf.data_loss(tf.V, st['A'](c).to(tf.E.dtype))) + rho_q * float((Q(c) ** 2).sum())
        if kind == 'stressfn':
            out += rho_p * float((st['P'](c) ** 2).sum())
        return out
    return obj


@pytest.mark.parametrize('kind', ['eigen', 'stressfn'])
def test_two_material_step_descends_and_gradient(kind):
    """A two-material coefficient step lowers the objective, and the step's predicted first-order change (minus the
    Newton decrement) matches a finite difference of the objective along the step."""
    tf = _fit([0, 1])
    if kind == 'eigen':
        tf.eigen_smooth_sd = SMOOTH_SD
        st = tf._eigen_state(SPACING_EIGEN)
        step = lambda: tf.eigenstrain_step(SPACING_EIGEN, cg_iters=CG_ITERS)
    else:
        tf.stressfn_smooth_sd = SMOOTH_SD
        tf.stressfn_multiplier = False    # the objective below is the plain penalty (no multiplier shift)
        st = _stressfn_ops(tf)
        step = lambda: tf.stressfn_step(SPACING_STRESSFN, cg_iters=CG_ITERS)
    with torch.no_grad():                         # the fit's strain at the coefficients, so the step's gradient is there
        tf.E = st['A'](st['c']).to(tf.E.dtype).contiguous()
        st['Jc'] = None; st['Pc'] = None
        tf.sync()
    c0 = st['c'].clone()
    _, decrease = step()
    alpha, dec = tf.last_eigen['alpha'], tf.last_eigen['decrement']
    c1 = st['c']
    obj = _objective(tf, st, kind)                # after the step, which may refresh the open beam it evaluates at
    l0 = obj(c0)
    assert decrease > 0 and alpha > 0
    assert obj(c1) < l0
    from mbirtorch.hsnt.strain.tomo import EIGEN_SOLVE_TOL
    tol = SOLVE_REL * EIGEN_SOLVE_TOL if kind == 'eigen' else DECREASE_TOL
    assert abs((l0 - obj(c1)) - decrease) < tol * decrease
    x = (c1 - c0) / alpha                         # the Newton step
    h = FD_STEP
    fd = (obj(c0 + h * x) - obj(c0 - h * x)) / (2 * h)
    assert abs(fd - (-dec)) < FD_TOL * abs(dec), (fd, -dec)


def test_touching_materials_warn_once(capsys):
    """Two materials whose bodies share a face give one warning, and separate bodies give none."""
    tf = _fit([0, 1])
    a = torch.zeros(N, N, N, dtype=torch.bool); a[2:5] = True
    b = torch.zeros_like(a); b[6:9] = True
    tf._warn_touching([a, b])
    assert 'WARNING' not in capsys.readouterr().out
    b[5] = True
    tf._warn_touching([a, b]); tf._warn_touching([a, b])
    assert capsys.readouterr().out.count('WARNING') == 1


INC_SD = 1e-3                                        # the incompatibility prior on the elastic strain, when a test turns it on


def test_eigenstrain_step_with_inc_prior_descends_and_gradient():
    """An eigenstrain step with the incompatibility prior on the elastic strain (eigen_inc_sd) and no coefficient
    smoothness lowers the objective, and its predicted first-order change matches a finite difference along the step."""
    from mbirtorch.hsnt.strain.tomo import EIGEN_SOLVE_TOL
    tf = _fit([0, 1])
    tf.eigen_inc_sd = INC_SD
    st = tf._eigen_state(SPACING_EIGEN)
    with torch.no_grad():
        tf.E = st['A'](st['c']).to(tf.E.dtype).contiguous()
        st['Jc'] = None; st['Pc'] = None
        tf.sync()
    c0 = st['c'].clone()
    _, decrease = tf.eigenstrain_step(SPACING_EIGEN, cg_iters=CG_ITERS)
    alpha, dec = tf.last_eigen['alpha'], tf.last_eigen['decrement']
    c1 = st['c']
    w = tf.voxel_scale ** -1 / INC_SD ** 2

    def obj(c):
        E = st['A'](c).to(tf.E.dtype)
        return float(tf.data_loss(tf.V, E)) + tf._inc_value(E, weight=w)
    l0 = obj(c0)
    assert decrease > 0 and alpha > 0 and obj(c1) < l0
    assert abs((l0 - obj(c1)) - decrease) < SOLVE_REL * EIGEN_SOLVE_TOL * decrease
    x = (c1 - c0) / alpha
    fd = (obj(c0 + FD_STEP * x) - obj(c0 - FD_STEP * x)) / (2 * FD_STEP)
    assert abs(fd - (-dec)) < FD_TOL * abs(dec), (fd, -dec)


def test_eigenstrain_step_keeps_an_exact_fit():
    """When the data are the model's own prediction at the current coefficients, an eigenstrain step leaves the
    coefficients where they are: the step's damping does not pull them toward zero."""
    tf = _fit([0, 1])
    st = tf._eigen_state(SPACING_EIGEN)
    fit = tf.fit
    with torch.no_grad():
        tf.E = st['A'](st['c']).to(tf.E.dtype).contiguous()
        st['Jc'] = None
        tf.sync(); tf.refresh_spread(); fit.refresh_open_beam()
        W, eps = tf.rays(tf.V, tf.E); cache = fit._state(fit.g)
        fit.T = torch.cat([fit.mean(sl, W=W[sl], eps=eps[sl], cache=cache, eps_all=eps)[0].to(fit.T.dtype)
                           for sl in fit.chunks()])
    c0 = st['c'].clone()
    assert float(c0.abs().max()) > 0
    tf.eigenstrain_step(SPACING_EIGEN, cg_iters=CG_ITERS)
    assert _rel(st["c"], c0) < EXACT_FIT_TOL
