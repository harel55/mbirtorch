"""Tests of elastic bodies in several separate pieces: the eigenstrain maps solve each piece as a free body, the bonded
model keeps every piece of at least EIGEN_MIN_PIECE voxels, and smaller islands are dropped with a warning."""
import numpy as np
import pytest
import torch

N = 12                                     # the volume's side, in voxels
SPACING_EIGEN = 3                          # the eigenstrain grid's spacing, in voxels
ANGLES = np.linspace(0, np.pi, 5, endpoint=False)
MOUNTS = [('x', ANGLES), (((2, 0, 1), (-1, 1, -1), (3.0, -0.5, 0.25)), ANGLES)]
PHASES = [('bcc', 2.8665), ('fcc', 3.524)]          # each material's lattice type and lattice parameter (angstrom)
LATTICE_RANGE = 0.01                                 # each lattice parameter's bounds, relative
ELASTIC = [(211e9, 0.29), (70e9, 0.33)]              # each material's Young's modulus and Poisson's ratio
BLOCKS = [(slice(1, 4), slice(2, 10), slice(2, 10)),  # three blocks, one empty voxel apart
          (slice(5, 8), slice(2, 10), slice(2, 10)),
          (slice(9, 11), slice(2, 10), slice(2, 10))]
BLOCK_MATERIAL = [0, 1, 0]                           # the material of each block
ISLANDS = [(6, 0, 0), (0, 11, 11), (11, 0, 6)]       # one-voxel islands, apart from the blocks and each other
FILL = 0.05                                          # the volume fraction in each block
STRAIN_SD = 1e-4                                     # the random strain's and coefficients' standard deviation
INIT_CG_ITERS = 2                                    # iterations of the least-squares start (kept short)
SOLVE_REL = 10                                       # maps with elastic solves agree to this many times the solves' tolerance
MAP_N = 16                                           # the map tests' volume side, in voxels (two coarser grids)
MAP_BLOCKS = [(slice(2, 6), slice(2, 14), slice(2, 14)),  # the map tests' three blocks, one empty voxel apart
              (slice(7, 10), slice(2, 14), slice(2, 14)),
              (slice(11, 14), slice(2, 14), slice(2, 14))]
MAP_TOL = 1e-8                                       # the map tests' elastic-solve tolerance
EXTRA_ITERS = 2                                      # separate pieces may need this many more iterations than the
                                                     # slowest piece alone
SPEED_OPTIONS = [{}, dict(warm='span', coarse_direct=True, fused=True)]


def _fit(blocks, materials, bonded, islands=()):
    """A TomoFit on the CPU with the given materials (indices into PHASES), block k filled with material
    materials[k], one-voxel islands of the first material, flat data and a random strain."""
    from mbirtorch.hsnt.strain.model import Hybrid2, FitB
    from mbirtorch.hsnt.strain.tomo import MultiProjector, TomoFit
    used = sorted(set(materials))
    pr = MultiProjector(N, MOUNTS, 2, ror_mask=False)
    lam = np.linspace(2.0, 4.4, 60)
    lat = [(PHASES[r][0], (PHASES[r][1] * (1 - LATTICE_RANGE), PHASES[r][1] * (1 + LATTICE_RANGE))) for r in used]
    M = Hybrid2(lam, np.full_like(lam, 50.0), lat, smooth_degree=3, n_contam=1, device='cpu')
    g = torch.zeros(M.n_global, dtype=torch.float64)
    for k, r in enumerate(used):
        sl = M.slices[k]
        g[sl['a']] = PHASES[r][1]; g[sl['h'][0]:sl['h'][1]] = 0.3
    g[M.slices[0]['c'][0]] = 0.2
    P = sum(pr.counts)
    gen = torch.Generator().manual_seed(0)
    fit = FitB(M, 1 + 0.1 * torch.rand(P, M.K, generator=gen), g, torch.ones(P, 1), torch.zeros(1, M.K),
               eps=torch.zeros(P, 1), chunk=512)
    R = len(used)
    V = torch.zeros(N, N, N, R)
    for blk, r in zip(blocks, materials):
        V[blk + (used.index(r),)] = FILL
    for isl in islands:
        V[isl + (0,)] = FILL
    E = STRAIN_SD * torch.randn(N, N, N, R, 6, generator=gen)
    w = 2 * torch.rand(pr.V, 6, generator=gen) - 1
    tf = TomoFit(fit, pr, V, E, weights=w, elastic=[ELASTIC[r] for r in used])
    tf.eigen_init_cg_iters = INIT_CG_ITERS
    tf.bonded = bonded
    return tf


def _rel(a, b):
    return float((a - b).norm()) / max(float(b.norm()), 1e-300)


def test_bonded_separate_pieces_match_separate_bodies(capsys):
    """(a) Three separate blocks of two materials (the first material in two of them): the bonded model gives the same
    strain in every block as separate bodies, to the elastic solves' tolerance, and no piece is dropped."""
    from mbirtorch.hsnt.strain.tomo import EIGEN_SOLVE_TOL
    sep = _fit(BLOCKS, BLOCK_MATERIAL, bonded=False)._eigen_state(SPACING_EIGEN)
    bond = _fit(BLOCKS, BLOCK_MATERIAL, bonded=True)._eigen_state(SPACING_EIGEN)
    assert 'WARNING' not in capsys.readouterr().out
    gen = torch.Generator().manual_seed(1)
    c = STRAIN_SD * torch.randn(sep['c'].shape, generator=gen, dtype=torch.float64)
    Es, Eb = sep['A'](c), bond['A'](c)
    for blk, r in zip(BLOCKS, BLOCK_MATERIAL):
        a, b = Eb[blk + (r,)], Es[blk + (r,)]
        assert float(b.norm()) > 0
        assert _rel(a, b) < SOLVE_REL * EIGEN_SOLVE_TOL


def test_single_body_is_unchanged():
    """(b) A body in one piece keeps the one multigrid hierarchy and all its stiffness weights, so its fit is the same
    as before separate pieces were kept."""
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap, BondedEigenstrainMap
    tf = _fit(BLOCKS[:1], [0], bonded=False)
    w = tf._stiffness_weights(tf.V.detach() > 0)[0]
    assert tf._sizeable_pieces(w) is w
    one = torch.zeros(MAP_N, MAP_N, MAP_N, dtype=torch.float64); one[MAP_BLOCKS[0]] = 1
    assert EigenstrainMap(one, ELASTIC[0][1])._pieces is None
    fills = torch.stack([one, torch.zeros_like(one)])
    assert BondedEigenstrainMap(fills, [1.0, 1.0], [nu for _, nu in ELASTIC])._pieces is None


def test_small_islands_are_dropped_with_one_warning(capsys):
    """(c) Islands of one voxel lose their stiffness, with one warning that gives the voxels and pieces dropped, and
    the separate blocks keep theirs, alone and in the bonded union."""
    tf = _fit(BLOCKS, [0, 0, 0], bonded=False, islands=ISLANDS)
    own = tf.V.detach() > 0
    w = tf._stiffness_weights(own)[0]
    w2 = tf._stiffness_weights(own)[0]
    out = capsys.readouterr().out
    assert out.count('WARNING') == 1
    assert f'{len(ISLANDS)} voxels in {len(ISLANDS)} separate pieces' in out
    assert torch.equal(w, w2)
    for isl in ISLANDS:
        assert float(w[isl]) == 0
    for blk in BLOCKS:
        assert bool((w[blk] > 0).all())
    tb = _fit(BLOCKS[:2], [0, 1], bonded=True, islands=ISLANDS)
    fills = tb._bonded_fills(tb.V.detach() > 0)
    assert 'WARNING' in capsys.readouterr().out
    for isl in ISLANDS:
        assert float(fills[(slice(None),) + isl].sum()) == 0
    for blk in BLOCKS[:2]:
        assert bool((fills[(slice(None),) + blk].sum(0) > 0).all())


@pytest.mark.parametrize('bonded', [False, True])
@pytest.mark.parametrize('options', SPEED_OPTIONS)
def test_separate_pieces_converge_like_one(bonded, options):
    """The elastic map of three separate blocks gives each block the strain of that block alone, to the solves'
    tolerance, in about as many conjugate-gradient iterations as the slowest block alone."""
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap, BondedEigenstrainMap
    nu = ELASTIC[0][1]

    def make(w):
        if bonded:
            half = (torch.arange(MAP_N) < MAP_N // 2).to(w.dtype)[:, None, None]
            return BondedEigenstrainMap(torch.stack([w * half, w * (1 - half)]), [1.0, ELASTIC[1][0] / ELASTIC[0][0]],
                                        [nu, ELASTIC[1][1]], tol=MAP_TOL, **options)
        return EigenstrainMap(w, nu, tol=MAP_TOL, **options)

    gen = torch.Generator().manual_seed(2)
    es = STRAIN_SD * torch.randn(MAP_N, MAP_N, MAP_N, 6, generator=gen, dtype=torch.float64)
    x = es.expand(2, *es.shape).contiguous() if bonded else es
    ws = []
    for blk in MAP_BLOCKS:
        w = torch.zeros(MAP_N, MAP_N, MAP_N, dtype=torch.float64); w[blk] = 1; ws.append(w)
    m = make(sum(ws))
    assert len(m._pieces) == len(MAP_BLOCKS)
    y = m.apply(x)
    iters = m.last_iters['apply']
    alone = []
    for blk, w in zip(MAP_BLOCKS, ws):
        m1 = make(w)
        y1 = m1.apply(x)
        alone.append(m1.last_iters['apply'])
        assert _rel(y[blk], y1[blk]) < SOLVE_REL * MAP_TOL
    assert iters <= max(alone) + EXTRA_ITERS, (iters, alone)
