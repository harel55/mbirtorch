"""Tests of strain fits of samples of several metals: the compiled passes over the spectra with a second metal in the rays, against the package's own passes in double precision.
They need a CUDA device."""
import math
import types

import numpy as np
import pytest
import torch

from mbirtorch.hsnt.strain.balanced_strain import full_fraction
from mbirtorch.hsnt.strain.geometry import directions_from_weights
from mbirtorch.hsnt.strain.model import TEXTURE_COEFFS, FitB, Hybrid2
from mbirtorch.hsnt.strain.nvrtc_spectra import FastSpectra
from mbirtorch.hsnt.strain.nvrtc_trace import FastTraced, join_groups
from mbirtorch.hsnt.strain.compiled_fit import free_globals
from mbirtorch.hsnt.strain.edge_prior import EdgePrior
from mbirtorch.hsnt.strain import several_metals
from mbirtorch.hsnt.strain.several_metals import PIXEL_RANK, TEXTURE_MODEL, JointPlacement, JointPulse, JointStrain, JointVolume, gain_step, link, split
from mbirtorch.hsnt.strain.scatter_term import ScatterTerm
from mbirtorch.hsnt.strain.several_metals_fit import SeveralMetalsFit
from mbirtorch.hsnt.strain.spread_slopes import SpreadSlopes
from mbirtorch.hsnt.strain.tomo import DetectorSubRays, TomoFit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='the compiled kernels need a GPU')

METALS = [('bcc', 2.8665), ('fcc', 3.595)]
PULSE = [0.0, 0.0006, 0.0, 0.00005, 3.2, 0.0041]
GROUP, PIXELS, BINS = 4, 96, 260


def scene():
    """Returns one FitB of both metals in double precision, and one FitB in single precision for each metal, all with the same data and rays."""
    lam = np.linspace(1.9, 4.5, BINS)
    dose = np.full(BINS, 900.0)
    draw = torch.Generator().manual_seed(3)
    rand = lambda *s: torch.rand(*s, generator=draw, dtype=torch.float64)
    P = PIXELS * GROUP
    W = (30 * rand(PIXELS, 2)).repeat_interleave(GROUP, 0) + 3 * rand(P, 2)
    W[:GROUP * 4, 1] = 0                                                                  # some pixels see the first metal alone
    eps, trace = 2e-3 * (rand(P, 2) - 0.5), 1e-3 * (rand(P, 2) - 0.5)
    sd = 1e-3 * (0.5 + rand(P, 2))
    decs = []

    def model(which, dtype):
        M = Hybrid2(lam, dose, [(METALS[r][0], (METALS[r][1] * 0.99, METALS[r][1] * 1.01)) for r in which], n_contam=0, device='cuda', dtype=dtype)
        g = torch.zeros(M.n_global, dtype=torch.float64)
        for slot, r in enumerate(which):
            ns, sl = M.mats[slot]['ns'].cpu().numpy(), M.slices[slot]
            wave = np.random.default_rng(r)
            M.set_dec(slot, 0.9 + 0.2 * wave.random(len(ns)), 0.05 * wave.random(len(ns)))
            g[sl['a']] = METALS[r][1] * (1 + 1e-4)
            g[sl['h'][0]:sl['h'][1]] = torch.as_tensor(0.02 + 0.02 * wave.random(len(ns)))
            g[sl['c'][0]], g[sl['c'][0] + 1] = 0.006, 0.012
        g[M.res_sl[0]:M.res_sl[0] + 6] = torch.tensor(PULSE, dtype=torch.float64)
        return M, g.cuda()

    def fit(which, dtype, T):
        M, g = model(which, dtype)
        cut = lambda x: x[:, which].to('cuda', dtype)
        out = FitB(M, T.to('cuda', dtype), g, cut(W), torch.zeros(M.J, M.K, device='cuda', dtype=dtype), eps=torch.cat([cut(eps), cut(trace)], 1), chunk=4096)
        out.eps_sd = cut(sd)
        out.set_group(GROUP)
        return out
    both = fit([0, 1], torch.float64, torch.ones(PIXELS, BINS, dtype=torch.float64))
    with torch.no_grad():
        clean = both.group_mean(both.mean(slice(0, P), cache=both._state(both.g))[0])
    T = (clean * (1 + 0.03 * torch.randn(clean.shape, generator=torch.Generator('cuda').manual_seed(1), device='cuda', dtype=torch.float64))).clamp_min(1e-4)
    both.T = T
    ones = [fit([r], torch.float32, T) for r in (0, 1)]
    fast = [FastSpectra(f) for f in ones]
    fast[0].others, fast[1].others = [fast[1]], [fast[0]]
    return both, fast


def test_both_metals_passes_give_the_loss_and_the_rays_equations_of_the_whole_sample():
    both, fast = scene()
    whole = float(both.data_loss())
    G, F = both.ray_system(slice(0, both.P), both._state(both.g))
    for r, one in enumerate(fast):
        s = one.ray_system()
        assert abs(one.data_loss() / whole - 1) < 1e-5 and abs(s['loss'] / whole - 1) < 1e-5
        take = [r, 2 + r, 4 + r]
        assert float((s['G'] - G[:, take]).abs().max() / G[:, take].abs().max()) < 1e-3
        assert float((s['F'] - F[:, take][:, :, take]).abs().max() / F[:, take][:, :, take].abs().max()) < 1e-3


def test_the_system_of_all_metals_has_their_shared_information():
    both, fast = scene()
    G, F = both.ray_system(slice(0, both.P), both._state(both.g))
    s = fast[0].metals_system()
    order = [0, 2, 4, 1, 3, 5]
    assert abs(s['loss'] / float(both.data_loss()) - 1) < 1e-5
    assert float((s['G'] - G[:, order]).abs().max() / G.abs().max()) < 1e-3
    assert float((s['F'] - F[:, order][:, :, order]).abs().max() / F.abs().max()) < 1e-3


N, STRAIN = 16, 1e-3
CORNERS = 0.02                               # the share of the rays whose third moment may cross its limit in a test, where it has a corner
LARGER = 24                                 # a grid on which both metals of the uneven ellipsoid have voxels away from their surfaces
ANGLES = np.linspace(0, np.pi, 12, endpoint=False)
MOUNTS = [((0, 1, 2), (1, 1, 1), (0.3, -0.2, 0.25), (1.0, -0.7, 0.5)), ((1, 2, 0), (1, 1, 1), (0.0, 0.4, -0.3), (1.5, -1.0, 0.5)),
          ((2, 0, 1), (1, 1, 1), (0.2, 0.1, 0.0), (-1.0, 0.5, 0.8))]
MODULI, RATIOS = [210e9, 140e9, 70e9], [0.29, 0.34, 0.34]
THIRD = 'fcc', 4.05                          # the third metal's lattice, aluminum's


def test_the_metals_rays_join_the_same_point_rays():
    """A round plug fills the bore of a block. A ray along the plug is in one metal or in the other, so its paths add up to the block's height."""
    side, height, radius, fine = 24, 14, 6.3, 16
    u = (torch.arange(side * fine, dtype=torch.float64) + 0.5) / fine - 0.5 - (side - 1) / 2
    inside = ((u[:, None] - 0.2) ** 2 + (u[None, :] + 0.3) ** 2 < radius ** 2).double()
    share = inside.reshape(side, fine, side, fine).mean((1, 3)).cuda()
    fills = [torch.zeros(side, side, side, device='cuda') for _ in range(2)]
    low, high = (side - height) // 2, (side + height) // 2
    fills[0][:, :, low:high], fills[1][:, :, low:high] = (1 - share)[..., None].float(), share[..., None].float()
    base = DetectorSubRays(side, [(((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0), (0.0, 90.0, 0.0)), np.zeros(1))], 1, [0.0], False, 2, sub_rays=True)
    projectors = [FastTraced(base, points=4, group_paths=True, cut=x) for x in fills]
    paths = lambda: torch.stack([p.with_q(1).fwd(x[..., None].contiguous())[:, 0] for p, x in zip(projectors, fills)], 1)
    middle = lambda w: w[(w > 0.5).all(1)]                                                  # the rays with some of both metals
    alone = middle(paths()).sum(1)
    join_groups(projectors, [1.3, 0.8])
    joined = middle(paths()).sum(1)
    assert len(joined) > 20 and float((joined - height).abs().max()) < 0.03 * height         # the planes of the two metals differ a little at the ends
    assert float((alone - height).abs().max()) > 5                                          # each metal's own groups pair rays that do not belong together


@pytest.fixture
def larger(monkeypatch):
    """A larger grid for the tests that move the volume fractions, which need full voxels to compare the surface's voxels with."""
    monkeypatch.setitem(globals(), 'N', LARGER)


def cored_ball(outer, inner, axes=(1.0, 1.0, 1.0)):
    """Returns the volume fractions of a shell and of the core that fills it (N, N, N, 2). axes stretches both along the three axes."""
    p = (torch.arange(8 * N, dtype=torch.float32, device='cuda') + 0.5) / 8 - N / 2
    r2 = (p / axes[0])[:, None, None] ** 2 + (p / axes[1])[None, :, None] ** 2 + (p / axes[2])[None, None, :] ** 2
    mean = lambda x: x.float().reshape(N, 8, N, 8, N, 8).mean((1, 3, 5))
    return torch.stack([mean((r2 < outer ** 2) & (r2 >= inner ** 2)), mean(r2 < inner ** 2)], -1)


UNEVEN = 1.0, 0.8, 0.65                    # the axes of an ellipsoid. A ball looks the same from all sides, so a scan of it could turn unseen


def joint_fit(smooth_sd=3e-4, texture=False, axes=(1.0, 1.0, 1.0), scans=None, microstrain=0.0, misfit_strain=STRAIN, metals=2, rays=4, chips=None, textures=0.0):
    """Returns a JointStrain of a shell with a core of another metal, whose fits hold noise-free data of a strain in balance that jumps between the metals, and that strain. The fits' own strain is
    zero. With texture, each metal has a texture in every voxel, which starts as a random powder. textures is the size of the coefficients of the texture that the data hold, the same in every voxel
    of a metal. scans is a list of (mount, angles), by default the three of MOUNTS. metals is 2 or 3. The third is half of the shell. rays is the number of rays for each pixel, 4 or 1. chips
    (2, 2, 2) holds the displacements of the detector's chips in every scan. The fits then have them too."""
    V = cored_ball(0.36 * N, 0.2 * N, axes)
    if metals == 3:
        half = (torch.arange(N, device='cuda') < N // 2)[:, None, None]
        V = torch.stack([V[..., 0] * half, V[..., 1], V[..., 0] * ~half], -1)
    lam = np.linspace(1.9, 4.5, 160)
    fits = []
    for r, (lattice, a) in enumerate([*METALS, THIRD][:metals]):
        M = Hybrid2(lam, np.full_like(lam, 1e6), [(lattice, (a * 0.99, a * 1.01))], n_contam=0, device='cuda',
                    **(dict(shape_model=TEXTURE_MODEL, texture_basis=TEXTURE_COEFFS[TEXTURE_MODEL]) if texture else {}))
        M.set_dec(0, np.ones(len(M.mats[0]['ns'])), np.zeros(len(M.mats[0]['ns'])))
        g, sl = torch.zeros(M.n_global, dtype=torch.float64, device='cuda'), M.slices[0]
        g[sl['a']] = a; g[sl['h'][0]:sl['h'][1]] = 0.2; g[sl['c'][0]] = 0.1
        g[M.res_sl[0]:M.res_sl[0] + 6] = torch.tensor(PULSE, dtype=torch.float64)
        base = DetectorSubRays(N, scans or [(m, ANGLES) for m in MOUNTS], 1, [0.0] * len(scans) if scans else [0.4, -0.3, 0.1], False, 2, sub_rays=False)
        P = sum(base.counts)
        fit = FitB(M, torch.ones(P, M.K, device='cuda'), g, torch.ones(P, 1, device='cuda'), torch.zeros(0, M.K, device='cuda'), eps=torch.zeros(P, 1, device='cuda'), chunk=4096)
        tf = TomoFit(fit, base, V[..., r:r + 1].clone(), torch.zeros(N, N, N, 1, 6, device='cuda'), weights=torch.as_tensor(base.strain_weights(), device='cuda'), elastic=[(MODULI[r], RATIOS[r])])
        if texture:
            weights = base.strain_weights()
            M.view_dirs, fit.ray_view = directions_from_weights(weights), torch.arange(len(weights), device='cuda').repeat_interleave(base.rays_per_view)
            tf.set_texture_voxels()
        if rays > 1:
            tf.set_transmission_average(2)
        tf.proj = FastTraced(tf.proj, cut=V[..., r])
        if chips is not None:
            tf.proj.set_chip_moves(np.broadcast_to(chips, (len(MOUNTS),) + chips.shape).copy())
        tf.edge_spread = tf.edge_skew = True
        tf.sync()
        fits.append(tf)
    link(fits)
    strain = JointStrain(fits, smooth_sd, MODULI[:metals], microstrain=microstrain)
    strain.start()
    misfit = torch.zeros(metals, 6, N, N, N, dtype=torch.float64, device='cuda')
    misfit[1, :3] = -2 * misfit_strain                                                           # the core was too large for its hole
    x = (torch.arange(N, dtype=torch.float64, device='cuda') - (N - 1) / 2) / N
    misfit[:, 0] += misfit_strain * x[None, None, :, None]
    true, _ = strain.project(misfit * strain.held, 1e-10, 2000)
    strain._set(true)
    strain.refresh_spread()
    for r, tf in enumerate(fits if textures else []):
        draw = torch.randn(1, 1, 1, *tf.Tx.shape[3:], generator=torch.Generator('cuda').manual_seed(r), device='cuda')
        tf.Tx = (textures * draw).expand(tf.Tx.shape).clone()
        tf.sync()
    pixels = torch.arange(len(fits[0].fit._T), device='cuda', dtype=torch.int32)
    T = fits[0].fast.model(pixels)
    for tf in fits:
        tf.fit.T = T
        if textures:
            tf.Tx = torch.zeros_like(tf.Tx)
            tf.sync()
    strain._set(torch.zeros_like(true))
    strain.refresh_spread()
    return strain, true


def test_the_strain_of_a_pressed_in_core_has_the_closed_form_stress():
    strain, true = joint_fit()
    again, _ = strain.project(true, 1e-10, 2000)
    assert float((again - true).norm() / true.norm()) < 1e-6
    stress = torch.zeros_like(true[0])                                                        # each metal's own law, summed without the package's
    for x, w, E, nu in zip(true, strain.stiffness, MODULI, RATIOS):
        stress += w * x / (1 + nu)
        stress[:3] += w[0] * x[:3].sum(0) * nu / ((1 + nu) * (1 - 2 * nu))
    xx, yy, zz, xy, yz, zx = stress                                                           # axis 1 is x, axis 0 is y and axis 2 is z
    next_, last = lambda s, d: torch.roll(s, -1, d), lambda s, d: torch.roll(s, 1, d)
    for own, first, second, d, e, f in ((xx, xy, zx, 1, 0, 2), (yy, xy, yz, 0, 1, 2), (zz, zx, yz, 2, 1, 0)):
        force = next_(own, d) - own + first - last(first, e) + second - last(second, f)       # on the faces across the axis
        assert float(force.norm() / own.norm()) < 1e-6
    core = strain.stiffness[1][0] > 0.99 * strain.shares[1]
    inside = [float(true[1, k][core].mean()) for k in range(3)]                               # the core's pressure is even: all its normal strains agree
    assert max(inside) < 0 and abs(max(inside) / min(inside) - 1) < 0.15


def test_the_joint_steps_find_both_metals_strains(larger):
    """The sample is no round ball, because the rays hardly tell the strain of a round ball from another one."""
    strain, true = joint_fit(axes=UNEVEN, microstrain=0.5 * STRAIN)
    fill = torch.stack([w / share for w, share in zip(strain.stiffness, strain.shares)])       # a voxel that holds little of a metal carries little of its force
    size = lambda x: float((x ** 2 * fill).sum() ** 0.5)
    first, errors = strain.data_loss(), [1.0]
    for _ in range(4):
        strain.step(40)
        assert strain.last['decrease'] > 0
        errors.append(size(strain._state() - true) / size(true))
    assert strain.data_loss() < 0.02 * first
    assert all(b < a for a, b in zip(errors, errors[1:])) and errors[-1] < 0.4


def test_the_lattice_constants_follow_the_strain(larger):
    """Without a strain, the step of the lattice constants takes up the metals' mean strains. The strain's steps give them back."""
    strain, true = joint_fit(axes=UNEVEN, microstrain=0.5 * STRAIN)
    fits, places = strain.fits, [tf.fit.M.slices[0]['a'] for tf in strain.fits]
    right = [float(tf.fit.g[i]) for tf, i in zip(fits, places)]
    off = lambda: max(abs(float(tf.fit.g[i]) / a - 1) for tf, i, a in zip(fits, places, right))
    for tf in fits:
        tf.fit.global_step()
    first = off()
    assert first > 0.3 * STRAIN
    for _ in range(4):
        strain.step(40)
        assert strain.last['decrease'] > 0
    fill = torch.stack([w / share for w, share in zip(strain.stiffness, strain.shares)])
    size = lambda x: float((x ** 2 * fill).sum() ** 0.5)
    assert off() < 0.1 * first and size(strain._state() - true) / size(true) < 0.4


def test_the_texture_step_of_a_metal_sees_the_other_metal():
    strain, _ = joint_fit(texture=True)
    fits = strain.fits
    true = [0.2 * torch.randn(1, 1, 1, *tf.Tx.shape[3:], generator=torch.Generator('cuda').manual_seed(r), device='cuda').expand(tf.Tx.shape).clone() for r, tf in enumerate(fits)]
    powder = [tf.Tx for tf in fits]
    for tf, X in zip(fits, true):
        tf.Tx = X; tf.sync()
    T = fits[0].fast.model(torch.arange(len(fits[0].fit._T), device='cuda', dtype=torch.int32))
    for tf, X in zip(fits, powder):
        tf.fit.T = T; tf.Tx = X; tf.sync()
    for r, tf in enumerate(fits):                                                             # the gradient against differences of the loss along one direction
        gradient = tf._texture_system()[0]

        def loss(t):
            tf.Tx = powder[r] + t * true[r]; tf.sync()
            return strain.data_loss()
        slope = (loss(0.05) - loss(-0.05)) / 0.1
        tf.Tx = powder[r]; tf.sync()
        assert abs(float((gradient * true[r]).sum()) / slope - 1) < 0.02
    first = strain.data_loss()
    for _ in range(4):
        for tf in fits:
            assert tf.texture_step() < 0
    assert strain.data_loss() < 0.1 * first


def test_the_spectra_and_the_rays_share_what_differences_give():
    """The gradient with respect to both metals' global parameters agrees with differences of the loss."""
    strain, true = joint_fit()
    strain._set(0.8 * true)
    strain.refresh_spread()
    fits, free = strain.fits, [free_globals(tf.fit) for tf in strain.fits]
    s = fits[0].fast.metals_system(free)
    assert abs(s['loss'] / strain.data_loss() - 1) < 1e-6
    at = 0
    for tf, idx in zip(fits, free):
        for k in (0, 3, len(idx) - 2):
            g, h = tf.fit.g, 1e-3 / float(s['Hg'][at + k, at + k]) ** 0.5 * strain.data_loss() ** 0.5
            values = []
            for sign in (1, -1):
                new = g.clone()
                new[idx[k]] += sign * h
                tf.fit.g = new
                values.append(strain.data_loss())
            tf.fit.g = g
            noise = float(s['Hg'][at + k, at + k]) ** 0.5 * strain.data_loss() ** 0.5
            assert abs((values[0] - values[1]) / (2 * h) - float(s['gg'][at + k])) < 2e-2 * noise
        at += len(idx)
    z = torch.randn(len(s['G']), 6, device='cuda', dtype=torch.float64) * s['F'].diagonal(dim1=1, dim2=2).double().clamp_min(1e-3).rsqrt()
    cross = torch.einsum('pan,pa->n', s['Cg'].double(), z)                                     # no larger than what both sides' information allow
    assert float((cross ** 2 / s['Hg'].diagonal()).max()) < float(torch.einsum('pab,pa,pb->', s['F'].double(), z, z))


def test_the_pixels_curvature_in_factors_is_the_whole_one(monkeypatch):
    """With as many directions as a pixel has numbers, the factors give each ray's own curvature and what the rays share with the global parameters. With PIXEL_RANK
    directions, a step of the strain and one of the volume are nearly the same as with all of them."""
    strain, true = joint_fit(axes=UNEVEN, microstrain=0.5 * STRAIN)
    strain._set(0.6 * true)
    strain.refresh_spread()
    fits, free = strain.fits, [free_globals(tf.fit) for tf in strain.fits]
    fast, group = fits[0].fast, fits[0].fit.group
    s, low = fast.metals_system(free, True), fast.metals_system(free, True, typical=strain._typical(), rank=1000)
    L = low['L'][:].reshape(-1, 10, low['L'].shape[2])
    typical = strain._typical().float()
    F = (group * torch.bmm(L, L.transpose(1, 2)) - s['F']) * typical[:, :, None] * typical[:, None]
    assert float(F.abs().max() / (s['F'] * typical[:, :, None] * typical[:, None]).abs().max()) < 1e-3
    shared = (low['L'][:] @ low['R'][:]).view(s['Cg'].shape)
    of = s['Hg'].diagonal().sqrt().float()
    assert float(((shared - s['Cg']) * typical[:, :, None] / of).norm() / (s['Cg'] * typical[:, :, None] / of).norm()) < 1e-3
    assert float((low['G'] - s['G']).norm() / s['G'].norm()) < 1e-5 and low['left'] < 1e-9
    moves = []
    for rank in (PIXEL_RANK, 1000):
        monkeypatch.setattr(several_metals, 'PIXEL_RANK', rank)
        again, _ = joint_fit(axes=UNEVEN, microstrain=0.5 * STRAIN)
        again._set(0.6 * true)
        again.step(iters=30)
        moved = again._state() - 0.6 * true
        again._set(0.6 * true)
        again.refresh_spread()
        JointVolume(again).step()
        moves.append((moved, torch.stack([tf.V for tf in again.fits]) - torch.stack([tf.V for tf in fits])))
    for few, all_ in zip(*moves):
        assert float((few - all_).norm() / all_.norm()) < 0.02


def test_the_strains_gradient_and_curvature_hold_the_spread_along_the_rays():
    """The gradient with respect to the strains agrees with differences of the loss when the rays' spread and skew follow the strain. The derivatives of the spread
    agree with differences too, and have their adjoint."""
    strain, true = joint_fit()
    here = 0.7 * true + 0.2 * STRAIN * torch.randn(true.shape, generator=torch.Generator('cuda').manual_seed(0), device='cuda', dtype=torch.float64) * strain.held

    def put(x):
        strain._set(x)
        strain.refresh_spread()
        for tf in strain.fits:
            tf.fit._data_memo = None
        return strain.data_loss(), [torch.cat([tf.fit.eps_sd.double() ** 2, tf.fit.eps_k3.double()], 1) for tf in strain.fits]
    put(here)
    system, slopes = strain.fits[0].fast.metals_system(spread=True), [SpreadSlopes(part) for part in strain.parts]
    gradient, held = strain._to_strain(system['G'].double(), slopes), strain._to_strain(system['G'].double(), [None, None])
    for seed, step in ((1, 0.02), (2, 0.02)):
        way = STRAIN * torch.randn(true.shape, generator=torch.Generator('cuda').manual_seed(seed), device='cuda', dtype=torch.float64) * strain.held
        (up, above), (down, below) = put(here + step * way), put(here - step * way)
        by_differences = (up - down) / (2 * step)
        assert float((gradient * way).sum()) == pytest.approx(by_differences, rel=0.01)
        assert abs(float((held * way).sum()) / by_differences - 1) > 0.05                                  # the spread matters here
        for r, one in enumerate(slopes):
            change = one.fwd(way[r])
            for k in range(2):
                off = (change[:, k] - (above[r] - below[r])[:, k] / (2 * step)).abs()
                most = off <= off.quantile(1 - CORNERS)
                assert float(off[most].norm() / change[most, k].norm()) < 0.03
            y = torch.randn(change.shape, generator=torch.Generator('cuda').manual_seed(3), device='cuda', dtype=torch.float64) / change.abs().mean(0)
            assert float((one.back(y) * way[r]).sum()) == pytest.approx(float((y * change).sum()), rel=1e-3, abs=1e-3 * float((y * change).abs().sum()))


def test_the_joint_volume_step_finds_which_metal_a_voxel_holds():
    """Both metals' volume fractions start wrong by a smooth exchange that keeps the attenuation nearly the same, and ten joint steps undo most of it."""
    strain, true = joint_fit()
    strain._set(true)
    strain.refresh_spread()
    fits = strain.fits
    right = [tf.V.clone() for tf in fits]
    x = (torch.arange(N, device='cuda') - (N - 1) / 2) / N
    swap = 0.1 * torch.cos(2 * math.pi * x)[:, None, None, None] * right[0]
    fits[0].V, fits[1].V = right[0] - swap, right[1] + swap
    for tf in fits:
        tf.sync()
    volume = JointVolume(strain)
    strain.refresh_body()

    def off():
        """The errors of both metals' volume fractions, but for each metal's scale, which its spectrum makes up for."""
        scaled = [float((tf.V * V).sum() / tf.V.pow(2).sum()) * tf.V for tf, V in zip(fits, right)]
        return [float((x - V).norm() / V.norm()) for x, V in zip(scaled, right)]
    first, loss = off(), strain.data_loss()
    for _ in range(10):
        _, decrease = volume.step()
        assert decrease > 0
    last = off()
    assert strain.data_loss() < 0.02 * loss and last[0] < 0.75 * first[0] and last[1] < 0.45 * first[1]


def test_the_joint_pulse_step_lowers_the_loss():
    strain, true = joint_fit()
    strain._set(true)
    strain.refresh_spread()
    for tf in strain.fits:
        g = tf.fit.g.clone()
        g[tf.fit.M.res_sl[0] + 1] *= 1.3
        tf.fit.g = g
    first, pulse = strain.data_loss(), JointPulse(strain)
    assert pulse.step() > 0 and strain.data_loss() < 0.2 * first
    assert torch.equal(*[tf.fit.g[slice(*tf.fit.M.res_sl)] for tf in strain.fits])


def displaced(strain, size):
    """Returns a JointPlacement whose scans lie off their true places by about size (degrees, voxels, pixels), and the true mounts."""
    place = JointPlacement(strain)
    truth = place.state()
    m = size * (2 * torch.rand(place.n, generator=torch.Generator().manual_seed(0), dtype=torch.float64) - 1).cuda()
    place.install(place.after(truth, m))
    for tf in strain.fits:
        tf.sync()
    return place, np.array(truth[0])


def test_the_joint_placement_brings_the_scans_back():
    strain, true = joint_fit(axes=UNEVEN)
    strain._set(true)
    strain.refresh_spread()
    place, truth = displaced(strain, 0.15)
    first = strain.data_loss()
    for _ in range(9):
        assert place.step()['decrease'] >= 0
    assert strain.data_loss() < 1e-5 * first
    assert np.abs(np.array(place.state()[0]) - truth).max() < 0.01
    mounts = [np.array([list(turn) + list(shift) for (_, _, shift, turn), _ in tf.proj.parts]) for tf in strain.fits]
    assert np.array_equal(*mounts)                                                            # both metals have moved with the scans


CHIPS = np.array([[[0.2, -0.1], [-0.15, 0.05]], [[0.1, 0.2], [-0.15, -0.15]]])               # the chips' displacements in pixels. Their mean is zero


def test_the_joint_placement_brings_the_chips_back():
    strain, true = joint_fit(axes=UNEVEN, chips=CHIPS)
    strain._set(true)
    strain.refresh_spread()
    place = JointPlacement(strain, chips='shared')
    truth = place.state()
    place.install(place.after(truth, 0.15 * (2 * torch.rand(place.n, generator=torch.Generator().manual_seed(0), dtype=torch.float64) - 1).cuda()))
    for tf in strain.fits:
        tf.sync()
    first = strain.data_loss()
    for _ in range(9):
        assert place.step()['decrease'] >= 0
    assert strain.data_loss() < 1e-6 * first
    assert np.abs(np.array(place.state()[0]) - np.array(truth[0])).max() < 0.01
    for tf in strain.fits:
        assert np.abs(tf.proj._mp.chip_moves - CHIPS).max() < 1e-3


@pytest.mark.parametrize('scene, options, most', [(dict(rays=1), {}, 0.5), (dict(metals=3), {}, 0.5), (dict(texture=True, textures=0.1), {}, 0.7),
                                                  (dict(scans=[(MOUNTS[0], ANGLES)]), dict(places=False), 1.0), (dict(chips=CHIPS), dict(chips='shared'), 0.7)])
def test_the_whole_fit_with_one_more_feature_nears_the_true_strain(scene, options, most):
    """The features are one ray for each pixel, a third metal, a texture, a single scan and shifted chips of the detector. A single scan does not determine the
    whole strain. The chips start near their places, as after the first registration."""
    strain, true = joint_fit(axes=UNEVEN, **scene)
    if 'chips' in scene:
        for tf in strain.fits:
            tf.proj.set_chip_moves(np.broadcast_to(0.85 * CHIPS, (len(MOUNTS),) + CHIPS.shape).copy())
    fit = SeveralMetalsFit(strain.fits, MODULI[:len(strain.fits)], crystallites=None, microstrain=1e-6, **options)
    with pytest.warns(UserWarning, match='has not settled'):
        fit.run(5)
    fill = torch.stack([w / share for w, share in zip(fit.strain.stiffness, fit.strain.shares)])
    size = lambda x: float((x ** 2 * fill).sum() ** 0.5)
    assert fit.rows[-1]['data_loss'] < 0.2 * fit.rows[0]['data_loss']
    assert size(fit.strain._state() - true) / size(true) < most


def test_single_images_find_their_places():
    """Every image is a scan of its own, with an orientation and a place of its own. A shift along the beam cannot be seen. An ellipsoid can look the same
    from two directions, so an image or two may turn to the wrong one."""
    turns = 40 * (2 * np.random.default_rng(3).random((12, 3)) - 1)
    strain, true = joint_fit(axes=UNEVEN, scans=[(((0, 1, 2), (1, 1, 1), (0.0, 0.0, 0.0), tuple(turn)), np.zeros(1)) for turn in turns])
    strain._set(true)
    strain.refresh_spread()
    place, truth = displaced(strain, 0.05)
    assert place.n == 1 + 5 * (len(turns) - 1)
    first = strain.data_loss()
    for _ in range(9):
        assert place.step()['decrease'] >= 0
    assert strain.data_loss() < 1e-5 * first
    assert (np.abs(np.array(place.state()[0]) - truth).max(1) < 0.01).sum() >= len(turns) - 2


def test_the_scans_follow_the_joint_volume_step(larger):
    """The fractions and the scans' places start slightly wrong. The step's model, which holds both, says how much the objective falls. Further steps bring the
    scans back."""
    strain, true = joint_fit(axes=UNEVEN)
    strain._set(true)
    strain.refresh_spread()
    fits = strain.fits
    x = (torch.arange(N, device='cuda') - (N - 1) / 2) / N
    for tf in fits:
        tf.V = tf.V * (1 - 0.02 * (1 + torch.cos(2 * math.pi * x)))[:, None, None, None]
    place, truth = displaced(strain, 0.03)
    away = lambda: np.abs(np.array(place.state()[0]) - truth).max()
    volume = JointVolume(strain, placement=place)
    strain.refresh_body()
    first, start = strain.data_loss(), away()
    place.refresh()
    assert volume.step()[1] > 0
    length, fell, said = volume.last['trials'][0]
    assert length == 1 and fell == pytest.approx(said, rel=0.1)
    for _ in range(9):
        place.refresh()
        volume.step()
    assert strain.data_loss() < 1e-3 * first and away() < 0.3 * start


def test_the_whole_fit_settles_at_the_true_strain(larger):
    """The fit starts without a strain and with the scans slightly wrong. It ends by itself."""
    strain, true = joint_fit(axes=UNEVEN)
    fits = strain.fits
    displaced(strain, 0.03)
    fit = SeveralMetalsFit(fits, MODULI[:2], crystallites=1e5, microstrain=1e-6)
    assert fit.run()
    part = fit.strain
    fill = torch.stack([w / share for w, share in zip(part.stiffness, part.shares)])
    size = lambda x: float((x ** 2 * fill).sum() ** 0.5)
    assert fit.outline.widths is not None and fit.rows[-1]['left'] < 0.05 * part.parts[0].tf.E.abs().max()
    assert size(part._state() - true) / size(true) < 0.15


def test_a_metal_with_few_full_voxels_does_not_make_the_loss_rise():
    """Most voxels of the core lie at its surface, so the median of its fractions moves with every step."""
    strain, true = joint_fit(axes=UNEVEN)
    fit = SeveralMetalsFit(strain.fits, MODULI[:2], places=False, crystallites=None, microstrain=1e-6)
    with pytest.warns(UserWarning, match='has not settled'):
        fit.run(12)
    loss = [row['data_loss'] for row in fit.rows]
    assert all(b < 1.05 * a for a, b in zip(loss[1:], loss[2:])) and loss[-1] < 0.1 * loss[1]
    assert fit.rows[-1]['crystallites'] == [None, None]
    fill = torch.stack([w / share for w, share in zip(fit.strain.stiffness, fit.strain.shares)])
    size = lambda x: float((x ** 2 * fill).sum() ** 0.5)
    assert size(fit.strain._state() - true) / size(true) < 0.2


def test_the_rays_stay_joined_when_the_volume_step_is_made():
    strain, true = joint_fit(axes=UNEVEN)
    volume = JointVolume(strain)
    volume._use_all([step.projector(tf.V) for step, tf in zip(volume.steps, strain.fits)])
    joined = [tf.rays(tf.V, tf.E)[0].clone() for tf in strain.fits]
    JointVolume(strain)
    for tf, a in zip(strain.fits, joined):
        assert torch.allclose(tf.rays(tf.V, tf.E)[0], a, atol=1e-4)


def test_a_fit_without_the_strains_spread_is_refused():
    strain, _ = joint_fit()
    strain.fits[1].edge_spread = False
    with pytest.raises(ValueError, match='edge_spread'):
        SeveralMetalsFit(strain.fits, MODULI[:2])


def test_a_held_pulse_stays():
    """The clock's zero is no part of the pulse, and it moves all the same."""
    strain, true = joint_fit(axes=UNEVEN, microstrain=0.5 * STRAIN)
    strain._set(0.9 * true)
    fits = strain.fits
    pulses = lambda: torch.stack([tf.fit.g[tf.fit.M.res_sl[0]:][:len(PULSE)] for tf in fits])
    before = pulses()
    for hold in (True, False):
        pulse = JointPulse(strain, hold_pulse=hold)
        for tf in fits:
            g = tf.fit.g.clone()
            g[tf.fit.M.slices[0]['h'][0]] *= 1.01
            tf.fit.g = g
        assert pulse.step() > 0
        assert torch.allclose(pulses(), before, rtol=1e-12, atol=0) == hold
    assert JointPulse(strain, hold_pulse=True).search() == 0


def test_search_brings_the_metals_dead_tail_back():
    strain, true = joint_fit(axes=UNEVEN, microstrain=0.5 * STRAIN)
    strain._set(true)
    strain.refresh_spread()
    fits = strain.fits
    bright = fits[0].fast.model(torch.arange(len(fits[0].fit._T), device='cuda', dtype=torch.int32))
    for tf in fits:
        tf.fit.T = bright
        tf.sync()
        g = tf.fit.g.clone()
        g[tf.fit.M.res_sl[0]:][:6] = torch.tensor([0.0, 0.0010, 0.0, 0.0004, 9.0, 0.0], dtype=g.dtype)
        tf.fit.g = g
    pulse = JointPulse(strain)
    for _ in range(4):
        pulse.step()
    assert pulse.tail_died()
    start = pulse._objective()
    assert pulse.search() == pytest.approx(start - pulse._objective(), rel=1e-6) and pulse._objective() < 0.25 * start
    assert not pulse.tail_died()
    assert torch.equal(*(tf.fit.g[tf.fit.M.res_sl[0]:][:len(PULSE)] for tf in fits))


def test_a_thin_part_of_a_metal_inside_the_other_holds_strain():
    """The second metal is a foil of two voxels inside the first one and a block apart from the foil."""
    strain, _ = joint_fit()
    first, second = (torch.zeros(N, N, N, dtype=torch.bool, device='cuda') for _ in range(2))
    first[2:-2, 2:-2, 2:-2] = True
    second[3:-3, 9:11, 3:-3] = True
    foil = second.clone()
    second[5:9, 3:7, 5:9] = True
    for tf, on in zip(strain.fits, (first & ~second, second)):
        tf.V = on.float()[..., None]
    strain._make_body()
    whole = torch.zeros(N, N, N, dtype=torch.bool, device='cuda')
    whole[strain.parts[1].box] = strain.parts[1].held[0]
    assert bool(whole[foil].all())


def test_split_gives_each_metal_its_part_of_the_penalties():
    """The fit of both metals holds each spectrum's scale, and its spectra have been scaled since the penalties were set."""
    V, lam = cored_ball(0.36 * N, 0.2 * N, UNEVEN), np.linspace(1.9, 4.5, 80)
    M = Hybrid2(lam, np.full_like(lam, 1e6), [(l, (a * 0.99, a * 1.01)) for l, a in METALS], n_contam=0, device='cuda')
    g = torch.zeros(M.n_global, dtype=torch.float64, device='cuda')
    for r, (_, a) in enumerate(METALS):
        sl = M.slices[r]
        M.set_dec(r, np.ones(len(M.mats[r]['ns'])), np.zeros(len(M.mats[r]['ns'])))
        g[sl['a']] = a; g[sl['h'][0]:sl['h'][1]] = 0.2; g[sl['c'][0]] = 0.1; g[sl['s'][0]:sl['s'][1]] = 0.01
    g[M.res_sl[0]:M.res_sl[0] + 6] = torch.tensor(PULSE, dtype=torch.float64)
    base = DetectorSubRays(N, [(m, ANGLES) for m in MOUNTS], 14, [0.0] * 3, False, 2, sub_rays=False)
    P = sum(base.counts)
    fit = FitB(M, torch.ones(P, M.K, device='cuda'), g, torch.ones(P, 2, device='cuda'), torch.zeros(0, M.K, device='cuda'), eps=torch.zeros(P, 4, device='cuda'), chunk=4096)
    both = TomoFit(fit, base, V, torch.zeros(N, N, N, 2, 6, device='cuda'), weights=torch.as_tensor(base.strain_weights(), device='cuda'), elastic=list(zip(MODULI, RATIOS)), voxel_scale=0.5)
    at = M.Kf // 2
    fit.scale_anchor = at, 1.01 * M.spectra(fit.g)[:, at], 1e6
    for r, factor in enumerate((0.5, 2.0)):
        fit.rescale_material(r, factor)
    pixels = torch.arange(len(fit._T), device='cuda')
    fit.set_detector_gain(pixels // N ** 2, pixels % N ** 2, len(fit._T) // N ** 2, N ** 2)
    parts = split(both)
    assert float(fit.penalties()) == pytest.approx(sum(float(tf.fit.penalties()) for tf in parts), rel=1e-6)
    assert all(tf.fit.detector_gain is fit.detector_gain for tf in parts)
    assert all(tf.voxel_scale == both.voxel_scale for tf in parts)


def test_a_fit_that_has_not_settled_says_so():
    strain, _ = joint_fit()
    with pytest.warns(UserWarning, match='has not settled'):
        assert not SeveralMetalsFit(strain.fits, MODULI[:2], places=False).run(3)


def test_the_volume_step_finds_the_distance_from_both_metals_light(larger):
    """The metals have a microstrain, because without one the light has a peak at a Bragg edge that is narrower than the wavelengths it is computed at."""
    strain, true = joint_fit(microstrain=0.5 * STRAIN)
    strain._set(true)
    strain.refresh_spread()
    fits = strain.fits
    options = dict(voxel=0.2, flight=2500.0, absorption=[0.02, 0.05])
    ScatterTerm(strain, [5.0], **options).refresh(1)
    pixels = torch.arange(len(fits[0].fit._T), device='cuda', dtype=torch.int32)
    bright = fits[0].fast.model(pixels)
    assert fits[0].fast.added is fits[1].fast.added and torch.allclose(bright, fits[1].fast.model(pixels), rtol=1e-4)
    for tf in fits:
        tf.fit.T = bright
        tf.sync()
    light, volume = ScatterTerm(strain, [4.0], **options), JointVolume(strain)
    strain.refresh_body()
    for it in range(1, 7):
        light.refresh(it)
        assert volume.step()[1] >= 0
    assert light.added.distances()[0] == pytest.approx(5.0, rel=0.02)


def test_the_search_finds_a_lost_tail():
    strain, true = joint_fit()
    strain._set(true)
    strain.refresh_spread()
    best, pulse = strain.data_loss(), JointPulse(strain)
    for tf in strain.fits:
        g = tf.fit.g.clone()
        g[tf.fit.M.res_sl[0] + 5] = 0.0
        tf.fit.g = g
        tf.fit._data_memo = None
    lost = strain.data_loss()
    assert pulse.tail_died() and pulse.search() > 0
    assert strain.data_loss() - best < 0.05 * (lost - best) and not pulse.tail_died()


def test_each_metals_prior_finds_edges():
    """The step of two metals does what its model promises when the metals' priors find edges, and each metal has its own level."""
    strain, true = joint_fit()
    for part in strain.parts:
        part.edges = EdgePrior()
    strain._set(0.8 * true)
    strain.refresh_spread()
    strain.step(iters=30)
    assert strain.last['decrease'] == pytest.approx(strain.last['promised'], rel=0.2)
    levels = [part.edges.level for part in strain.parts]
    assert all(level > 0 for level in levels) and levels[0] != levels[1]


def with_gain(strain):
    """Starts a detector gain that the strain's fits share."""
    fits, views = strain.fits, sum(len(ANGLES) for _ in MOUNTS)
    rows = torch.arange(views * N * N, device='cuda')
    fits[0].fit.set_detector_gain(rows // (N * N), rows % (N * N), views, N * N, series=torch.arange(len(MOUNTS), device='cuda').repeat_interleave(len(ANGLES)))
    link(fits)


def test_the_gain_follows_the_joint_volume_step():
    """A start with a little metal in the air gives the detector a wrong gain, and the gain then asks for that metal. The steps clear the air only when the gain follows them."""
    strain, true = joint_fit()
    strain._set(true)
    with_gain(strain)
    tf, air = strain.fits[0], sum(tf.V for tf in strain.fits) <= 0
    tf.V = torch.where(air, 0.03 * tf.V.max() * torch.rand(tf.V.shape, generator=torch.Generator().manual_seed(4)).to(tf.V), tf.V)
    tf.sync()
    volume = JointVolume(strain)
    for _ in range(3):
        gain_step(strain.fits)
    start, loss = float(tf.V[air].sum()), strain.data_loss()
    for _ in range(3):
        volume.step()
        gain_step(strain.fits)
    assert float(tf.V[air].sum()) < 0.2 * start
    assert strain.data_loss() < 0.1 * loss


def test_the_gains_share_of_the_system_is_what_differences_give():
    """The change of the gain's gradient with a pixel's path agrees with what SpectraFollowers.cross says."""
    strain, true = joint_fit()
    strain._set(true)
    with_gain(strain)
    gain_step(strain.fits)
    fits = strain.fits
    block = several_metals.SpectraFollowers(fits, torch.tensor([1.0, STRAIN, STRAIN] * 2, device='cuda').expand(fits[0].fit.P, -1))
    z = torch.zeros(fits[0].fit.P, 6, device='cuda', dtype=torch.float64)
    z[:, 0] = 1e-2 * (fits[0].fit.W[:, 0] > 1)
    said, n = block.cross(z), block.n
    sums = lambda: fits[0].fast.metals_system([free_globals(tf.fit) for tf in fits], typical=torch.ones(1, 6, device='cuda').expand(fits[0].fit.P, -1), rank=1)['by_log_gain']
    before, W = sums(), fits[0].fit.W
    fits[0].fit.W = (W + z[:, :1]).to(W.dtype)
    after = sums()
    fits[0].fit.W = W
    found = block._gain_sums(after - before)
    c = block.sizes[1]
    assert float((said[n:n + c] - found[:c]).norm() / found[:c].norm()) < 0.05
    u = torch.randn(len(said), device='cuda', dtype=torch.float64, generator=torch.Generator('cuda').manual_seed(0)) * block.gradient.abs().clamp_min(1e-6)
    assert float(said @ u) == pytest.approx(float((block.cross_t(u).double() * z).sum()), rel=1e-3)


def test_the_metals_share_one_detector_gain():
    """The sensitivity of every pixel drifts by a pattern of its own, times a level that each view has. The levels' mean is zero in each series."""
    strain, true = joint_fit()
    strain._set(true)
    strain.refresh_spread()
    fits, views = strain.fits, sum(len(ANGLES) for _ in MOUNTS)
    draw = torch.Generator().manual_seed(2)
    pattern, level = 0.03 * torch.randn(N * N, generator=draw, dtype=torch.float64).cuda(), torch.randn(len(MOUNTS), len(ANGLES), generator=draw, dtype=torch.float64).cuda()
    level = (level - level.mean(1, keepdim=True)).view(-1)
    view, pixel = (torch.arange(views * N * N, device='cuda') // (N * N)), (torch.arange(views * N * N, device='cuda') % (N * N))
    T = fits[0].fit._T * torch.exp(level[view] * pattern[pixel])[:, None].float()
    for tf in fits:
        tf.fit.T = T
    fits[0].fit.set_detector_gain(view, pixel, views, N * N, series=torch.arange(len(MOUNTS), device='cuda').repeat_interleave(len(ANGLES)))
    link(fits)
    before = strain.data_loss()
    gain_step(fits)
    assert strain.data_loss() < 0.05 * before
    assert abs(float(fits[1].fast.data_loss()) / strain.data_loss() - 1) < 1e-2
