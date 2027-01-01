"""Strain fits of samples that hold several metals, one next to the other and held together.

Each metal has a fit of its own (TomoFit) with its own volume fractions, strain and spectrum. The fits share the data, the scans' places and the
instrument's pulse. Two things link them. A ray passes all metals, so its transmission is the product of what they transmit. The forces that the
metals put on each other must balance.

    fits = split(tf)                         # tf is a TomoFit of all metals
    link(fits)                               # gives them the compiled passes and links their rays
    strain = JointStrain(fits, smooth_sd=3e-4, moduli=[211e9, 193e9])
    volume, pulse = JointVolume(strain), JointPulse(strain)
    strain.start()
    for it in range(iterations):
        volume.step()
        strain.refresh_body()
        strain.step(20)
        pulse.step()

It needs a CUDA GPU, and the fits' projectors must be FastTraced (nvrtc_trace)."""
import math
import warnings

import torch

from . import compiled_fit
from .balanced_strain import (INNER_ITERS, INNER_TOL, LINE_SHRINK, LINE_TRIES, LOCATION_FILL, MOST_CHANGE, PROBE, PROJECT_ITERS, PROJECT_TOL, ROUNDS, SOLVE, SOLVED,
                              BalancedStrain, dot, drop_specks, parabola_minimum)
from .followers import GlobalFollowers
from .geometry import directions_from_weights
from .model import LEGENDRE_DEGREE, TEXTURE_COEFFS, FitB, Hybrid2, _warn_once
from .nvrtc_balance import FastBalance
from .nvrtc_spectra import band_slopes
from .nvrtc_trace import join_groups
from .offset_grid import VolumeSlopes
from .placement import Placement, PlacementFollowers
from .pulse import (DAMPING, LEAST_DAMPING, MORE_DAMPING, NEW_SIZE, NEW_STEPS, NEW_TAILS, PULSE, SETTLED, SPREAD_UNIT, TRIES, UNIT,
                    PulseStep, bounded_step)
from .spread_slopes import SpreadSlopes
from .tomo import TomoFit
from .volume import DIAGONAL_FLOOR, ENOUGH, GOOD, LEAST_MOVE, ROUNDING, TURN_GROW, TURN_SHRINK, VolumeStep, choose_levels

SUMS = 3                   # a ray's sums for each metal: its path, its strain sum and its trace sum
PIXEL_RANK = 8             # SpectraFollowers: the directions that the curvature of a detector pixel keeps
MOST_LEFT = 1e-5           # ... and the share of the curvature left out above which it warns
WITH_SPREAD = 5            # the same with the variance of the strain along the ray and its third central moment
TEXTURE_MODEL = 'cubic468'    # the texture's degrees that the compiled passes take
MOST_ALIKE = 0.99          # the preconditioner takes the metals' curvatures in a voxel as no more alike than this
RIDGE = 1e-6               # the ridge of the spectra's curvature, as a share of its diagonal. It exceeds the rounding of sums in single precision


def split(tf, smooth_degree=LEGENDRE_DEGREE, rebin=None, texture=None, **options):
    """Returns one TomoFit for each metal of tf, a TomoFit of several metals. Each keeps its metal's volume fractions and spectrum, and all keep the same data,
    projector and pulse. The strain starts at zero. smooth_degree and rebin are those that tf's model was made with. texture holds the options of
    TomoFit.set_texture_voxels. Every metal then has a texture in every voxel, which starts as a random powder, and TomoFit.texture_step moves it. None leaves the
    texture out. options go to each TomoFit. The voxel_scale is tf's unless options holds another one."""
    fit, M = tf.fit, tf.fit.M
    options = dict(dict(voxel_scale=tf.voxel_scale), **options)
    out = []
    for r in range(M.R):
        m, of = M.mats[r], M.slices[r]
        one = Hybrid2(M.lam.cpu().numpy(), M.d.cpu().numpy(), [(m['lattice'], m['a_range'])], smooth_degree=smooth_degree, n_contam=0, device=fit.device, dtype=M.dt, rebin=rebin,
                      **({} if texture is None else dict(shape_model=TEXTURE_MODEL, texture_basis=TEXTURE_COEFFS[TEXTURE_MODEL])))
        g = torch.zeros(one.n_global, dtype=torch.float64, device=fit.device)
        into = one.slices[0]
        for name, place in of.items():
            if name == 'x':                                    # the texture of tf's model does not go to the parts
                continue
            a, b = (place, into[name]) if isinstance(place, int) else (slice(*place), slice(*into[name]))
            g[b], one.lb[b], one.ub[b] = fit.g[a], M.lb[a], M.ub[a]
        a, b = slice(*M.res_sl), slice(*one.res_sl)
        g[b], one.lb[b], one.ub[b] = fit.g[a], M.lb[a], M.ub[a]
        if 'alpha' in m:
            one.set_dec(0, m['alpha'].cpu().numpy(), m['beta'].cpu().numpy())
        shape = getattr(M, 'nb_shape', None)
        if shape is not None and shape[r] is not None:
            one.nb_shape = [shape[r]]
        own = FitB(one, fit._T, g, fit.W[:, r:r + 1].clone(), torch.zeros(0, one.K, device=fit.device, dtype=M.dt), eps=torch.zeros_like(fit.W[:, r:r + 1]), chunk=fit.chunk, inflation=fit.inflation)
        own.ray_weight, own.ray_dose, own.group = fit.ray_weight, fit.ray_dose, fit.group
        weights = tf.w_ray[::tf.proj.rays_per_view]
        if texture is not None:
            one.view_dirs = directions_from_weights(weights.cpu().numpy())
            own.ray_view = torch.arange(len(weights), device=fit.device).repeat_interleave(tf.proj.rays_per_view)
        anchor = getattr(fit, 'scale_anchor', None)
        if anchor is not None:
            weight = anchor[2]                                 # one number, or one for each metal
            own.scale_anchor = anchor[0], anchor[1][r:r + 1].clone(), weight[r:r + 1].clone() if torch.is_tensor(weight) and weight.dim() else weight
        scale = getattr(fit, 'spline_scale', None)
        if scale is not None:
            own.spline_scale = scale[r:r + 1].clone()
        own.detector_gain = getattr(fit, 'detector_gain', None)
        prior = getattr(fit, 'height_prior', None)
        if prior is not None and r in prior['targets']:
            own.height_prior = dict(targets={0: prior['targets'][r]}, sd=prior['sd'])
        part = TomoFit(own, tf.proj, tf.V[..., r:r + 1].clone(), torch.zeros(*tf.V.shape[:3], 1, 6, device=tf.V.device, dtype=tf.V.dtype), weights=weights,
                       elastic=[tf.elastic[r]], **options)
        if texture is not None:
            part.set_texture_voxels(**texture)
        out.append(part)
    return out


def link(fits):
    """Gives each of the fits the compiled passes, and tells the passes of each which other metals its rays go through. The steps of one metal then hold the pulse,
    because all metals share it. JointPulse moves it. A detector gain (FitB.set_detector_gain) of the first fit counts for all of them, and gain_step moves it."""
    for tf in fits:
        if compiled_fit.install(tf) is None:
            raise ValueError('several metals need fits that the compiled passes cover. The warning above says what they do not cover')
    for tf in fits:
        tf.fast.others = [other.fast for other in fits if other is not tf]
        tf.fit.detector_gain = fits[0].fit.detector_gain
        M, pulse = tf.fit.M, slice(*tf.fit.M.res_sl)
        M.lb[pulse] = M.ub[pulse] = tf.fit.g[pulse]
    _join_rays(fits, [tf.proj for tf in fits])
    for tf in fits:
        tf.sync()


def gain_step(fits):
    """Fits the detector gain that the linked fits share, with everything else held (TomoFit.detector_gain_step)."""
    fits[0].detector_gain_step()
    for tf in fits:
        tf.fit.detector_gain = fits[0].fit.detector_gain
        tf.fit._data_memo = None


def _join_rays(fits, projectors):
    """Makes the new projectors of the fits' metals join the same point rays to a ray (nvrtc_trace.join_groups)."""
    join_groups(projectors, [float(tf.fit.M.spectra(tf.fit.g)[0].mean()) for tf in fits])


def _shear(nu):
    """Returns the shear modulus of a metal with Poisson's ratio nu and a Young's modulus of one."""
    return 1 / (2 * (1 + nu))


def _volume(nu):
    """Returns the first Lame constant of a metal with Poisson's ratio nu and a Young's modulus of one."""
    return nu / ((1 + nu) * (1 - 2 * nu))


class JointStrain:
    """The strain step in equilibrium for several metals. fits holds their linked TomoFits, and moduli their Young's moduli.

    Every metal has its own strain, so the strain may jump where two metals meet. A voxel that both share carries the forces of both. smooth_sd and options are
    those of BalancedStrain, and an option may be a list with one entry for each metal. parts holds each metal's BalancedStrain."""

    def __init__(self, fits, smooth_sd, moduli, **options):
        self.fits, R = fits, len(fits)
        self.shares = [float(E) / max(moduli) for E in moduli]
        self.ratios = [float(tf.elastic[0][1]) for tf in fits]
        self.nu = sum(self.ratios) / R                                         # the balance's fills are in units of a metal with this ratio
        pick = lambda r: {k: v[r] if isinstance(v, (list, tuple)) else v for k, v in options.items()}
        self.parts = [BalancedStrain(tf, smooth_sd, **pick(r)) for r, tf in enumerate(fits)]
        for part in self.parts:
            part._put_in_balance = lambda: 0.0                                 # one metal alone is not in balance
        self.last, self.last_amplitude = {}, {}
        self._make_body()

    # ---- the body
    def _make_body(self):
        """Makes the force balance of the whole sample from the metals' fills."""
        fills = [part.fills() for part in self.parts]
        whole = drop_specks(sum(fills).clamp(max=1)) > 0                       # a thin part of one metal next to another metal is no speck
        fills = []
        for part in self.parts:
            part.whole_body = whole
            part._make_body()
            w = part.weight / torch.tensor([1.0, 1, 1, 2, 2, 2], dtype=part.weight.dtype, device=part.weight.device)[:, None, None, None]
            fills.append(torch.where(part.held, w, torch.zeros_like(w)))
        self.stiffness = [s * w for s, w in zip(self.shares, fills)]           # (6, n, n, n) for each metal: the fill times the modulus
        self.shear, self.volume = ([of(nu) / of(self.nu) for nu in self.ratios] for of in (_shear, _volume))       # the factors for its two elastic constants
        self.held = torch.stack([part.held for part in self.parts])
        self.count = max(int(self.held.sum()), 1)
        self.total = sum(w.double() * c for w, c in zip(self.stiffness, self.shear))
        self.on = self.total > LOCATION_FILL * min(self.shares)
        self.bulk = sum(w[0].double() * c for w, c in zip(self.stiffness, self.volume)) * self.on[0]
        self.balance = FastBalance(torch.cat([(self.total * self.on)[[0, 3, 4, 5]], self.bulk[None]]), self.nu)

    def refresh_body(self):
        """Takes the bodies from the present volume fractions and moves the strains to the nearest ones in balance. Returns the move (RMS)."""
        self._make_body()
        return self._put_in_balance()

    def start(self):
        """Moves the strains to the voxel edges and into balance, and makes the fits use the metals' ray models. Returns the move (RMS)."""
        for part in self.parts:
            part.start()
        return self._put_in_balance()

    def project(self, y, tol, iters):
        """Returns the strains in balance nearest to y (metals, 6, n, n, n), in the sense of the strain energy, and what the solve took. All metals take the strain of one
        displacement."""
        mean = self.common(y)
        put, said = self.balance.project(mean, tol, iters)
        return (y - (mean - put).to(y.dtype)[None]) * self.held, said

    def common(self, y):
        """Returns the one strain (6, n, n, n) that puts the same stress on the whole sample's stiffness as the metals' strains y put on theirs."""
        mu, lam, stress = _shear(self.nu), _volume(self.nu), torch.zeros(y.shape[1:], dtype=torch.float64, device=y.device)
        for w, shear, volume, x in zip(self.stiffness, self.shear, self.volume, y):
            stress += 2 * mu * shear * (w.double() * x)
            stress[:3] += lam * volume * (w[0].double() * x[:3].sum(0))
        least = torch.finfo(torch.float64).tiny
        trace = stress[:3].sum(0) / (2 * mu * self.total[0] + 3 * lam * self.bulk).clamp_min(least)
        stress[:3] -= lam * self.bulk * trace
        return stress.div_((2 * mu * self.total).clamp_min(least)).mul_(self.on)

    def _put_in_balance(self):
        y = self._state() * self.held
        x, _ = self.project(y, PROJECT_TOL, PROJECT_ITERS)
        self._set(x)
        return math.sqrt(float((x - y).pow(2).sum()) / self.count)

    # ---- the strains of all metals (metals, 6, n, n, n)
    def _state(self):
        return torch.stack([part._parts(part.tf.E) for part in self.parts])

    def _set(self, x):
        for part, one in zip(self.parts, x):
            part._set(one)

    def refresh_spread(self):
        """Makes every metal's spread of strain along the rays again."""
        for part in self.parts:
            part.tf.refresh_spread()

    # ---- the metric: each metal's strain energy
    def _each(self, name, x, *args):
        return torch.stack([getattr(part, name)(one, *args) for part, one in zip(self.parts, x)])

    def _unweigh(self, r):
        return torch.stack([part._unweigh(one) / s for part, one, s in zip(self.parts, r, self.shares)])

    def _power(self, x, p):
        return torch.stack([s ** p * part._power(one, p) for part, one, s in zip(self.parts, x, self.shares)])

    # ---- the data
    def _to_strain(self, y, slopes):
        """The gradient with respect to the strains from that with respect to the rays' numbers (rays, 5 metals). slopes holds each metal's SpreadSlopes, or None for
        a metal without a spread."""
        out, dt = [], self.fits[0].V.dtype
        for part, of, one in zip(self.parts, y.split(WITH_SPREAD, 1), slopes):
            out.append((part._to_strain(of[:, :SUMS].to(dt)) + (0 if one is None else one.back(of[:, SUMS:]))).to(SOLVE))
        return torch.stack(out)

    def _to_rays(self, d, slopes):
        """Returns the change of the rays' numbers (rays, 5 metals) for the change d of the strains."""
        z = []
        for part, one, by in zip(self.parts, d, slopes):
            _, U, trace = part._offset().fwd(part.tf.V, part._whole(one))
            z += [torch.zeros_like(U), U, trace, torch.zeros_like(U).expand(-1, WITH_SPREAD - SUMS) if by is None else by.fwd(one)]
        return torch.cat([x.to(SOLVE) for x in z], 1)

    def _typical(self):
        """Returns the size of the change of every number of the rays (rays, 5 metals) for a change of the strain by one everywhere. The paths do not change."""
        out = []
        for part in self.parts:
            path, fit = part._offset().fwd(part.tf.V, part.tf.E)[0].double(), part.tf.fit
            sd = torch.zeros_like(path) if fit.eps_sd is None else fit.eps_sd.double().reshape(path.shape)
            out += [torch.zeros_like(path), path, path, 2 * sd, 3 * sd ** 2]
        return torch.cat(out, 1)

    def _curvature(self, d, block, slopes):
        """The data's curvature times d with the followers of block at their best, plus the prior's."""
        z = self._to_rays(d, slopes)
        return self._to_strain(block.curvature(z), slopes) + self._each('_prior_curvature', d)

    def _ray_system(self):
        """The curvature (rays, 3 metals, 3 metals) and the gradient (rays, 3 metals) of the data loss for the rays' sums of every metal."""
        self.refresh_spread()
        for tf in self.fits:
            tf._sync_if_needed()
        s = self.fits[0].fast.metals_system()
        return s['F'], s['G']

    def data_loss(self):
        """Returns the data loss, which all fits have in common."""
        return float(self.fits[0].data_loss())

    def prior(self, x):
        return sum(part.prior(one) for part, one in zip(self.parts, x))

    # ---- the step
    def _solve(self, curvature, g, iters):
        """BalancedStrain._solve for all metals at once. curvature(d) applies the curvature of the data and the prior."""
        info = dict(projections=0)

        def balanced(r):
            z, said = self.project(self._unweigh(r), INNER_TOL, INNER_ITERS)
            info['projections'] += said['iters']
            return z
        r = -g * self.held
        z = balanced(r)
        data = dot(z, curvature(z) - self._each('_prior_curvature', z))
        first = self.parts[0]
        ratio = first._cell / first._scale ** 2 * dot(z, z) / data if data > 0 else 0.0
        damp = (1 + ratio * first._prior_symbol()).to(SOLVE)

        def precondition(r):
            u = torch.fft.rfftn(self._power(balanced(r), 0.5), dim=(2, 3, 4))
            u = self._power(torch.fft.irfftn(u / damp, s=r.shape[2:], dim=(2, 3, 4)), -0.5)
            return self.project(u, INNER_TOL, INNER_ITERS)[0]
        z = precondition(r)
        p, d, rz = z.clone(), torch.zeros_like(g), dot(r, z)
        start, it = rz, 0
        while it < iters and rz > SOLVED * start:
            q = curvature(p)
            pq = dot(p, q)
            if not pq > 0:
                break
            d, r = d + rz / pq * p, r - rz / pq * q * self.held
            new = precondition(r)
            beta = max(dot(r, new - z) / rz, 0.0)
            z, rz, p, it = new, dot(r, new), new + beta * p, it + 1
        info.update(iters=it, left=math.sqrt(max(rz, 0.0) / start) if start > 0 else 0.0)
        return self.project(d.double(), PROJECT_TOL, PROJECT_ITERS)[0], info

    def step(self, iters=100):
        """Moves the strains of all metals once. The metals' global parameters follow, because a metal's lattice constant and its mean strain move its Bragg edges
        alike, and steps of one after the other part them very slowly. The spread and the skew of the strain along the rays follow as well. iters is the most
        conjugate-gradient iterations of the solve. Returns the move (RMS) and the decrease of the data loss plus the priors and penalties. The attribute last
        holds more about the step."""
        E = self._state()
        self.refresh_spread()
        for tf in self.fits:
            tf._sync_if_needed()
        block = SpectraFollowers(self.fits, self._typical(), spread=True)
        G, data = block.system
        G = G - block.cross_t(block.solve(block.gradient))
        own = 0.5 * float(block.gradient @ block.solve(block.gradient))
        slopes = [SpreadSlopes(part) if getattr(part.tf, 'edge_spread', False) else None for part in self.parts]
        curvature = lambda x: self._curvature(x, block, slopes)
        g = (self._to_strain(G, slopes) + self._each('_prior_gradient', E)).to(SOLVE)
        d, info = self._solve(curvature, g, iters)
        slope, curve = dot(g, d), dot(d, curvature(d))
        before, start = float(data) + self.prior(E) + block.penalty(), block.state()
        whole, share, crossed = -slope / curve if curve > 0 else 1.0, 1.0, block.cross(self._to_rays(d, slopes))

        def put(share, state):
            """Puts the share of the step into the fits, with the rays' spread made again, and returns the data loss."""
            block.install(state)
            self._set(E + share * whole * d)
            self.refresh_spread()
            for tf in self.fits:
                tf.fit._data_memo = None
            return self.data_loss()
        for _ in range(LINE_TRIES):
            length = share * whole
            block.install(start)
            after = put(share, block.state(-block.solve(share * block.gradient + length * crossed))) + self.prior(E + length * d) + block.penalty()
            if after < before:
                break
            share *= LINE_SHRINK
        else:
            length, share, after = 0.0, 0.0, before
            put(0.0, start)
        self.last = dict(length=length, decrease=before - after, promised=own * share * (2 - share) - (length * slope + 0.5 * length ** 2 * curve), **info)
        return length * math.sqrt(float(d.pow(2).sum()) / self.count), before - after

    def refit_amplitude(self):
        """Multiplies all strains by the one factor that minimizes the data loss alone, and returns it, as BalancedStrain.refit_amplitude does."""
        total = 1.0
        for _ in range(ROUNDS):
            self.refresh_spread()
            now = self.data_loss()
            at = [part._loss_at(part._parts(part.tf.E)) for part in self.parts]

            def loss(s):
                for one in at:
                    one(s, value=False)
                return self.data_loss()
            tried = [(d, loss(1 + d)) for d in (-PROBE, PROBE)]
            move = parabola_minimum([tried[0], (0.0, now), tried[1]])
            if move is None:
                move = math.copysign(MOST_CHANGE, tried[0][1] - tried[1][1])
            move = max(-MOST_CHANGE, min(MOST_CHANGE, move))
            tried.append((move, loss(1 + move)))
            move, least = min(tried, key=lambda t: t[1])
            move = move if least < now else 0.0
            loss(1 + move)
            total *= 1 + move
            if abs(move) <= PROBE:
                break
        self.last_amplitude = dict(factor=total)
        return total


class SpectraFollowers(GlobalFollowers):
    """The global parameters of all metals, which follow a step of the volume fractions, at the fits' state. It works as followers.GlobalFollowers does. A step of them
    is one vector with one metal after the other, then the unknowns of the light that the passes add (FastSpectra.added), and then the parameters of the detector gain
    that the metals share, once it has started. system holds the
    data's gradient (rays, 3 metals) and the data loss. The curvature is that of whole pixels. It is kept in factors of PIXEL_RANK directions per pixel
    (FastSpectra.metals_system), and typical is that method's. With spread, every metal has five numbers per ray in place of three."""

    ridge = RIDGE

    def __init__(self, fits, typical, spread=False):
        self.fits, self.fit, free = fits, fits[0].fit, [compiled_fit.free_globals(tf.fit) for tf in fits]
        for tf, idx in zip(fits, free):
            if not tf.fast.covers(idx):
                raise ValueError('The compiled passes have no derivative for some of the global parameters that these fits move')
        s = fits[0].fast.metals_system(free, spread, typical, PIXEL_RANK)
        self.system, self.factor, self.shared, H, self.gradient, self.left = (s['G'], s['loss']), s['L'], s['R'], s['Hg'], s['gg'], s['left']
        dg = getattr(self.fit, 'detector_gain', None)
        self.dg = dg if dg is not None and dg['started'] else None
        if self.left > MOST_LEFT:
            _warn_once(fits[0], 'pixel_rank', f"The {PIXEL_RANK} directions per detector pixel (PIXEL_RANK) leave out {self.left:.1e} of the data's curvature. The "
                       'steps of the strain and the volume may be poorer, so the fit may need more iterations. A larger PIXEL_RANK mends this and takes more memory.')
        known = sum(len(idx) for idx in free)
        self.added = fits[0].fast.added if len(self.gradient) > known else None
        self.n = len(self.gradient)
        self.of_metals, self.index = [len(idx) for idx in free] + [self.n - known], [torch.as_tensor(idx, device=H.device) for idx in free]
        live, a = [], 0
        for tf, idx, at in zip(fits, free, self.index):
            pull, stiff = tf.fit.penalty_system(idx)
            b, M, g = a + len(idx), tf.fit.M, tf.fit.g[at]
            self.gradient[a:b] += pull
            H[a:b, a:b] += stiff
            slope = self.gradient[a:b]
            live.append(~(((g <= M.lb[at]) & (slope > 0)) | ((g >= M.ub[at]) & (slope < 0))))
            a = b
        live.append(torch.ones_like(self.gradient[known:], dtype=torch.bool))
        self.sizes = [self.n, 0, 0, 0, 0]
        self.pattern_curvature = self.pattern_cross = None
        if self.dg is not None:
            self.gain_shared, self.kept = s['K'], dict(gain_info=s['fi'], gain_global=s['th'].double())
            self._set_rows(1)
            self.gradient = torch.cat([self.gradient, self._gain_sums(s['by_log_gain'])])
            self.gradient[-self.sizes[4]:] += self._pattern_prior() * self.dg['s']
            H = self._add_gain(H)
            self.kept = None
        self._factor(H, torch.cat(live))

    def _inside(self, z):
        """Returns the pixels' factors (pixels, rank) of the rays' change z (rays, numbers)."""
        z = z.reshape(len(self.factor), 1, -1).to(torch.float32)
        return torch.cat([torch.bmm(z[at], self.factor[at])[:, 0] for at in self.factor.blocks()])

    def _outside(self, a, shape):
        """Returns the adjoint of _inside applied to a (pixels, rank), as an array (rays, numbers) of the shape shape."""
        return torch.cat([torch.bmm(self.factor[at], a[at][..., None])[..., 0] for at in self.factor.blocks()]).view(shape)

    def _sums(self, a):
        """Returns the followers' numbers that the pixels' factors a (pixels, rank) give."""
        out = sum(compiled_fit._ray_sums(self.shared[at], a[at]) for at in self.shared.blocks())
        return out if self.dg is None else torch.cat([out, self._gain_sums((self.gain_shared * a).sum(1).double())])

    def _sums_t(self, u):
        """Returns the adjoint of _sums applied to the followers' numbers u."""
        step, *gain = u.split(self.sizes)
        out = torch.cat([self.shared[at] @ step.to(torch.float32) for at in self.shared.blocks()])
        return out if self.dg is None else out + self.gain_shared * self._log_gain_change(*gain).to(torch.float32)[:, None]

    def cross(self, z):
        """Returns the change of the followers' gradient for the rays' change z (rays, numbers)."""
        return self._sums(self._inside(z))

    def cross_t(self, u):
        """Returns the change of the rays' gradient for the followers' step u."""
        return self._outside(self._sums_t(u), self.system[0].shape)

    def curvature(self, z):
        """Returns the data's curvature times the rays' change z (rays, numbers) with the followers at their best."""
        a = self._inside(z)
        return self._outside(a - self._sums_t(self.solve(self._sums(a))), z.shape).to(z.dtype)

    def of_rays(self):
        """Returns the curvature of each ray alone (rays, numbers, numbers). It is at least as large as the pixels' own curvature."""
        numbers = self.system[0].shape[1]
        group, out = self.factor.shape[1] // numbers, []
        for at in self.factor.blocks():
            rows = self.factor[at].reshape(-1, numbers, self.factor.shape[2])
            out.append(group * torch.bmm(rows, rows.transpose(1, 2)))
        return torch.cat(out)

    def state(self, u=None):
        """Returns the metals' global parameters after the step u, or the fits' own without u, for install. The last two entries are the detector gain's parameters and the
        added light's unknowns (None without them)."""
        light = None if self.added is None else self.added.at
        if u is None:
            return [tf.fit.g for tf in self.fits] + [None if self.dg is None else {k: self.dg[k] for k in ('c', 'a', 'b', 's', 'gain')}, light]
        own, *gain = u.split(self.sizes)
        out, steps = [], own.split(self.of_metals)
        for tf, at, d in zip(self.fits, self.index, steps):
            g, M = tf.fit.g.clone(), tf.fit.M
            g[at] = torch.maximum(torch.minimum(g[at] + d.to(g.dtype), M.ub[at]), M.lb[at])
            out.append(g)
        return out + [self._gain_after(*gain), None if light is None else self.added.after(steps[-1])]

    def install(self, state):
        """Puts values of state into the fits."""
        for tf, g in zip(self.fits, state):
            tf.fit.g = g
        if self.dg is not None:
            self.dg.update(state[-2])
        if state[-1] is not None:
            self.added.move(state[-1])

    def penalty(self):
        """Returns the penalties on the metals' global parameters, and that on the gain's pattern."""
        own = sum(float(tf.fit.penalties()) for tf in self.fits)
        return own if self.dg is None else own + self.fit._gain_pattern_prior(self.dg['s'], self.dg['width'])


class JointPlacement(Placement):
    """The places of the scans and of the detector's chips for the fits of the JointStrain strain. All metals move with a scan, so they share its place. It works as
    placement.Placement does, and fixed and chips are its options. A ray's sums are those of every metal, one metal after the other."""

    def __init__(self, strain, fixed=(0,), chips=None):
        super().__init__(strain.parts[0], fixed, chips)
        self.strain, self.fits = strain, strain.fits

    def _ray_sums(self):
        out = []
        for part, tf in zip(self.strain.parts, self.fits):
            path, along, trace = part._offset().fwd(tf.V, tf.E)
            out += [path, along, trace if tf.anisotropic else torch.zeros_like(trace)]
        return torch.cat(out, 1).double()

    def install(self, state):
        for tf in self.fits:
            for s, mount in enumerate(state[0]):
                tf.proj.set_mount(s, rot=mount[:3], shift=mount[3:6], offset=mount[6])
            tf.proj.set_chip_moves(state[1])
            tf.refresh_weights()

    def _sync(self):
        for tf in self.fits:
            tf.sync()


class JointVolume(VolumeStep):
    """The step on the volume fractions of all metals at once, for the fits of the JointStrain strain. The metals' global parameters follow it. The step works as
    volume.VolumeStep does, and tol and iters are its options. With placement, a JointPlacement, the scans and chips follow it too.

    The rays measure the sum of the metals much better than each metal alone, so steps of one metal after the other find very slowly which metal a voxel holds."""

    def __init__(self, strain, tol=3e-2, iters=300, placement=None, **options):
        self.strain, self.fits, self.tf, self.placement = strain, strain.fits, strain.fits[0], placement
        self.steps = [VolumeStep(part, **options) for part in strain.parts]
        self.tol, self.iters = tol, int(iters)
        self._length, self._limit, self._last_change = 1.0, None, None
        self.last = {}
        self._use_all([tf.proj for tf in self.fits])                           # each metal's own step made a projector that knows nothing of the others

    def _solve(self, curvature, g, free, diagonal, x):
        """VolumeStep._solve with a preconditioner that joins the metals of a voxel. diagonal is their block (n, n, n, metals, metals) for every voxel."""
        on = free.movedim(0, -1).to(g.dtype)
        block = diagonal * on[..., None] * on[..., None, :] + torch.diag_embed(1 - on)
        inverse = torch.linalg.inv(block)

        def precondition(r):
            return (inverse @ r.movedim(0, -1)[..., None])[..., 0].movedim(-1, 0) * free
        first = float((g * free * precondition(g * free)).sum())
        r = (-g - curvature(x) if bool(x.any()) else -g) * free
        z = precondition(r)
        d, rz, it = z.clone(), float((r * z).sum()), 0
        while it < self.iters and rz > self.tol * first:
            q = curvature(d) * free
            dq = float((d * q).sum())
            if not dq > 0:
                break
            x = x + rz / dq * d
            r = r - rz / dq * q
            z = precondition(r)
            new = float((r * z).sum())
            d, rz, it = z + new / rz * d, new, it + 1
        return x, it

    def _block(self, F, slopes, weights, free):
        """Returns the preconditioner's block (n, n, n, metals, metals) for every voxel."""
        R, dt = len(self.fits), self.tf.V.dtype
        out = torch.zeros(*self.tf.V.shape[:3], R, R, device=F.device, dtype=dt)
        seen = lambda r, a, b: slopes[r].tangent.with_q(1).back(F[:, SUMS * a, SUMS * b][:, None].to(dt).contiguous())[..., 0]
        own = [seen(r, r, r) for r in range(R)]
        for a in range(R):
            for b in range(a + 1, R):
                part = sum(seen(r, a, b) / (seen(r, a, a) * seen(r, b, b)).clamp_min(torch.finfo(dt).tiny).sqrt() for r in (a, b)) / 2
                out[..., a, b] = out[..., b, a] = part.clamp(-MOST_ALIKE, MOST_ALIKE) * (own[a] * own[b]).clamp_min(0).sqrt()
        for r, tf in enumerate(self.fits):
            of_prior = tf.dens_diag(weights[r])
            d = own[r] + (of_prior[..., 0] if of_prior.dim() == 4 else of_prior)
            out[..., r, r] = d.clamp_min(float(d[free[r]].max()) * DIAGONAL_FLOOR if bool(free[r].any()) else 1.0)
        return out

    def _use_all(self, projectors, planes_of=None):
        _join_rays(self.fits, projectors)
        for r, (step, proj) in enumerate(zip(self.steps, projectors)):
            step._take(proj, None if planes_of is None else planes_of[r])
        for step in self.steps:                     # the first projection takes the planes of all metals
            step._refresh()

    def _loss_here(self):
        self._use_all([step.projector(tf.V) for step, tf in zip(self.steps, self.fits)])
        return float(self.tf.data_loss())

    def _put(self, state, block):
        volumes, projectors, rays, followers, places = state
        block.install(followers)
        if places is not None:
            self.placement.install(places)
        for step, V, proj, of in zip(self.steps, volumes, projectors, rays):
            tf, part = step.tf, step.strain
            tf.V, tf.proj = V, proj
            part._rays_of, part._offset_rays = proj, of
            step._refresh()

    def _try(self, chips):
        fits, steps, R, place = self.fits, self.steps, len(self.fits), self.placement
        volumes = [tf.V for tf in fits]
        v = torch.stack([V[..., 0] for V in volumes])
        dt = v.dtype
        choose_levels(steps, self._loss_here, self.last.get('decrease', 0.0))
        surfaces = [step._surface(V) for step, V in zip(steps, volumes)]
        self._use_all([step.projector(V, of) for step, V, of in zip(steps, volumes, surfaces)])
        full = torch.tensor([float(s[0]) for s in surfaces], device=v.device, dtype=dt)[:, None, None, None]
        near = torch.stack([s[1] for s in surfaces])
        size = max(math.sqrt(float((tf.E.double() ** 2).sum() / tf.V.double().sum())) for tf in fits)           # the strain's, in a voxel of metal
        block = SpectraFollowers(fits, torch.tensor([1.0, size, size] * R, device=v.device).expand(fits[0].fit.P, -1))
        G, data = block.system
        G = G - block.cross_t(block.solve(block.gradient))
        of_volumes = lambda: sum(tf._dens_prior_value(tf.V) for tf in fits)
        before = data + of_volumes() + block.penalty()
        own = 0.5 * float(block.gradient @ block.solve(block.gradient))

        moved = PlacementFollowers(place, block.curvature, G.double()) if place is not None and place.slopes is not None else None
        if moved is not None:
            G, reduced, scans_own = moved.gradient, moved.reduce, moved.own
        else:
            reduced, scans_own = block.curvature, 0.0
        start_rays = [step.strain._offset() for step in steps]
        inside = (v >= 0) & (v < full) & near
        slopes = [VolumeSlopes(rays, V, tf.E, (i / f).to(dt)) for rays, V, tf, i, f in zip(start_rays, volumes, fits, inside, full)]
        fwd = lambda x: torch.cat([part for s, one in zip(slopes, x) for part in s.fwd(one.contiguous().to(dt))[:SUMS]], 1)
        back = lambda y: torch.stack([s.back(*y[:, SUMS * r:SUMS * (r + 1)].to(dt).split(1, 1)) for r, s in enumerate(slopes)])
        weights = [tf._dens_wts(V) for tf, V in zip(fits, volumes)]
        prior = lambda x: torch.stack([tf.dens_lap(one[..., None], w)[..., 0] for tf, one, w in zip(fits, x, weights)])
        g = back(G) + torch.stack([tf.dens_grad(V, w)[..., 0] for tf, V, w in zip(fits, volumes, weights)])
        seen = torch.stack([tf.proj.support for tf in fits])
        free = torch.stack([tf._free_density(V, one[..., None])[..., 0] for tf, V, one in zip(fits, volumes, g)]) & seen
        top = float(self.tf.v_max)
        if self._limit is None:
            self._limit, self._last_change = torch.full_like(v, top), torch.zeros_like(v)
        fill = v / full
        limit = torch.minimum(torch.minimum(fill, (1 - fill).abs()).clamp_min(LEAST_MOVE) * full, self._limit)
        limit = torch.where(near, limit, torch.full_like(v, top))
        x, info = self._direction(lambda d: back(reduced(fwd(d))) + prior(d), g, free, self._block(block.of_rays(), slopes, weights, free), v, limit)

        followers, trials, places = block.state(), [], None if moved is None else place.state()
        whole = None if moved is None else place.capped(moved.best(fwd(self._clamped(v, x, seen) - v)))

        def attempt(length):
            """Sets the fits to the share length of the step, as in VolumeStep._try."""
            new = self._clamped(v, length * x, seen)
            if moved is not None:
                place.install(places)                       # the model is that of the start
            z = fwd(new - v)
            said = own * length * (2 - length) + scans_own - float((g * (new - v)).sum() + 0.5 * ((new - v) * prior(new - v)).sum()) - 0.5 * dot(z, reduced(z))
            to = None
            if moved is not None:
                m = place.capped(length * whole)
                said -= moved.short(z, m)
                z, to = z + place.rays(m), place.after(places, m)
            block.install(followers)
            state = block.state(-block.solve(length * block.gradient + block.cross(z)))
            block.install(state)
            if to is not None:
                place.install(to)
            for tf, one in zip(fits, new):
                tf.V = one[..., None].contiguous()
            self._use_all([step.projector(tf.V, of) for step, tf, of in zip(steps, fits, surfaces)], start_rays)
            after = float(self.tf.data_loss()) + of_volumes() + block.penalty()
            trials.append((length, before - after, said))
            return length, after, (before - after) / said if said > 0 else math.inf, said, ([tf.V for tf in fits], [tf.proj for tf in fits], [step.strain._offset() for step in steps], state, to)
        best, length, passed = None, self._length, False
        while not passed:
            here = attempt(length)
            passed = here[1] < before and here[2] >= ENOUGH
            if not passed and len(trials) == 1 and chips:
                self._put((volumes, [rays.proj for rays in start_rays], start_rays, followers, places), block)
                return None
            if here[1] < before and (best is None or here[1] < best[1]):
                best = here
            length *= LINE_SHRINK
            if here[3] <= ROUNDING * abs(before):
                break
        if passed and len(trials) == 1:
            while best[0] < 1:
                here = attempt(min(1.0, best[0] / LINE_SHRINK))
                if here[1] >= best[1]:
                    break
                best = here
        if best is None:
            length, after, self._length = 0.0, before, 1.0
            self._put((volumes, [rays.proj for rays in start_rays], start_rays, followers, places), block)
        else:
            length, after, share, _, state = best
            self._length = min(1.0, length / LINE_SHRINK) if share > GOOD else length
            self._put(state, block)
            change = torch.stack([tf.V[..., 0] for tf in fits]) - v
            turned = change * self._last_change < 0
            self._limit = torch.where(turned, TURN_SHRINK * change.abs(), TURN_GROW * limit).clamp_max(top)
            self._last_change = change
        self.last = dict(length=length, decrease=before - after, trials=trials, **info)
        moved = torch.stack([tf.V[..., 0] for tf in fits]) - v
        return math.sqrt(float((moved.double().pow(2) * free).sum()) / max(int(free.sum()), 1)), before - after


class JointPulse:
    """The step on the pulse that all metals share, together with each metal's own spread of strain and spectrum. It works as pulse.PulseStep does, and options are its
    options."""

    def __init__(self, strain, **options):
        self.fits, self.parts, self.damping, self.last = strain.fits, [PulseStep(part, **options) for part in strain.parts], DAMPING, {}

    @torch.no_grad()
    def step(self):
        """Moves the unknowns once by a damped Gauss-Newton step that lowers the objective. Returns the decrease of the objective, or zero when no step was taken."""
        fits, parts, lead = self.fits, self.parts, self.parts[0]
        for tf in fits:
            tf.refresh_spread()
            tf._sync_if_needed()
        inside = lambda M, i: M.res_sl[0] <= i < M.res_sl[1]
        free = [[i for i in compiled_fit.free_globals(tf.fit) if not inside(tf.fit.M, i)] for tf in fits]
        pulse, before = lead._pulse(), [p._spread() for p in parts]
        H, g, data0 = fits[0].fast.metals_pulse_system(free, lead._band_slopes())
        on = dict(dtype=torch.float64, device=g.device)
        sizes = [len(idx) for idx in free] + [len(pulse)] + [len(b) for b in before]
        unit, a = torch.ones(len(g), **on), sum(sizes[:len(fits) + 1])
        for b in before:
            unit[a] = SPREAD_UNIT                                          # the passes give this derivative per unit of strain squared
            a += len(b)
        H, g, a = H * unit[:, None] * unit, g * unit, 0
        for tf, idx in zip(fits, free):
            with torch.enable_grad():
                pull, stiff = tf.fit.penalty_system(idx)
            b = a + len(idx)
            g[a:b] += pull
            H[a:b, a:b] += stiff
            a = b
        at = [torch.as_tensor(idx, device=g.device) for idx in free]
        x = torch.cat([tf.fit.g[i].double() for tf, i in zip(fits, at)] + [torch.tensor([*pulse.values()] + sum(before, []), **on)])
        reach = [lead._pulse_reach(q, value) for q, value in pulse.items()] + [r for p in parts for r in p._spread_reach()]
        low, high = (torch.cat([getattr(tf.fit.M, name)[i].double() for tf, i in zip(fits, at)] + [torch.tensor([r[side] for r in reach], **on)]) for side, name in enumerate(('lb', 'ub')))
        spreads, squares, old = [tf.fit.eps_sd for tf in fits], [p.strain.microstrain ** 2 for p in parts], [tf.fit.g for tf in fits]
        penalties = lambda: sum(float(tf.fit.penalties()) for tf in fits)
        start = data0 + penalties()

        def put(d):
            """Sets the fits to the state after the step d. Returns the data loss and the objective."""
            y = torch.minimum(torch.maximum(x + d, low), high).split(sizes)
            for r, (tf, p) in enumerate(zip(fits, parts)):
                new = old[r].clone()
                new[at[r]] = y[r].to(new.dtype)
                tf.fit.g = p._with_pulse(new, dict(zip(p.places, y[len(fits)].tolist())))
                p._set_spread(y[len(fits) + 1 + r].tolist())
                tf.fit.eps_sd = ((spreads[r].double() ** 2 - squares[r] + p.strain.microstrain ** 2).clamp_min(0).sqrt() * (tf.fit.W > 0)).to(spreads[r].dtype)
                band_slopes(tf.fit)
            data = float(fits[0].fast.data_loss())
            return data, data + penalties()
        damping, taken, value = self.damping, False, start
        first = sum(len(idx) for idx in free)
        held = range(first, first + len(PULSE)) if lead.hold_pulse else ()
        moves = torch.tensor([i for i in range(len(g)) if i not in held], device=g.device)
        for tries in range(1, TRIES + 1):
            d = torch.zeros_like(g)
            d[moves] = torch.as_tensor(bounded_step(H[moves][:, moves], g[moves], (low - x)[moves], (high - x)[moves], damping), **on)
            expected = float(-(g @ d) - 0.5 * d @ H @ d)
            if not math.isfinite(expected):
                warnings.warn("The pulse step's equations have no finite solution. So the pulse, the microstrain and the spectra stay as they are in this "
                              'iteration, and the fit goes on. If it recurs, look for the step before it that made a state without a finite loss.')
                break
            if expected < SETTLED:
                break
            _, value = put(d)
            taken = value < start
            if taken:
                break
            damping *= MORE_DAMPING
        self.damping = max(damping / MORE_DAMPING, LEAST_DAMPING) if taken else DAMPING
        if not taken:
            for tf, p, spread, b, g_ in zip(fits, parts, spreads, before, old):
                tf.fit.eps_sd, tf.fit.g = spread, g_
                p._set_spread(b)
                band_slopes(tf.fit)
        for tf, p in zip(fits, parts):
            p._hold(tf.fit.g)
            tf.fit._data_memo = None
            tf._mark_synced()
        self.last = dict(taken=taken, tries=tries, expected=expected)
        return start - value if taken else 0.0

    # ---- a new tail
    def tail_died(self):
        """Returns whether the pulse has lost its tail (pulse.PulseStep.tail_died)."""
        return self.parts[0].tail_died()

    def _objective(self):
        return float(self.fits[0].fast.data_loss()) + sum(float(tf.fit.penalties()) for tf in self.fits)

    def _state(self):
        return [(tf.fit.g.clone(), tf.fit.eps_sd, p._spread()) for tf, p in zip(self.fits, self.parts)], self.damping

    def _put(self, state):
        each, self.damping = state
        for tf, p, (g, eps_sd, spread) in zip(self.fits, self.parts, each):
            tf.fit.eps_sd, tf.fit.g = eps_sd, g.clone()
            p._set_spread(spread)
            band_slopes(tf.fit)
            p._hold(tf.fit.g)
            tf.fit._data_memo = None
            tf._mark_synced()

    def search(self):
        """Looks for a better pulse with a new tail, as pulse.PulseStep.search does. Returns the decrease of the objective, or zero when the present pulse stays."""
        if self.parts[0].hold_pulse:
            return 0.0
        for tf in self.fits:
            tf.refresh_spread()
            tf._sync_if_needed()
        M = self.fits[0].fit.M
        shortest, longest = float(M.lam.min()), float(M.lam.max())
        old, start = self._state(), self._objective()
        best, found = start, old
        for share in NEW_TAILS:
            each = []
            for tf, (g, eps_sd, spread) in zip(self.fits, old[0]):
                g, first = g.clone(), tf.fit.M.res_sl[0]                       # the metals have different numbers of edges before the pulse
                g[first + PULSE['storage_from']] = shortest + share * (longest - shortest)
                for name in ('gauss', 'slowing_down', 'tail'):
                    g[first + PULSE[name]] = NEW_SIZE * UNIT[PULSE[name]]
                each.append((g, eps_sd, spread))
            self._put((each, DAMPING))
            for _ in range(NEW_STEPS):
                if not self.step():
                    break
            value = self._objective()
            if value < best - SETTLED:
                best, found = value, self._state()
        self._put(found)
        return start - best
