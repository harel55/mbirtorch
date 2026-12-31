"""Strain fits of samples that hold several metals, one next to the other and held together.

Each metal has a fit of its own (TomoFit) with its own volume fractions, strain and spectrum. The fits share the data, the scans' places and the
instrument's pulse. Two things link them. A ray passes all metals, so its transmission is the product of what they transmit. The forces that the
metals put on each other must balance.

    fits = split(tf)                         # tf is a TomoFit of all metals
    link(fits)                               # gives them the compiled passes and links their rays
    strain = JointStrain(fits, smooth_sd=3e-4, moduli=[211e9, 193e9])
    strain.start()
    strain.step(20)

It needs a CUDA GPU, and the fits' projectors must be FastTraced (nvrtc_trace)."""
import math

import torch

from . import compiled_fit
from .balanced_strain import (INNER_ITERS, INNER_TOL, LINE_SHRINK, LINE_TRIES, LOCATION_FILL, MOST_CHANGE, PROBE, PROJECT_ITERS, PROJECT_TOL, ROUNDS, SOLVED,
                              BalancedStrain, parabola_minimum)
from .model import LEGENDRE_DEGREE, FitB, Hybrid2
from .nvrtc_balance import FastBalance
from .tomo import TomoFit

SUMS = 3                   # a ray's sums for each metal: its path, its strain sum and its trace sum


def split(tf, smooth_degree=LEGENDRE_DEGREE, rebin=None, **options):
    """Returns one TomoFit for each metal of tf, a TomoFit of several metals. Each keeps its metal's volume fractions and spectrum, and all keep the same data,
    projector and pulse. The strain starts at zero. smooth_degree and rebin are those that tf's model was made with. options go to each TomoFit."""
    fit, M = tf.fit, tf.fit.M
    out = []
    for r in range(M.R):
        m, of = M.mats[r], M.slices[r]
        one = Hybrid2(M.lam.cpu().numpy(), M.d.cpu().numpy(), [(m['lattice'], m['a_range'])], smooth_degree=smooth_degree, n_contam=0, device=fit.device, dtype=M.dt, rebin=rebin)
        g = torch.zeros(one.n_global, dtype=torch.float64, device=fit.device)
        into = one.slices[0]
        for name, place in of.items():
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
        anchor = getattr(fit, 'scale_anchor', None)
        if anchor is not None:
            own.scale_anchor = anchor[0], anchor[1][r:r + 1].clone(), anchor[2]
        prior = getattr(fit, 'height_prior', None)
        if prior is not None and r in prior['targets']:
            own.height_prior = dict(targets={0: prior['targets'][r]}, sd=prior['sd'])
        part = TomoFit(own, tf.proj, tf.V[..., r:r + 1].clone(), torch.zeros(*tf.V.shape[:3], 1, 6, device=tf.V.device, dtype=tf.V.dtype), weights=tf.w_ray[::tf.proj.rays_per_view],
                       elastic=[tf.elastic[r]], **options)
        out.append(part)
    return out


def link(fits):
    """Gives each of the fits the compiled passes, and tells the passes of each which other metals its rays go through."""
    for tf in fits:
        if compiled_fit.install(tf) is None:
            raise ValueError('several metals need fits that the compiled passes cover. The warning above says what they do not cover')
    for tf in fits:
        tf.fast.others = [other.fast for other in fits if other is not tf]


def share_pulse(fits, of):
    """Gives every fit the instrument's pulse of the fit number of."""
    at = lambda tf: slice(*tf.fit.M.res_sl)
    pulse = fits[of].fit.g[at(fits[of])]
    for tf in fits:
        if tf is not fits[of] and not torch.equal(tf.fit.g[at(tf)], pulse):
            g = tf.fit.g.clone()
            g[at(tf)] = pulse
            tf.fit.M.lb[at(tf)] = tf.fit.M.ub[at(tf)] = pulse                  # the steps of the other parameters leave it there
            tf.fit.g = g


class JointStrain:
    """The strain step in equilibrium for several metals. fits holds their linked TomoFits, and moduli their Young's moduli.

    Every metal has its own strain, so the strain may jump where two metals meet. A voxel that both share carries the forces of both. smooth_sd and options are
    those of BalancedStrain, and an option may be a list with one entry for each metal. parts holds each metal's BalancedStrain. All metals take one
    Poisson's ratio in the force balance, the mean of theirs."""

    def __init__(self, fits, smooth_sd, moduli, **options):
        self.fits, R = fits, len(fits)
        self.shares = [float(E) / max(moduli) for E in moduli]
        nu = sum(float(tf.elastic[0][1]) for tf in fits) / R
        for tf in fits:
            tf.elastic = [(tf.elastic[0][0], nu)]
        pick = lambda r: {k: v[r] if isinstance(v, (list, tuple)) else v for k, v in options.items()}
        self.parts = [BalancedStrain(tf, smooth_sd, **pick(r)) for r, tf in enumerate(fits)]
        for part in self.parts:
            part._put_in_balance = lambda: 0.0                                 # one metal alone is not in balance
        self.nu, self.last, self.last_amplitude = nu, {}, {}
        self._make_body()

    # ---- the body
    def _make_body(self):
        """Makes the force balance of the whole sample from the metals' fills."""
        fills = []
        for part in self.parts:
            part._make_body()
            w = part.weight / torch.tensor([1.0, 1, 1, 2, 2, 2], dtype=torch.float64, device=part.weight.device)[:, None, None, None]
            fills.append(torch.where(part.held, w, torch.zeros_like(w)))
        self.stiffness = [s * w for s, w in zip(self.shares, fills)]           # (6, n, n, n) for each metal: the fill times the modulus
        self.total = sum(self.stiffness)
        self.held = torch.stack([part.held for part in self.parts])
        self.count = max(int(self.held.sum()), 1)
        whole = self.total[[0, 3, 4, 5]]
        self.balance = FastBalance(whole * (whole > LOCATION_FILL * min(self.shares)), self.nu)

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
        mean = sum(w * x for w, x in zip(self.stiffness, y)) / self.total.clamp_min(torch.finfo(torch.float64).tiny) * (self.total > 0)
        put, said = self.balance.project(mean, tol, iters)
        return (y - (mean - put)[None]) * self.held, said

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
    def _to_strain(self, y):
        """The gradient with respect to the strains from that with respect to the rays' sums (rays, 3 metals)."""
        return torch.stack([part._to_strain(y[:, SUMS * r:SUMS * (r + 1)]) for r, part in enumerate(self.parts)])

    def _curvature(self, F, d):
        z = []
        for part, one in zip(self.parts, d):
            _, U, trace = part._offset().fwd(part.tf.V, part._whole(one))
            z += [torch.zeros_like(U), U, trace]
        y = torch.einsum('pab,pb->pa', F, torch.cat(z, 1).to(F.dtype))
        return self._to_strain(y) + self._each('_prior_curvature', d)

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

    def loss_at(self, x):
        """Returns the data loss at the strains x with the present spread along the rays. The fits' strains stay as they were."""
        kept = [(tf.E, tf.fit.W, tf.fit.eps) for tf in self.fits]
        for part, one in zip(self.parts, x):
            tf = part.tf
            tf.fit.W, tf.fit.eps = part.rays(tf.V, part._whole(one))
        value = self.fits[0].fast.data_loss()
        for tf, (E, W, eps) in zip(self.fits, kept):
            tf.E, tf.fit.W, tf.fit.eps = E, W, eps
        return value

    def prior(self, x):
        return sum(part.prior(one) for part, one in zip(self.parts, x))

    # ---- the step
    def _solve(self, F, g, iters):
        """BalancedStrain._solve for all metals at once."""
        info = dict(projections=0)

        def balanced(r):
            z, said = self.project(self._unweigh(r), INNER_TOL, INNER_ITERS)
            info['projections'] += said['iters']
            return z
        r = -g * self.held
        z = balanced(r)
        data = float((z * (self._curvature(F, z) - self._each('_prior_curvature', z))).sum())
        first = self.parts[0]
        ratio = first._cell / first._scale ** 2 * float((z * z).sum()) / data if data > 0 else 0.0
        damp = 1 + ratio * first._prior_symbol()

        def precondition(r):
            u = torch.fft.rfftn(self._power(balanced(r), 0.5), dim=(2, 3, 4))
            u = self._power(torch.fft.irfftn(u / damp, s=r.shape[2:], dim=(2, 3, 4)), -0.5)
            return self.project(u, INNER_TOL, INNER_ITERS)[0]
        z = precondition(r)
        p, d, rz = z.clone(), torch.zeros_like(g), float((r * z).sum())
        start, it = rz, 0
        while it < iters and rz > SOLVED * start:
            q = self._curvature(F, p)
            pq = float((p * q).sum())
            if not pq > 0:
                break
            d, r = d + rz / pq * p, r - rz / pq * q * self.held
            new = precondition(r)
            beta = max(float((r * (new - z)).sum()) / rz, 0.0)
            z, rz, p, it = new, float((r * new).sum()), new + beta * p, it + 1
        info.update(iters=it, left=math.sqrt(max(rz, 0.0) / start) if start > 0 else 0.0)
        return self.project(d, PROJECT_TOL, PROJECT_ITERS)[0], info

    def step(self, iters=100):
        """Moves the strains of all metals once. iters is the most conjugate-gradient iterations of the solve. Returns the move (RMS) and the decrease of the data loss
        plus the priors. The attribute last holds more about the step."""
        E = self._state()
        F, G = self._ray_system()
        g = self._to_strain(G) + self._each('_prior_gradient', E)
        d, info = self._solve(F, g, iters)
        slope, curve = float((g * d).sum()), float((d * self._curvature(F, d)).sum())
        before = self.data_loss() + self.prior(E)
        length = -slope / curve if curve > 0 else 1.0
        for _ in range(LINE_TRIES):
            after = self.loss_at(E + length * d) + self.prior(E + length * d)
            if after < before:
                break
            length *= LINE_SHRINK
        else:
            length, after = 0.0, before
        if length:
            self._set(E + length * d)
        self.last = dict(length=length, decrease=before - after, promised=-(length * slope + 0.5 * length ** 2 * curve), **info)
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
