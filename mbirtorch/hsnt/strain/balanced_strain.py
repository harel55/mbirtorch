"""The strain step of a tomographic fit whose strain is in equilibrium at every iteration.

BalancedStrain takes the place of TomoFit's own strain steps for a fit of one material. The strain has its shears on the voxel edges (offset_grid),
and it always belongs to a body in equilibrium with free surfaces (nvrtc_balance). The body is the fitted volume fractions.

    strain = BalancedStrain(tf, smooth_sd=3e-4)
    strain.start()
    for it in range(iterations):
        ...                              # a step of the volume fractions
        strain.refresh_body()            # after the volume fractions have moved
        strain.step()
        strain.refit_amplitude()

It needs a CUDA GPU and a fit whose projector is a FastTraced (nvrtc_trace). compiled_fit.install makes the fit several times faster. Call it before
start()."""
import math

import torch

from mbirtorch.hsnt.strain import compiled_fit, tomo
from mbirtorch.hsnt.strain.nvrtc_balance import FastBalance
from mbirtorch.hsnt.strain.offset_grid import SHEAR_AXES, OffsetRays, edge_mean, from_centres, to_centres
from mbirtorch.qggmrf import b_tilde_by_definition

MIN_FILL = 0.05            # a voxel filled less than this holds no strain
LOCATION_FILL = 1e-3       # ... nor does an edge whose four voxels are filled less than this on average
SOLID_FILL = 0.5           # drop_specks: a voxel above this fill counts as solid
BLOCK_SIDE = 3             # ... a piece of solid voxels needs a block of this many voxels a side to hold strain
REACH = 2                  # ... and a voxel that is not solid holds strain at most this many voxels away from such a piece
SOLVE = torch.float32      # the type of the vectors of the step's conjugate gradients. The fit keeps its strain in single precision too
PROJECT_TOL = 1e-8         # the forces that a projection leaves, as a share of those that it found
PROJECT_ITERS = 2000       # ... and its iterations, at most
INNER_TOL = 1e-4           # the same two numbers for the projections inside the step's conjugate gradients
INNER_ITERS = 100
SOLVED = 1e-14             # the step's conjugate gradients end when the preconditioned residual's square falls by this factor
LINE_SHRINK = 0.5          # the line search: the factor between the tried step lengths
LINE_TRIES = 8             # ... and their number
PRIOR_ORDER = 2            # the smoothness prior acts on second differences
CENTRE_WIDTH = 5.0         # recentre: the standard deviation of the smoothing of the second differences, in voxels of a grid whose voxel_scale is 1
BLUR_REACH = 4             # blur: the Gaussian ends this many standard deviations from its centre
BOX_MARGIN = 4             # strain_box: the voxels without strain on every side of the body
BOX_STEP = 8               # ... and its side is a multiple of this many voxels
ROUNDS = 2                 # refit_amplitude: its rounds, at most
MOST_CHANGE = 0.25         # ... the largest relative change of the amplitude in one round
PROBE = 0.05               # ... the relative changes at which a round takes the data loss
LEAST_PROBE = 0.005        # ... the least change that a short refit probes
SETTLED = 0.05             # ... and short refits start once the loss's curvature changes by at most this share between two full ones


def drop_specks(fill):
    """Returns fill (n, n, n) with zero in the voxels that do not belong to a body. A body is a connected piece of solid voxels that holds a block of
    BLOCK_SIDE voxels a side, together with the voxels up to REACH voxels away from it. Fitted volume fractions leave specks in the air, and a speck
    that touches nothing makes the force balance nearly singular. When no piece has such a block, fill is returned unchanged."""
    import numpy as np
    from scipy import ndimage
    around = np.ones((3, 3, 3))
    solid = fill.detach().cpu().numpy() > SOLID_FILL
    pieces, count = ndimage.label(solid, structure=around)
    keep = np.zeros(count + 1, dtype=bool)
    keep[np.unique(pieces[ndimage.binary_erosion(solid, structure=np.ones((BLOCK_SIDE,) * 3))])] = True
    keep[0] = False
    if not keep.any():
        return fill
    body = ndimage.maximum_filter(keep[pieces].astype(np.uint8), 2 * REACH + 1)
    return fill * torch.as_tensor(body, device=fill.device).bool()


def strain_box(held):
    """Returns the slices of a cube of the grid that holds every True voxel of held (n, n, n) with BOX_MARGIN voxels to spare on every side. It is the
    whole grid when no smaller cube does."""
    n = held.shape[0]
    whole = (slice(0, n),) * 3
    if not bool(held.any()):
        return whole
    ends = []
    for d in range(3):
        on = held.amax([k for k in range(3) if k != d]).nonzero()
        ends.append((int(on.min()), int(on.max()) + 1))
    side = max(b - a for a, b in ends) + 2 * BOX_MARGIN
    side = -(-side // BOX_STEP) * BOX_STEP
    if side >= n or any(a < BOX_MARGIN or b > n - BOX_MARGIN for a, b in ends):
        return whole
    starts = [min(max((a + b - side) // 2, 0), n - side) for a, b in ends]
    return tuple(slice(s, s + side) for s in starts)


def full_fraction(tf):
    """Returns the volume fraction of the fit tf that counts as a full voxel. It is tf.full_voxel once the volume step has chosen one (volume.choose_levels).
    Until then it is the median of the fractions over the material's voxels, or one when the material has none."""
    level = getattr(tf, 'full_voxel', None)
    if level is not None:
        return level
    V = tf.V.detach().double()
    own = tf.material_voxels(V)
    return V[own].median().clamp_min(torch.finfo(V.dtype).tiny) if bool(own.any()) else torch.ones((), dtype=V.dtype, device=V.device)


def parabola_minimum(points):
    """Returns the place of the minimum of the parabola through three points (x, y), or None when the parabola does not open upward."""
    (x0, y0), (x1, y1), (x2, y2) = points
    d1, d2 = (y1 - y0) / (x1 - x0), (y2 - y1) / (x2 - x1)
    curve = 2.0 * (d2 - d1) / (x2 - x0)
    return 0.5 * (x0 + x1) - d1 / curve if curve > 0 else None


def dot(a, b):
    """Returns the sum of the products of the arrays a and b. The sum is in double precision."""
    return float((a * b).sum(dtype=torch.float64))


def blur(x, width):
    """Smooths x (c, n, n, n) along its last three axes with a Gaussian whose standard deviation is width voxels. x counts as zero outside its box."""
    reach = math.ceil(BLUR_REACH * width)
    at = torch.arange(-reach, reach + 1, dtype=x.dtype, device=x.device)
    kernel = torch.exp(-0.5 * (at / width) ** 2)
    kernel = (kernel / kernel.sum())[None, None]
    for axis in (1, 2, 3):
        lines = x.movedim(axis, -1)
        x = torch.nn.functional.conv1d(lines.reshape(-1, 1, lines.shape[-1]), kernel, padding=reach).reshape(lines.shape).movedim(-1, axis)
    return x


class BalancedStrain:
    """The strain step in equilibrium for the TomoFit tf. start() makes the fit use this class's ray model and strain spread.

    The step minimizes the data loss plus a smoothness prior over the strains in equilibrium. It solves the data's Gauss-Newton model with
    conjugate gradients whose search directions are all in equilibrium, and a line search on the true loss follows.

    The solve works on a cube of m voxels a side around the body (strain_box), because the rest of the grid holds no strain."""

    def __init__(self, tf, smooth_sd, min_fill=MIN_FILL, microstrain=0.0, crystallites=None, full_every=5):
        """smooth_sd is the scale of the smoothness prior: second differences of the strain well below it are charged by their square, and larger
        ones much less (the package's q-GGMRF potential). microstrain is the spread of strain (RMS) that the metal's grains hold at every point
        around the fitted strain. crystallites (crystallites.Crystallites) adds the broadening by the crystallites' finite size. It needs the compiled passes
        (compiled_fit). refit_amplitude takes all its losses at every full_every-th call."""
        if tf.R != 1 or tf.C != 6:
            raise ValueError('BalancedStrain needs a fit of one material with six strain components')
        if not hasattr(tf.proj, 'moments'):
            raise TypeError('BalancedStrain needs a fit whose projector is a FastTraced (nvrtc_trace)')
        self.tf, self.smooth_sd, self.min_fill, self.full_every = tf, float(smooth_sd), min_fill, full_every
        self.microstrain, self.crystallites = float(microstrain), crystallites
        self.nu = float(tf.elastic[0][1])
        self.lam, self.mu = self.nu / ((1 + self.nu) * (1 - 2 * self.nu)), 1 / (2 * (1 + self.nu))
        self._rays_of, self._offset_rays = None, None
        self._symbol, self._curve, self._kept = None, None, None
        self.families = None                                                   # family_strain.FamilyStrain sets itself here
        self.last, self.last_amplitude = {}, {}
        self._centre = None                                                    # recentre
        self._make_body()

    # ---- the body
    whole_body = None                                                          # the voxels of the whole sample (n, n, n) when it holds other metals too

    def fills(self):
        """Returns the fill (n, n, n) of the voxels that hold enough of the metal, and zero elsewhere."""
        V = self.tf.V.detach()[..., 0].double()
        fill = (V / full_fraction(self.tf)).clamp(0, 1)
        return fill * (fill > self.min_fill)

    def body(self):
        """Returns the fill (n, n, n) of the voxels that hold strain, and zero elsewhere."""
        return drop_specks(self.fills()) if self.whole_body is None else self.fills() * self.whole_body

    def _make_body(self):
        """Makes the fills, the force balance and the prior's masks from the fit's volume fractions."""
        self.balance = self.held = self.weight = self._bounds = None           # their memory is free for the new ones
        self._smooth = []
        fill = self.body()
        self.box = strain_box(fill > 0 if self.whole_body is None else self.whole_body)
        fill = fill[self.box]
        parts = torch.stack([fill] + [edge_mean(fill, c) for c in SHEAR_AXES])
        parts = parts * (parts > LOCATION_FILL)
        if self.whole_body is None:                                            # the whole sample has one balance (several_metals.JointStrain)
            self.balance = FastBalance(parts, self.nu)
        places = parts[[0, 0, 0, 1, 2, 3]]
        self.held = places > 0                                                 # (6, m, m, m): the box's locations that hold strain
        self.count = max(int(self.held.sum()), 1)
        twice = torch.tensor([1.0, 1, 1, 2, 2, 2], dtype=torch.float64, device=fill.device)[:, None, None, None]   # each shear stands for two entries
        self.weight = (torch.where(self.held, places, torch.ones_like(places)) * twice).to(SOLVE)
        for d in range(1, 4):                                                  # along each axis: the differences whose locations all hold strain
            size = self.held.shape[d] - PRIOR_ORDER
            on = self.held.narrow(d, 0, size)
            for j in range(1, PRIOR_ORDER + 1):
                on = on & self.held.narrow(d, j, size)
            self._smooth.append(on)
        side = float(getattr(self.tf, 'voxel_scale', 1.0))
        self._scale, self._cell = self.smooth_sd * side ** PRIOR_ORDER, side ** 3
        if self._symbol is not None and self._symbol.shape[0] != self.held.shape[1]:
            self._symbol = None

    def refresh_body(self):
        """Takes the body from the fit's present volume fractions and moves the strain to the nearest one in equilibrium there, in the sense of the
        strain energy. Call it after the volume fractions have moved. Returns the move (RMS)."""
        self._make_body()
        return self._put_in_balance()

    def start(self):
        """Moves the fit's strain, which is at the voxel centres, to the voxel edges and into equilibrium, and makes the fit use this class's ray
        model and strain spread. Returns the move (RMS)."""
        tf = self.tf
        tf.E = from_centres(tf.E, tf.V[..., 0])
        tf.rays, tf.refresh_spread = self.rays, self.refresh_spread
        if compiled_fit.passes(tf) is not None:
            tf.fast.own_spread = lambda: self.microstrain
            if self.crystallites is not None:
                tf.fast.set_second_spread(lambda spacing, form: self.crystallites.laws(spacing))
        elif self.crystallites is not None:
            raise ValueError("the crystallites' size needs a fit with the compiled passes (compiled_fit.install)")
        return self._put_in_balance()

    def _put_in_balance(self):
        y = self._parts(self.tf.E) * self.held
        x, _ = self.balance.project(y, PROJECT_TOL, PROJECT_ITERS)
        self._set(x)
        return math.sqrt(float((x - y).pow(2).sum()) / self.count)

    # ---- the fit's strain (n, n, n, 1, 6) and the box's part of it as (6, m, m, m) in double precision
    def _parts(self, E):
        return E[self.box][..., 0, :].double().permute(3, 0, 1, 2)

    def _whole(self, x):
        out = torch.zeros_like(self.tf.E)
        out[self.box] = x.permute(1, 2, 3, 0)[..., None, :].to(out.dtype)
        return out

    def _set(self, x):
        self.tf.E = self._whole(x)
        self.tf.sync()

    # ---- the rays
    def _offset(self):
        if self._rays_of is not self.tf.proj:
            self._rays_of, self._offset_rays = self.tf.proj, OffsetRays(self.tf.proj, self.tf.w_ray)
        self._offset_rays.weights = self.tf.w_ray                              # new when the mounts turn
        return self._offset_rays

    def rays(self, V, E):
        """Returns each ray's path and its mean strain, as TomoFit.rays does, for a strain with the shears on the voxel edges."""
        W, U, trace = self._offset().fwd(V, E)
        if self.tf.anisotropic:
            U = torch.cat([U, trace], 1)
        return W.clamp_min(0), torch.where(W > tomo.EPS_W_MIN, U / W.clamp_min(tomo.EPS_W_MIN), torch.zeros_like(U))

    def centred(self):
        """Returns the fit's strain (n, n, n, 1, 6) at the voxel centres."""
        out = torch.zeros_like(self.tf.E)
        out[self.box] = to_centres(self.tf.E[self.box], self.held.permute(1, 2, 3, 0))
        return out

    def one_spread(self):
        """Returns the standard deviation of the one normal law that comes closest to the metal's own spread of strain, for the edge at the longest
        wavelength."""
        if self.crystallites is None:
            return self.microstrain
        return self.crystallites.one_width(self.microstrain, self.tf.fast.reflections(self.tf.fit.g)[0].max())

    def refresh_spread(self):
        """Sets each ray's spread of the strain along the beam, and its third moment when the fit uses it, from the strain at the voxel centres. The
        microstrain adds to the spread. It does nothing for the spread unless the fit uses it."""
        tf = self.tf
        if self.families is not None:
            self.families.refresh()
        if not getattr(tf, 'edge_spread', False):
            return
        E, fit = self.centred(), tf.fit
        sums = tf.proj.moments(tf.V[..., 0].contiguous(), E[..., 0, :].contiguous(), tf.w_ray[::tf.proj.rays_per_view])
        W = sums[:, :1]
        eps = torch.where(W > tomo.EPS_W_MIN, sums[:, 1:2] / W.clamp_min(tomo.EPS_W_MIN), torch.zeros_like(W))
        kept = fit.eps, fit.W                                                  # the spread's variance is that of one field, the centred one
        fit.eps, fit.W = eps.to(fit.eps.dtype), W.to(fit.W.dtype)
        try:
            tf._set_spread(sums[:, 2:3], sums[:, 3:4] if getattr(tf, 'edge_skew', False) else None)
        finally:
            fit.eps, fit.W = kept
        if self.microstrain:
            fit.eps_sd = (fit.eps_sd ** 2 + self.microstrain ** 2).sqrt() * (fit.W > 0)

    # ---- the prior
    def recentre(self, width=CENTRE_WIDTH):
        """Makes the smoothness prior charge only what the strain's second differences depart from a smoothed copy of their present values.

        The prior pulls the strain towards a smooth one, and this is a bias. Call this when the fit has come to rest, and then run the fit on until it rests
        again. The prior then no longer pulls on the patterns that are longer than the smoothing, so most of their bias goes. width is the standard deviation
        of the smoothing in voxels of a grid whose voxel_scale is 1. With width 0 the prior is centred on the strain itself, and then the noise grows."""
        x, self._centre = self._parts(self.tf.E), []
        width = width / float(getattr(self.tf, 'voxel_scale', 1.0))
        for k in range(3):
            apart, on = self._differences(x, k), self._smooth[k].double()
            if width:
                apart = on * blur(apart, width) / blur(on, width).clamp_min(torch.finfo(torch.float32).tiny)
            whole = torch.zeros_like(x)
            whole.narrow(k + 1, 0, apart.shape[k + 1]).copy_(apart)
            self._centre.append(self._whole(whole))                            # on the whole grid, because the box can change

    def _differences(self, x, k):
        return x.diff(dim=k + 1, n=PRIOR_ORDER) * self._smooth[k]

    def _departures(self, x, k):
        """Returns the differences that the prior charges: those of the strain x, less those that the last recentre kept. Differences with a location that
        held no strain at that time count in full."""
        out = self._differences(x, k)
        return out if self._centre is None else out - self._parts(self._centre[k]).narrow(k + 1, 0, out.shape[k + 1]) * self._smooth[k]

    def prior(self, x):
        """Returns the smoothness prior at the strain x (6, m, m, m)."""
        return self._cell * sum(float((tomo.TomoFit._qggmrf_rho(self._departures(x, k), self._scale) * self._smooth[k]).sum()) for k in range(3))

    def _prior_gradient(self, x):
        """The prior's gradient at x. It also sets the curvature of _prior_curvature, a quadratic bound of the prior that touches it at x."""
        apart = [self._departures(x, k) for k in range(3)]
        self._bounds = [(2 * self._cell * b_tilde_by_definition(d, self._scale, tomo.QGGMRF_P, tomo.QGGMRF_Q, tomo.QGGMRF_T)).to(SOLVE) for d in apart]
        return self._spread_back(x, [d * bound for d, bound in zip(apart, self._bounds)])

    def _prior_curvature(self, x):
        return self._spread_back(x, [self._differences(x, k) * self._bounds[k] for k in range(3)])

    @staticmethod
    def _spread_back(x, differences):
        """Returns the adjoint of the differences along the three axes, as an array like x."""
        out = torch.zeros_like(x)
        for k, d in enumerate(differences):
            for j, c in enumerate(tomo.DIFFERENCE_STENCILS[PRIOR_ORDER]):
                out.narrow(k + 1, j, d.shape[k + 1]).add_(d, alpha=c)
        return out

    def _prior_symbol(self):
        """The curvature of the squared differences for each spatial frequency of a periodic grid."""
        if self._symbol is None:
            n, on = self.held.shape[1], dict(device=self.held.device, dtype=torch.float64)
            f = torch.meshgrid(torch.fft.fftfreq(n, **on), torch.fft.fftfreq(n, **on), torch.fft.rfftfreq(n, **on), indexing='ij')
            self._symbol = sum((2 * torch.sin(math.pi * x)) ** (2 * PRIOR_ORDER) for x in f)
        return self._symbol

    # ---- the metric M, the strain energy's second derivative at each location
    def _unweigh(self, r):
        """M^-1 r."""
        s = r / (self.weight * 2 * self.mu)
        s[:3] -= self.lam / (2 * self.mu + 3 * self.lam) * s[:3].sum(0)
        return s * self.held

    def _power(self, x, p):
        """M^p x."""
        out = x * (self.weight * 2 * self.mu) ** p
        mean = x[:3].mean(0)
        out[:3] = self.weight[:3] ** p * ((2 * self.mu) ** p * (x[:3] - mean) + (3 * self.lam + 2 * self.mu) ** p * mean)
        return out * self.held

    # ---- the data
    def _ray_system(self):
        """The curvature (rays, k, k) and the gradient (rays, k) of the data loss for each ray's path, strain sum and, with anisotropic elastic
        constants, trace sum."""
        tf, fit = self.tf, self.tf.fit
        tf.refresh_spread()
        fit.refresh_open_beam()
        tf._sync_if_needed()
        if compiled_fit.passes(tf) is not None:
            s = tf.fast.ray_system()
            fit.remember_data_loss(s['loss'])
            return s['F'], s['G']
        cache, k = fit._state(fit.g), 3 if tf.anisotropic else 2
        G = torch.zeros(fit.P, k, device=fit.device, dtype=torch.float64)
        F = torch.zeros(fit.P, k, k, device=fit.device, dtype=torch.float64)
        losses = []
        for sl in fit.chunks():
            G[sl], F[sl] = fit.ray_system(sl, cache, deviance=losses)
        fit.remember_data_loss(tomo.all_sum_float(float(sum(losses)), fit.device))
        return F.float(), G.float()

    def _to_strain(self, y):
        """The gradient with respect to the strain (6, m, m, m) from that with respect to the rays' sums (rays, k)."""
        return self._parts(self._offset().back(self.tf.V, y[:, 1:2], y[:, 2:3] if self.tf.anisotropic else None))

    def _curvature(self, F, d):
        """The data's Gauss-Newton curvature times d, plus the prior's."""
        _, U, trace = self._offset().fwd(self.tf.V, self._whole(d))
        z = torch.cat([torch.zeros_like(U), U] + ([trace] if self.tf.anisotropic else []), 1).to(F.dtype)
        return self._to_strain(torch.einsum('pab,pb->pa', F, z)).to(d.dtype) + self._prior_curvature(d)

    # ---- the step
    def _solve(self, F, g, iters):
        """The minimizer over the strains in equilibrium of the quadratic model with the gradient g and the curvature of F and the prior, by at most
        iters conjugate-gradient iterations. The preconditioner is the projection onto the equilibrium. It also divides each spatial frequency
        by the prior's curvature there. The vectors have the type SOLVE. Returns the direction in double precision and what the solve took."""
        info, g = dict(projections=0), g.to(SOLVE)

        def balanced(r):
            z, said = self.balance.project(self._unweigh(r), INNER_TOL, INNER_ITERS)
            info['projections'] += said['iters']
            return z

        r = -g * self.held
        z = balanced(r)
        data = dot(z, self._curvature(F, z) - self._prior_curvature(z))
        ratio = self._cell / self._scale ** 2 * dot(z, z) / data if data > 0 else 0.0            # the prior's curvature over the data's
        damp = (1 + ratio * self._prior_symbol()).to(SOLVE)

        def precondition(r):
            u = torch.fft.rfftn(self._power(balanced(r), 0.5), dim=(1, 2, 3))
            u = self._power(torch.fft.irfftn(u / damp, s=r.shape[1:], dim=(1, 2, 3)), -0.5)
            return self.balance.project(u, INNER_TOL, INNER_ITERS)[0]

        z = precondition(r)
        p, d, rz = z.clone(), torch.zeros_like(g), dot(r, z)
        first, it = rz, 0
        while it < iters and rz > SOLVED * first:
            q = self._curvature(F, p)
            pq = dot(p, q)
            if not pq > 0:
                break
            d, r = d + rz / pq * p, r - rz / pq * q * self.held
            new = precondition(r)
            beta = max(dot(r, new - z) / rz, 0.0)                 # the form that a preconditioner with rounded projections needs
            z, rz, p, it = new, dot(r, new), new + beta * p, it + 1
        info.update(iters=it, left=math.sqrt(max(rz, 0.0) / first) if first > 0 else 0.0)
        return self.balance.project(d.double(), PROJECT_TOL, PROJECT_ITERS)[0], info

    def step(self, iters=100):
        """Moves the strain once. iters is the most conjugate-gradient iterations of the solve. Returns the move (RMS) and the decrease of the data
        loss plus the prior. The attribute last holds more about the step."""
        tf, E = self.tf, self._parts(self.tf.E)
        F, G = self._ray_system()
        g = (self._to_strain(G) + self._prior_gradient(E)).to(SOLVE)
        d, info = self._solve(F, g, iters)
        slope, curve = dot(g, d), dot(d, self._curvature(F, d))
        before = float(tf.data_loss()) + self.prior(E)
        length = -slope / curve if curve > 0 else 1.0
        for _ in range(LINE_TRIES):
            after = float(tf.data_loss(tf.V, self._whole(E + length * d))) + self.prior(E + length * d)
            if after < before:
                break
            length *= LINE_SHRINK
        else:
            length, after = 0.0, before
        self._bounds = None
        if length:
            self._set(E + length * d)
        self.last = dict(length=length, decrease=before - after, promised=-(length * slope + 0.5 * length ** 2 * curve), **info)
        return length * math.sqrt(float(d.pow(2).sum()) / self.count), before - after

    # ---- the amplitude
    def _loss_at(self, E):
        """Returns a function of a factor s that sets the fit's strain to s E and returns the data loss there. Nothing is projected again, because
        each ray's mean strain and spread grow with s, and its third moment with s cubed. The microstrain stays."""
        tf, fit = self.tf, self.tf.fit
        eps, sd, third, own = fit.eps, fit.eps_sd, fit.eps_k3, self.microstrain ** 2

        def loss(s, value=True):
            tf.E = self._whole(s * E)
            fit.eps = s * eps
            if sd is not None:
                fit.eps_sd = (s ** 2 * (sd ** 2 - own).clamp_min(0) + own).sqrt() * (fit.W > 0)
            if third is not None:
                fit.eps_k3 = s ** 3 * third
            tf._mark_synced()
            return float(tf.data_loss()) if value else None
        return loss

    def refit_amplitude(self):
        """Multiplies the strain by the factor that minimizes the data loss alone, and returns the factor. The smoothness prior shrinks the strain, and
        this takes that part of its bias out. Call it after step(). Each round takes the data loss a little below and above the present
        amplitude and goes to the minimum of the parabola through the three values, if the loss is lower there. Once the loss's curvature has
        settled, most calls take one loss in place of three and do not check that the loss falls."""
        kept, tf = self._kept, self.tf
        tf.refresh_spread()
        if kept is not None and kept['calls'] < self.full_every - 1:
            return self._short_refit()
        self._kept, total, moves = None, 1.0, []
        for _ in range(ROUNDS):
            tf.refresh_spread()
            now, loss = float(tf.data_loss()), self._loss_at(self._parts(tf.E))
            tried = [(d, loss(1 + d)) for d in (-PROBE, PROBE)]
            move = parabola_minimum([tried[0], (0.0, now), tried[1]])
            curve = (tried[0][1] + tried[1][1] - 2 * now) / PROBE ** 2
            if move is None:                                                   # no minimum nearby: as far as a round goes, to the lower side
                move = math.copysign(MOST_CHANGE, tried[0][1] - tried[1][1])
            move = max(-MOST_CHANGE, min(MOST_CHANGE, move))
            tried.append((move, loss(1 + move)))
            move, least = min(tried, key=lambda t: t[1])
            if not least < now:
                move = 0.0
            loss(1 + move, value=False)
            total *= 1 + move
            moves.append(move)
            if abs(move) <= PROBE:
                break
        if len(moves) == 1 and abs(moves[0]) <= PROBE:
            before, self._curve = self._curve, curve
            if before is not None and curve > 0 and abs(curve - before) <= SETTLED * curve:
                self._kept = dict(calls=0, move=moves[0], curve=curve)
        self.last_amplitude = dict(factor=total, moves=moves, short=False)
        return total

    def _short_refit(self):
        """refit_amplitude with the curvature of the last full refit. A minimum past the probes makes a full refit in its place."""
        kept, tf = self._kept, self.tf
        kept['calls'] += 1
        now, loss = float(tf.data_loss()), self._loss_at(self._parts(tf.E))
        d = kept['move'] if abs(kept['move']) >= LEAST_PROBE else PROBE
        move = 0.5 * d - (loss(1 + d) - now) / (d * kept['curve'])
        if abs(move) > PROBE:
            loss(1.0, value=False)
            self._kept = None
            return self.refit_amplitude()
        loss(1 + move, value=False)
        kept['move'] = move
        self.last_amplitude = dict(factor=1 + move, moves=[move], short=True)
        return 1 + move
