"""A strain that a metal's Bragg edges do not share, found during a tomographic strain fit.

A metal that has flowed keeps elastic strains that depend on how each grain stands to the direction of the flow. The grains that make one Bragg edge then
have a mean strain of their own, and the edges disagree about the strain. Without a place for it, this disagreement goes into the fit's strain.

For a cubic metal such a strain is, for the lattice planes hkl and the direction n, the sum over the degrees l of K_l(hkl) G_l(n). K_l is the crystal's
harmonic of degree l at the planes' normal, and G_l is a function of the direction. FamilyStrain finds the part with the crystal's degree 6 and the
angular degree 4. The parts with the crystal's degree 4 have the form of the metal's elastic response to a stress, so the data cannot tell them from the
fit's own strain. The part that is found has no mean stress and no mean strain, so it needs no balance of forces.

    families = FamilyStrain(strain)
    ...
    if fit_is_at_rest and it % 2 == 0:
        families.step()"""
import math

import numpy as np
import torch

from . import compiled_fit
from . import model as strain_model
from .tomo import EPS_W_MIN

CRYSTAL_DEGREE, ANGULAR_DEGREE = 6, 4
CELL = 2                    # voxels along each axis of a cell of the unknowns
START_SIZE = 10.0           # the prior's size at the start (microstrain)
START_LENGTH = 2.0          # the prior's length at the start (cells)
LEAST_SIZE = 0.1            # the smallest size of the prior (microstrain)
LEAST_LENGTH = 1.0          # the smallest length of the prior (cells). The largest is half the volume
LEAST_FILL = 0.5            # a voxel at least this full, against the metal's mean, holds metal
LEAST_KNOWN = 1.0           # the least number of unknowns that the data are taken to determine
MOST_CHANGE = 2.0           # the largest factor on the prior's size in one step
LENGTH_CHANGE = 0.3         # the largest change of the logarithm of the prior's length in one step
SOLVE_ITERS = 100           # the most conjugate-gradient iterations of a solve
SOLVE_TOL = 1e-2            # ... and the share of the first residual at which it stops
SMOOTH_TOL = 1e-4           # the same share for the solve with the prior alone
TRIES = 4                   # the lengths of a step that are tried ...
SHRINK = 0.25               # ... and the factor from one to the next


class FamilyStrain:
    """The strain that the edges do not share, for the BalancedStrain strain's fit. The fit needs the compiled passes (compiled_fit.install) and a cubic
    metal. The fit's ray model holds this strain from the start, when it is zero.

    The unknowns are nine harmonics of the direction in every cell of CELL voxels a side. They follow the volume, so nothing is assumed about the sample's
    shape. Each unknown is a random field that is expected to have a certain size, and to forget itself over a certain length: its correlation falls as
    exp(-distance / length). step() finds the size and the length as well, as the ones that make the data most probable. The attribute last holds more about
    the last step.

    Call step() only once the fit's own strain has come to rest (settled.Settled). While that strain still moves, its error goes into this one."""

    def __init__(self, strain):
        tf = strain.tf
        if compiled_fit.passes(tf) is None:
            raise ValueError('FamilyStrain needs a fit with the compiled passes (compiled_fit.install)')
        self.strain, self.tf, device = strain, tf, tf.V.device
        shape = tuple(tf.V.shape[:3])
        if any(n % CELL for n in shape):
            raise ValueError(f'FamilyStrain: the volume {shape} does not divide into cells of {CELL} voxels')
        material = tf.fit.M.mats[0]
        by_edge = torch.tensor(strain_model.cubic_k6(material['lattice'], [int(round(float(n))) for n in material['ns']]), dtype=torch.float32, device=device)
        if not bool(by_edge.any()):
            raise ValueError('FamilyStrain needs a cubic metal')
        self.crystal = by_edge / by_edge.abs().max()                           # how much of the strain each edge shows
        # The strains whose rays' equations step() takes: this one, and one that all edges share. The passes take three.
        self.columns = torch.stack([self.crystal, torch.ones_like(by_edge), torch.zeros_like(by_edge)], 1)
        self.cells = tuple(n // CELL for n in shape)
        self.x = torch.zeros(2 * ANGULAR_DEGREE + 1, *self.cells, dtype=torch.float32, device=device)      # the unknowns, in microstrain
        self.size, self.length, self.last = START_SIZE, START_LENGTH, {}
        self._made, self._random = None, torch.Generator(device).manual_seed(0)
        strain.families = self

    # ---- between the unknowns and the rays
    def _coefficients(self):
        """Returns the coefficients (views, 1, unknowns per cell) of the unknowns in what the rays see."""
        M = self.tf.fit.M
        if self._made is None or self._made[0] is not M.view_dirs:             # new when the mounts turn
            n = torch.as_tensor(M.view_dirs, dtype=torch.float64, device=self.x.device)
            self._made = M.view_dirs, strain_model.harmonics_l(n / n.norm(dim=1, keepdim=True), ANGULAR_DEGREE).float()[:, None]
        return self._made[1]

    def _rays(self, x):
        """Returns each ray's path times its mean of the unknowns x (rays, 1), in microstrain."""
        for axis in (1, 2, 3):
            x = x.repeat_interleave(CELL, axis)
        return self.tf.proj.combined_fwd(self.tf.V[..., :1].float() * x.movedim(0, -1), self._coefficients())

    def _back(self, y):
        """The transpose of _rays."""
        z = (self.tf.V[..., :1].float() * self.tf.proj.combined_back(y.float(), self._coefficients())).movedim(-1, 0)
        a, b, c = self.cells
        return z.reshape(len(z), a, CELL, b, CELL, c, CELL).sum((2, 4, 6))

    def by_edge(self):
        """Returns the strain that every edge shows on every ray besides the fit's own strain (rays, edges), in the model's order of the edges."""
        path = self.tf.proj.fwd(self.tf.V[..., :1].float())[:, :1]
        return 1e-6 * torch.where(path > EPS_W_MIN, self._rays(self.x) / path.clamp_min(EPS_W_MIN), torch.zeros_like(path)) * self.crystal

    def refresh(self):
        """Gives the fit's ray model the edges' strains for the present volume fractions and unknowns. BalancedStrain.refresh_spread calls it."""
        self.tf.fast.put_moves(self.by_edge() if bool(self.x.any()) else None)

    # ---- the prior
    def _metal(self):
        """Returns ones for the cells that hold metal and zeros for the others."""
        v = self.tf.V[..., 0].float()
        a, b, c = self.cells
        return (v > LEAST_FILL * (v * v).sum() / v.sum().clamp_min(1e-30)).reshape(a, CELL, b, CELL, c, CELL).any(5).any(3).any(1).float()

    @staticmethod
    def _bend(x, on, square):
        """Returns x minus square (in cells) times its Laplacian within the metal on. Nothing passes the metal's surface."""
        out = x
        for axis in (1, 2, 3):
            pair = on * torch.roll(on, -1, axis - 1)
            pair.index_fill_(axis - 1, torch.tensor([on.shape[axis - 1] - 1], device=on.device), 0.0)
            d = (torch.roll(x, -1, axis) - x) * pair * square
            out = out + torch.roll(d, 1, axis) - d
        return out

    def _stiffness(self):
        """Returns the factor of the prior's curvature. The curvature is this times the square of _bend."""
        return 1 / (8 * math.pi * self.size ** 2 * self.length ** 3)

    def _stiff(self, x, on):
        """Returns the prior's curvature times the unknowns x."""
        return self._bend(self._bend(x, on, self.length ** 2), on, self.length ** 2) * self._stiffness() * on

    # ---- the step
    def _solve(self, H, rhs, on, level):
        """Solves H x = rhs by conjugate gradients. The preconditioner is the prior on the whole grid plus level, the data's mean curvature. Returns x and
        the number of iterations."""
        waves = [2 * torch.sin(math.pi * f(n, device=rhs.device)) for f, n in zip((torch.fft.fftfreq, torch.fft.fftfreq, torch.fft.rfftfreq), self.cells)]
        k2 = sum(w ** 2 for w in torch.meshgrid(*waves, indexing='ij'))
        weight = 1 / ((1 + self.length ** 2 * k2) ** 2 * self._stiffness() + level)

        def ease(r):
            return torch.fft.irfftn(torch.fft.rfftn(r, dim=(1, 2, 3)) * weight, s=self.cells, dim=(1, 2, 3)) * on
        x, r = torch.zeros_like(rhs), rhs * on
        p = z = ease(r)
        now = first = _dot(r, z)
        used = 0
        while used < SOLVE_ITERS and now > SOLVE_TOL ** 2 * first and first > 0:
            Hp = H(p)
            a = now / _dot(p, Hp)
            x, r = x + a * p, r - a * Hp
            z = ease(r)
            last, now = now, _dot(r, z)
            p = z + now / last * p
            used += 1
        return x, used

    def _signs(self, on):
        """Returns random signs for the unknowns in the metal. Their products with a matrix estimate its trace."""
        return (torch.randint(0, 2, self.x.shape, device=on.device, generator=self._random).float() * 2 - 1) * on

    def _expect(self, data, H, on, level):
        """Moves the size and the length towards the ones that make the data most probable: one step of the fixed point for the size, and one of a gradient
        ascent for the length. data(x) is the data's curvature times x, and H(x) that curvature with the prior's. The traces come from one
        random vector. Returns how many unknowns the data determine."""
        z, square = self._signs(on), self.length ** 2
        u = data(self._solve(H, z, on, level)[0])
        known = max(_dot(z, u), LEAST_KNOWN)
        energy = _dot(self.x, self._stiff(self.x, on))                         # near known when the size is right
        w, r = torch.zeros_like(u), u.clone()                                  # w becomes the solution of _bend(w) = u
        p, first = r.clone(), _dot(r, r)
        now = first
        for _ in range(SOLVE_ITERS):
            if now <= SMOOTH_TOL ** 2 * first:
                break
            Ap = self._bend(p, on, square)
            a = now / _dot(p, Ap)
            w, r = w + a * p, r - a * Ap
            last, now = now, _dot(r, r)
            p = r + now / last * p
        bent = self._bend(self.x, on, square)
        curved = 4 * _dot(bent - self.x, bent) * self._stiffness()
        longer = 0.5 * ((_dot(z, u) - 4 * _dot(z, w)) - (curved - 3 * energy))      # the derivative of the evidence's logarithm by that of the length
        self.size = max(self.size * float(np.clip((energy / known) ** 0.5, 1 / MOST_CHANGE, MOST_CHANGE)), LEAST_SIZE)
        self.length = float(np.clip(self.length * math.exp(np.clip(2 * longer / known, -LENGTH_CHANGE, LENGTH_CHANGE)), LEAST_LENGTH, 0.5 * max(self.cells)))
        return known

    @torch.no_grad()
    def step(self):
        """Moves the strain by one damped Gauss-Newton step, and then the size and the length of its prior. The step uses only what the edges of a ray say
        against each other. The strain that all edges of a ray share is free in it, and the fit's own strain follows in its next step. Returns the change
        (microstrain, RMS over the metal), or zero when no step lowered the objective."""
        tf, fit, on, old = self.tf, self.tf.fit, self._metal(), self.x
        tf.refresh_spread()
        tf._sync_if_needed()
        noise = float(fit.dispersion) * float(fit.inflation)                   # the noise of neighbouring pixels goes together, and the unknowns are smooth
        system = tf.fast.ray_system(own=self.columns)
        F, G = system['F'] * (1e-12 / noise), system['G'] * (1e-6 / noise)     # the unknowns are in microstrain
        follow = F[:, 0, 1:2] / F[:, 1, 1:2].clamp_min(torch.finfo(F.dtype).tiny)      # a ray's shared strain follows by minus this times the unknowns' strain
        curve, slope = F[:, 0, :1] - follow * F[:, 1, :1], G[:, :1] - follow * G[:, 1:2]

        def data(x):
            return self._back(curve * self._rays(x * on)) * on

        def H(x):
            return data(x) + self._stiff(x, on)

        def prior(x):
            return 0.5 * _dot(x, self._stiff(x, on))
        z = self._signs(on)
        level = _dot(z, data(z)) / max(float(z.abs().sum()), 1.0)
        old = old * on
        d, used = self._solve(H, -(self._back(slope) * on + self._stiff(old, on)), on, level)
        path = fit.W[:, :1]
        shared = -follow * self._rays(d) * 1e-6 / torch.where(path > 0, path, torch.full_like(path, math.inf))
        start, share, value = system['loss'] / noise + prior(old), 1.0, None
        for _ in range(TRIES):
            self.x = old + share * d
            self.refresh()
            eps = fit.eps.clone()
            eps[:, :1] += share * shared.to(eps.dtype)
            value = tf.fast.data_loss(eps=eps) / noise + prior(self.x)
            if value < start:
                break
            share *= SHRINK
        else:
            self.x, share, value = old, 0.0, start
            self.refresh()
        fit._data_memo = None
        known = self._expect(data, H, on, level)
        self.last = dict(share=share, decrease=start - value, iterations=used, known=known, size=self.size, length=self.length * CELL)
        return share * math.sqrt(_dot(d, d) / max(float(on.sum()), 1.0))

    def summary(self):
        """Returns the RMS over the rays with metal of the strain that each edge shows besides the fit's own strain, in microstrain, by
        h^2 + k^2 + l^2."""
        size = 1e6 * self.by_edge()[self.tf.fit.W[:, 0] > EPS_W_MIN].double().pow(2).mean(0).sqrt()
        return {int(round(float(n))): float(x) for n, x in zip(self.tf.fit.M.mats[0]['ns'], size)}


def _dot(a, b):
    return float((a.double() * b.double()).sum())
