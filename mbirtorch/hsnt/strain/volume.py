"""The volume step of a tomographic fit whose rays see the sample's surface as planes.

The rays of a FastTraced (nvrtc_trace) see each voxel at the sample's surface cut by a plane, and the planes come from the volume fractions. VolumeStep
makes that projector from the fit's volume fractions, and it moves the fractions with the strain held. The global parameters, the detector gain and,
with a Placement, the mounts and the detector's chips follow each step.

    strain = BalancedStrain(tf, smooth_sd=3e-4)
    volume = VolumeStep(strain)
    strain.start()
    for it in range(iterations):
        volume.step()
        strain.refresh_body()
        strain.step()"""
import math

import numpy as np
import torch

from . import compiled_fit
from .balanced_strain import full_fraction
from .geometry import directions_from_weights
from .nvrtc_trace import FastTraced
from .offset_grid import VolumeSlopes
from .placement import PlacementFollowers
from .raytrace import BOUNDARY_LEVEL, CUT_MIN, boundary_voxels

GROW = 1                # the rays see the voxels this many voxels from the material, so that it can grow
DIAGONAL_FLOOR = 1e-6   # the preconditioner's diagonal is at least this share of its largest entry
SOLVES = 3              # the solves at most, each without the voxels that the last one moved past a bound
LEAST_MOVE = 0.01       # every surface voxel may move at least this far in a step, in full voxels
TURN_SHRINK = 0.5       # a surface voxel whose change turns back may next move by this share of the change ...
TURN_GROW = 2.0         # ... and the limit of the other ones grows by this factor
LINE_SHRINK = 0.5       # the line search: the factor between the tried step lengths
ENOUGH = 0.25           # ... it stops at a trial that lowers the objective by at least this share of what the model says
GOOD = 0.75             # ... and above this share the next step starts from a longer trial
ROUNDING = 1e-7         # ... and it ends where the model promises less than this share of the objective


class VolumeStep:
    """The step on the volume fractions of the BalancedStrain strain's fit. The step minimizes the data loss, the density prior and the global penalties.

    The fit needs one material and a FastTraced projector. The step takes the number of point rays and group_paths from that projector, and it puts a
    projector with a cut in its place. edge_fill is the volume fraction from which the slope of an empty or full surface voxel is taken
    (RayTraced's slope_fill). placement (placement.Placement) lets the mounts and chips follow, once its refresh or step has run. curvature_every is the
    number of steps for which the followers keep their curvatures. A fit with the compiled passes (compiled_fit) makes them at every step. The solves take at
    most iters conjugate-gradient iterations each, and they end when the preconditioned residual's square falls below the share tol."""

    def __init__(self, strain, edge_fill=0.01, placement=None, curvature_every=5, tol=1e-2, iters=300):
        self.strain, self.tf, self.placement = strain, strain.tf, placement
        self.edge_fill, self.curvature_every, self.tol, self.iters = edge_fill, int(curvature_every), tol, int(iters)
        proj = self.tf.proj
        self._base, self._options = proj.base, dict(points=proj.points, group_paths=proj.group_paths)
        self._kept, self._age = None, 0
        self._rays_symbol = self._prior_symbol = None
        self._length, self._limit, self._last_change = 1.0, None, None
        self.last = {}
        self._use(self.projector(self.tf.V))

    # ---- the projector
    def _surface(self, V):
        """Returns the volume fraction of a full voxel and the voxels (n, n, n) at the material's surface."""
        full = full_fraction(self.tf, V)
        return full, boundary_voxels((V[..., 0].double() / full).clamp(0, 1).float())

    def projector(self, V, surface=None):
        """Returns the projector for the volume fractions V (n, n, n, 1). Only the surface's voxels are cut. Every other voxel counts as full or empty, and
        its volume fraction acts as a density. surface holds what _surface gives, when it is not V's own."""
        full, near = self._surface(V) if surface is None else surface
        v = V.detach()[..., 0]
        fill = (v.double() / full).clamp(0, 1).float()
        cut = torch.where(near, fill, (fill >= BOUNDARY_LEVEL).float())
        seen = torch.nn.functional.max_pool3d((v > 0).float()[None, None], 2 * GROW + 1, stride=1, padding=GROW)[0, 0] > 0
        even = v > full.to(v.dtype) * (1 + CUT_MIN)          # more material than a full voxel's changes evenly until the voxel is just full
        return FastTraced(self._base, cut=cut, support=seen, with_tangent=True, slope_fill=self.edge_fill, even=even, **self._options)

    def _use(self, proj, planes_of=None):
        """Gives the fit the projector proj. planes_of, the OffsetRays of another projector, lends its planes' directions."""
        self.tf.proj = proj
        if planes_of is not None:
            proj.hold_planes(planes_of.proj)
        rays = self.strain._offset()
        if planes_of is not None:
            for c, moved in rays.moved.items():
                moved.hold_planes(planes_of.moved[c])
        self._refresh()

    def _refresh(self):
        tf = self.tf
        tf.sync()
        tf.refresh_spread()

    # ---- the solve
    def _filter(self, rays, prior, free):
        """Returns the preconditioner of the solve, a function of the residual (n, n, n) and of the voxels that are free. rays and prior are the shares of
        the curvature's diagonal that come from the data and from the prior. The data determine a volume's coarse waves much better than its fine
        ones, so that conjugate gradients with the diagonal alone need more iterations on finer grids. The preconditioner divides each spatial frequency by
        the curvature that parallel rays all around the rotation axes give it, and by the prior's."""
        if self._rays_symbol is None:
            n, on = free.shape[0], dict(device=free.device, dtype=torch.float32)
            f = torch.stack(torch.meshgrid(torch.fft.fftfreq(n, **on), torch.fft.fftfreq(n, **on), torch.fft.rfftfreq(n, **on), indexing='ij'))
            directions = directions_from_weights(self._base.strain_weights())[:, [1, 0, 2]]                 # along the volume's array axes (y, x, z)
            ends = np.cumsum([0] + [part[1].V for part in self._base.parts])
            total = 0
            for a, b in zip(ends[:-1], ends[1:]):            # each scan's rotation axis is the direction that its rays do not have
                axis = torch.as_tensor(np.linalg.svd(directions[a:b])[2][-1], **on)
                across = (f.pow(2).sum(0) - torch.einsum('a,axyz->xyz', axis, f) ** 2).clamp_min(0).sqrt()
                total = total + (b - a) / across.clamp_min(0.5 / n)
            self._rays_symbol = total / torch.fft.irfftn(total, s=(n,) * 3)[0, 0, 0]           # the diagonal of its operator is 1
            self._prior_symbol = sum((2 * torch.sin(math.pi * x)) ** 2 for x in f) / 6
        diagonal = rays + prior
        share = float((prior / diagonal)[free].mean()) if bool(free.any()) else 0.0
        damp, root = (1 - share) * self._rays_symbol + share * self._prior_symbol, diagonal.rsqrt()

        def precondition(r, held):
            u = root * held
            return u * torch.fft.irfftn(torch.fft.rfftn((u * r).float()) / damp, s=r.shape).to(r.dtype)
        return precondition

    def _solve(self, curvature, g, free, precondition, x):
        """Solves curvature(x) = -g on the voxels free by conjugate gradients from the start x. Returns the solution and the iterations."""
        first = float((g * precondition(g, free)).sum())
        r = (-g - curvature(x) if bool(x.any()) else -g) * free
        z = precondition(r, free)
        d, rz, it = z.clone(), float((r * z).sum()), 0
        while it < self.iters and rz > self.tol * first:
            q = curvature(d) * free
            dq = float((d * q).sum())
            if not dq > 0:
                break
            x, r = x + rz / dq * d, r - rz / dq * q
            z = precondition(r, free)
            new = float((r * z).sum())
            d, rz, it = z + new / rz * d, new, it + 1
        return x, it

    def _direction(self, curvature, g, free, precondition, v, limit):
        """Returns the step (n, n, n) that minimizes the quadratic model on the voxels free, within the bounds of the volume fractions v and within limit
        of them, and what the solves took."""
        top = self.tf.v_max
        x, its = torch.zeros_like(g), 0
        for k in range(SOLVES):
            x, it = self._solve(curvature, g, free, precondition, x * free)
            its += it
            out = free & (((v <= 0) & (x < 0)) | ((v >= top) & (x > 0)))
            if k == SOLVES - 1 or not bool(out.any()):
                break
            free = free & ~out
        low, high = torch.maximum(-v, -limit), torch.minimum(top - v, limit)
        out = free & ((x < low) | (x > high))
        if bool(out.any()):                                  # these voxels stop at their limits, and the others adapt
            held = torch.where(out, torch.where(x < low, low, high), torch.zeros_like(x))
            rest = free & ~out
            x, it = self._solve(curvature, g + curvature(held), rest, precondition, x * rest)
            x, its = x * rest + held, its + it
        return torch.maximum(torch.minimum(x, high), low) * free, dict(iters=its, free=int(free.sum()), limited=int(out.sum()))

    # ---- the step
    def step(self):
        """Moves the volume fractions once. A line search on the true objective takes the step, and the surface planes keep their directions in its trials.
        The next step makes them again. Returns the move (RMS over the voxels that may move) and the decrease of the objective. The attribute last
        holds more about the step."""
        place = self.placement
        chips = place is not None and place.slopes is not None and place.side > 1 and place.chips_follow
        done = self._try(chips)
        if done is None:                                     # the loss can rise steeply where rays run along a face, which the chips' slopes do not show
            place.chips_follow = False
            done = self._try(False)
            self.last['chips_stayed'] = True
        return done

    def _try(self, chips):
        """step, once. It returns None, with the fit as it was, when the chips moved with the volume (chips) and the first trial failed."""
        tf, fit, strain, place = self.tf, self.tf.fit, self.strain, self.placement
        V = tf.V
        v = V[..., 0]
        surface = self._surface(V)
        full, near = surface
        self._use(self.projector(V, surface))
        fit.refresh_open_beam()
        block = compiled_fit.followers(tf, self._kept if self._age < self.curvature_every else None)
        self._kept, self._age = block.kept, 1 if block.fresh else self._age + 1
        F, G, data = block.system
        fit.remember_data_loss(data)
        before = data + tf._dens_prior_value(V) + block.penalty()
        F = F.double()

        def curve(z):                                        # the rays' curvature with the followers at their best
            return torch.einsum('pab,pb->pa', F, z) - block.cross_t(block.solve(block.cross(z)))
        G = G.double() - block.cross_t(block.solve(block.gradient))
        own = 0.5 * float(block.gradient @ block.solve(block.gradient))
        moved = PlacementFollowers(place, curve, G) if place is not None and place.slopes is not None else None
        if moved is not None:
            G, reduced, scans_own = moved.gradient, moved.reduce, moved.own
        else:
            reduced, scans_own = curve, 0.0
        start_rays = strain._offset()
        inside = (v >= 0) & (v < full) & near
        slopes = VolumeSlopes(start_rays, V, tf.E, (inside / full).to(v.dtype))

        def fwd(x):
            return torch.cat(slopes.fwd(x.to(v.dtype))[:F.shape[1]], 1).double()

        def back(y):
            return slopes.back(*y.to(v.dtype).split(1, 1))
        weights = tf._dens_wts(V)

        def prior(x):
            return tf.dens_lap(x[..., None], weights)[..., 0]
        g = back(G) + tf.dens_grad(V, weights)[..., 0]
        seen = tf.proj.support
        free = tf._free_density(V, g[..., None])[..., 0] & seen
        of_rays = slopes.tangent.with_q(1).back(F[:, 0, :1].to(v.dtype).contiguous())[..., 0]
        of_prior = tf.dens_diag(weights)
        of_prior = (of_prior[..., 0] if of_prior.dim() == 4 else of_prior).expand_as(of_rays)
        of_rays = of_rays.clamp_min(float((of_rays + of_prior)[free].max()) * DIAGONAL_FLOOR if bool(free.any()) else 1.0)
        if self._limit is None:
            self._limit, self._last_change = torch.full_like(v, float(tf.v_max)), torch.zeros_like(v)
        fill = v / full.to(v.dtype)
        limit = torch.minimum(torch.minimum(fill, (1 - fill).abs()).clamp_min(LEAST_MOVE) * full.to(v.dtype), self._limit)
        limit = torch.where(near, limit, torch.full_like(v, float(tf.v_max)))
        x, info = self._direction(lambda d: back(reduced(fwd(d))) + prior(d), g, free, self._filter(of_rays, of_prior, free), v, limit)

        # the line search
        followers, places = block.state(), None if moved is None else place.state()
        whole = None if moved is None else place.capped(moved.best(fwd(self._clamped(v, x, seen) - v)))
        trials = []

        def attempt(length):
            """Sets the fit to the share length of the step. Returns the length, the objective, the decrease over the model's, what the model says and the
            state."""
            new = self._clamped(v, length * x, seen)
            if moved is not None:
                place.install(places)                        # the slopes' projector follows the mounts, and the model is that of the start
            z = fwd(new - v)
            said = own * length * (2 - length) + scans_own - float((g * (new - v)).sum() + 0.5 * ((new - v) * prior(new - v)).sum()) - 0.5 * float((z * reduced(z)).sum())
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
            tf.V = new[..., None].contiguous()
            self._use(self.projector(tf.V, surface), start_rays)
            after = float(tf.data_loss()) + tf._dens_prior_value(tf.V) + block.penalty()
            trials.append((length, before - after, said))
            return length, after, (before - after) / said if said > 0 else math.inf, said, (tf.V, tf.proj, strain._offset(), state, to)
        best, length, passed = None, self._length, False
        while not passed:
            here = attempt(length)
            passed = here[1] < before and here[2] >= ENOUGH
            if not passed and len(trials) == 1 and chips:
                self._install((V, start_rays.proj, start_rays, followers, places), block)
                return None
            if here[1] < before and (best is None or here[1] < best[1]):
                best = here
            length *= LINE_SHRINK
            if here[3] <= ROUNDING * abs(before):            # the loss cannot tell a shorter step from none
                break
        if passed and len(trials) == 1:                      # longer steps may lower the objective further
            while best[0] < 1:
                here = attempt(min(1.0, best[0] / LINE_SHRINK))
                if here[1] >= best[1]:
                    break
                best = here
        if best is None:
            length, after, self._length = 0.0, before, 1.0
            self._install((V, start_rays.proj, start_rays, followers, places), block)
        else:
            length, after, share, _, state = best
            self._length = min(1.0, length / LINE_SHRINK) if share > GOOD else length
            self._install(state, block)
            change = tf.V[..., 0] - v
            turned = change * self._last_change < 0
            self._limit = torch.where(turned, TURN_SHRINK * change.abs(), TURN_GROW * limit).clamp_max(float(tf.v_max))
            self._last_change = change
        self.last = dict(length=length, decrease=before - after, trials=trials, **info)
        return math.sqrt(float(((tf.V[..., 0] - v).double().pow(2) * free).sum()) / max(int(free.sum()), 1)), before - after

    def _clamped(self, v, x, seen):
        """Returns the volume fractions v + x within their bounds, and zero where no ray sees them."""
        return (v + x).clamp(0, self.tf.v_max) * seen

    def _install(self, state, block):
        """Puts a state of the search back into the fit."""
        tf, strain = self.tf, self.strain
        V, proj, rays, followers, places = state
        block.install(followers)
        if places is not None:
            self.placement.install(places)
        tf.V, tf.proj = V, proj
        strain._rays_of, strain._offset_rays = proj, rays
        self._refresh()
