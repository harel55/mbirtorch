"""The places of the scans and of the detector's chips in a strain fit, found together with the volume.

A scan (series) of a TomoFit has a mount: three rotations, three shifts and a channel offset. A detector made of several chips can also have each
chip displaced from its place on the detector's even grid. Placement takes Gauss-Newton steps on all of these. PlacementFollowers lets them follow a
step of the volume fractions, because a move of the volume's surface and a move of a scan can lower the loss together where neither does alone."""
import numpy as np
import torch

from .tomo import MOUNT_FD, MOUNT_MAX_STEP

DAMP = 1e-2             # the damping of a step, as a share of the curvature's diagonal
RIDGE = 1e-12           # the multiple of the identity that keeps the system regular
LINE_SHRINK = 0.5       # the line search: the factor between the tried step lengths
LINE_TRIES = 3          # ... and their number
ROTATIONS, ROW_SHIFT, OFFSET = (0, 1, 2), 5, 6      # places in a mount, the list of three rotations, three shifts and the offset
ONE_VIEW = ROTATIONS + (ROW_SHIFT,)                 # what moves in a scan of one view besides its offset
PROBED = ROTATIONS + (ROW_SHIFT, OFFSET)            # the moves whose derivatives are differences of the rays. The other moves are combinations of them


def _kind(k):
    """Returns the place in MOUNT_FD and MOUNT_MAX_STEP of the mount parameter k."""
    return 0 if k < 3 else 1 if k < 6 else 2


class Placement:
    """The mounts and chips of the BalancedStrain strain's fit, whose projector is traced.

    fixed lists the series whose rotations and shifts stay. The first series fixes the sample's frame, so it is among them by default. Every
    series' offset moves. In a series of one view, a shift along the beam is not seen and a shift across it is the offset, so only its rotations, its shift along
    the rows and its offset move. chips says how the detector's chips move: 'shared' gives them the same places in every series, 'series' gives each series its
    own, and None leaves them. The projector then needs set_chip_moves first. The chips' mean displacement stays, because a move
    of all chips together is a move of the scan.

    A step of the unknowns is a vector m of n numbers, in the order of names."""

    def __init__(self, strain, fixed=(0,), chips=None):
        if chips not in (None, 'shared', 'series'):
            raise ValueError(f"chips must be 'shared', 'series' or None, not {chips!r}")
        self.strain, self.tf, self.chips = strain, strain.tf, chips
        proj = self.tf.proj
        self.views = [part[1].V for part in proj.parts]
        self.names = [(s, k) for s in range(len(self.views)) for k in ((() if s in fixed else ONE_VIEW if self.views[s] == 1 else tuple(range(6))) + (OFFSET,))]
        self.side = 1
        if chips is not None:
            if proj.base_chip_moves() is None:
                raise ValueError('Placement: chips needs a projector with set_chip_moves')
            self.side = proj.base_chip_moves().shape[1]
        many = self.side ** 2
        if many > 1:                                         # a chip's unknowns are the moves of all chips but the first, less their mean
            self.names += [(None if chips == 'shared' else s, (c, axis)) for s in range(1 if chips == 'shared' else len(self.views))
                           for c in range(1, many) for axis in range(2)]
        self.n = len(self.names)
        self.cap = torch.tensor([MOUNT_MAX_STEP[_kind(k) if s is not None and np.isscalar(k) else 2] for s, k in self.names], dtype=torch.float64)
        self.scans = torch.tensor([np.isscalar(k) for _, k in self.names], device=self.tf.w_ray.device, dtype=torch.float64)      # one for a mount's unknowns
        self.slopes, self.chips_follow = None, True

    # ---- the derivatives
    def _chip_changes(self):
        """Returns the chips' displacements (series, chips, 2, n) that each unknown makes."""
        many = self.side ** 2
        out = np.zeros((len(self.views), many, 2, self.n))
        for i, (s, k) in enumerate(self.names):
            if not np.isscalar(k):
                c, axis = k
                for of in range(len(self.views)) if s is None else (s,):
                    out[of, :, axis, i] -= 1 / many
                    out[of, c, axis, i] += 1
        return out

    def refresh(self):
        """Makes the rays' derivatives with respect to the mounts and chips at the fit's present state. Call it before rays and back. It costs two
        projections for each of the five moves in PROBED, whatever the number of series."""
        tf, start = self.tf, self.state()
        device = tf.w_ray.device
        ends = []
        with torch.no_grad():
            for k in PROBED:                                 # every series moves at once, because a ray sees only its own series' mount
                h = MOUNT_FD[_kind(k)]
                pair = []
                for sign in (1, -1):
                    mounts = [list(m) for m in start[0]]
                    for m in mounts:
                        m[k] += sign * h
                    self.install((mounts, start[1]))
                    pair.append(self._ray_sums())
                ends.append((pair[0] - pair[1]) / (2 * h))
        self.install(start)
        self.slopes = torch.stack(ends, 2)                   # (rays, k, moves in PROBED)
        # Each unknown as a sum of the moves in PROBED, for every view and chip.
        many, pitch = self.side ** 2, tf.proj._pixel_pitch()
        chips = self._chip_changes()
        table, first = np.zeros((sum(self.views) * many, len(PROBED), self.n)), 0
        for s, count in enumerate(self.views):
            angles = np.asarray(tf.proj.parts[s][1].angles, float)
            block = table[first * many:(first + count) * many].reshape(count, many, len(PROBED), self.n)
            for i, (of, k) in enumerate(self.names):
                if of != s or not np.isscalar(k):
                    continue
                if k in PROBED:
                    block[:, :, PROBED.index(k), i] = 1.0
                else:                                        # a shift across the rotation axis moves the shadow along the channels
                    block[:, :, PROBED.index(OFFSET), i] = (-np.sin(angles) if k == 3 else np.cos(angles))[:, None]
            block[:, :, PROBED.index(ROW_SHIFT)] -= pitch * chips[s, :, 0]                       # a chip's move is the opposite move of the shadow
            block[:, :, PROBED.index(OFFSET)] -= pitch * chips[s, :, 1]
            first += count
        self.table = torch.as_tensor(table, device=device)
        of_ray = [tf.proj.chip_of_rays(s, self.side) + many * v for s, v in
                  ((s, v) for v, s in enumerate(s for s, count in enumerate(self.views) for _ in range(count)))]
        self.group = torch.as_tensor(np.concatenate(of_ray), device=device)
        self.chips_follow = True

    def _ray_sums(self):
        """Returns each ray's path, strain sum and, with anisotropic elastic constants, trace sum (rays, k), in double precision."""
        tf = self.tf
        out = self.strain._offset().fwd(tf.V, tf.E)
        return torch.cat(out[:3 if tf.anisotropic else 2], 1).double()

    def rays(self, m):
        """Returns the change (rays, k) of the rays' sums for the step m."""
        return torch.einsum('pak,pk->pa', self.slopes, (self.table @ m)[self.group])

    def back(self, y):
        """Returns the gradient (n,) with respect to a step of a function whose derivatives with respect to the rays' sums are y (rays, k). It is the
        adjoint of rays."""
        each = torch.zeros(self.table.shape[:2], device=y.device, dtype=self.slopes.dtype)
        each.index_add_(0, self.group, torch.einsum('pak,pa->pk', self.slopes, y.double()))
        return torch.einsum('gk,gkn->n', each, self.table)

    def curvature(self, F):
        """Returns the unknowns' curvature (n, n) for the rays' curvature F (rays, k, k)."""
        k = len(PROBED)
        each = torch.zeros(len(self.table), k, k, device=F.device, dtype=self.slopes.dtype)
        each.index_add_(0, self.group, torch.einsum('pak,pab,pbl->pkl', self.slopes, F.double(), self.slopes))
        return torch.einsum('gkn,gkl,glm->nm', self.table, each, self.table)

    def factor(self, curvature, damp):
        """Returns the Cholesky factor of the damped curvature."""
        diagonal = torch.diagonal(curvature)
        return torch.linalg.cholesky(curvature + torch.diag(damp * diagonal + RIDGE * (1 + diagonal.max())))

    def capped(self, m):
        """Returns the step m, shortened as a whole when one of its parts is longer than MOUNT_MAX_STEP allows."""
        most = float((m.abs() / self.cap.to(m)).max()) if len(m) else 0.0
        return m / max(most, 1.0)

    # ---- the fit's state
    def state(self):
        """Returns the mounts, a list of [three rotations (degrees), three shifts (voxels), offset (channels)] for each series, and the chips'
        displacements as set_chip_moves takes them, or None."""
        proj = self.tf.proj
        moves = proj.base_chip_moves()
        return ([list(turn) + list(shift) + [float(proj.offsets[s])] for s, ((_, _, shift, turn), _) in enumerate(proj.parts)],
                None if moves is None else moves.copy())

    def after(self, start, m):
        """Returns the state that the step m makes of the state start."""
        values = m.tolist()
        mounts = [list(one) for one in start[0]]
        for (s, k), value in zip(self.names, values):
            if s is not None and np.isscalar(k):
                mounts[s][k] += value
        moves = start[1]
        if self.side > 1:
            moves = moves + (self._chip_changes() @ np.asarray(values)).reshape(moves.shape)
        return mounts, moves

    def install(self, state):
        """Puts a state into the fit's projector and makes the rays' strain weights again. The fit's rays are then stale (TomoFit.sync)."""
        proj = self.tf.proj
        for s, mount in enumerate(state[0]):
            proj.set_mount(s, rot=mount[:3], shift=mount[3:6], offset=mount[6])
        proj.set_chip_moves(state[1])
        self.tf.refresh_weights()

    def _sync(self):
        """Makes the fit's rays again after install."""
        self.tf.sync()

    # ---- the step
    def step(self, damp=DAMP):
        """Moves the mounts and chips once, with the volume fractions, the strain and the spectra held. A line search on the data loss takes the step. The
        derivatives stay for a PlacementFollowers. Returns a dictionary: the step's length, the loss's decrease, and the error of each unknown
        that the counting noise leaves with everything else held (error)."""
        tf = self.tf
        F, G = self.strain._ray_system()
        self.refresh()
        curvature = self.curvature(F)
        m = self.capped(-torch.cholesky_solve(self.back(G)[:, None], self.factor(curvature, damp))[:, 0])
        error = torch.cholesky_inverse(self.factor(curvature, 0.0)).diagonal().sqrt()
        start, before, length = self.state(), float(tf.data_loss()), 1.0
        for _ in range(LINE_TRIES):
            self.install(self.after(start, length * m))
            self._sync()
            after = float(tf.data_loss())
            if after < before:
                return dict(length=length, decrease=before - after, error=error.tolist())
            length *= LINE_SHRINK
        self.install(start)
        self._sync()
        return dict(length=0.0, decrease=0.0, error=error.tolist())


class PlacementFollowers:
    """The mounts and chips of a Placement that follow a step of the volume fractions, eliminated from its Gauss-Newton system. placement.refresh must
    have run, though a few steps ago is near enough.

    With placement.chips_follow False, the chips stay and only the mounts follow. The next refresh sets it to True again.

    curve(z) applies the rays' curvature to a change z (rays, k) of the rays' sums, and G (rays, k) is the rays' gradient. Both may already hold the
    share of other followers (followers.GlobalFollowers). gradient is G once the mounts and chips have taken their best step, and own is what that step lowers
    the model by."""

    def __init__(self, placement, curve, G, damp=DAMP):
        self.placement, self.curve, self.G = placement, curve, G.double()
        self.moves = torch.ones_like(placement.scans) if placement.chips_follow else placement.scans
        unit = torch.eye(placement.n, device=G.device, dtype=torch.float64)
        M = torch.stack([self._back(curve(self._rays(e))) for e in unit], 1)
        M = 0.5 * (M + M.T)
        self.root = placement.factor(M, damp)
        self.system = self.root @ self.root.T
        g = self._back(self.G)
        m = self._solve(g)
        self.own = 0.5 * float(g @ m)
        self.gradient = self.G - curve(self._rays(m))

    def _rays(self, m):
        return self.placement.rays(m * self.moves)

    def _back(self, y):
        return self.placement.back(y) * self.moves

    def _solve(self, b):
        return torch.cholesky_solve(b[:, None], self.root)[:, 0]

    def reduce(self, z):
        """Returns curve(z) with the mounts and chips at their best step for the change z."""
        y = self.curve(z)
        return y - self.curve(self._rays(self._solve(self._back(y))))

    def best(self, z):
        """Returns the best step of the mounts and chips for the change z of the rays' sums that the volume makes."""
        return -self._solve(self._back(self.G + self.curve(z)))

    def short(self, z, m):
        """Returns how much less the model falls when the mounts and chips take the step m in place of best(z)."""
        d = m - self.best(z)
        return 0.5 * float(d @ self.system @ d)
