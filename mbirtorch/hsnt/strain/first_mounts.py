"""Finds the places from which a tomographic strain fit's scans start, from their images alone.

Only one thing must be known: how the sample was put on the rotation stage for each scan, as an order of the volume's axes and their signs.

The centre of mass of the shadow moves over the turns of a scan as a sine about the rotation axis' place on the detector, and its height stays. A
least-squares fit of the sine gives the axis' offset and the place of the centre of mass in the scan's own frame. The centre of mass is the same point of the
sample in every scan, so it gives the shifts between the scans.

The scans' small rotations against each other come next. The sample's attenuation is reconstructed from the other scans, and the scan's rotation, shift and
offset move until the images of this volume agree with the scan's own. A strain fit that moves its volume and its mounts in turns finds such rotations far too
slowly, because its volume follows the wrong mounts.

A detector made of several chips can hold them a part of a pixel off the even grid. Chips whose upper and lower halves lie apart along the channels look
like a turned scan. So the chips' places are found together with the scans' places.

    scans = [ScanImages(attenuation_images(T), angles, perm, signs) for ...]
    first = find_mounts(scans, chips=(2, 2))
    series = [(mount, scan.angles) for mount, scan in zip(first.mounts, scans)]        # for tomo.DetectorSubRays, with first.offsets"""
import warnings
from typing import NamedTuple

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial.transform import Rotation

FRAME_TURN = (0.4, 0.4, 0.3)  # degrees: the turn of the volume against the first scan. Without it, a whole row of that scan's rays passes from one voxel layer to
                              # the next at the same place, where the loss jumps and a fit of the mounts can get stuck
LEAST_T = 1e-3                # the least transmission taken into the logarithm
SHADOW = 0.1                  # a pixel belongs to the shadow when its path is above this share of the longest one ...
MARGIN = 2                    # ... or when it lies within this many pixels of such a pixel
LONGEST = 99.0                # the percentile of the paths that counts as the longest one
SMOOTH = 3                    # the pixels a side over which an image is averaged before its shadow is found
ROUNDS = 10                   # the most times that every scan is registered to the others
FIRST_ITERS, LATER_ITERS = 30, 10          # iterations of the reconstruction in the first round, and in the later ones, which start from the last volume
MOVES = 6                     # the most steps of a scan's registration in one round
STEP_DEG, STEP_PX = 0.2, 0.1  # the changes of the rotations, and of the shifts and offsets, that give the derivatives
FIRST_DAMPING, MOST_DAMPING, DAMPING_FACTOR = 1e-6, 1e3, 10        # the registration's damping: its start, its end, and its change from try to try
SMALL = 1e-4                  # a step that lowers the difference by less than this share is the last one
SETTLED_DEG, SETTLED_PX = 0.01, 0.01       # the registration ends when no scan and no chip moves by more in a round
BLUR = 1.0                    # the standard deviation in pixels of the smoothing before images are compared. A pixel averages over its area, and a ray through
                              # its middle does not
SINE_OUTLIER, SINE_FITS = 5.0, 5           # a view whose centre lies this many typical deviations off the sine is left out of it, in this many fits at most
VIEW_OUTLIER = 10.0           # a view whose image differs from the volume's by this many times the usual is bad
REACH = 0.9                   # a ray's points lie within this many times the volume's width of the middle, so that a ray from any side passes it all
POINTS_AT_ONCE = 1 << 25      # the points of rays that are computed at a time


class ScanImages(NamedTuple):
    """The images of one scan. paths (views, rows along the rotation axis, channels) holds each pixel's mean attenuation, NaN for views without data, and
    angles the turns in radians. perm and signs say how the sample stood on the stage, as in tomo.DetectorSubRays: the scan's axis k is the volume's axis
    perm[k] times signs[k]."""
    paths: np.ndarray
    angles: np.ndarray
    perm: tuple
    signs: tuple


class FirstMounts(NamedTuple):
    """What find_mounts returns. mounts holds (perm, signs, shift, rotation in degrees) for each scan, and offsets the rotation axes' offsets in channels.
    chip_moves (chips along the rows, along the channels, 2) holds the chips' displacements in pixels as nvrtc_trace.FastTraced.set_chip_moves takes them for a series.
    bad_views holds for each scan the views that do not fit the others. settled says whether the search came to rest."""
    mounts: list
    offsets: list
    chip_moves: np.ndarray
    bad_views: list
    settled: bool


def attenuation_images(T):
    """Returns each pixel's attenuation, the mean of -log(transmission) over the last axis of T."""
    return -np.log(np.clip(np.asarray(T, float), LEAST_T, None)).mean(-1)


def _shadow_level(image):
    return SHADOW * np.percentile(image, LONGEST)


def _centres(p):
    """Returns the shadow's centre of mass in every image of p, as rows and channels. It is NaN for a view without data."""
    out = np.full((len(p), 2), np.nan)
    r, c = np.mgrid[:p.shape[1], :p.shape[2]]
    for v, image in enumerate(p):
        if np.isfinite(image).all():
            smooth = ndimage.uniform_filter(image, SMOOTH)
            on = ndimage.binary_dilation(smooth > _shadow_level(smooth), iterations=MARGIN)
            w = np.where(on, image - np.median(image[~on]), 0.0)
            out[v] = (w * r).sum() / w.sum(), (w * c).sum() / w.sum()
    return out


def centre_of_mass(p, angles, n=None):
    """Returns the rotation axis' offset in channels and the centre of mass (3,) in the scan's own frame, from the detector's middle, and the views whose
    shadow lies off the sine that the others follow. n is the detector's number of rows, when the images p hold only the first ones."""
    at = _centres(p) - ((n or p.shape[1]) - 1) / 2
    A = np.stack([np.ones(len(angles)), -np.sin(angles), np.cos(angles)], 1)
    use = np.isfinite(at).all(1)
    for _ in range(SINE_FITS):
        x = np.linalg.lstsq(A[use], at[use, 1], rcond=None)[0]
        off = np.hypot(at[:, 1] - A @ x, at[:, 0] - np.median(at[use, 0]))
        now = off <= max(SINE_OUTLIER * np.nanmedian(off), 1e-6)
        if (now == use).all():
            break
        use = now
    return float(x[0]), np.array([x[1], x[2], at[use, 0].mean()]), set(np.nonzero(~use)[0].tolist())


class _Mount(NamedTuple):
    perm: tuple
    signs: tuple
    shift: np.ndarray
    rot: np.ndarray
    offset: float

    def matrix(self):
        """The map (3, 3) from the scan's own frame to the volume's."""
        M = np.zeros((3, 3))
        M[list(self.perm)] = np.asarray(self.signs, float)[:, None] * Rotation.from_rotvec(self.rot, degrees=True).as_matrix()
        return M

    def moved(self, d):
        """The mount after the move d: three turns in degrees after its own rotation, three shifts and the offset."""
        R = Rotation.from_rotvec(d[:3], degrees=True) * Rotation.from_rotvec(self.rot, degrees=True)
        return self._replace(rot=R.as_rotvec(degrees=True), shift=self.shift + d[3:6], offset=float(self.offset + d[6]))


def _from_centres(scans, rows, frame_turn):
    """Returns the scans' mounts from their centres of mass, and each scan's views off the sine. The first scan has no shift."""
    turn, mounts, odd, mass = Rotation.from_rotvec(frame_turn, degrees=True).as_matrix(), [], [], None
    for scan in scans:
        offset, own, off = centre_of_mass(scan.paths[:, :rows], scan.angles, scan.paths.shape[1])
        A = _Mount(scan.perm, scan.signs, np.zeros(3), np.zeros(3), 0.0).matrix()
        m = _Mount(tuple(scan.perm), tuple(scan.signs), np.zeros(3), Rotation.from_matrix(A.T @ turn @ A).as_rotvec(degrees=True), offset)
        M = m.matrix()
        mass = M @ own if mass is None else mass
        mounts.append(m._replace(shift=own - M.T @ mass))
        odd.append(off)
    return mounts, odd


class _Scan:
    """A scan's images as line integrals through a volume of the images' size. The images are smoothed by BLUR, and their level beside the sample is
    taken off. moves (chips, 2) holds the chips' displacements, row by row."""

    def __init__(self, scan, rows, chips, device):
        p, n = np.asarray(scan.paths, float), scan.paths.shape[1]
        if p.shape[2] != n:
            raise ValueError(f'find_mounts needs square images, not {n} rows of {p.shape[2]} channels')
        beside = [q[ndimage.uniform_filter(q, SMOOTH) < _shadow_level(q)] if np.isfinite(q).all() else q[:0] for q in p]
        air = np.array([np.median(q) if q.size else 0.0 for q in beside])
        on = dict(dtype=torch.float32, device=device)
        self.device, self.angles, self.n, self.bad = device, np.asarray(scan.angles, float), n, {v for v, q in enumerate(beside) if not q.size}
        self.rows = n if rows is None else rows
        self.leave_out()
        place = torch.arange(n, **on)
        self.weights = torch.exp(-0.5 * ((place[:, None] - place) / BLUR) ** 2) / (BLUR * (2 * np.pi) ** 0.5)       # beyond the image there is air
        self.p = self._smooth(torch.as_tensor(np.nan_to_num(p) - air[:, None, None], **on))
        first, second = (torch.arange(n, device=device) * k // n for k in chips)
        self.chip, self.moves = first[:, None] * chips[1] + second, np.zeros((chips[0] * chips[1], 2))
        self.along = torch.arange(-int(REACH * n), int(REACH * n) + 1, **on)
        size = max(POINTS_AT_ONCE // (n * n * len(self.along)), 1)
        self.parts = [slice(k, k + size) for k in range(0, len(p), size)]

    def leave_out(self, more=()):
        """Makes every view count but the bad ones and those in more."""
        self.counts = torch.ones(len(self.angles), self.n, 1, dtype=torch.float32, device=self.device)
        self.counts[:, self.rows:] = 0
        self.counts[sorted(self.bad | set(more))] = 0

    def _smooth(self, images):
        return self.weights @ images @ self.weights

    def views(self, volume, mount, part):
        """The smoothed images (views, rows, channels) of volume (n, n, n) at the views of the slice part."""
        n, c, angles = self.n, (self.n - 1) / 2, self.angles[part]
        M, zero = mount.matrix(), np.zeros(len(angles))

        def on(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=volume.device)
        beam = on(np.stack([np.cos(angles), np.sin(angles), zero], 1) @ M.T)
        across = on(np.stack([-np.sin(angles), np.cos(angles), zero], 1) @ M.T)
        place, moves = torch.arange(n, dtype=torch.float32, device=volume.device) - c, on(self.moves)[self.chip]
        J, U = place[:, None] + moves[..., 0], place - mount.offset + moves[..., 1]
        start = J[..., None] * on(M[:, 2]) + U[..., None] * across[:, None, None] - on(M @ mount.shift)              # (views, rows, channels, 3)
        x = start[..., None, :] + self.along[:, None] * beam[:, None, None, None]
        at = (2 * x / (n - 1)).flip(-1)                                                                              # from -1 to 1, the last axis first
        seen = torch.nn.functional.grid_sample(volume[None, None], at.reshape(1, len(angles) * n, n, -1, 3), align_corners=True)
        return self._smooth(seen.reshape(len(angles), n, n, -1).sum(-1))

    def all(self, volume, mount):
        """The images of volume at all views, zero where the scan does not count."""
        return torch.cat([self.views(volume, mount, part) for part in self.parts]) * self.counts

    def data(self):
        return self.p * self.counts

    def back(self, images, mount, like):
        """The transpose of all, for a volume of the size of like."""
        total, images = torch.zeros_like(like), images * self.counts
        for part in self.parts:
            with torch.enable_grad():
                x = torch.zeros_like(like, requires_grad=True)
                total += torch.autograd.grad((self.views(x, mount, part) * images[part]).sum(), x)[0]
        return total


def _dot(a, b):
    return float((a.double() * b.double()).sum())


def _reconstruct(scans, mounts, start, iters):
    """Returns the volume whose images agree best with those of the scans, by conjugate gradients for the least squares from the volume start."""
    def ahead(x):
        return [s.all(x, m) for s, m in zip(scans, mounts)]

    def back(images):
        return sum(s.back(q, m, start) for s, m, q in zip(scans, mounts, images))
    x, left = start.clone(), [s.data() - q for s, q in zip(scans, ahead(start))]
    r = back(left)
    d, now = r.clone(), _dot(r, r)
    for _ in range(iters):
        if not now > 0:
            break
        Ad = ahead(d)
        a = now / sum(_dot(q, q) for q in Ad)
        x, left = x + a * d, [q - a * w for q, w in zip(left, Ad)]
        r = back(left)
        last, now = now, _dot(r, r)
        d = r + now / last * d
    return x


def _apart(many):
    """Returns the map (2 many, 2 many - 2) from the chips' unknowns to their displacements, whose mean is zero, because a common one is a move of the scan."""
    return np.kron(np.eye(many)[:, 1:] - 1.0 / many, np.eye(2))


def _register(scan, mount, volume):
    """Moves a scan's mount and the chips until the images of volume agree best with the scan's own, by damped Gauss-Newton steps. Returns the mount, and what this
    scan alone says of the chips: their unknowns and the unknowns' information, with the mount free."""
    apart, data = _apart(len(scan.moves)), scan.data()
    size = np.array([STEP_DEG] * 3 + [STEP_PX] * (4 + apart.shape[1]))
    x = np.linalg.pinv(apart) @ scan.moves.ravel()

    def error(m, x):
        scan.moves = (apart @ x).reshape(-1, 2)
        return scan.all(volume, m) - data
    e = error(mount, x)
    now, damping = _dot(e, e), FIRST_DAMPING
    for _ in range(MOVES):
        ends = [[error(mount.moved(s * h[:7]), x + s * h[7:]) for s in (1, -1)] for h in np.diag(size)]
        D = torch.stack([(a - b).reshape(-1) / 2 for a, b in ends]).double()
        H, g = (D @ D.T).cpu().numpy(), (D @ e.reshape(-1).double()).cpu().numpy()
        value = np.inf
        while not value < now and damping < MOST_DAMPING:
            d = -np.linalg.lstsq(H + damping * np.diag(np.diag(H)), g, rcond=1e-10)[0] * size
            trial = mount.moved(d[:7]), x + d[7:]
            new = error(*trial)
            value = _dot(new, new)
            damping = damping / DAMPING_FACTOR if value < now else damping * DAMPING_FACTOR
        if not value < now:
            break
        (mount, x), e, last, now = trial, new, now, value
        if last - now < SMALL * last:
            break
    H = H / np.outer(size, size)
    return mount, x, H[7:, 7:] - H[7:, :7] @ np.linalg.pinv(H[:7, :7], rcond=1e-10) @ H[:7, 7:]


def _bad_views(scan, mount, volume):
    """Returns the numbers of the views whose images differ from those of volume by more than VIEW_OUTLIER times the usual."""
    off = (scan.all(volume, mount) - scan.data()).square().mean((1, 2)).sqrt().cpu().numpy()
    return {int(v) for v in np.nonzero(off > VIEW_OUTLIER * np.median(off[off > 0]))[0]} if (off > 0).any() else set()


@torch.no_grad()
def find_mounts(scans, chips=(1, 1), rows=None, frame_turn=FRAME_TURN, device='cuda'):
    """Returns the FirstMounts of the scans (a list of ScanImages). The first scan fixes the volume's frame, so it keeps its rotation and shift. chips says how many
    chips the detector has along its rows and its channels. Their displacements are the same in every scan. rows leaves out the detector rows from this one
    on, for example because the sample's holder shows there. frame_turn is the volume's turn against the first scan, a rotation vector in degrees along
    the volume's axes."""
    (mounts, odd), many = _from_centres(scans, rows, frame_turn), chips[0] * chips[1]
    data = [_Scan(scan, rows, chips, device) for scan in scans]
    for one, views in zip(data, odd):                                                        # these views count again once a volume can judge them
        one.leave_out(views)
    volume, places, settled = torch.zeros((data[0].n,) * 3, device=device), np.zeros((many, 2)), len(scans) == 1
    for k in range(0 if settled else ROUNDS):
        turn, push, said = 0.0, 0.0, []
        for s in range(1, len(scans)):
            rest = [i for i in range(len(scans)) if i != s and (k or i < s)]                 # in the first round only scans that have been registered
            volume = _reconstruct([data[i] for i in rest], [mounts[i] for i in rest], volume, LATER_ITERS if k else FIRST_ITERS)
            new, own, sure = _register(data[s], mounts[s], volume)
            said.append((own, sure))
            for one in data:
                one.moves = places
            old, mounts[s] = mounts[s], new
            turned = Rotation.from_rotvec(new.rot, degrees=True) * Rotation.from_rotvec(old.rot, degrees=True).inv()
            turn = max(turn, float(np.degrees(turned.magnitude())))
            push = max(push, float(np.abs(new.shift - old.shift).max()), abs(new.offset - old.offset))
        if many > 1:                                                                         # the scans' answers together, each with its own weight
            x = np.linalg.lstsq(sum(w for _, w in said), sum(w @ x for x, w in said), rcond=1e-10)[0]
            before, places = places, (_apart(many) @ x).reshape(many, 2)
            push = max(push, float(np.abs(places - before).max()))
            for one in data:
                one.moves = places
        volume, found_bad = _reconstruct(data, mounts, volume, LATER_ITERS), False
        for one, mount in zip(data, mounts):
            one.leave_out()
            more = _bad_views(one, mount, volume)
            one.bad, found_bad = one.bad | more, found_bad or bool(more)
            one.leave_out()
        if turn < SETTLED_DEG and push < SETTLED_PX and not found_bad:
            settled = True
            break
    if not settled:
        warnings.warn(f'find_mounts: the scans still moved after {ROUNDS} rounds. A fit can start from the places that it returns, but its own steps on the mounts then '
                      'have more to do. Check that the order and the signs of the axes are right for every scan.')
    return FirstMounts([(m.perm, m.signs, tuple(m.shift.tolist()), tuple(m.rot.tolist())) for m in mounts], [m.offset for m in mounts], places.reshape(*chips, 2),
                       [sorted(one.bad) for one in data], settled)
