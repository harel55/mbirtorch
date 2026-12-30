"""Strain fields whose shears sit on the voxels' edges, and the rays through them.

On this grid the normal strains xx, yy, zz sit at the voxel centres. Each shear sits on the voxel edges along the axis that it does not name, so
the differences that give the forces and the strain of a displacement are all between neighbours (nvrtc_balance.FastBalance uses the same grid).
The arrays keep the shape (n, n, n, materials, 6) of TomoFit.E, with the components xx, yy, zz, xy, yz, zx. A shear's slot i along each of its two
axes means the edge between the voxels i and i + 1. Neighbours wrap around the grid's sides, so the body needs an empty margin.

    rays = OffsetRays(proj, weights)
    W, U, trace = rays.fwd(V, E)

from_centres and to_centres convert between this grid and a strain at the voxel centres."""
import torch

SHEAR_AXES = {3: (0, 1), 4: (0, 2), 5: (1, 2)}       # the array axes of the shears xy, yz and zx. The arrays are (y, x, z)
PATH_LEAST = 1e-4                                    # voxels. A ray with a shorter path through a shear's own cells keeps the plain sum


def edge_mean(x, c):
    """Returns the mean of x (n, n, n, ...) over the four voxels around each edge of the shear component c."""
    a, b = SHEAR_AXES[c]
    x = 0.5 * (x + torch.roll(x, -1, a))
    return 0.5 * (x + torch.roll(x, -1, b))


def edge_mean_T(y, c):
    """Returns the adjoint of edge_mean at y (n, n, n, ...), a value for each edge."""
    a, b = SHEAR_AXES[c]
    y = 0.5 * (y + torch.roll(y, 1, a))
    return 0.5 * (y + torch.roll(y, 1, b))


def _ratio(num, den):
    """num over den, and zero where den is zero."""
    return torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(num))


def from_centres(E, V):
    """Returns the strain on this grid from the strain E (n, n, n, 1, 6) at the voxel centres. V (n, n, n) holds the volume fractions. Each
    shear is the mean over the four voxels around its edge, weighted by their volume fractions."""
    out = E.clone()
    for c in SHEAR_AXES:
        out[..., 0, c] = _ratio(edge_mean(V * E[..., 0, c], c), edge_mean(V, c))
    return out


def to_centres(E, held):
    """Returns the strain at the voxel centres from the strain E (n, n, n, 1, 6) on this grid. held (n, n, n, 6) is True at the locations that
    hold strain. Each shear is the mean over the edges around the voxel that hold strain."""
    out = E.clone()
    for c in SHEAR_AXES:
        on = held[..., c].to(E.dtype)
        out[..., 0, c] = _ratio(edge_mean_T(E[..., 0, c] * on, c), edge_mean_T(on, c))
    return out


class OffsetRays:
    """The ray sums of a strain on this grid. proj is a RayTraced or FastTraced projector, and weights (rays, 6) holds each ray's factors on the
    strain's components (TomoFit.w_ray).

    The rays see each shear through a copy of the projector that is moved by half a voxel along the shear's two axes. The cells of those copies see
    a surface of their own, so a ray's path through them differs from its path W through the voxels. Each shear's sum is scaled by the ratio of
    the two paths. A uniform strain then gives every ray exactly that strain.

    The copies follow the projector's mounts by themselves. Make a new OffsetRays when the projector's cut changes."""

    def __init__(self, proj, weights):
        if not getattr(proj, 'traced', False):
            raise TypeError('OffsetRays needs a RayTraced projector')
        self.proj, self.weights = proj, weights
        self.moved = {}
        for c, axes in SHEAR_AXES.items():
            cut = None if proj.cut is None else edge_mean(proj.cut.double(), c).float()
            support = None if proj.support is None or cut is not None else edge_mean(proj.support.double(), c) > 0
            self.moved[c] = proj.moved([0.5 if a in axes else 0.0 for a in range(3)], cut=cut, support=support)

    def _path_ratio(self, W, own):
        return torch.where(own > PATH_LEAST, W / own.clamp_min(PATH_LEAST), torch.ones_like(W))

    def fwd(self, V, E):
        """Returns each ray's path W, its sum U of the strain along the beam and its sum of the strain's trace, each of shape (rays, 1). V (n, n, n,
        1) holds the volume fractions and E (n, n, n, 1, 6) the strain. U / W is the ray's mean strain along the beam."""
        e = E[..., 0, :]
        out = self.proj.with_q(4).fwd(torch.cat([V, V * e[..., :3]], -1).contiguous())
        W, sums = out[:, 0], [out[:, 1], out[:, 2], out[:, 3]]
        for c, p in self.moved.items():
            v = edge_mean(V[..., 0], c)
            shear = p.with_q(2).fwd(torch.stack([v * e[..., c], v], -1).contiguous())
            sums.append(shear[:, 0] * self._path_ratio(W, shear[:, 1]))
        sums = torch.stack(sums, -1)
        return out[:, :1], (sums * self.weights).sum(-1, keepdim=True), sums[:, :3].sum(-1, keepdim=True)

    def back(self, V, gU, gT=None):
        """Returns the gradient (n, n, n, 1, 6) with respect to the strain of a function whose derivatives with respect to fwd's U and trace are gU
        and gT (rays, 1). It is the adjoint of fwd at fixed volume fractions V (n, n, n, 1)."""
        g = gU * self.weights
        if gT is not None:
            g = torch.cat([g[:, :3] + gT, g[:, 3:]], 1)
        parts = list((self.proj.with_q(3).back(g[:, :3].contiguous()) * V).unbind(-1))
        W = self.proj.with_q(1).fwd(V.contiguous())[:, 0]
        for c, p in self.moved.items():
            v = edge_mean(V[..., 0], c)
            ratio = self._path_ratio(W, p.with_q(1).fwd(v[..., None].contiguous())[:, 0])
            parts.append(p.with_q(1).back((g[:, c] * ratio)[:, None].contiguous())[..., 0] * v)
        return torch.stack(parts, -1)[..., None, :]
