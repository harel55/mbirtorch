"""Pieces of one metal that meet at a sharp surface, such as a rod that was pressed into a block.

The strain jumps at that surface, and a voxel that the surface cuts holds two strains. A fit with one strain in a voxel has to smear the jump. When the shape of
the surface is known, each piece can have its own volume fractions and its own strain instead.

    pieces = cylinder(tf.V[..., 0], radius, axis, point)
    fits = split_pieces(tf, pieces)
    trace_pieces(fits, group_paths=True)     # after each fit's set_transmission_average
    link(fits)
    fit = SeveralMetalsFit(fits, [modulus] * len(fits), hold_volumes=True)
    settled = fit.run(report=print)
    strain = voxel_strain(fit.strain)

The place of the surface is not fitted. The data hardly tell a wrong surface from the right one, and a surface that is off by a voxel can cost all that the pieces
gain. Use pieces only when the surface is known to about half a voxel."""
import torch

from .balanced_strain import full_fraction
from .nvrtc_trace import FastTraced
from .raytrace import BOUNDARY_LEVEL, CUT_MIN, boundary_voxels, plane_cuts
from .several_metals import split

POINTS = 8                 # cylinder: the points along each side of a voxel that find its share
REACH = 3                  # the joint goes on past the sample's surface by this many voxels, for the planes of the voxels near it
HALF = 0.5                 # a voxel belongs to the sample, or whole to a piece, when it is filled more than this
SUM_TOL = 1e-3             # split_pieces: the largest difference between the pieces' sum and the sample, in volume fractions


def cylinder(volume, radius, axis, point):
    """Returns the volume fractions (n, n, n, 2) of what lies outside and inside a round cylinder that goes through the whole sample. They add up to volume
    (n, n, n), the volume fractions of the sample. radius is in voxels, axis is the cylinder's direction along the three axes of volume, and point is the
    index of any place on its middle line, with whole numbers at the centers of voxels."""
    device = volume.device
    axis, point = (torch.as_tensor(x, dtype=torch.float64, device=device) for x in (axis, point))
    axis = axis / axis.norm()
    index = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float64, device=device) for n in volume.shape], indexing='ij'), -1) - point
    offsets = (torch.arange(POINTS, dtype=torch.float64, device=device) + 0.5) / POINTS - 0.5
    share = torch.zeros(volume.shape, dtype=torch.float64, device=device)
    for offset in torch.cartesian_prod(offsets, offsets, offsets):
        x = index + offset
        share += (x ** 2).sum(-1) - (x @ axis) ** 2 < radius ** 2
    share = (share / POINTS ** 3).to(volume.dtype)
    return torch.stack([volume * (1 - share), volume * share], -1)


def split_pieces(tf, pieces, **options):
    """Returns one TomoFit for each piece of a sample of one metal. tf is a TomoFit of the whole sample, and pieces (n, n, n, pieces) holds the volume fractions of
    each piece. They must add up to the volume fractions of tf. All fits start with the spectrum of tf and without strain. After that each piece has its own
    spectrum and lattice parameter. options are those of several_metals.split."""
    if tf.V.shape[-1] != 1:
        raise ValueError(f'split_pieces takes a fit of one metal, not of {tf.V.shape[-1]}')
    if pieces.dim() != 4 or pieces.shape[:3] != tf.V.shape[:3]:
        raise ValueError(f'the pieces have the shape {tuple(pieces.shape)}, and the volume has {tuple(tf.V.shape[:3])}')
    off = float((pieces.sum(-1) - tf.V[..., 0]).abs().max())
    if off > SUM_TOL or float(pieces.min()) < 0:
        raise ValueError(f'the pieces must not be negative, and their sum must be the sample. It differs by up to {off:.3g} in a voxel')
    full, fits = full_fraction(tf), []
    for r in range(pieces.shape[-1]):
        part = split(tf, **options)[0]
        part.V = pieces[..., r:r + 1].to(tf.V.dtype).contiguous()
        part.fit.W = part.proj.with_q(1).fwd(part.V).to(part.fit.W.dtype)
        part._mask = None                                            # the mask of the whole sample does not fit a piece
        part.full_voxel = full                                       # a small piece has too few full voxels to find this level by itself
        part.is_piece = True
        fits.append(part)
    return fits


def _continued(share, body):
    """Returns the shares (n, n, n) with values also for the voxels up to REACH outside body, from their neighbours inside."""
    mean = lambda x: torch.nn.functional.avg_pool3d(x[None, None], 3, stride=1, padding=1)[0, 0]
    known, out = body.double(), share * body
    for _ in range(REACH):
        weight = mean(known)
        out = torch.where(known > 0, out, mean(out * known) / weight.clamp_min(CUT_MIN))
        known = (weight > 0).double()
    return out


def piece_cuts(pieces, full):
    """Returns, for each of the pieces (n, n, n, pieces), the cut and the planes (indices, normals, offsets) of its projector (RayTraced.give_planes). full is the
    volume fraction of a full voxel. With these planes the path lengths of the pieces add up to those of the whole sample for every ray. They do not when each
    projector finds its own planes, because a voxel where the joint meets the sample's surface has two planes."""
    V = pieces.double()
    whole = V.sum(-1)
    fill = (whole / full).clamp(0, 1)
    surface = torch.where(boundary_voxels(fill), fill, (fill >= BOUNDARY_LEVEL).double())
    at_surface, normals, offsets = plane_cuts(surface)
    body = fill > HALF
    shares = [_continued((v / whole.clamp_min(CUT_MIN)).clamp(0, 1), body) for v in V.unbind(-1)]
    holds = torch.stack([(s > CUT_MIN) & (s < 1 - CUT_MIN) for s in shares])
    joint, first = (holds.sum(0) == 2) & body & ~at_surface, holds.double().argmax(0)
    found = [plane_cuts(s) for s in shares]
    out = []
    for r, share in enumerate(shares):
        cut = torch.where(at_surface, surface, (share > HALF).double() * surface)
        on, n, o = at_surface.clone(), torch.zeros(*whole.shape, 3, dtype=V.dtype, device=V.device), torch.zeros_like(whole)
        n[at_surface], o[at_surface] = normals, offsets
        for p, (mask, theirs, off) in enumerate(found):              # two pieces use one plane from its two sides. It is the plane of the first one
            use, side = joint & mask & (first == p) & holds[r], 1.0 if p == r else -1.0
            n[use], o[use] = side * theirs[use[mask]], side * off[use[mask]]
            cut, on = torch.where(use, share, cut), on | use
        index = torch.nonzero(on.reshape(-1))[:, 0]
        out.append((cut, (index, n.reshape(-1, 3)[index], o.reshape(-1)[index])))
    return out


def trace_pieces(fits, **options):
    """Gives the fits of split_pieces the FastTraced projectors that link() needs, with the cuts and planes of piece_cuts. options are those of FastTraced."""
    full = float(full_fraction(fits[0]))
    for tf, (cut, planes) in zip(fits, piece_cuts(torch.cat([tf.V for tf in fits], -1), full)):
        tf.proj = FastTraced(tf.proj, cut=cut.float(), **options)
        tf.proj.give_planes(*planes)
        tf.edge_spread = tf.edge_skew = True
        tf.sync()


def voxel_strain(strain):
    """Returns the mean strain at the centers of the voxels (n, n, n, 6) over the pieces that they hold. strain is the JointStrain of the fit
    (SeveralMetalsFit.strain). The mean weighs each piece with its volume fraction. It is zero where no piece holds strain."""
    total = weights = 0
    for part in strain.parts:
        holds = torch.zeros(part.tf.V.shape[:3], dtype=torch.bool, device=part.tf.V.device)
        holds[part.box] = part.held[0]
        weight = (part.tf.V[..., 0].double() * holds)[..., None]
        total, weights = total + weight * part.centred()[..., 0, :].double(), weights + weight
    return total / weights.clamp_min(torch.finfo(torch.float64).tiny)
