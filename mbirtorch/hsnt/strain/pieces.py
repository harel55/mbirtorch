"""Pieces of one metal that meet at a sharp surface, such as a rod that was pressed into a block.

The strain jumps at that surface, and a voxel that the surface cuts holds two strains. A fit with one strain in a voxel has to smear the jump. When the shape of
the surface is known, each piece can have its own volume fractions and its own strain instead.

    pieces = cylinder(tf.V[..., 0], radius, axis, point)
    fits = split_pieces(tf, pieces)
    ...                                      # each fit gets its FastTraced projector with a cut
    link(fits)
    fit = SeveralMetalsFit(fits, [modulus] * len(fits), hold_volumes=True)
    settled = fit.run(report=print)
    strain = voxel_strain(fit.strain)

The place of the surface is not fitted. The data hardly tell a wrong surface from the right one, and a surface that is off by a voxel can cost all that the pieces
gain. Use pieces only when the surface is known to about half a voxel."""
import torch

from .balanced_strain import full_fraction
from .several_metals import split

POINTS = 8                 # cylinder: the points along each side of a voxel that find its share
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
