"""Pieces of one metal that meet at a sharp surface, such as a rod that was pressed into a block.

The strain jumps at that surface, and a voxel that the surface cuts holds two strains. A fit with one strain in a voxel has to smear the jump. When the shape of
the surface is known, each piece can have its own volume fractions and its own strain instead.

    pieces = cylinder(tf.V[..., 0], radius, axis, point)
    fits = split_pieces(tf, pieces)
    ...                                      # each fit gets its FastTraced projector with a cut
    link(fits)
    fit = SeveralMetalsFit(fits, [modulus] * len(fits), hold_volumes=True)
    settled = fit.run(report=print)
    strain = voxel_strain(fits)

The place of the surface is not fitted. The data hardly tell a wrong surface from the right one, and a surface that is off by a voxel can cost all that the pieces
gain. Use pieces only when the surface is known to about half a voxel."""
import torch

from .balanced_strain import full_fraction
from .several_metals import split

POINTS = 8                 # cylinder: the points along each side of a voxel that find its share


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
    each piece. All fits start with the spectrum of tf and without strain. options are those of several_metals.split."""
    if tf.V.shape[-1] != 1:
        raise ValueError(f'split_pieces takes a fit of one metal, not of {tf.V.shape[-1]}')
    if pieces.dim() != 4 or pieces.shape[:3] != tf.V.shape[:3]:
        raise ValueError(f'the pieces have the shape {tuple(pieces.shape)}, and the volume has {tuple(tf.V.shape[:3])}')
    full, fits = full_fraction(tf), []
    for r in range(pieces.shape[-1]):
        part = split(tf, **options)[0]
        part.V = pieces[..., r:r + 1].to(tf.V.dtype).contiguous()
        part.fit.W = part.proj.with_q(1).fwd(part.V).to(part.fit.W.dtype)
        part._mask, part.full_voxel = None, full                     # both belong to the whole sample. A small piece has too few full voxels to find its own level
        fits.append(part)
    return fits


def voxel_strain(fits):
    """Returns the mean strain of each voxel (n, n, n, 6) over the pieces that it holds. It is zero where there is no metal."""
    amount = torch.cat([tf.V for tf in fits], -1).double()
    strain = torch.stack([tf.E[..., 0, :] for tf in fits], -2).double()
    return (amount[..., None] * strain).sum(-2) / amount.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
