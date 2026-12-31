"""GPU memory of a TomoFit: the number of items that each chunked loop takes at once, set from the free memory.

A chunked loop takes its default number of items when the GPU has room for them, and fewer when it does not. The
chunk size does not change the results, except for the rounding of sums that are taken chunk by chunk.
"""
import torch

from ..._memory_estimate import device_budget_bytes
from ._dist import all_min_int
from .model import _warn_once

HALF_MOST = 1e4               # HalfArray: the largest number over its scale. Half precision ends at 65504
HALF_ROWS = 2 ** 16           # ... and the rows that come back in single precision at once
CHUNK_MEMORY_SHARE = 0.5      # a chunked loop may use this share of the memory that is free when the loop starts
INT32_BYTES = 4               # the size of the pivot indices of an LU factorization


def chunk_items(device, bytes_per_item, default, agree=False, owner=None, what=None):
    """Returns the number of items that a chunked loop takes at once.

    On a GPU the number is the share CHUNK_MEMORY_SHARE of the free memory divided by bytes_per_item. It is at least 1
    and at most default. On a CPU it is default. With agree, every process takes the smallest number over the
    processes. Use agree when every process holds the loop's result in full, because the rounding of a batched GPU
    routine can change with the batch size. When the number is below default and what names the loop, a warning is
    issued once for owner."""
    default = int(default)
    device = torch.device(device)
    if device.type != 'cuda':
        return default
    free = device_budget_bytes(device)
    n = max(1, min(default, int(CHUNK_MEMORY_SHARE * free // max(1, int(bytes_per_item)))))
    if agree:
        n = all_min_int(n, device)
    if n < default and what is not None:
        _warn_once(owner, ('chunk', what),
                   f'{what} takes {n:,} items at a time in place of {default:,}, because the GPU has {free / 1e9:.2f} GB '
                   f'free and each item needs {bytes_per_item:,} bytes. The results are the same up to rounding, and the '
                   f'loop is slower. More free GPU memory or more GPUs restore the default.')
    return n


def texture_ray_bytes(elt, nt, no, nc):
    """Bytes per ray of the texture step's gathered harmonics (_texture_system's terms and spread). elt is the bytes
    per number, nt the number of textured materials, no the number of texture orders, and nc the number of texture
    coefficients."""
    return elt * (no * nc + nt * nc + nt * no)


def ray_sum_bytes(R, C):
    """Bytes per ray of the sum that builds the data's strain block (_data_strain_block), for R materials and C strain
    channels. The sum is taken in float64."""
    return 8 * (2 * C + 3 * R)


def invert_bytes(elt, R, C):
    """Bytes per spatial frequency of the inversion of the preconditioner's blocks (_invert_blocks): the sum with the
    added block, the inverse and the LU factors, for R materials, C strain channels and elt bytes per number."""
    return 3 * elt * R * C * C + INT32_BYTES * R * C


def host_slab_bytes(freqs, elt_inv, elt_f, R, C):
    """Bytes per plane of the preconditioner's inverse when it waits in host memory (low_memory): the plane's blocks on
    the GPU and the product with the residual's transform. freqs is the number of frequencies in a plane, and elt_inv
    and elt_f are the bytes per number of the inverse and of the transform."""
    return freqs * (elt_inv * R * C * C + 2 * elt_f * R * C)


class HalfArray:
    """An array (rows, a, b) of single precision numbers that is kept in half precision, for arrays that need no more than three digits. Each index of one of the
    axes 1 and 2 has a scale of its own, so numbers of very different units may stand next to each other. put() writes rows, and a slice of the array gives them
    back in single precision."""

    def __init__(self, shape, axis, device):
        self.half = torch.zeros(shape, dtype=torch.float16, device=device)
        self.shape, self.over = torch.Size(shape), [d for d in range(3) if d != axis]
        self.scale = torch.zeros([n if d == axis else 1 for d, n in enumerate(shape)], dtype=torch.float32, device=device)

    def put(self, rows, x):
        """Writes the rows x at the indices rows. The scales grow when x needs it."""
        most = x.abs().amax(self.over, keepdim=True)
        grow = most > HALF_MOST * self.scale
        if bool(grow.any()):
            new = torch.where(grow, most, self.scale)
            self.half *= torch.where(new > 0, self.scale / new.clamp_min(torch.finfo(new.dtype).tiny), torch.ones_like(new)).half()
            self.scale = new
        self.half[rows] = (x / torch.where(self.scale > 0, self.scale, torch.ones_like(self.scale))).half()

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        return self.half[rows].float().mul_(self.scale)

    def blocks(self):
        """Returns slices that cover the rows, with HALF_ROWS rows each."""
        return [slice(at, at + HALF_ROWS) for at in range(0, len(self), HALF_ROWS)]
