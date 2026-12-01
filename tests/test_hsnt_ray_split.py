"""Tests for the strain fit's rays split over processes (torch.distributed with the gloo backend on the CPU): the warm
start's streamed factorization gives the same spectra for any number of processes."""
import os
import tempfile

import numpy as np
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from mbirtorch.hsnt.denoise import _dehydrate_split

PIXELS, BINS, MATERIALS = 700, 40, 2      # the synthetic data's size
DOSE = 200.0                              # the open beam's counts per bin
SEED = 3
H_RTOL = 1e-4                             # the spectra agree to this relative difference (the W solves' tolerance)


def _data():
    """Return Poisson transmission data (PIXELS, BINS) from two nonnegative spectra and random maps."""
    rng = np.random.default_rng(SEED)
    k = np.linspace(0, 1, BINS)
    H = np.stack([0.5 + 0.4 * k, 1.0 - 0.6 * k ** 2])
    W = rng.uniform(0, 1.5, (PIXELS, MATERIALS))
    T = rng.poisson(DOSE * np.exp(-W @ H)) / DOSE
    return T.astype(np.float32)


def _worker(rank, world, init_file, out_file):
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world)
    try:
        T = _data()
        mine = np.arange(rank, PIXELS, world)                    # every world-th pixel
        W, H = _dehydrate_split(T[mine], MATERIALS, mine, device='cpu', open_beam=np.full(BINS, DOSE))
        if rank == 0:
            np.save(out_file, H)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('world', [2, 3])
def test_split_factorization_matches_one_process(world):
    """The streamed factorization split over 2 and 3 processes gives the spectra of the unsplit one."""
    T = _data()
    _, H1 = _dehydrate_split(T, MATERIALS, np.arange(PIXELS), device='cpu', open_beam=np.full(BINS, DOSE))
    with tempfile.TemporaryDirectory() as d:
        init_file, out_file = os.path.join(d, 'init'), os.path.join(d, 'H.npy')
        mp.spawn(_worker, args=(world, init_file, out_file), nprocs=world, join=True)
        Hn = np.load(out_file)
    np.testing.assert_allclose(Hn, H1, rtol=H_RTOL, atol=H_RTOL * float(np.abs(H1).max()))
