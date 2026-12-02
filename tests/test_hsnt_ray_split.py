"""Tests for the strain fit's rays split over processes (torch.distributed with the gloo backend on the CPU): the warm
start's streamed factorization gives the same spectra for any number of processes."""
import os
import tempfile

import numpy as np
import pytest
import torch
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


ROWS, COLS = 60, 8                        # the split product's matrix (rays x unknowns)
COPY_NOISE = 1e-3                         # each process's copy of the vector differs by this much (a GPU's rounding, magnified)


def _agree_worker(rank, world, init_file, out_file):
    """Each process holds every world-th row of A and its own copy of x. It writes the summed product A^T A x with and
    without agreeing x first, and process 0's value of a number that differs between processes."""
    from mbirtorch.hsnt.strain._dist import agree_, agree_float, all_sum
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world)
    try:
        rng = np.random.default_rng(SEED)
        A = torch.as_tensor(rng.standard_normal((ROWS, COLS)))
        x = torch.as_tensor(rng.standard_normal(COLS)) + COPY_NOISE * rank        # the processes' copies differ
        mine = A[rank::world]

        def product(v):
            return all_sum(mine.T @ (mine @ v))

        plain = product(x.clone())
        xa = x.clone(); agree_(xa)
        agreed = product(xa)
        xt = torch.as_tensor(rng.standard_normal((COLS, 2))).T + COPY_NOISE * rank    # a non-contiguous tensor
        agree_(xt)
        number = agree_float(1.0 + rank, 'cpu')
        np.savez(f'{out_file}{rank}.npz', plain=plain.numpy(), agreed=agreed.numpy(), xt=xt.numpy(), number=number)
    finally:
        dist.destroy_process_group()


def test_agree_gives_every_process_process_zeros_vector():
    """With the rays split, a sum of each process's product with its own copy of a vector is not the full product when
    the copies differ; after agree_, every process gets the full product with process 0's vector, and agree_float gives
    every process process 0's number (tomo: the volume, texture, coefficient and joint steps)."""
    world = 2
    rng = np.random.default_rng(SEED)
    A = rng.standard_normal((ROWS, COLS)); x0 = rng.standard_normal(COLS)
    full = A.T @ (A @ x0)                                                   # the product with process 0's vector
    with tempfile.TemporaryDirectory() as d:
        init_file, out = os.path.join(d, 'init'), os.path.join(d, 'out')
        mp.spawn(_agree_worker, args=(world, init_file, out), nprocs=world, join=True)
        res = [np.load(f'{out}{r}.npz') for r in range(world)]
    for r in res:
        np.testing.assert_allclose(r['agreed'], full, rtol=1e-12, atol=1e-12)
        assert float(r['number']) == 1.0
        np.testing.assert_array_equal(r['xt'], res[0]['xt'])
    assert np.abs(res[0]['plain'] - full).max() > 1e-6                     # without agreement the sum is off
