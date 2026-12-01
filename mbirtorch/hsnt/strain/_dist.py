"""Sums across processes for a fit whose rays are split over several GPUs (one process per GPU, torch.distributed).
Each process holds a share of the rays and a full copy of the volumes and global parameters; every sum over rays is
completed by these helpers. Without an initialized process group they do nothing."""
import numpy as np
import torch
import torch.distributed as dist


def active():
    """True when the rays are split over several processes."""
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def rank():
    return dist.get_rank() if active() else 0


def world():
    """Returns the number of processes that share the rays, which is 1 without a process group."""
    return dist.get_world_size() if active() else 1


def all_sum(t):
    """Sum a tensor over the processes, in place; returns it."""
    if active():
        dist.all_reduce(t)
    return t


def all_max(t):
    """Replaces a tensor by its elementwise largest value over the processes, in place, and returns it."""
    if active():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t


def all_sum_float(x, device):
    """Sum a Python number over the processes."""
    if not active():
        return x
    t = torch.tensor([float(x)], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return float(t)


def broadcast_objects(objs, src=0):
    """Give every process the Python objects of process src (a list, changed in place); returns it."""
    if active():
        dist.broadcast_object_list(objs, src=src)
    return objs


def all_gather_objects(obj):
    """Returns a list with every process's Python object obj, in the order of the processes. Without a process group
    the list holds obj alone."""
    if not active():
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def gather_rows(index, rows):
    """Returns the rows of all processes in the order of their global indices. index (n,) holds the global index of
    each of this process's rows (numpy integers), and rows (n, ...) holds the rows (a tensor). The result is a CPU
    tensor with every process's rows, sorted by their global index, and the sorted indices. Use it to give every
    process the same small subset of the rays, whatever the split."""
    parts = all_gather_objects((np.asarray(index, dtype=np.int64), rows.detach().cpu()))
    idx = np.concatenate([p[0] for p in parts])
    order = np.argsort(idx, kind='stable')
    return torch.cat([p[1] for p in parts])[torch.from_numpy(order)], idx[order]
