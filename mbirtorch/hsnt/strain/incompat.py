"""The incompatibility of a strain field on the voxel grid, inc E = curl x E x curl.

A strain field is compatible (it is the symmetric gradient of a displacement) exactly when its incompatibility is zero.
With free surfaces and no load, an elastic strain in equilibrium is zero exactly when its incompatibility is zero, so the
incompatibility is the source of residual stress (Kroner). TomoFit uses it as a strain prior (strain_prior='inc').

The derivatives are forward differences on the voxel grid. The second derivative d_k d_l is the forward difference along
k after the forward difference along l, and these commute. So inc(sym grad u) is zero to rounding for every displacement
u, when sym grad u is formed with the same forward differences (symmetric_gradient). A row of the incompatibility at
voxel i uses the voxels i to i + 2 along each axis. Strain tensors are (..., 6) in COMPONENTS order xx, yy, zz, xy, yz,
xz with tensor shears, on volume axes (y, x, z) as in TomoFit."""

import itertools

import torch

INC_NORM_WEIGHTS = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)   # |inc E|^2 of a symmetric tensor: each shear counts twice
VOLUME_AXIS = (1, 0, 2)                            # the volume axis of each physical axis x, y, z
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))   # the tensor index pair of each component
INC_STENCIL_REACH = 2                              # a row at voxel i uses voxels up to i + 2 along each axis


def _component(i, j):
    """The COMPONENTS index of the tensor entry (i, j)."""
    return _PAIRS.index((min(i, j), max(i, j)))


def _levi(i, j, k):
    """The Levi-Civita symbol."""
    return (i - j) * (j - k) * (k - i) / 2


def _inc_terms():
    """The terms of (inc E)_ij = sum e_ikm e_jln d_k d_l E_mn, as {(k, l): [(out, in, coefficient), ...]} with k <= l."""
    terms = {}
    for out, (i, j) in enumerate(_PAIRS):
        acc = {}
        for k, m, l, n in itertools.product(range(3), repeat=4):
            c = _levi(i, k, m) * _levi(j, l, n)
            if c:
                key = ((min(k, l), max(k, l)), _component(m, n))
                acc[key] = acc.get(key, 0.0) + c
        for ((kl, inp), c) in acc.items():
            if c:
                terms.setdefault(kl, []).append((out, inp, c))
    return terms


INC_TERMS = _inc_terms()


def _forward(x, axis, absolute):
    """The forward difference x[i + 1] - x[i] along a volume axis (periodic), or with absolute=True the sum
    x[i + 1] + x[i], which has the same stencil."""
    nxt = torch.roll(x, -1, axis)
    return nxt + x if absolute else nxt - x


def incompatibility(E, absolute=False):
    """inc E of the strain E (n, n, n, ..., 6), (n, n, n, ..., 6), periodic over the volume. With absolute=True every
    coefficient is replaced by its absolute value, so that a row is zero exactly when its stencil touches only zeros
    of a nonnegative E (incompatibility_rows uses it)."""
    out = torch.zeros_like(E)
    for (k, l), terms in INC_TERMS.items():
        inputs = sorted({i for _, i, _ in terms})
        d = _forward(_forward(E[..., inputs], VOLUME_AXIS[l], absolute), VOLUME_AXIS[k], absolute)
        for o, i, c in terms:
            out[..., o] += (abs(c) if absolute else c) * d[..., inputs.index(i)]
    return out


def _forward_T(y, axis):
    """The transpose of the forward difference along a volume axis (periodic): y[i - 1] - y[i]."""
    return torch.roll(y, 1, axis) - y


def incompatibility_T(Z):
    """The transpose of incompatibility (absolute=False) applied to Z (n, n, n, ..., 6)."""
    out = torch.zeros_like(Z)
    for (k, l), terms in INC_TERMS.items():
        inputs = sorted({i for _, i, _ in terms})
        g = torch.zeros(*Z.shape[:-1], len(inputs), device=Z.device, dtype=Z.dtype)
        for o, i, c in terms:
            g[..., inputs.index(i)] += c * Z[..., o]
        out[..., inputs] += _forward_T(_forward_T(g, VOLUME_AXIS[k]), VOLUME_AXIS[l])
    return out


def incompatibility_rows(inside):
    """(n, n, n, R, 6) bool: the rows of inc E whose stencil touches only voxels inside the material, per material
    (inside (n, n, n, R) bool). Rows whose stencil would pass the volume's high faces are left out."""
    outside = (~inside).to(torch.float64)[..., None].expand(*inside.shape, 6)
    rows = incompatibility(outside, absolute=True) == 0
    for d in range(3):
        n = rows.shape[d]
        rows.narrow(d, n - INC_STENCIL_REACH, INC_STENCIL_REACH).zero_()
    return rows


def symmetric_gradient(u):
    """The strain (n, n, n, 6) of the displacement u (n, n, n, 3) (components x, y, z), with the forward differences
    of incompatibility, so that incompatibility(symmetric_gradient(u)) is zero to rounding (use it in tests)."""
    g = [[_forward(u[..., a], VOLUME_AXIS[b], False) for b in range(3)] for a in range(3)]   # g[a][b] = d_b u_a
    return torch.stack([0.5 * (g[i][j] + g[j][i]) for (i, j) in _PAIRS], -1)
