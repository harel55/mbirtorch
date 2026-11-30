"""Tests of mbirtorch.hsnt.strain.stressfn: strain from a stress function on the whole voxel grid."""
import pytest


def _body(n=24):
    import torch
    b = torch.zeros(n, n, n, dtype=torch.bool)
    b[4:20, 4:20, 4:20] = True
    b[10:14, 10:14, :] = False                       # a through hole: the map needs no special treatment for it
    return b


@pytest.mark.parametrize('diagonal', [False, True])
def test_stress_has_zero_divergence(diagonal):
    """The stress inc Phi has zero divergence, up to the error of the finite differences used to check it."""
    import torch
    from mbirtorch.hsnt.strain.stressfn import StressFunctionMap, AXIS_OF, SYM

    n = 24
    M = StressFunctionMap(_body(n), 6, 0.3, diagonal=diagonal)
    c = torch.randn(M.shape(), generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    sig = M.stress(c)
    div = torch.zeros(n - 2, n - 2, n - 2, 3, dtype=torch.float64)
    grad = 0.0
    for i in range(3):
        for j in range(3):
            ax = AXIS_OF[j]
            d = (sig[..., SYM[i][j]].narrow(ax, 2, n - 2) - sig[..., SYM[i][j]].narrow(ax, 0, n - 2)) / 2
            sl = [slice(1, n - 1)] * 3; sl[ax] = slice(None)
            div[..., i] += d[tuple(sl)]
            grad += float(d.abs().mean())
    assert float(div.abs().mean()) < 0.02 * grad


@pytest.mark.parametrize('diagonal', [False, True])
def test_adjoint_and_column_norms(diagonal):
    """adjoint is the transpose of apply, and column_norms gives each coefficient's squared column norm."""
    import torch
    from mbirtorch.hsnt.strain.stressfn import StressFunctionMap

    M = StressFunctionMap(_body(12), 3, 0.3, diagonal=diagonal)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(M.shape(), generator=g, dtype=torch.float64)
    y = torch.randn(12, 12, 12, 6, generator=g, dtype=torch.float64)
    a, b = float((M.apply(x) * y).sum()), float((x * M.adjoint(y)).sum())
    assert abs(a - b) < 1e-10 * abs(a)
    cols = M.column_norms(M.apply)
    for idx in ((0, 0, 0, 0), (3, 2, 4, 3), (5, 5, 5, 5)):
        idx = idx[:3] + (idx[3] % M.shape()[-1],)
        e = torch.zeros(M.shape(), dtype=torch.float64); e[idx] = 1
        assert abs(float((M.apply(e) ** 2).sum()) - float(cols[idx])) < 1e-10 * (1 + float(cols[idx]))


@pytest.mark.parametrize('diagonal', [False, True])
def test_normal_symbol(diagonal):
    """normal_symbol, applied by fft_apply, equals adjoint after apply for coefficients far from the grid's edges in a
    sample that fills the grid."""
    import torch
    from mbirtorch.hsnt.strain.stressfn import StressFunctionMap

    M = StressFunctionMap(torch.ones(40, 40, 40, dtype=torch.bool), 4, 0.3, diagonal=diagonal)
    m = M.m
    c = torch.zeros(M.shape(), dtype=torch.float64)
    c[m // 2 - 1:m // 2 + 2, m // 2 - 1:m // 2 + 2, m // 2 - 1:m // 2 + 2] = torch.randn(
        3, 3, 3, M.shape()[-1], generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    a, b = M.adjoint(M.apply(c)), M.fft_apply(M.normal_symbol(), c)
    assert float((a - b).abs().max()) < 1e-10 * float(a.abs().max())
