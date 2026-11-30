"""Tests of mbirtorch.hsnt.strain.eigenstrain: the elastic strain of an eigenstrain on the voxel grid."""


def _box(n=12):
    import torch
    w = torch.zeros(n, n, n, dtype=torch.float64)
    w[2:10, 3:9, 2:11] = 1.0
    return w


def test_uniform_eigenstrain_is_stress_free():
    """A uniform eigenstrain over a free body only expands it: the elastic strain is zero."""
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap

    w = _box()
    M = EigenstrainMap(w, 0.29)
    es = torch.zeros(*w.shape, 6, dtype=torch.float64)
    es[..., 0], es[..., 3] = 1e-3, -4e-4
    assert float(M.apply(es * (w > 0)[..., None]).abs().max()) < 1e-9


def test_adjoint_matches_apply():
    """adjoint is the transpose of apply (to the solver's tolerance), and CoarseBasis.adjoint of CoarseBasis.apply."""
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap, CoarseBasis

    w = _box()
    M = EigenstrainMap(w, 0.3)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(*w.shape, 6, generator=g, dtype=torch.float64) * (w > 0)[..., None]
    y = torch.randn(*w.shape, 6, generator=g, dtype=torch.float64) * (w > 0)[..., None]
    a, b = float((M.apply(x) * y).sum()), float((x * M.adjoint(y)).sum())
    assert abs(a - b) < 1e-6 * abs(a)
    B = CoarseBasis(w.shape[0], 3)
    c = torch.randn(B.shape(), generator=g, dtype=torch.float64)
    z = torch.randn(*w.shape, 6, generator=g, dtype=torch.float64)
    assert abs(float((B.apply(c) * z).sum()) - float((c * B.adjoint(z)).sum())) < 1e-9


def test_inclusion_stress_balances():
    """A dilatational eigenstrain in a central inclusion: the inclusion is in compression and the surrounding shell
    carries the balancing tension, so the volume-weighted mean stress over the free body is near zero."""
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap
    from mbirtorch.hsnt.strain.tomo import TomoFit

    n = 14
    w = torch.zeros(n, n, n, dtype=torch.float64); w[2:12, 2:12, 2:12] = 1.0
    es = torch.zeros(n, n, n, 6, dtype=torch.float64); es[5:9, 5:9, 5:9, :3] = 1e-3
    M = EigenstrainMap(w, 0.3)
    e = M.apply(es)
    s = torch.stack(TomoFit._stress(e, 0.3), -1)
    tr_in = float(s[5:9, 5:9, 5:9, :3].sum(-1).mean())
    mean = s[w > 0].mean(0)
    assert tr_in < -1e-4
    assert float(mean.abs().max()) < 0.02 * abs(tr_in)


def test_stiffness_product_matches_energy_gradient():
    """The explicit stiffness product and eigenstrain forces equal the energy's gradient by automatic differentiation."""
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap

    w = _box()
    w[4:6, 4:6, 4:6] = 0.6
    M = EigenstrainMap(w, 0.3)
    g = torch.Generator().manual_seed(2)
    u = torch.randn(13, 13, 13, 3, generator=g, dtype=torch.float64)
    es = torch.randn(12, 12, 12, 6, generator=g, dtype=torch.float64)
    x = u.clone().requires_grad_(True)
    grad = torch.autograd.grad(M._energy(x, es), x)[0]
    explicit = M._K(u) - M.fine.ridge * u - M._force(es)
    assert float((explicit - grad).abs().max()) < 1e-10 * float(grad.abs().max())


def test_galerkin_coarse_level_matches_restricted_stiffness():
    """The multigrid's coarse level equals the restricted fine stiffness R K P, and a solve meets its tolerance."""
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap, _restrict, _prolong

    w = _box()
    w[4:6, 4:6, 4:6] = 0.0
    M = EigenstrainMap(w, 0.3, tol=1e-6)
    fine, coarse = M.levels[0], M.levels[1]
    g = torch.Generator().manual_seed(3)
    x = torch.randn(coarse.n + 1, coarse.n + 1, coarse.n + 1, 3, generator=g).to(fine.w.dtype)
    ref = _restrict(fine.K(_prolong(x)))
    assert float((coarse.K(x) - ref).norm()) < 1e-5 * float(ref.norm())
    es = torch.randn(12, 12, 12, 6, generator=g, dtype=torch.float64) * (w > 0)[..., None]
    f = M._force(es)
    u = M.solve(f, 'check')
    assert float((M._K(u) - f).norm()) <= 1e-6 * float(f.norm()) * 1.0001


def test_coarse_basis_column_norms_match_brute_force():
    """For a map local to each coefficient's support, the probed column norms equal the norms of each column."""
    import itertools
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import CoarseBasis
    basis = CoarseBasis(9, 2)
    w = torch.linspace(0.5, 2.0, 9 ** 3, dtype=torch.float64).reshape(9, 9, 9, 1)
    fn = lambda c: w * basis.apply(c)
    got = basis.column_norms(fn)
    want = torch.zeros(basis.shape(), dtype=torch.float64)
    for idx in itertools.product(*(range(k) for k in basis.shape())):
        e = torch.zeros(basis.shape(), dtype=torch.float64); e[idx] = 1
        want[idx] = (fn(e) ** 2).sum()
    assert torch.allclose(got, want, rtol=1e-10, atol=1e-12)


def test_grid_differences_adjoint():
    """The smoothness prior's difference operator and its transpose agree: <D c, g> = <c, D^T g>."""
    import torch
    from mbirtorch.hsnt.strain.tomo import _grid_differences, _grid_differences_adjoint
    gen = torch.Generator().manual_seed(0)
    c = torch.randn(5, 5, 5, 6, generator=gen, dtype=torch.float64)
    d = _grid_differences(c)
    g = torch.randn(d.shape, generator=gen, dtype=torch.float64)
    assert torch.allclose((d * g).sum(), (c * _grid_differences_adjoint(g, c.shape)).sum())



def test_speed_options_keep_the_solutions():
    """The elastic map's speed options (warm starts, the coarsest grid's direct solve, the fused multigrid, a float64
    preconditioner) give the same strains as the defaults to the solver's tolerance, and the fused grid transfers, the
    fused stencil and the dense coarse operator equal the plain ones."""
    import torch
    import mbirtorch.hsnt.strain.eigenstrain as eig

    w = _box()
    ref = eig.EigenstrainMap(w, 0.3, tol=1e-9)
    g = torch.Generator().manual_seed(4)
    es = [torch.randn(12, 12, 12, 6, generator=g, dtype=torch.float64) * (w > 0)[..., None] for _ in range(2)]
    es.append(es[0] + 0.01 * es[1])                          # a right-hand side near an earlier one
    want = [(ref.apply(e), ref.adjoint(e)) for e in es]
    L = ref.levels[-1]
    x = torch.randn(L.n + 1, L.n + 1, L.n + 1, 3, generator=g).to(L.S.dtype)
    Kx = L.K(x)
    assert float((L.dense().to(x.dtype) @ x.reshape(-1) - Kx.reshape(-1)).norm()) < 1e-5 * float(Kx.norm())
    xf = torch.randn(2 * L.n + 1, 2 * L.n + 1, 2 * L.n + 1, 3, generator=g, dtype=torch.float64)
    assert torch.allclose(eig._prolong(x.double(), True), eig._prolong(x.double(), False), atol=1e-12)
    assert torch.allclose(eig._restrict(xf, True), eig._restrict(xf, False), atol=1e-12)
    L.fused = True
    assert float((L.K(x) - Kx).norm()) < 1e-5 * float(Kx.norm())
    tol = 1e-6
    options = [dict(warm='none'), dict(warm='span'), dict(coarse_direct=True), dict(mg_dtype=torch.float64),
               dict(warm='none', coarse_direct=True, fused=True)]
    for kw in options:
        M = eig.EigenstrainMap(w, 0.3, tol=tol, **kw)
        for e, (ya, yt) in zip(es, want):
            assert float((M.apply(e) - ya).norm()) < 100 * tol * float(ya.norm()), kw
            assert float((M.adjoint(e) - yt).norm()) < 100 * tol * float(yt.norm()), kw


def test_cuda_graph_v_cycle():
    """On a GPU, the V-cycle replayed as a CUDA graph gives the same strains as the V-cycle run kernel by kernel."""
    import pytest
    import torch
    import mbirtorch.hsnt.strain.eigenstrain as eig
    if not torch.cuda.is_available():
        pytest.skip('needs a GPU')
    w = _box().cuda()
    g = torch.Generator(device='cuda').manual_seed(5)
    es = torch.randn(12, 12, 12, 6, generator=g, device='cuda', dtype=torch.float64) * (w > 0)[..., None]
    kw = dict(tol=1e-6, coarse_direct=True, fused=True, warm='none')
    plain, graph = eig.EigenstrainMap(w, 0.3, **kw), eig.EigenstrainMap(w, 0.3, graph=True, **kw)
    a, b = plain.apply(es), graph.apply(es)
    assert graph._graph
    assert float((a - b).norm()) <= 1e-10 * float(a.norm())
