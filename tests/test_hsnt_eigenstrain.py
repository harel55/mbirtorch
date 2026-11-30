"""Tests of mbirtorch.hsnt.strain.eigenstrain: the elastic strain of an eigenstrain on the voxel grid."""


def _box(n=12):
    import torch
    w = torch.zeros(n, n, n, dtype=torch.float64)
    w[2:10, 3:9, 2:11] = 1.0
    return w


def _small_box():
    """A smaller body (side 8), for the tests that run many elastic solves."""
    import torch
    w = torch.zeros(8, 8, 8, dtype=torch.float64)
    w[1:7, 2:6, 1:7] = 1.0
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


def test_noise_bounds_match_dense_traces():
    """The Hutchinson noise bounds (TomoFit.eigen_noise_bound) agree with dense traces on a small random problem."""
    import torch
    from mbirtorch.hsnt.strain.tomo import _noise_bounds, _grid_differences, _grid_differences_adjoint
    torch.manual_seed(0)
    n, m, probes = 4, 3, 400                                    # strain grid side, coefficient grid side, probes
    shape = (m, m, m, 6)
    nc, ne = m ** 3 * 6, n ** 3 * 6
    M = torch.randn(ne, nc, dtype=torch.float64) / ne ** 0.5    # the strain map
    B = torch.randn(nc, nc, dtype=torch.float64)
    Hm = B @ B.T / nc + 1e-3 * torch.eye(nc, dtype=torch.float64)   # the data's curvature (positive definite)
    ridge, rho = 1e-3, 0.3
    body = torch.zeros(n, n, n, dtype=torch.bool); body[1:, :, 1:] = True
    H = lambda c: (Hm @ c.reshape(-1)).reshape(shape)
    Jt = lambda e: (M.T @ e.reshape(-1)).reshape(shape)
    Qt = lambda q: _grid_differences_adjoint(q, shape)
    g = torch.Generator().manual_seed(1)
    est = _noise_bounds(H, Jt, ridge, _grid_differences, Qt, rho, body, (0, 2), probes, 400, 1e-10, g)
    Qm = torch.stack([_grid_differences(e.reshape(shape)) for e in torch.eye(nc, dtype=torch.float64)], 1)
    A1 = Hm + 2 * ridge * torch.eye(nc, dtype=torch.float64)
    A2 = A1 + 2 * rho * Qm.T @ Qm
    for comp in (0, 2):
        sel = torch.zeros(n, n, n, 6, dtype=torch.float64); sel[..., comp] = body.double()
        S = M[sel.reshape(-1) > 0]
        nb = int(body.sum())
        crb = torch.trace(S @ torch.linalg.solve(A1, S.T)) / nb
        bayes = torch.trace(S @ torch.linalg.solve(A2, S.T)) / nb
        A2i = torch.linalg.inv(A2)
        mapn = torch.trace(S @ A2i @ Hm @ A2i @ S.T) / nb
        for key, exact in (('crb', crb), ('bayes', bayes), ('map_noise', mapn)):
            assert abs(est[comp][key] / float(exact) ** 0.5 - 1) < 0.08, (comp, key, est[comp][key], float(exact) ** 0.5)
    assert est['cg_residual'] < 1e-8


def test_diagonal_basis_adjoint_and_column_norms():
    """A diagonal CoarseBasis gives zero shears, its adjoint is its transpose, and its probed column norms match."""
    import itertools
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import CoarseBasis
    g = torch.Generator().manual_seed(4)
    for spacing in (1, 2):
        B = CoarseBasis(7, spacing, diagonal=True)
        assert B.shape()[-1] == 3
        c = torch.randn(B.shape(), generator=g, dtype=torch.float64)
        z = torch.randn(7, 7, 7, 6, generator=g, dtype=torch.float64)
        e = B.apply(c)
        assert float(e[..., 3:].abs().max()) == 0.0
        assert abs(float((e * z).sum()) - float((c * B.adjoint(z)).sum())) < 1e-9 * float(e.norm() * z.norm())
    B = CoarseBasis(7, 2, diagonal=True)
    w = torch.linspace(0.5, 2.0, 7 ** 3 * 6, dtype=torch.float64).reshape(7, 7, 7, 6)
    fn = lambda c: w * B.apply(c)
    want = torch.zeros(B.shape(), dtype=torch.float64)
    for idx in itertools.product(*(range(k) for k in B.shape())):
        e = torch.zeros(B.shape(), dtype=torch.float64); e[idx] = 1
        want[idx] = (fn(e) ** 2).sum()
    assert torch.allclose(B.column_norms(fn), want, rtol=1e-10, atol=1e-12)


def test_body_differences_adjoint():
    """The differences restricted to pairs inside a body and their transpose agree, and pairs that leave the body are zero."""
    import torch
    from mbirtorch.hsnt.strain.tomo import _grid_differences, _grid_differences_adjoint, body_pairs
    gen = torch.Generator().manual_seed(5)
    body = _box(12) > 0
    pairs = body_pairs(body)
    c = torch.randn(12, 12, 12, 6, generator=gen, dtype=torch.float64)
    d = _grid_differences(c, pairs)
    g = torch.randn(d.shape, generator=gen, dtype=torch.float64)
    assert torch.allclose((d * g).sum(), (c * _grid_differences_adjoint(g, c.shape, pairs)).sum())
    outside = c.clone(); outside[~body] = 7.0                  # values outside the body do not change the differences
    assert torch.equal(_grid_differences(outside, pairs), d)


def test_strain_prior_gradient_matches_finite_difference():
    """The smoothness prior on the elastic strain, rho |D S U c|^2, has the gradient 2 rho U^T S^T D^T D S U c that
    eigenstrain_step uses (checked by a central difference along a random direction)."""
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import EigenstrainMap, CoarseBasis
    from mbirtorch.hsnt.strain.tomo import _grid_differences, _grid_differences_adjoint, body_pairs
    w = _small_box()
    M = EigenstrainMap(w, 0.3, tol=1e-9)
    for diagonal in (False, True):
        B = CoarseBasis(8, 4, diagonal=diagonal)
        pairs = body_pairs(w > 0); rho = 0.7
        f = lambda c: rho * float((_grid_differences(M.apply(B.apply(c)), pairs) ** 2).sum())
        grad = lambda c: 2 * rho * B.adjoint(M.adjoint(_grid_differences_adjoint(
            _grid_differences(M.apply(B.apply(c)), pairs), (8, 8, 8, 6), pairs)))
        gen = torch.Generator().manual_seed(6)
        c = 1e-3 * torch.randn(B.shape(), generator=gen, dtype=torch.float64)
        v = torch.randn(B.shape(), generator=gen, dtype=torch.float64)
        h = 1e-4
        fd = (f(c + h * v) - f(c - h * v)) / (2 * h)
        an = float((grad(c) * v).sum())
        assert abs(fd - an) < 1e-5 * abs(an), (diagonal, fd, an)


def test_projection_keeps_a_strain_in_the_range():
    """The projection's least squares (TomoFit._eigen_fit) returns a strain in the map's range unchanged, stops at its
    tolerance, and reports the iterations and the residual. A dense random map with a null space stands in for the
    elastic map, which the other tests check."""
    import types
    import torch
    from mbirtorch.hsnt.strain.eigenstrain import CoarseBasis
    from mbirtorch.hsnt.strain.tomo import TomoFit
    gen = torch.Generator().manual_seed(7)
    n = 4
    B = CoarseBasis(n, 1)
    k = n ** 3 * 6
    A = torch.randn(k, k // 2, generator=gen, dtype=torch.float64)
    A = A @ torch.randn(k // 2, k, generator=gen, dtype=torch.float64) / k      # rank k / 2, like the elastic map
    emap = types.SimpleNamespace(apply=lambda e: (A @ e.reshape(-1)).reshape(e.shape),
                                 adjoint=lambda g: (A.T @ g.reshape(-1)).reshape(g.shape))
    T = emap.apply(torch.randn(B.shape(), generator=gen, dtype=torch.float64))
    info = {}
    c = TomoFit._eigen_fit(emap, B, T, 2000, 1e-8, info)
    assert info['iters'] < 2000 and info['normal_residual'] <= 1e-8
    assert float((emap.apply(c) - T).norm()) < 1e-5 * float(T.norm())
