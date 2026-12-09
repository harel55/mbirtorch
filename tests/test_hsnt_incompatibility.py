"""Tests of the strain incompatibility (mbirtorch.hsnt.strain.tomo.incompatibility) and its prior in TomoFit."""


def _sym_grad(u):
    """The symmetric gradient by forward differences of a displacement u (n, n, n, 3; x, y, z), in COMPONENTS order."""
    import torch
    from mbirtorch.hsnt.strain.tomo import INC_AXIS, INC_PAIRS
    F = lambda a, i: torch.roll(a, -1, INC_AXIS[i]) - a
    return torch.stack([0.5 * (F(u[..., j], i) + F(u[..., i], j)) for i, j in INC_PAIRS], -1)


def test_compatible_strain_has_no_incompatibility():
    """The symmetric gradient of any displacement (forward differences) has zero incompatibility inside the mask."""
    import torch
    from mbirtorch.hsnt.strain.tomo import incompatibility
    g = torch.Generator().manual_seed(1)
    n = 9
    u = torch.randn(n, n, n, 3, generator=g, dtype=torch.float64)
    mask = torch.zeros(n, n, n, dtype=torch.bool); mask[1:8, 2:8, 1:7] = True
    inc = incompatibility(_sym_grad(u), mask)
    assert float(inc.abs().max()) < 1e-12
    assert float(incompatibility(torch.randn(n, n, n, 6, generator=g, dtype=torch.float64), mask).abs().max()) > 0.1


def test_incompatibility_of_a_known_field():
    """e_xx = y^2 (y along volume axis 0) has inc_zz = d^2 e_xx / dy^2 = 2 and no other entry, away from the edges;
    voxels whose stencil leaves the mask are zero."""
    import torch
    from mbirtorch.hsnt.strain.tomo import incompatibility
    n = 8
    y = torch.arange(n, dtype=torch.float64)
    e = torch.zeros(n, n, n, 6, dtype=torch.float64)
    e[..., 0] = (y ** 2)[:, None, None]
    mask = torch.ones(n, n, n, dtype=torch.bool)
    inc = incompatibility(e, mask)
    inner = inc[:n - 2, :n - 2, :n - 2]
    assert torch.allclose(inner[..., 2], torch.full_like(inner[..., 2], 2.0))
    assert float(inner[..., [0, 1, 3, 4, 5]].abs().max()) == 0.0
    assert float(inc[n - 2:].abs().max()) == 0.0


def test_inc_prior_joins_the_equilibrium_residual_only_as_a_prior():
    """With inc_sd set, TomoFit._eq_residual holds the incompatibility scaled by eq_sd / inc_sd after the equilibrium
    and traction parts; constraint=True (the hard projection) and inc_sd None leave it out."""
    import torch
    from mbirtorch.hsnt.strain.tomo import TomoFit, incompatibility
    n = 10
    tf = object.__new__(TomoFit)
    tf.R, tf.C, tf.elastic, tf.eq_stencil, tf.D = 1, 6, [(1.0, 0.3)], 'corner', None
    tf.traction, tf.traction_model, tf.traction_sd, tf.eq_sd = True, 'planefit', 1e-4, 1e-5
    ins = torch.zeros(n, n, n, dtype=torch.bool); ins[2:8, 2:8, 3:7] = True
    tf.V = ins.to(torch.float64)[..., None]
    tf.mask_freeze, tf._mask = True, ins[..., None]
    mask = tf._eq_mask()
    X = 1e-3 * torch.randn(n, n, n, 1, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    base = tf._eq_residual(X, mask)
    tf.inc_sd = 4e-5
    full = tf._eq_residual(X, mask)
    assert torch.equal(full[..., :base.shape[-1]], base)
    want = (1e-5 / 4e-5) * incompatibility(X[..., 0, :], mask[..., 0])
    assert torch.allclose(full[..., base.shape[-1]:], want)
    assert torch.equal(tf._eq_residual(X, mask, constraint=True), base)
