"""Tests the treatment of edges outside the measured wavelength range: the height prior takes its common scale from the
in-range edges only (FitB.spline_penalty), and table_outside_heights sets the outside heights to the table times that
scale."""
import numpy as np
import torch

from mbirtorch.hsnt.strain.model import FitB, Hybrid2, measured_edges, table_outside_heights

LAM = (2.1, 4.4, 300)     # the wavelength axis: first and last wavelength (Angstrom), bins; bcc Fe's 2.03 A edge is below it
A_FE = 2.8665             # the bcc lattice parameter (Angstrom)
A_RANGE = 0.01            # the model's relative lattice-parameter range
RAYS = 4                  # the stand-in fit's rays
SD = 0.05                 # the height prior's relative standard deviation in these tests
SCALE = 3.0               # the in-range heights' scale on the table
RUN_OFF = 1775.0          # a height far from the table, given to every edge outside the range


def _fit_with_table():
    """A small one-material bcc Fe fit with an edge below its wavelength range, a stand-in table (positive heights) and
    the in-range mask. Returns (fit, table, inside)."""
    lam = np.linspace(*LAM[:2], LAM[2])
    M = Hybrid2(lam, np.ones_like(lam), [('bcc', (A_FE * (1 - A_RANGE), A_FE * (1 + A_RANGE)))], n_contam=1,
                device='cpu', dtype=torch.float64)
    g = torch.zeros(M.n_global, dtype=torch.float64)
    sl = M.slices[0]
    g[sl['a']] = A_FE
    fit = FitB(M, torch.ones(RAYS, M.K, dtype=torch.float64), g, torch.ones(RAYS, 1, dtype=torch.float64),
               torch.zeros(1, M.K, dtype=torch.float64))
    ne = sl['h'][1] - sl['h'][0]
    table = torch.linspace(1.0, 2.0, ne, dtype=torch.float64)
    inside = measured_edges(M, fit.g, 0)
    assert bool(inside.any()) and bool((~inside).any())
    return fit, table, inside


def _heights(fit, table, inside, outside_value):
    """A copy of the fit's g with the in-range heights SCALE times the table and the others at outside_value."""
    sl = fit.M.slices[0]
    g = fit.g.clone()
    g[sl['h'][0]:sl['h'][1]] = torch.where(inside, SCALE * table, torch.full_like(table, outside_value))
    return g


def test_height_prior_scale_comes_from_the_in_range_edges():
    """With in-range heights on the table's shape, the prior is the outside edges' terms alone, each measured against
    the in-range scale, so run-off heights outside the range do not move the in-range targets."""
    fit, table, inside = _fit_with_table()
    g = _heights(fit, table, inside, RUN_OFF)
    fit.height_prior = None
    base = float(fit.spline_penalty(g))
    fit.height_prior = dict(targets={0: table}, sd=SD)
    prior = float(fit.spline_penalty(g)) - base
    t_out = table[~inside]
    expected = float((0.5 * ((RUN_OFF - SCALE * t_out) / (SD * SCALE * t_out)) ** 2).sum())
    assert abs(prior - expected) <= 1e-9 * expected


def test_height_prior_pulls_an_outside_height_toward_the_table():
    """The prior's gradient on a run-off height outside the range is positive, so a descent step lowers it toward the
    table times the in-range scale, and the prior is zero once every height is on the table's shape."""
    fit, table, inside = _fit_with_table()
    fit.height_prior = dict(targets={0: table}, sd=SD)
    sl = fit.M.slices[0]
    g = _heights(fit, table, inside, RUN_OFF).requires_grad_(True)
    grad, = torch.autograd.grad(fit.spline_penalty(g), g)
    h_grad = grad[sl['h'][0]:sl['h'][1]]
    assert bool((h_grad[~inside] > 0).all())
    fit.height_prior = None
    g_ok = _heights(fit, table, inside, 0.0)
    g_ok[sl['h'][0]:sl['h'][1]] = SCALE * table
    base = float(fit.spline_penalty(g_ok))
    fit.height_prior = dict(targets={0: table}, sd=SD)
    assert abs(float(fit.spline_penalty(g_ok)) - base) < 1e-9


def test_table_outside_heights_sets_the_table_times_the_in_range_scale():
    """table_outside_heights gives each outside edge SCALE times its table height, keeps the in-range heights and the
    rest of g, and leaves a material without tabulated in-range heights unchanged."""
    fit, table, inside = _fit_with_table()
    sl = fit.M.slices[0]
    g = _heights(fit, table, inside, RUN_OFF)
    g0 = g.clone()
    table_outside_heights(fit.M, g, 0, table)
    h = g[sl['h'][0]:sl['h'][1]]
    assert torch.allclose(h[~inside], SCALE * table[~inside], rtol=1e-12)
    assert torch.equal(h[inside], g0[sl['h'][0]:sl['h'][1]][inside])
    rest = torch.ones_like(g, dtype=torch.bool); rest[sl['h'][0]:sl['h'][1]] = False
    assert torch.equal(g[rest], g0[rest])
    g1 = g0.clone()
    table_outside_heights(fit.M, g1, 0, torch.where(inside, torch.zeros_like(table), table))
    assert torch.equal(g1, g0)
