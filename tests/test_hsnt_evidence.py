"""Tests of the prior-strength evidence (mbirtorch.hsnt.strain.evidence) on a small linear model with Gaussian noise
and a Gaussian smoothness prior, where the exact evidence is known."""
import math

import pytest
import torch

from mbirtorch.hsnt.strain import evidence as ev
from mbirtorch.hsnt.strain.tomo import _grid_differences, _grid_differences_adjoint

N_UNKNOWNS = 40                 # the test problem's unknowns
N_DATA = 30                     # ... and its data (fewer than the unknowns: the prior matters)
NOISE_SD = 0.1                  # the data's noise standard deviation
RIDGE = 1e-2                    # the prior's weak ridge (precision)
TRUE_SD = 0.3                   # the smoothness standard deviation of the truth's random walk
SDS = (0.03, 0.1, 0.3, 1.0, 3.0)   # the smoothness standard deviations compared
SLQ_PROBES_TEST = 64            # probes of the log-determinant tests
SLQ_SE_TOL = 4.0                # a log-determinant with as many Lanczos steps as unknowns errs only by its probes: within
#                                 this many of its standard errors
GRID_SIDE = 5                   # the cosine-transform test's grid
EXACT_SOLVE_TOL = 1e-12          # the Newton correction solved to rounding (the exactness test)


def problem(seed=0):
    """A random linear model y = A theta + noise, theta a random walk, and the difference operator D (path)."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(N_DATA, N_UNKNOWNS, generator=g, dtype=torch.float64) / math.sqrt(N_UNKNOWNS)
    theta = torch.cumsum(TRUE_SD * torch.randn(N_UNKNOWNS, generator=g, dtype=torch.float64), 0)
    y = A @ theta + NOISE_SD * torch.randn(N_DATA, generator=g, dtype=torch.float64)
    D = torch.diff(torch.eye(N_UNKNOWNS, dtype=torch.float64), dim=0)
    return A, y, D


def prior_precision(D, sd):
    return RIDGE * torch.eye(D.shape[1], dtype=torch.float64) + D.T @ D / sd ** 2


def exact_log_evidence(A, y, P):
    """log N(y; 0, sigma^2 I + A P^-1 A^T)."""
    S = NOISE_SD ** 2 * torch.eye(len(y), dtype=torch.float64) + A @ torch.linalg.solve(P, A.T)
    return float(torch.distributions.MultivariateNormal(torch.zeros_like(y), S).log_prob(y))


def laplace(A, y, P, theta, logdet=torch.logdet):
    """The Laplace formula at the state theta (not necessarily the optimum), with the Newton correction."""
    F = A.T @ A / NOISE_SD ** 2
    r = y - A @ theta
    nll = float(r @ r) / (2 * NOISE_SD ** 2) + 0.5 * len(y) * math.log(2 * math.pi * NOISE_SD ** 2)
    g = -A.T @ r / NOISE_SD ** 2 + P @ theta
    gain, _, _ = ev.newton_gain(lambda x: (F + P) @ x, g, tol=EXACT_SOLVE_TOL)
    return ev.laplace_log_evidence(nll, 0.5 * float(theta @ P @ theta), gain, float(logdet(P)), float(logdet(F + P)))


def test_laplace_matches_exact_evidence_away_from_the_optimum():
    """For a linear model with Gaussian noise and prior, the Laplace formula with the Newton correction is exact, at
    any state: the correction moves it to the optimum."""
    A, y, D = problem()
    theta0 = torch.zeros(N_UNKNOWNS, dtype=torch.float64)
    for sd in SDS:
        P = prior_precision(D, sd)
        assert laplace(A, y, P, theta0) == pytest.approx(exact_log_evidence(A, y, P), rel=1e-8, abs=1e-6)


def test_slq_logdet_matches_dense_with_and_without_diagonal_scaling():
    A, y, D = problem()
    M = A.T @ A / NOISE_SD ** 2 + prior_precision(D, TRUE_SD)
    exact = float(torch.logdet(M))
    draw = lambda gen: (torch.randint(0, 2, (N_UNKNOWNS,), generator=gen) * 2 - 1).double()
    for diag in (None, torch.diagonal(M).clone()):
        est = ev.slq_logdet(lambda x: M @ x, draw, probes=SLQ_PROBES_TEST, steps=N_UNKNOWNS, diag=diag)
        assert abs(est['value'] - exact) < SLQ_SE_TOL * est['se'], (est['value'], est['se'], exact)


def test_evidence_with_slq_picks_the_exact_strength():
    """The strength with the largest Laplace evidence (stochastic log-determinants, as the fits use) is the one with the
    largest exact evidence."""
    A, y, D = problem()
    draw = lambda gen: (torch.randint(0, 2, (N_UNKNOWNS,), generator=gen) * 2 - 1).double()
    slq = lambda M: torch.tensor(ev.slq_logdet(lambda x: M @ x, draw, probes=SLQ_PROBES_TEST, steps=N_UNKNOWNS,
                                               diag=torch.diagonal(M).clone())['value'])
    theta0 = torch.zeros(N_UNKNOWNS, dtype=torch.float64)
    exact = [exact_log_evidence(A, y, prior_precision(D, sd)) for sd in SDS]
    approx = [laplace(A, y, prior_precision(D, sd), theta0, logdet=slq) for sd in SDS]
    assert max(range(len(SDS)), key=exact.__getitem__) == max(range(len(SDS)), key=approx.__getitem__), (exact, approx)


def test_cosine_transform_diagonalizes_the_grid_smoothness_prior():
    """eigen_evidence applies the eigenstrain coefficients' smoothness prior through the cosine transform."""
    shape = (GRID_SIDE,) * 3 + (2,)
    x = torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    U, mu = ev.neumann_dct(GRID_SIDE)
    lap = mu[:, None, None] + mu[None, :, None] + mu[None, None, :]
    direct = _grid_differences_adjoint(_grid_differences(x), shape)
    via = ev.grid_transform(lap[..., None] * ev.grid_transform(x, U), U, inverse=True)
    assert torch.allclose(direct, via, atol=1e-10)
