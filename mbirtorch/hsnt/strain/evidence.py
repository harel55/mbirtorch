"""Choosing a prior's strength from the data, by the Laplace approximation of the evidence.

The evidence of a prior strength is the probability of the data at that strength, with the unknowns integrated out.  A
larger evidence means that the data favour that strength.  The Laplace approximation evaluates it from one fitted state
theta (negative log-likelihood NLL, prior penalty Phi, both in the fit's units):

    log p(y | s) = -NLL(theta) - Phi_s(theta) + g^T A^-1 g / 2 + log det(P_s) / 2 - log det(A) / 2 + const,

with A = F + P_s, F the data's Fisher information, P_s the prior's curvature, and g the objective's gradient at theta.
The term g^T A^-1 g / 2 is the Newton correction: it moves theta to the optimum at strength s by one Newton step, so a
fit made at one strength gives the evidence at nearby strengths.  It is zero at a fit converged at strength s.  For a
linear model with Gaussian noise and a Gaussian prior, the formula is exact.

The log-determinants of large operators are estimated by stochastic Lanczos quadrature: random sign probes, each with a
short Lanczos run.  The estimates carry a random error, which the functions report as a standard error.  Use the same
probes (the same seed) at every strength, so that the differences between strengths are less noisy than the values."""
import math
import warnings

import torch

SLQ_PROBES = 8                  # random sign probes of each log-determinant estimate
SLQ_STEPS = 60                  # Lanczos steps per probe
SLQ_SEED = 20261130             # the probes' random signs (the same probes at every prior strength)
SLQ_CHECK_EVERY = 5             # a probe's Lanczos run checks every this many steps whether its value has settled ...
SLQ_ABS_TOL = 0.05              # ... to within this change (log-evidence units; small against the differences compared)
SOLVE_CG_ITERS = 300            # conjugate-gradient iterations of the Newton correction's solve
SOLVE_CG_TOL = 1e-8             # ... and the relative residual at which the solve stops
LANCZOS_BREAKDOWN_REL = 1e-12   # Lanczos stops when the new vector's norm falls below this fraction of the first diagonal entry
CG_WARN_RESIDUAL = 1e-3         # a Newton-correction solve that ends above this relative residual is reported
_WARNED = set()                 # the warnings already given (each is given once)


def lanczos(A, v, steps, done=None):
    """The Lanczos tridiagonal matrix of the symmetric operator A from the start vector v, with full
    reorthogonalization.  Returns the diagonal and off-diagonal entries as lists of floats.  Use it for Gauss quadrature
    of v^T f(A) v (gauss_quadrature).  done(alpha, beta), when given, is asked every SLQ_CHECK_EVERY steps whether to
    stop early."""
    q = v / v.norm()
    Q, alpha, beta = [q], [], []
    for j in range(steps):
        w = A(Q[j])
        a = float((w * Q[j]).sum())
        alpha.append(a)
        w = w - a * Q[j] - (beta[-1] * Q[j - 1] if j else 0.0)
        for _ in range(2):                                    # full reorthogonalization, twice
            for qq in Q:
                w = w - float((w * qq).sum()) * qq
        b = float(w.norm())
        if j == steps - 1 or b <= LANCZOS_BREAKDOWN_REL * abs(alpha[0]):
            break
        if done is not None and (j + 1) % SLQ_CHECK_EVERY == 0 and done(alpha, beta):
            break
        beta.append(b)
        Q.append(w / b)
    return alpha, beta[:len(alpha) - 1]


def gauss_quadrature(alpha, beta, f):
    """e1^T f(T) e1 for the Lanczos tridiagonal T (alpha, beta), the Gauss quadrature of v^T f(A) v / |v|^2.  Also
    returns T's smallest eigenvalue."""
    T = torch.diag(torch.tensor(alpha, dtype=torch.float64))
    if beta:
        off = torch.tensor(beta, dtype=torch.float64)
        T = T + torch.diag(off, 1) + torch.diag(off, -1)
    ev, U = torch.linalg.eigh(T)
    return float((U[0] ** 2 * f(ev.clamp_min(torch.finfo(torch.float64).tiny))).sum()), float(ev.min())


def slq_logdet(A, draw, probes=SLQ_PROBES, steps=SLQ_STEPS, seed=SLQ_SEED, device='cpu', diag=None):
    """The log-determinant of the symmetric positive definite operator A, by stochastic Lanczos quadrature.  draw(gen)
    returns one random sign vector of A's shape.  With diag (a positive tensor of A's shape), the estimate is that of
    log det(diag) + log det(D^-1/2 A D^-1/2), D = diag(diag): the same value, with less error when diag is close to A's
    diagonal.  Use it when A is too large to factor.  Returns a dict with the estimate 'value', its standard error 'se'
    the per-probe values 'values' and the Lanczos steps each probe used.  A probe stops before `steps` when its value
    changes by less than SLQ_ABS_TOL over SLQ_CHECK_EVERY steps.  The standard error is only that of the probes; too few
    Lanczos steps add a bias that it does not include."""
    gen = torch.Generator(device=device).manual_seed(seed)
    if diag is None:
        op, shift = A, 0.0
    else:
        s = diag.double().rsqrt()
        op, shift = (lambda x: s * A(s * x)), float(diag.double().log().sum())
    vals, low, used = [], math.inf, []
    for _ in range(probes):
        z = draw(gen).double()
        nz = float((z * z).sum())
        last = [None]

        def done(al, be):                                 # the probe's value has settled
            q = nz * gauss_quadrature(al, be, torch.log)[0]
            settled = last[0] is not None and abs(q - last[0]) < SLQ_ABS_TOL
            last[0] = q
            return settled
        al, be = lanczos(op, z, steps, done)
        q, lo = gauss_quadrature(al, be, torch.log)
        vals.append(nz * q)
        low = min(low, lo)
        used.append(len(al))
    if low <= 0 and 'slq' not in _WARNED:
        _WARNED.add('slq')
        warnings.warn('slq_logdet: the operator has a Ritz value at or below zero, so it is not positive definite; the '
                      'log-determinant counts those values at the smallest positive float and is not reliable.')
    t = torch.tensor(vals, dtype=torch.float64)
    se = float(t.std() / math.sqrt(len(vals))) if len(vals) > 1 else math.nan
    return dict(value=shift + float(t.mean()), se=se, values=[shift + v for v in vals], lanczos_steps=used)


def cg_solve(A, b, iters=SOLVE_CG_ITERS, tol=SOLVE_CG_TOL, precond=None):
    """x with A x = b for a symmetric positive definite operator A, by preconditioned conjugate gradients from zero
    (precond: a function that applies an approximate inverse of A, or None).  Returns (x, relative residual)."""
    x = torch.zeros_like(b)
    r = b.clone()
    z = r if precond is None else precond(r)
    p = z.clone()
    rz, b0 = float((r * z).sum()), float(b.norm())
    rn = b0
    for _ in range(iters):
        if not rz > 0 or rn <= tol * b0:
            break
        Ap = A(p)
        a = rz / float((p * Ap).sum())
        x = x + a * p
        r = r - a * Ap
        rn = float(r.norm())
        z = r if precond is None else precond(r)
        rz_new = float((r * z).sum())
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, rn / max(b0, torch.finfo(torch.float64).tiny)


def laplace_log_evidence(nll, prior_value, newton_gain, logdet_prior, logdet_posterior):
    """The Laplace approximation of the log evidence, up to a constant that does not depend on the prior strength:
    -nll - prior_value + newton_gain + logdet_prior / 2 - logdet_posterior / 2.  nll and prior_value are the negative
    log-likelihood and the prior penalty at the fitted state, newton_gain is g^T A^-1 g / 2 (zero at a converged fit),
    logdet_prior is log det of the prior's curvature P and logdet_posterior is log det(F + P)."""
    return -nll - prior_value + newton_gain + 0.5 * logdet_prior - 0.5 * logdet_posterior


def newton_gain(A, g, iters=SOLVE_CG_ITERS, tol=SOLVE_CG_TOL, precond=None, project=None, what='the evidence'):
    """g^T A^-1 g / 2 and the Newton step -A^-1 g, for the objective's gradient g and curvature A.  With project (a
    linear projection), the step stays in its range: the gradient and A are projected.  Warns once per `what` when
    the solve ends above CG_WARN_RESIDUAL; the gain is then too small (conjugate gradients approach it from below)."""
    if project is not None:
        g = project(g)
        A_ = (lambda x: project(A(x)))
    else:
        A_ = A
    x, res = cg_solve(A_, -g, iters, tol, precond)
    if res > CG_WARN_RESIDUAL and what not in _WARNED:
        _WARNED.add(what)
        warnings.warn(f'{what}: the Newton correction\'s solve stopped at relative residual {res:.2g} after {iters} '
                      f'iterations, so the correction is underestimated and the evidence away from the fitted strength '
                      f'is too low.  Raise the iterations (evidence.SOLVE_CG_ITERS) or refit at that strength.')
    return 0.5 * float(-(g * x).sum()), x, res


def neumann_dct(m, device='cpu'):
    """The orthonormal eigenvectors (m, m; columns) and eigenvalues (m,) of the second-difference matrix D^T D of a path
    of m points (free ends): the cosine transform.  Use it to apply functions of a grid smoothness prior exactly."""
    j = torch.arange(m, dtype=torch.float64, device=device)
    k = torch.arange(m, dtype=torch.float64, device=device)
    U = torch.cos(math.pi * (j[:, None] + 0.5) * k[None, :] / m)
    U = U / U.norm(dim=0, keepdim=True)
    return U, 2.0 - 2.0 * torch.cos(math.pi * k / m)


def grid_transform(x, U, inverse=False):
    """x (m, m, m, C) in the basis U (m, m) along each of its three grid axes (U^T x), or back (U x) with inverse."""
    M = U if inverse else U.T
    return torch.einsum('ai,bj,ck,ijkz->abcz', M, M, M, x)
