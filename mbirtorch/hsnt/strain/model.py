"""Hybrid Bragg model, version 2: open-beam artifacts, a measured wavelength axis, a wavelength-dependent resolution
kernel applied to the transmission, and per-pixel lattice strain.

Forward model for pixel p and measured bin k (transmission ratio = sample counts / open-beam counts):

    m_pk = s_k * n_pk + sum_j f_jk * beta_pj,      s_k = 1 - sum_j f_jk
    n_pk = sum_i Rt_ki exp(-X_pi)                       neutrons, through the instrument
    X_pi = sum_r W_pr mu_r(lam_i; eps_pr)               attenuation on a fine, uniform wavelength grid lam_i
    beta_pj = exp(-sum_r kappa_jr W_pr)                 what the sample passes of contamination j

- The fine grid spans the measured range and the capture gaps; each measured bin covers its own wavelength
  interval [lo_k, hi_k] (from the bin centres, never assuming a constant step).
- Rt is the resolution operator, banded: Rt_ki is proportional to Phi_i times the probability that a neutron of true
  wavelength lam_i is recorded in bin k, normalized over i; Phi is the incident flux (the measured open beam,
  interpolated across the gaps). Kernel: exponentially modified Gaussian centred on its median, sigma(lam)^2 =
  s0^2 + (s1 lam)^2, tau(lam) = t0 + t1 lam: generic time-of-flight terms, no beamline values.
- mu_r: a Bragg material, (lam / lam_ref)^2 sum_e h_e step(2 d_e (1 + eps) - lam) + c0 + c1 lam / lam_ref +
  spline(lam), heights >= 0. eps is a per-pixel lattice dilation (strain), exact; off unless asked for.
- Contamination j: an additive share f_jk >= 0 of bin k's open beam that does not follow exp(-X) (a prompt flash,
  delayed gammas, scatter, ...). Its sample transmission beta depends on the maps through one coefficient per
  material. f is free per bin and stays at zero unless the data ask for it: an L1 threshold of z standard
  deviations of its score at zero (z: Bonferroni level over the bins; standard deviation from the Fisher
  information and the fit's Pearson dispersion).

Stage A (StageA) fits free spectra H (R, K) on the measured bins with the same contamination terms, no resolution:
the contamination is separated from the neutron spectra before any lattice is sought. Stage B (Hybrid2 + FitB)
replaces H by Bragg materials. Loss: Poisson deviance of the counts, sum_pk d_k (m - T + T log(T / m)), d_k the open
beam's counts per pixel in bin k; plus the L1 on f and a ridge on the splines.
"""
import math
import mmap
import os
import platform
import sys
import warnings
import weakref

import numpy as np
import psutil
import torch
from scipy.stats import norm

from ..._memory_estimate import device_budget_bytes
from .bragg import legendre_columns, reflections
from ._dist import all_gather_objects, all_sum, all_sum_float, rank


class RayTexture:
    """The rays' views and, per material, their texture-basis weights Q (Pc, nb): the density-weighted ray averages
    of the smooth texture field's basis functions (TomoFit.texture_q). Passed to Hybrid2.spectra in place of the views
    when the texture varies over the sample (texture_basis > 1)."""

    def __init__(self, views, Q):
        self.views, self.Q = views, Q


def multiplicities(lattice, ns):
    """Number of (h, k, l), signs and permutations included, allowed by the lattice type for each h^2 + k^2 + l^2
    (for "hcp:<c/a>", each effective index of bragg.hcp_index, with l of either sign)."""
    from .bragg import LATTICES, HCP_TOL, hcp_ratio, hcp_allowed, hcp_index
    ca = hcp_ratio(lattice)
    if ca is not None:
        out = []
        for n in ns:
            hm = int(math.ceil(math.sqrt(n))) + 1; lm = int(math.ceil(math.sqrt(n) * ca)) + 1
            out.append(sum(1 for h in range(-hm, hm + 1) for k in range(-hm, hm + 1) for l in range(-lm, lm + 1)
                           if (h, k, l) != (0, 0, 0) and hcp_allowed(h, k, abs(l)) and abs(hcp_index(h, k, l, ca) - n) < HCP_TOL))
        return out
    allowed = LATTICES[lattice]
    out = []
    for n in ns:
        n = int(round(n)); hm = int(math.isqrt(n)) + 1
        out.append(sum(1 for h in range(-hm, hm + 1) for k in range(-hm, hm + 1) for l in range(-hm, hm + 1)
                       if h * h + k * k + l * l == n and allowed(abs(h), abs(k), abs(l))))
    return out


def cubic_k4(lattice, ns):
    """Returns, for each h^2 + k^2 + l^2 in ns, the cubic harmonic of degree 4, (h^4 + k^4 + l^4) / (h^2 + k^2 + l^2)^2 - 3/5,
    averaged over the (h, k, l) that the lattice type allows. Several families can share h^2 + k^2 + l^2. In a cubic
    crystal, a texture's lowest-order effect on reflection hkl is proportional to this value. It is 0.4 for 200 and
    -0.1 for 110, 211 and 220. A hexagonal lattice ("hcp:<c/a>") has no cubic harmonic, so its values are 0 and
    shape_model 'cubic4' leaves it untextured."""
    from .bragg import LATTICES, hcp_ratio
    if hcp_ratio(lattice) is not None:
        return [0.0] * len(ns)
    allowed = LATTICES[lattice]
    out = []
    for n in ns:
        n = int(round(n)); hm = int(math.isqrt(n)) + 1
        v = [(h ** 4 + k ** 4 + l ** 4) / n ** 2 - 0.6 for h in range(-hm, hm + 1) for k in range(-hm, hm + 1)
             for l in range(-hm, hm + 1) if h * h + k * k + l * l == n and allowed(abs(h), abs(k), abs(l))]
        out.append(float(np.mean(v)))
    return out


def _harmonics4_raw(u):
    """Returns the 9 real spherical harmonics of degree 4 at unit vectors u (..., 3) as unnormalized polynomials."""
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    return torch.stack([35 * z ** 4 - 30 * z ** 2 + 3, x * z * (7 * z ** 2 - 3), y * z * (7 * z ** 2 - 3),
                        (x * x - y * y) * (7 * z ** 2 - 1), x * y * (7 * z ** 2 - 1), x * z * (x * x - 3 * y * y),
                        y * z * (3 * x * x - y * y), x ** 4 - 6 * x * x * y * y + y ** 4, x * y * (x * x - y * y)], -1)


def _sphere_quadrature(dtype=torch.float64, device="cpu"):
    """Returns the points and the weights (summing to 1) of a product quadrature on the sphere. It is exact for
    polynomials up to degree 8."""
    nz, nphi = CUBIC4_QUADRATURE
    zq, wq = np.polynomial.legendre.leggauss(nz)
    phi = 2 * math.pi * np.arange(nphi) / nphi
    Z, P = np.meshgrid(zq, phi, indexing="ij"); W = np.repeat(wq[:, None] / 2 / nphi, nphi, 1)
    r = np.sqrt(1 - Z ** 2)
    pts = np.stack([r * np.cos(P), r * np.sin(P), Z], -1).reshape(-1, 3)
    return torch.as_tensor(pts, dtype=dtype, device=device), torch.as_tensor(W.reshape(-1), dtype=dtype, device=device)


def harmonics4(u):
    """Returns the 9 real spherical harmonics of degree 4 at unit vectors u (..., 3) in float64. Each is scaled to a root
    mean square of 1 over the sphere, and they are orthogonal. To lowest order, a texture changes the pole density of a
    cubic material's reflection hkl along direction y by k4(hkl) * sum_j c_j harmonics4(y)_j (cubic_k4). There is no
    degree-2 term."""
    u = torch.as_tensor(u, dtype=torch.float64)
    pts, w = _sphere_quadrature(device=u.device)
    norm = torch.sqrt((w[:, None] * _harmonics4_raw(pts) ** 2).sum(0))
    return _harmonics4_raw(u) / norm


def legendre_p6(x):
    """Returns the Legendre polynomial of degree 6 at x. With x = sin(theta), it is the average of a degree-6 harmonic
    over a reflection's diffraction cone, relative to the harmonic's value along the beam."""
    x2 = x * x
    return (231 * x2 ** 3 - 315 * x2 ** 2 + 105 * x2 - 5) / 16


def legendre_p6_slope(x):
    """Returns the derivative of legendre_p6 at x."""
    x2 = x * x
    return (1386 * x2 ** 2 - 1260 * x2 + 210) * x / 16


def _harmonics6_raw(u):
    """Returns the 13 real spherical harmonics of degree 6 at unit vectors u (..., 3) as unnormalized functions. The
    first is symmetric about z. The others come in pairs, with cos(m phi) and sin(m phi) for m = 1 to 6."""
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    leg = np.polynomial.legendre.Legendre.basis(TEXTURE6_DEGREE)
    out = []
    c, s = torch.ones_like(x), torch.zeros_like(x)                     # the real and imaginary parts of (x + i y)^m
    for mo in range(TEXTURE6_DEGREE + 1):
        coef = leg.deriv(mo).convert(kind=np.polynomial.Polynomial).coef
        pz = torch.zeros_like(z)
        for a in coef[::-1]:                                             # Horner's rule in z
            pz = pz * z + float(a)
        if mo == 0:
            out.append(pz)
        else:
            out += [c * pz, s * pz]
        c, s = c * x - s * y, s * x + c * y
    return torch.stack(out, -1)


def harmonics6(u):
    """Returns the 13 real spherical harmonics of degree 6 at unit vectors u (..., 3) in float64. Each is scaled to a
    root mean square of 1 over the sphere, and they are orthogonal. They are the degree-6 analogue of harmonics4. The
    sphere quadrature is exact for these squares, because its Gauss-Legendre nodes and its azimuths integrate degree 12
    exactly."""
    u = torch.as_tensor(u, dtype=torch.float64)
    pts, w = _sphere_quadrature(device=u.device)
    norm = torch.sqrt((w[:, None] * _harmonics6_raw(pts) ** 2).sum(0))
    return _harmonics6_raw(u) / norm


def _cubic4_raw(u):
    """Returns the cubic harmonic of degree 4, x^4 + y^4 + z^4 - 3/5, at unit vectors u (..., 3)."""
    return (u ** 4).sum(-1) - 0.6


def _cubic6_raw(u):
    """Returns the cubic harmonic of degree 6, x^2 y^2 z^2 + (x^4 + y^4 + z^4 - 3/5) / 22 - 1/105, at unit vectors u
    (..., 3). It is orthogonal on the sphere to every polynomial of degree 4 or less."""
    return (u ** 2).prod(-1) + _cubic4_raw(u) / 22 - 1.0 / 105


def cubic6_scale():
    """Returns the factor that gives the degree-6 cubic harmonic (_cubic6_raw) the same root mean square over the sphere
    as the degree-4 one (_cubic4_raw). cubic_k6 uses it, so that the degree-6 texture coefficients have the same scale
    as the degree-4 ones."""
    pts, w = _sphere_quadrature()
    return float(torch.sqrt((w * _cubic4_raw(pts) ** 2).sum() / (w * _cubic6_raw(pts) ** 2).sum()))


def cubic_k6(lattice, ns):
    """Returns, for each h^2 + k^2 + l^2 in ns, the cubic harmonic of degree 6 (_cubic6_raw times cubic6_scale) at the
    unit vector along (h, k, l), averaged over the (h, k, l) that the lattice type allows. It is the degree-6 analogue of
    cubic_k4, and shape_model 'cubic46' uses it. A hexagonal lattice ("hcp:<c/a>") has no cubic harmonic, so its values
    are 0."""
    from .bragg import LATTICES, hcp_ratio
    if hcp_ratio(lattice) is not None:
        return [0.0] * len(ns)
    allowed = LATTICES[lattice]
    scale = cubic6_scale()
    out = []
    for n in ns:
        n = int(round(n)); hm = int(math.isqrt(n)) + 1
        hkl = [(h, k, l) for h in range(-hm, hm + 1) for k in range(-hm, hm + 1) for l in range(-hm, hm + 1)
               if h * h + k * k + l * l == n and allowed(abs(h), abs(k), abs(l))]
        u = torch.as_tensor(hkl, dtype=torch.float64) / math.sqrt(n)
        out.append(scale * float(_cubic6_raw(u).mean()))
    return out


def cubic46_min(a, b):
    """Returns the smallest value of 1 + a P4(x) + b P6(x) over x in [0, 1], for tensors a and b of the same shape. P4 and
    P6 are the Legendre polynomials of degree 4 and 6, and x is sin(theta). It is exact, because the function is a cubic
    in x^2, and its smallest value lies at an end of [0, 1] or where its derivative in x^2 is zero."""
    a = a.double(); b = b.double()
    c2 = 693 * b / 16                                                    # the derivative in s = x^2: c2 s^2 + c1 s + c0
    c1 = 70 * a / 8 - 630 * b / 16
    c0 = -30 * a / 8 + 105 * b / 16
    sq = (c1 * c1 - 4 * c2 * c0).clamp_min(0).sqrt()
    qq = -0.5 * (c1 + torch.where(c1 >= 0, sq, -sq))
    roots = [qq / c2, c0 / qq]                                           # a stable form of the quadratic's roots
    cand = [torch.zeros_like(a), torch.ones_like(a)] + [torch.nan_to_num(s_, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
                                                          for s_ in roots]
    x = torch.stack(cand, 0).sqrt()
    p4 = (35 * x ** 4 - 30 * x ** 2 + 3) / 8
    return (1 + a[None] * p4 + b[None] * legendre_p6(x)).amin(0)


def legendre_l(x, l):
    """Returns the Legendre polynomial of degree l at x (a tensor), by Horner's rule on its power-series coefficients."""
    coef = np.polynomial.legendre.Legendre.basis(l).convert(kind=np.polynomial.Polynomial).coef
    out = torch.zeros_like(x)
    for a in coef[::-1]:
        out = out * x + float(a)
    return out


def legendre_l_slope(x, l):
    """Returns the derivative of the Legendre polynomial of degree l at x (a tensor)."""
    coef = np.polynomial.legendre.Legendre.basis(l).deriv().convert(kind=np.polynomial.Polynomial).coef
    out = torch.zeros_like(x)
    for a in coef[::-1]:
        out = out * x + float(a)
    return out


def _harmonics_raw(u, l):
    """Returns the 2 l + 1 real spherical harmonics of degree l at unit vectors u (..., 3) as unnormalized functions,
    in the order of _harmonics6_raw: the one symmetric about z, then the cos(m phi) and sin(m phi) pairs for m = 1 to
    l."""
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    leg = np.polynomial.legendre.Legendre.basis(l)
    out = []
    c, s = torch.ones_like(x), torch.zeros_like(x)
    for mo in range(l + 1):
        coef = leg.deriv(mo).convert(kind=np.polynomial.Polynomial).coef
        pz = torch.zeros_like(z)
        for a in coef[::-1]:
            pz = pz * z + float(a)
        if mo == 0:
            out.append(pz)
        else:
            out += [c * pz, s * pz]
        c, s = c * x - s * y, s * x + c * y
    return torch.stack(out, -1)


def harmonics_l(u, l):
    """Returns the 2 l + 1 real spherical harmonics of degree l at unit vectors u (..., 3) in float64, each scaled to a
    root mean square of 1 over the sphere. Shape models 'cubic468' and 'cubic46810' use them for degrees 8 and 10. The
    sphere quadrature is exact for their squares up to degree 10."""
    u = torch.as_tensor(u, dtype=torch.float64)
    pts, w = _sphere_quadrature(device=u.device)
    norm = torch.sqrt((w[:, None] * _harmonics_raw(pts, l) ** 2).sum(0))
    return _harmonics_raw(u, l) / norm


def _cubic_raw(u, l):
    """Returns P_l(x) + P_l(y) + P_l(z) at unit vectors u (..., 3). It is invariant under the cubic point group. At
    degrees 4, 6, 8 and 10 cubic symmetry admits only one such function, so for l = 8 and 10 it is the crystal-side
    function of a degree-l cubic texture, up to a constant factor."""
    return legendre_l(u[..., 0], l) + legendre_l(u[..., 1], l) + legendre_l(u[..., 2], l)


def cubic_kl(lattice, ns, l):
    """Returns, for each h^2 + k^2 + l^2 in ns, the degree-l cubic harmonic at the unit vector along (h, k, l), averaged
    over the (h, k, l) that the lattice type allows. The harmonic is _cubic_raw scaled to the root mean square over the
    sphere of the degree-4 one (_cubic4_raw). It is the degree-l analogue of cubic_k4 and cubic_k6, used by shape
    models 'cubic468' and 'cubic46810'. A hexagonal lattice gives 0."""
    from .bragg import LATTICES, hcp_ratio
    if hcp_ratio(lattice) is not None:
        return [0.0] * len(ns)
    allowed = LATTICES[lattice]
    pts, w = _sphere_quadrature()
    scale = float(torch.sqrt((w * _cubic4_raw(pts) ** 2).sum() / (w * _cubic_raw(pts, l) ** 2).sum()))
    out = []
    for n in ns:
        n = int(round(n)); hm = int(math.isqrt(n)) + 1
        hkl = [(h, k, m) for h in range(-hm, hm + 1) for k in range(-hm, hm + 1) for m in range(-hm, hm + 1)
               if h * h + k * k + m * m == n and allowed(abs(h), abs(k), abs(m))]
        u = torch.as_tensor(hkl, dtype=torch.float64) / math.sqrt(n)
        out.append(scale * float(_cubic_raw(u, l).mean()))
    return out


def texture_blocks(shape_model):
    """Returns the (start, stop) of each degree's coefficients within a material's coefficients for a harmonic texture
    model (TEXTURE_DEGREES): 9 for degree 4, then 13 for degree 6, 17 for degree 8 and 21 for degree 10."""
    out, o = [], 0
    for l in TEXTURE_DEGREES[shape_model]:
        out.append((o, o + 2 * l + 1)); o += 2 * l + 1
    return out


# A global parameter whose Fisher information is below this fraction of the largest is held in the global step.
INFO_FLOOR = 1e-12
CONTAM_MAX_SHARE = 0.99      # the contamination shares' largest sum per bin (the neutrons keep the rest)
LATTICE_HALF_WIDTH = 0.008   # relative half width of the lattice parameter search
LATTICE_COARSE_STEP = 5e-4   # relative spacing of its coarse grid: about a Bragg edge's width
LATTICE_TOL = 1e-6           # relative tolerance of its golden-section refinement
GOLDEN = (math.sqrt(5) - 1) / 2   # the golden section's ratio
CUBIC4_BOUND = 1.0               # cubic4: the bound on each degree-4 texture coefficient
KERNEL_LAG_SE = 1.0              # a free resolution kernel moves only on the global step's Fisher iterations once its last
                                 # move was below this many standard errors (RMS); before that, on every step
# FitB.fisher_rays takes this value to size the Fisher information's ray subset by the number of free global parameters.
# It is FitB's default.
FISHER_RAYS_AUTO = "auto"
# With FISHER_RAYS_AUTO, the ray subset holds this many rays per free global parameter. The subset's error in the Fisher
# information shrinks as one over the square root of its rays. A material's parameters learn only from the rays that
# cross it, and each added material adds parameters, so the subset grows with the parameter count.
FISHER_RAYS_PER_PARAMETER = 2048
FISHER_RAYS_SEED = 0             # This seed places each sampled ray within its stratum (FitB.fisher_subset).
# A chunk of the global step's Fisher passes holds FitB.chunk / GLOBAL_CHUNK_SHARE rays, and at least GLOBAL_CHUNK_MIN.
GLOBAL_CHUNK_SHARE = 4
GLOBAL_CHUNK_MIN = 64
# A chunk also holds fewer rays when its Jacobian, one column per free global parameter over the fine and the data
# bins, would pass GLOBAL_JAC_GB. Per-view parameters (the detector gain) make the columns many at full resolution.
GLOBAL_JAC_GB = 4
MODEL_FLOOR = 1e-12              # The global Fisher passes clamp the model from below at this value.
P4_MIN = -3.0 / 7.0                # the smallest value of the Legendre polynomial P4 (at x^2 = 3/7)
CUBIC4_FLOOR = 0.05              # cubic4: the smallest texture factor (a truncated expansion can go negative)
CUBIC4_QUADRATURE = (12, 24)     # cubic4: Gauss-Legendre nodes in cos(polar) x uniform azimuths, exact for degree 8
VIEW_TEXTURES = ("cubic4", "cubic46", "cubic468", "cubic46810")   # shape models whose spectra depend on the view
# shape_model 'cubic46' adds the degree-6 cubic harmonic to cubic4. It uses CUBIC4_FLOOR as its smallest texture factor.
TEXTURE6_DEGREE = 6              # the degree of the second cubic harmonic (harmonics6, cubic_k6)
CUBIC4_COEFFS = 9                # the number of degree-4 texture coefficients per material (harmonics4)
CUBIC6_COEFFS = 13               # the number of degree-6 texture coefficients per material (harmonics6)
CUBIC6_BOUND = 1.0               # cubic46: the bound on each degree-6 texture coefficient
# the number of texture coefficients per material and basis function for each view-dependent shape model
TEXTURE_COEFFS = {"cubic4": CUBIC4_COEFFS, "cubic46": CUBIC4_COEFFS + CUBIC6_COEFFS}
# Shape models 'cubic468' (TEXTURE_DEFAULT) and 'cubic46810' add the degree-8 and then the degree-10 cubic
# harmonics, 17 and 21 more coefficients. Cubic symmetry admits one crystal-side function at each of these degrees
# (cubic_kl).
TEXTURE_DEGREES = {"cubic4": (4,), "cubic46": (4, 6), "cubic468": (4, 6, 8), "cubic46810": (4, 6, 8, 10)}
HIGH_TEXTURES = ("cubic468", "cubic46810")
HIGH_WINDOWED = True             # 'cubic468' and 'cubic46810' take the windowed sum (False: every bin, as a check)
# The default per-voxel texture model (degrees 4, 6 and 8). Drivers use it when they ask for a per-voxel texture without
# naming a shape model.
TEXTURE_DEFAULT = "cubic468"
FLOOR_GRID = 1001                # their floor check: points in sin(theta) at which the factor is evaluated
FLOOR_GRID_MARGIN = 0.02         # their floor check: a ray within this of CUBIC4_FLOOR on the grid sums every bin
TEXTURE_COEFFS.update({m_: sum(2 * l_ + 1 for l_ in TEXTURE_DEGREES[m_]) for m_ in HIGH_TEXTURES})
EDGE_SPREAD_MIN = 1e-3           # edge_step: an edge spread below this share of a fine bin is a sharp step
WINDOW_COMPILE = True             # compile the windowed spectrum's assembly on a GPU (fused passes; no-gradient evaluations)
SHARED_WINDOW = False             # FitB.shared_window: one spectral window per material for all chunks of a pass, its fixed parts
                                  # computed once per state (rounding-level changes; needs lean_syncs)
DEVIANCE_COMPILE = False          # FitB.deviance_compile: compile each chunk's deviance and its sum on a GPU (rounding-level changes)
EDGE_SPREAD_REACH = 8.0          # edge spread: bins farther than this many widths from an edge take the sharp step's share
SHAPE_MODELS = (None, "extinction", "texture", "cubic4", "cubic46", "cubic468", "cubic46810")   # the shape models Hybrid2 accepts
CONTAM_INNER_ITERS = 300     # inner accelerated proximal-gradient iterations of the contamination Newton step
CONTAM_POWER_ITERS = 30      # power iterations for the largest curvature (the inner step size) of that step
CONTAM_STEP_MARGIN = 1.05    # the inner step is 1 / (this x the largest curvature)
LEGENDRE_DEGREE = 8          # the smooth part's polynomial degree (the spline's effective degrees of freedom
                             # on the real Fe cube, q79, were 8.9)
LEGENDRE_CURVATURE = 1e-2    # the smooth part's curvature penalty weight relative to FitB.ridge (q79 used 1.1e-2)
WINDOW_BUCKET = 8            # lean_syncs rounds a pass's window width up to a multiple of this many fine bins.
WINDOW_SLACK = 2             # With lean_syncs, this many fine bins are added to a pass's window width. A strain held in
                             # single or in double precision can move a window by one bin at either end.
# FitB's t_storage takes these values. 'device' keeps T as it is given, and 'host' keeps T in host memory.
T_STORAGES = ("device", "host")
STORE_BLOCK_RAYS = 65536     # FitB copies the transmission into its storage this many rays at a time.
# FitB's t_dtype takes this value to store T in float16. The default, None, keeps T's own dtype.
T_HALF = "float16"
# float16 storage refuses a transmission with a value beyond plus or minus this number, the largest finite float16.
HALF_MAX = float(torch.finfo(torch.float16).max)
# Positive float16 values below this number, the smallest normal float16, keep fewer significant bits.
HALF_TINY = float(torch.finfo(torch.float16).tiny)
HALF_SAMPLE_RAYS = 4096      # half_rounding samples at most this many rays for its logged statistics.
# pinned_empty passes this cudaHostRegister flag (cudaHostRegisterPortable), so every GPU treats the memory as pinned.
HOST_REGISTER_PORTABLE = 1
# With lean_passes, the fit keeps at most this many GB of the chunks' model parts (FitB.mean's n and beta) on the device,
# for a later pass at the same state. The chunks beyond it are computed again. FitB.keep_gb starts at this value.
# The fit keeps less when LEAN_KEEP_FREE_SHARE of the device's free memory is smaller.
LEAN_KEEP_GB = 8.0
GB = 1e9                     # bytes per gigabyte (the unit of LEAN_KEEP_GB)
# FitB's t_storage takes this value, the default, to choose 'host' or 'device' itself (transmission_buffer).
T_STORAGE_AUTO = "auto"
# Automatic storage pins a copy of T in host memory only when T takes at most this share of the free host memory.
T_HOST_MAX_SHARE = 0.5
# When T cannot be pinned, automatic storage moves T to the GPU only when T takes at most this share of the GPU's
# available memory.
DEVICE_T_SHARE = 0.5
# When the fisher_rays subset would hold at least this share of the kept rays, the global step uses all rays.
FISHER_RAYS_MAX_SHARE = 0.5
# The fit uses all rays when the subset's Fisher diagonal for a parameter differs from the full one by more than this
# fraction.
FISHER_CHECK_TOL = 0.5
# With lean_passes, the kept model parts take at most this share of the free memory of the fit's device.
LEAN_KEEP_FREE_SHARE = 0.5
GLOBAL_SETTLE = False            # FitB.global_settle starts at this value (False: a global step at every call). The speed
                                 # options stay off: on the measured Fe cube they departed from the default by 2.2x the
                                 # run-to-run spread of the strain (q1626, 2026-12-02).
# FitB.global_settle uses the next four values. A global step whose move is below GLOBAL_SETTLED_SE standard errors (root
# mean square, in the data's Fisher metric) counts as settled. A step whose predicted move is that small is not tried.
GLOBAL_SETTLED_SE = 0.1
GLOBAL_SETTLE_PATIENCE = 2       # After this many settled steps in a row, global_step skips its calls.
GLOBAL_SETTLE_EVERY = 5          # While it skips, every this many calls still take a step.
# A skipped call takes a step after all when the rays' projected densities have changed by more than
# GLOBAL_SETTLE_W_CHANGE (root mean square, relative) since the last step, or their mean strains by more than
# GLOBAL_SETTLE_EPS_CHANGE (root mean square, weighted by the projected density).
GLOBAL_SETTLE_W_CHANGE = 1e-2
GLOBAL_SETTLE_EPS_CHANGE = 2e-5
# With FitB.global_subset_grad, the gradient comes from the fisher_rays subset while the subset's expected sampling error
# in the step is below this share of the step, both measured in standard errors.
GLOBAL_SUBSET_GRAD_TOL = 0.3
# With lean_syncs, one window width serves a whole pass only while it is at most this many times the widest chunk's own
# width.
WINDOW_PLAN_MAX_RATIO = 3.0
DENSE_ROWS = 4096         # Hybrid2.spectra's exact dense sum takes this many rays at a time (memory: rays x edges x fine bins)
# FitB.window_split (with lean_syncs; on by default): the window width serves the bulk of the rays, and the few rays
# whose edges reach beyond it are summed in a separate evaluation with their own window. The results are the same up to
# rounding. The bulk is each edge's range between the WINDOW_BULK_QUANTILE and 1 - WINDOW_BULK_QUANTILE quantiles of
# the rays' edge positions, widened by the same quantile of the rays' edge spreads (as _window_bins widens an extent).
WINDOW_SPLIT = True
WINDOW_BULK_QUANTILE = 1e-3
# FitB.floor_split (with lean_syncs; on by default): in a chunk where some rays' texture factor could reach CUBIC4_FLOOR,
# only those rays take the sum over every bin, and the chunk's other rays keep the windowed sum. The results are the
# same up to rounding. Off, one such ray sends its whole chunk to the sum over every bin.
FLOOR_SPLIT = True
WINDOW_BULK_SAMPLE = 1_000_000   # the bulk's quantiles are taken over at most about this many rays (evenly spaced)
# FitB.set_detector_gain: a detector response that drifts during the experiment, as a fixed detector pattern s times a
# level a per view (the log gain of view v's pixel p is c[v, tile] + a[v] s[p]), fitted with the volume from the
# transmission alone.
DETECTOR_GAIN_ITERS = 10         # detector_gain_step: alternations of the pattern's and the views' Newton steps per call
DETECTOR_GAIN_HALVINGS = 30      # ... a Newton step is halved at most this many times until the loss does not rise
DETECTOR_GAIN_MIN_VIEWS = 3      # ... a pixel's pattern value is fitted only when the likelihood holds it in this many views
DETECTOR_GAIN_SEED = 0           # ... the seed of the views' starting levels (the pattern's search starts from them)
CGROUP_ROOT = "/sys/fs/cgroup"   # host_free_bytes reads the memory limits of the process's control groups below this.
PROC_SELF_CGROUP = "/proc/self/cgroup"   # This file names the process's control groups.


def half_rounding(T, d):
    """half_rounding measures what float16 storage does to the transmission T (rays, bins) at the counts per bin d
    (bins,). FitB logs the result. It returns the smallest and the largest value of T. It also samples every k-th ray,
    at most HALF_SAMPLE_RAYS rays. Over the sample, it returns the share of positive values below HALF_TINY, the root
    mean square relative rounding error of the positive values, and the median counts per bin (T times d). It raises
    ValueError when a value of T lies beyond plus or minus HALF_MAX, because float16 cannot hold that value."""
    lo, hi = (float(v) for v in torch.aminmax(T))
    if max(hi, -lo) > HALF_MAX:
        raise ValueError(f"float16 storage needs every value of the transmission within +-{HALF_MAX}. "
                         f"The values range from {lo} to {hi}.")
    x = T[::max(1, T.shape[0] // HALF_SAMPLE_RAYS)].double()
    xp = x[x > 0]
    rel = (xp.half().double() - xp) / xp
    counts = x * torch.as_tensor(d, device=x.device, dtype=torch.float64)
    return dict(min=lo, max=hi, sampled_rays=int(x.shape[0]),
                tiny_share=float((xp < HALF_TINY).double().mean()) if xp.numel() else 0.0,
                rms_relative_rounding=float(rel.pow(2).mean().sqrt()) if xp.numel() else 0.0,
                median_counts_per_bin=float(counts.median()))


def _compute_device(dev):
    """_compute_device returns the torch device dev. When dev names a GPU without an index, it returns the current
    GPU with its index."""
    d = torch.device(dev)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def pinned_empty(shape, dtype, device=None):
    """pinned_empty returns an uninitialized host tensor that is pinned (page-locked) for fast copies to a GPU. Use it
    for a large host array that is copied to the GPU in parts, such as the transmission T with t_storage 'host'.
    torch.empty(..., pin_memory=True) rounds each pinned block up to a power of two of bytes, and it keeps freed blocks
    pinned. So it can pin up to twice the size of a large tensor. pinned_empty pins only the pages that the tensor
    covers. The pages are unpinned when the tensor and all its views are freed. device is the GPU that the tensor is
    copied to. The default, None, means the current GPU. When device is not a GPU, when CUDA is missing, or when
    pinning fails, the tensor is pageable, and its is_pinned() returns False."""
    shape = tuple(int(s) for s in shape)
    np_dtype = torch.empty(0, dtype=dtype).numpy().dtype
    nbytes = int(np.prod(shape, dtype=np.int64)) * np_dtype.itemsize
    if nbytes == 0 or not torch.cuda.is_available():
        return torch.empty(shape, dtype=dtype)
    dev = _compute_device("cuda" if device is None else device)
    if dev.type != "cuda":
        return torch.empty(shape, dtype=dtype)
    page = mmap.PAGESIZE
    span = -(-nbytes // page) * page                  # The pinned range covers the tensor's bytes in whole pages.
    buf = np.empty(span + page, np.uint8)             # The extra page lets the pinned range start on a page boundary.
    start = -buf.ctypes.data % page
    arr = buf[start:start + nbytes].view(np_dtype).reshape(shape)
    ptr = arr.ctypes.data
    with torch.cuda.device(dev):
        err = int(torch.cuda.cudart().cudaHostRegister(ptr, span, HOST_REGISTER_PORTABLE))
    if err != 0:
        _clear_cuda_error(dev)
        return torch.from_numpy(arr)
    # The tensor keeps arr alive, and arr keeps buf alive. So buf is freed only after the tensor and all its views.
    # The finalizer runs before numpy frees buf's memory. It does not run at exit, when the process frees everything.
    weakref.finalize(buf, _unpin, ptr, dev).atexit = False
    return torch.from_numpy(arr)


def _unpin(ptr, dev):
    """_unpin unpins the host memory at ptr that pinned_empty pinned. It first waits for the GPU dev to finish its
    queued work, because a copy from that memory may still be running."""
    try:
        torch.cuda.synchronize(dev)
    finally:
        torch.cuda.cudart().cudaHostUnregister(ptr)


def _clear_cuda_error(dev):
    """_clear_cuda_error clears the error flag that a failed CUDA runtime call leaves behind. Torch would otherwise
    report that error at its next kernel launch. The function launches a small kernel on dev. The kernel's launch
    check reads the flag and clears it, and the function drops the error that the check raises."""
    try:
        torch.ones(1, device=dev).add_(1)
    except Exception:
        pass


class FallbackWarning(UserWarning):
    """A FallbackWarning says that a fit turned off a speed option, or used a slower path, because of its data or its
    computer. Its message says what this changes for the fit and what the user can do."""


_PROCESS_WARNED = set()      # The keys of the warnings about the computer. Each of them is issued once per process.
# _PIN_FAILED holds the GPU indices on which pinning failed in this process. Later calls do not try to pin again.
_PIN_FAILED = set()
CALLER_STACKLEVEL = 2        # warnings.warn names its caller's caller at this stack level.


def _user_stacklevel():
    """_user_stacklevel returns the stacklevel for a warnings.warn call in its caller, so that the warning names the
    first line outside this package. It returns CALLER_STACKLEVEL when the stack ends inside the package."""
    frame = sys._getframe(CALLER_STACKLEVEL)       # This frame is the one that the caller's warnings.warn names.
    level = CALLER_STACKLEVEL
    while frame is not None and frame.f_globals.get("__name__", "").startswith("mbirtorch"):
        frame = frame.f_back
        level += 1
    return level if frame is not None else CALLER_STACKLEVEL


def _warn_once(owner, key, text):
    """_warn_once issues text as a FallbackWarning once for owner and key. owner is a fit, or None for a warning about
    the computer, which is issued once per process."""
    seen = _PROCESS_WARNED if owner is None else owner.__dict__.setdefault("_warned", set())
    if key in seen:
        return
    seen.add(key)
    warnings.warn(text, FallbackWarning, stacklevel=_user_stacklevel())


def _read_text(path):
    """_read_text returns the stripped text of the file at path."""
    with open(path) as fh:
        return fh.read().strip()


def _cgroup_room(folder, limit_name, usage_name, total, inactive=False):
    """_cgroup_room returns the bytes that the control group in folder still allows, or None when it sets no limit.
    limit_name and usage_name name its limit file and its usage file. A limit at or above total counts as no limit.
    With inactive=True, the inactive file pages in memory.stat count as free, because the kernel can drop them."""
    try:
        text = _read_text(os.path.join(folder, limit_name))
        if text == "max":
            return None
        limit = int(text)
        if limit >= total:
            return None
        room = limit - int(_read_text(os.path.join(folder, usage_name)))
    except (OSError, ValueError):
        return None
    if inactive:
        try:
            for line in _read_text(os.path.join(folder, "memory.stat")).splitlines():
                name, _, value = line.partition(" ")
                if name == "inactive_file":
                    room += int(value)
                    break
        except (OSError, ValueError):
            pass
    return room


def host_free_bytes():
    """host_free_bytes returns the bytes of host memory that this process can still use. This is the system's available
    memory, or less when a control group's limit leaves less, as in a Slurm job or a capped shell."""
    mem = psutil.virtual_memory()
    free = int(mem.available)
    try:
        lines = _read_text(PROC_SELF_CGROUP).splitlines()
    except OSError:
        lines = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        if controllers == "":                      # A version 2 group is limited by its own limit and its parents'.
            root = os.path.normpath(CGROUP_ROOT)
            folder = os.path.normpath(os.path.join(root, path.strip("/")))
            while folder == root or folder.startswith(root + os.sep):
                room = _cgroup_room(folder, "memory.max", "memory.current", math.inf, inactive=True)
                if room is not None:
                    free = min(free, room)
                if folder == root:
                    break
                folder = os.path.dirname(folder)
        elif "memory" in controllers.split(","):
            folder = os.path.join(CGROUP_ROOT, "memory", path.strip("/"))
            room = _cgroup_room(folder, "memory.limit_in_bytes", "memory.usage_in_bytes", int(mem.total))
            if room is not None:
                free = min(free, room)
    return max(free, 0)


def device_free_bytes(device):
    """device_free_bytes returns the bytes that a new allocation can still get on device. On a GPU, this is
    device_budget_bytes, or less when PyTorch's per-process memory fraction leaves less. That fraction is set by
    torch.cuda.set_per_process_memory_fraction or by per_process_memory_fraction in PYTORCH_CUDA_ALLOC_CONF. On any
    other device, it is host_free_bytes."""
    dev = _compute_device(device)
    if dev.type != "cuda":
        return host_free_bytes()
    free = device_budget_bytes(dev)
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)   # Older PyTorch versions lack it.
    if get_fraction is not None:
        allowed = get_fraction(dev) * torch.cuda.get_device_properties(dev).total_memory
        free = min(free, int(allowed) - torch.cuda.memory_allocated(dev))
    return max(free, 0)


def _under_wsl():
    """_under_wsl returns True when Python runs under WSL (Windows Subsystem for Linux)."""
    return "microsoft" in platform.uname().release.lower()


def _nbytes(shape, dtype):
    """_nbytes returns the bytes of a tensor of this shape and dtype."""
    return int(np.prod([int(s) for s in shape], dtype=np.int64)) * torch.empty(0, dtype=dtype).element_size()


def _storage_message(reason, kept_on, nbytes, host_free=None, gpu_free=None):
    """_storage_message returns the text of the warning that the transmission is not kept in pinned host memory.
    reason is 'pinning' (this computer cannot pin memory) or 'host memory' (too little host memory is free). kept_on is
    'device' or 'host'. host_free and gpu_free are the free bytes that the decision saw, or None when it did not
    look."""
    t = nbytes / GB
    if reason == "pinning" and _under_wsl():
        why = "host memory cannot be pinned (page-locked) under WSL (Windows Subsystem for Linux)"
        fix = "run on Linux without WSL"
    elif reason == "pinning":
        why = "this computer cannot pin (page-lock) host memory, for example because its locked-memory limit is low"
        fix = "raise the locked-memory limit with 'ulimit -l unlimited' before starting Python"
    else:
        free = (host_free or 0) / GB
        why = (f"only {free:.1f} GB of host memory is free and a pinned copy may take at most "
               f"{T_HOST_MAX_SHARE:.0%} of it")
        fix = (f"free host memory or give the job more memory, so that at least {t / T_HOST_MAX_SHARE:.1f} GB is "
               f"free")
    if kept_on == "device":
        return (f"The fit keeps the transmission ({t:.1f} GB) in GPU memory instead of pinned host memory, because "
                f"{why}. The fit's results are the same, and it uses {t:.1f} GB more GPU memory. To keep it in host "
                f"memory, {fix}. To keep it on the GPU without this warning, pass t_storage='device' (driver: "
                f"--t-storage device).")
    gpu = "" if gpu_free is None else f", and the GPU has only {gpu_free / GB:.1f} GB free"
    if gpu_free is None:
        more = ", or pass t_storage='device' (driver: --t-storage device) when the GPU has room for it"
    else:
        more = f", or use a GPU with at least {t / DEVICE_T_SHARE:.1f} GB free"
    return (f"The fit keeps the transmission ({t:.1f} GB) in host memory without pinning it, because {why}{gpu}. "
            f"The fit's results are the same, but each copy of the transmission to the GPU is slower and no longer "
            f"overlaps the computation. To avoid this, {fix}{more}.")


def transmission_buffer(shape, dtype, device, given=None):
    """transmission_buffer returns (tensor, storage) for a transmission that a fit on device reads in chunks. storage
    is "host" or "device". On a GPU, the tensor is pinned host memory when pinning works and the tensor takes at most
    T_HOST_MAX_SHARE of the free host memory. Otherwise it is GPU memory when it takes at most DEVICE_T_SHARE of the
    GPU's free memory (device_free_bytes), and pageable host memory (given itself, when given) otherwise. The choice
    is _storage_choice's. A FallbackWarning says when it is not pinned host memory. Use it to load a large
    transmission directly into its final place. given is a host tensor of this shape and dtype, or None. The tensor
    is uninitialized unless it is given."""
    dev = _compute_device(device)
    if dev.type != "cuda":
        return (given if given is not None else torch.empty(shape, dtype=dtype, device=dev)), "device"
    if given is not None and given.is_pinned():
        return given, "host"
    nbytes = _nbytes(shape, dtype)
    host_free, gpu_free = host_free_bytes(), device_free_bytes(dev)
    place, reason = _storage_choice(nbytes, host_free, gpu_free, dev.index in _PIN_FAILED)
    if place == "pinned":
        buf = _pin_or_none(shape, dtype, dev)
        if buf is not None:
            return buf, "host"
        place, reason = _storage_choice(nbytes, host_free, gpu_free, True)
    _storage_warning(place, reason, nbytes, host_free, gpu_free)
    if place == "device":
        return torch.empty(shape, dtype=dtype, device=dev), "device"
    return (given if given is not None else torch.empty(shape, dtype=dtype)), "host"


def _storage_choice(nbytes, host_free, gpu_free, pin_failed):
    """_storage_choice returns (place, reason) for the automatic storage of a transmission of nbytes on a GPU. place is
    'pinned' (try pinned host memory), 'device' (GPU memory) or 'host' (pageable host memory). reason is None for
    'pinned'. Otherwise it is 'pinning' or 'host memory', the cause that _storage_message explains. host_free and
    gpu_free are the free bytes of host and GPU memory. pin_failed is True when pinning is known to fail."""
    if not pin_failed and nbytes <= T_HOST_MAX_SHARE * host_free:
        return "pinned", None
    reason = "pinning" if pin_failed else "host memory"
    return ("device" if nbytes <= DEVICE_T_SHARE * gpu_free else "host"), reason


def _storage_warning(place, reason, nbytes, host_free=None, gpu_free=None):
    """_storage_warning issues the FallbackWarning for a transmission of nbytes kept in place ('device' or 'host')
    instead of pinned host memory, because of reason. It is issued once per process for each place, reason and size."""
    _warn_once(None, (reason, place, round(nbytes / GB, 1)),
               _storage_message(reason, place, nbytes, host_free, gpu_free))


def _pin_or_none(shape, dtype, dev):
    """_pin_or_none returns pinned_empty's tensor when it is pinned, and None when pinning fails on the GPU dev. After
    one failure on a GPU, later calls in this process return None without trying."""
    if dev.index in _PIN_FAILED:
        return None
    buf = pinned_empty(shape, dtype, dev)
    if buf.is_pinned():
        return buf
    _PIN_FAILED.add(dev.index)                     # The pages of buf were never touched, so it cost no memory.
    return None


def resolve_t_storage(T, device):
    """resolve_t_storage returns (storage, T) with T in the place that t_storage "auto" chooses for a fit on device. A T
    on a GPU, or any T for a fit on the CPU, is kept as it is given. It keeps T's dtype, so it does not serve a fit
    that stores T in another dtype (t_dtype)."""
    dev = _compute_device(device)
    if dev.type != "cuda" or T.is_cuda:
        return "device", T
    buf, storage = transmission_buffer(T.shape, T.dtype, dev, given=T)
    if buf is not T:
        for i in range(0, T.shape[0], STORE_BLOCK_RAYS):
            buf[i:i + STORE_BLOCK_RAYS].copy_(T[i:i + STORE_BLOCK_RAYS])
    return storage, buf


_COPY_STREAMS = {}           # _copy_stream keeps the side stream of each GPU in this dictionary.


def _copy_stream(device):
    """_copy_stream returns the side stream on which FitB prefetches chunks of the transmission to device. Each GPU
    has one such stream."""
    if device not in _COPY_STREAMS:
        _COPY_STREAMS[device] = torch.cuda.Stream(device)
    return _COPY_STREAMS[device]


def edge_step(off, hf, width=None, where=False, skew=None):
    """Each fine bin's share below a Bragg edge: off is the edge's position less the bin's lower end, hf the bin width
    (the edge a sharp step, so the share is clamp(off / hf, 0, 1)). With width (the standard deviation of the edge's
    position, broadcastable to off), the share's expectation over a Gaussian edge position:
    (G(off) - G(off - hf)) / hf with G(u) = u Phi(u / width) + width phi(u / width). It is the sum of the edges of a ray
    whose strain along the beam has that spread (to second order in the spread; see FitB.eps_sd). With where=True, the
    function gives the same values without waiting for the GPU. It then evaluates the spread's formula on every
    element, so use it only for small arrays, such as a window's (FitB.lean_syncs).

    skew (broadcastable to off, used only with width) is the third cumulant k3 of the edge's position, in the units of
    off cubed. The share is then its expectation over the first Edgeworth density of the edge's position,
    phi_w(x) - (k3 / 6) phi_w'''(x), where phi_w is the Gaussian density with the standard deviation width. That
    expectation is S(off) + (k3 / 6) S'''(off). S is the Gaussian share above, and S''' is its third derivative with
    respect to off: S''' = (G3(off) - G3(off - hf)) / hf with G3(u) = -(u / width^3) phi(u / width). As a function of
    the bin's lower end x, the term is -(k3 / 6) d^3 S / dx^3. Use skew when a ray's strain along the beam is skewed
    (FitB.eps_k3)."""
    sharp = (off / hf).clamp(0, 1)
    if width is None:
        return sharp
    w = torch.as_tensor(width, dtype=off.dtype, device=off.device).clamp_min(1e-12 * hf).expand_as(off)
    # only bins within EDGE_SPREAD_REACH widths of the edge differ from the sharp step: elsewhere the share is 0 or 1 to
    # the dtype's precision, so the error functions are evaluated there alone
    near = (w > EDGE_SPREAD_MIN * hf) & (off > -EDGE_SPREAD_REACH * w) & (off < hf + EDGE_SPREAD_REACH * w)
    o, ww = _near_values(near, off, w, hf, where)
    G = lambda u: u * 0.5 * torch.erfc(-u / (ww * math.sqrt(2))) + ww * torch.exp(-0.5 * (u / ww) ** 2) / math.sqrt(2 * math.pi)
    val = (G(o) - G(o - hf)) / hf
    if skew is not None:
        k = _near_skew(near, skew, off, where)
        val = val + k / 6 * (_skew_g3(o, ww) - _skew_g3(o - hf, ww)) / hf
    if where:
        return torch.where(near, val, sharp)
    return sharp.index_put((near,), val)


def edge_step_slopes(off, hf, width=None, where=False, skew=None):
    """The derivatives of edge_step(off, hf, width) with respect to off and to width, as edge_step evaluates it (the
    sharp step's slope 1 / hf inside the bin, the spread step's within EDGE_SPREAD_REACH widths of the edge). The
    argument where has the same meaning as in edge_step.

    With skew (see edge_step), the derivatives are those of edge_step(off, hf, width, skew=skew), and a third value is
    returned. It is the derivative with respect to skew, S''' / 6."""
    d_off = ((off > 0) & (off < hf)).to(off.dtype) / hf
    d_w = torch.zeros_like(off)
    if width is None:
        return (d_off, d_w) if skew is None else (d_off, d_w, torch.zeros_like(off))
    w = torch.as_tensor(width, dtype=off.dtype, device=off.device).clamp_min(1e-12 * hf).expand_as(off)
    near = (w > EDGE_SPREAD_MIN * hf) & (off > -EDGE_SPREAD_REACH * w) & (off < hf + EDGE_SPREAD_REACH * w)
    o, ww = _near_values(near, off, w, hf, where)
    Phi = lambda u: 0.5 * torch.erfc(-u / (ww * math.sqrt(2)))
    phi = lambda u: torch.exp(-0.5 * (u / ww) ** 2) / math.sqrt(2 * math.pi)
    if skew is None:
        if where:
            return torch.where(near, (Phi(o) - Phi(o - hf)) / hf, d_off), torch.where(near, (phi(o) - phi(o - hf)) / hf, d_w)
        d_off = d_off.index_put((near,), (Phi(o) - Phi(o - hf)) / hf)
        d_w = d_w.index_put((near,), (phi(o) - phi(o - hf)) / hf)
        return d_off, d_w
    k = _near_skew(near, skew, off, where)
    # The skew term (k / 6) S''' has the derivative (k / 6) S'''' with respect to off, (k / 6) dS'''/dwidth with respect
    # to the width and S''' / 6 with respect to k. G4 and G3w are the matching derivatives of G3.
    G4 = lambda u: ((u / ww) ** 2 - 1) * phi(u) / ww ** 3
    G3w = lambda u: -u * phi(u) * ((u / ww) ** 2 - 3) / ww ** 4
    vals = ((Phi(o) - Phi(o - hf)) / hf + k / 6 * (G4(o) - G4(o - hf)) / hf,
            (phi(o) - phi(o - hf)) / hf + k / 6 * (G3w(o) - G3w(o - hf)) / hf,
            (_skew_g3(o, ww) - _skew_g3(o - hf, ww)) / (6 * hf))
    base = (d_off, d_w, torch.zeros_like(off))
    if where:
        return tuple(torch.where(near, v, b) for v, b in zip(vals, base))
    return tuple(b.index_put((near,), v) for v, b in zip(vals, base))


def _skew_g3(u, w):
    """Returns the third derivative of edge_step's G at u for the spread w: -(u / w^3) phi(u / w), with phi the standard
    normal density. edge_step uses it for the skew term."""
    return -u * torch.exp(-0.5 * (u / w) ** 2) / (math.sqrt(2 * math.pi) * w ** 3)


def _row_part(x, i, j):
    """Rows i to j of a per-ray argument of Hybrid2.spectra: None, a tensor of per-ray values, a RayTexture or a pair of
    tensors (a spread and its third cumulant)."""
    if x is None:
        return None
    if isinstance(x, RayTexture):
        return RayTexture(x.views[i:j], [None if q is None else q[i:j] for q in x.Q])
    if isinstance(x, tuple):
        return tuple(_row_part(v, i, j) for v in x)
    return x[i:j]


def _spread_parts(sd):
    """Returns the strain spread and the third cumulant of the strain along the beam from the argument sd of
    Hybrid2.spectra and its kin. sd is None, a spread tensor (Pc, R) or a pair (spread, third cumulant) of such tensors
    (FitB._sd with FitB.eps_k3). The third cumulant is None unless sd is a pair."""
    if isinstance(sd, tuple):
        return sd
    return sd, None


def _near_skew(near, skew, off, where):
    """Returns the third cumulants skew (broadcastable to off) at the elements where edge_step evaluates the spread's
    formula (_near_values). With where, these are all the elements, and the elements away from the edge get 0."""
    k = torch.as_tensor(skew, dtype=off.dtype, device=off.device).expand_as(off)
    if not where:
        return k[near]
    return torch.where(near, k, torch.zeros_like(off))


def _near_values(near, off, w, hf, where):
    """Returns the offsets and the spreads at which edge_step evaluates the spread's formula. Without where, these are
    the elements near the edge. With where, these are all the elements, and the elements away from the edge get an
    offset of 0 and a spread of one bin width. That keeps the formula and its derivatives finite where torch.where
    discards them."""
    if not where:
        return off[near], w[near]
    return torch.where(near, off, torch.zeros_like(off)), torch.where(near, w, torch.full_like(off, hf))


def _hi_lin(A6, C6):
    """The rays' higher-degree terms below the window: A6 (Pc,) x C6 (Kf,), or the sum over degrees of A6 (Pc, D) x C6
    (D, Kf)."""
    return A6[:, None] * C6[None, :] if A6.dim() == 1 else A6 @ C6


def _hi_q(A6, q, BqA6):
    """The rays' higher-degree slope terms below the window: (A6 q) BqA6 with A6 (Pc,) and BqA6 (n_e, Kf), or the sum
    over degrees with A6 (Pc, D) and BqA6 (D, n_e, Kf). q (Pc, n_e) is each ray's 1 / edge."""
    if A6.dim() == 1:
        return (A6[:, None] * q) @ BqA6
    out = (A6[:, :1] * q) @ BqA6[0]
    for d in range(1, A6.shape[1]):
        out = out + (A6[:, d:d + 1] * q) @ BqA6[d]
    return out


def _hi_fac(kp6, A6):
    """The rays' higher-degree factor terms in the window (Pc, n_e, wb): kp6 (n_e, wb) x A6 (Pc,), or the sum over
    degrees with kp6 (D, n_e, wb) and A6 (Pc, D)."""
    if A6.dim() == 1:
        return kp6[None] * A6[:, None, None]
    out = kp6[0][None] * A6[:, 0, None, None]
    for d in range(1, A6.shape[1]):
        out = out + kp6[d][None] * A6[:, d, None, None]
    return out


def _hi_C(coef, below, p6):
    """The higher-degree constant parts below the window: coef (n_e,) @ (below p6) (Kf,), or per degree with coef (D,
    n_e) and p6 (D, n_e, Kf), (D, Kf)."""
    if coef.dim() == 1:
        return coef @ (below * p6)
    return torch.einsum('de,def->df', coef, below[None] * p6)


def _hi_gather(p6, idx):
    """p6 (n_e, Kf) or (D, n_e, Kf) at the window bins idx (n_e, wb)."""
    return p6.gather(-1, idx.expand(*p6.shape[:-1], idx.shape[-1]))


def _window_terms(off, w, hf, t, ee, h, valid, kp4, A, k3=None, kp6=None, A6=None):
    """The windowed spectrum's per-bin edge terms (Pc, n_e, wb): height x edge step x slope x cubic4 factor, for the
    window offsets off. w (Pc, n_e, 1) the edge's spread (zeros for none), kp4 (n_e, wb) k4 x P4 or None, A (Pc,) the
    rays' texture term or None. The same values as edge_step and spectra's window, evaluated on the whole window with
    torch.where (the window is a few tens of bins), so torch.compile can fuse it (WINDOW_COMPILE).
    For shape_model 'cubic46', kp6 (n_e, wb) is k6 x P6 and A6 (Pc,) is the rays' degree-6 texture term. For
    'cubic468' and 'cubic46810' they carry a leading axis over the degrees above 4 (_hi_fac)."""
    # k3 (Pc, n_e, 1) is the third cumulant of the edge's position (edge_step's skew), or None.
    sharp = (off / hf).clamp(0, 1)
    ww = w.clamp_min(1e-12 * hf)
    sq2 = math.sqrt(2.0); isq2pi = 1.0 / math.sqrt(2 * math.pi)
    G = lambda u: u * 0.5 * torch.erfc(-u / (ww * sq2)) + ww * torch.exp(-0.5 * (u / ww) ** 2) * isq2pi
    near = (w > EDGE_SPREAD_MIN * hf) & (off > -EDGE_SPREAD_REACH * ww) & (off < hf + EDGE_SPREAD_REACH * ww)
    smooth = (G(off) - G(off - hf)) / hf
    if k3 is not None:
        smooth = smooth + k3 / 6 * (_skew_g3(off, ww) - _skew_g3(off - hf, ww)) / hf
    step = torch.where(near, smooth, sharp)
    shape = 1 - t[None, :, None] * (off - 0.5 * hf) / ee[:, :, None]
    if kp4 is not None and kp6 is None:
        shape = shape * (1 + kp4[None] * A[:, None, None]).clamp_min(CUBIC4_FLOOR)
    elif kp4 is not None:
        shape = shape * (1 + kp4[None] * A[:, None, None] + _hi_fac(kp6, A6)).clamp_min(CUBIC4_FLOOR)
    return h[None, :, None] * step * shape * valid[None]


def _assemble_spectrum(C0, Bq, q, C1, BqA, A, off, w, hf, t, ee, h, valid, kp4, idx, x2, smooth, k3=None,
                       C6=None, BqA6=None, A6=None, kp6=None):
    """The windowed spectrum (Pc, Kf) from its parts (see Hybrid2._ray_spectrum): below the windows the matrix
    products C0 + q Bq (+ A C1 + (A q) BqA with a texture), the windows' bin-by-bin edge terms added at idx, times
    x^2, plus the smooth part. One function, so torch.compile can fuse its passes over the (rays x bins) arrays.
    For shape_model 'cubic46', C6, BqA6, A6 and kp6 are the degree-6 analogues of C1, BqA, A and kp4."""
    out = C0[None, :] + q @ Bq
    if A is not None:
        out = out + A[:, None] * C1[None, :] + (A[:, None] * q) @ BqA
    if A6 is not None:
        out = out + _hi_lin(A6, C6) + _hi_q(A6, q, BqA6)
    win = _window_terms(off, w, hf, t, ee, h, valid, kp4, A, k3, kp6, A6)
    out = out.index_add(1, idx, win.reshape(win.shape[0], -1).to(out.dtype))
    return x2[None, :] * out + smooth[None, :]


_assemble_compiled = None


def _assemble_kernel(on_cuda):
    """The compiled _assemble_spectrum on a GPU when WINDOW_COMPILE is set (compiled once, for any size), else the
    plain function."""
    global _assemble_compiled
    if not (on_cuda and WINDOW_COMPILE):
        return _assemble_spectrum
    if _assemble_compiled is None:
        _assemble_compiled = torch.compile(_assemble_spectrum, dynamic=True)
    return _assemble_compiled


_deviance_compiled = {}


def _deviance_kernel(dim):
    """The deviance terms (deviance_terms) summed in float64, over everything (dim None) or over dim, compiled by
    torch.compile once per dim, for any size."""
    fn = _deviance_compiled.get(dim)
    if fn is None:
        if dim is None:
            def total(m, T, d, n):
                return deviance_terms(m, T, d, n).sum(dtype=torch.float64)
        else:
            def total(m, T, d, n):
                return deviance_terms(m, T, d, n).sum(dim, dtype=torch.float64)
        fn = _deviance_compiled[dim] = torch.compile(total, dynamic=True)
    return fn


def _float64(x):
    """Returns the tensor x in float64. A value that is not a tensor, such as a Python float or None, is returned as it
    is."""
    return x.double() if torch.is_tensor(x) else x


def deviance_terms(m, T, d, open_beam_obs=None):
    """Each ray and bin's share of the negative log-likelihood (up to a constant) of the transmission T at the model m,
    with d the counts at T = 1. Without open_beam_obs the counts are Poisson. With open_beam_obs (n, the open beam's
    counts over the sample's at T = 1) the transmission was divided by a measured open beam, and the counts are negative
    binomial with variance d m (1 + m / n): the Poisson term m - T becomes (T + n) log(1 + (T - m) / (m + n)).
    The terms are computed and returned in float64 for inputs of any dtype. When the model nearly equals the data, as
    for noiseless data near the truth, each term is far smaller than the float32 rounding of its parts. Float32 terms
    would then be mostly rounding error."""
    m, T, d, n = (_float64(v) for v in (m, T, d, open_beam_obs))
    m = m.clamp_min(1e-12)
    tlogt = torch.where(T > 0, T * torch.log(T.clamp_min(1e-30)), torch.zeros_like(T))
    if n is None:
        return d * (m - T - T * torch.log(m) + tlogt)
    return d * (tlogt - T * torch.log(m) - (T + n) * torch.log1p((T - m) / (m + n)))


def _l1_threshold(Fi0, dispersion, z):
    return z * torch.sqrt(dispersion * Fi0.clamp_min(0))


# ================================================================================================ stage A
class StageA:
    """Free nonnegative spectra H (R, K) and maps W (P, R) with contamination terms (f, kappa), on the measured bins.
    All arrays on the device at once (the cylinder test is 16k pixels)."""

    def __init__(self, T, d, W, H, n_contam=2, kappa=None, z=None, alpha=0.05, dtype=torch.float32):
        self.T, self.d = T, d.to(T.dtype)
        self.W, self.H = W.clone(), H.clone()
        self.R, self.K, self.J = H.shape[0], H.shape[1], n_contam
        self.f = torch.zeros(self.J, self.K, device=T.device, dtype=T.dtype)
        mu_bar = float(H.mean())
        self.kappa = (torch.as_tensor(kappa, device=T.device, dtype=T.dtype) if kappa is not None else
                      torch.stack([torch.full((self.R,), mu_bar * (0.1 + 0.4 * j)) for j in range(self.J)]).to(T.device, T.dtype)
                      if self.J else torch.zeros(0, self.R, device=T.device, dtype=T.dtype))
        self.z = norm.isf(alpha / (2 * self.K)) if z is None else z
        self.lam1 = torch.zeros_like(self.f)
        self.dispersion = 1.0

    def parts(self, W=None, H=None, f=None, kappa=None):
        W = self.W if W is None else W; H = self.H if H is None else H
        f = self.f if f is None else f; kappa = self.kappa if kappa is None else kappa
        e = torch.exp(-(W @ H))
        beta = torch.exp(-(W @ kappa.T)) if self.J else torch.zeros(W.shape[0], 0, device=W.device, dtype=W.dtype)
        s = 1 - f.sum(0)
        return s * e + beta @ f, e, beta, s

    def loss(self, **kw):
        m = self.parts(**kw)[0]
        f = kw.get('f', self.f)
        return float(deviance_terms(m, self.T, self.d).sum(dtype=torch.float64)) + float((self.lam1 * f).sum())

    def pixel_step(self):
        m, e, beta, s = self.parts()
        T, d, H, f, kap = self.T, self.d, self.H, self.f, self.kappa
        # dm/dW_pr = -s e_pk H_rk - sum_j f_jk beta_pj kappa_jr
        J = -(s * e)[:, :, None] * H.T[None] - torch.einsum('jk,pj,jr->pkr', f, beta, kap)
        mm = m.clamp_min(1e-12)
        grad = torch.einsum('pk,pkr->pr', d * (1 - T / mm), J).double()
        F = torch.einsum('pk,pka,pkb->pab', d / mm, J, J).double()
        self.W = _projected_newton_rows(self.W, grad, F, lambda Wn: deviance_terms(self.parts(W=Wn)[0], T, d).sum(1, dtype=torch.float64))

    def bin_step(self):
        """Per bin: (H_k, f_k) by projected Newton, f with the L1 threshold."""
        m, e, beta, s = self.parts()
        T, d, W, f = self.T, self.d, self.W, self.f
        R, Jc = self.R, self.J
        mm = m.clamp_min(1e-12)
        # derivatives: dm/dH_rk = -s_k e_pk W_pr ; dm/df_jk = beta_pj - e_pk; accumulated in pixel chunks
        n = R + Jc
        grad = torch.zeros(self.K, n, device=T.device, dtype=torch.float64)
        F = torch.zeros(self.K, n, n, device=T.device, dtype=torch.float64)
        Fi0 = torch.zeros(self.K, Jc, device=T.device, dtype=torch.float64)
        for i in range(0, T.shape[0], 2048):
            sl = slice(i, i + 2048)
            dH = -(s * e[sl])[:, :, None] * W[sl, None, :]
            dF = beta[sl, None, :] - e[sl, :, None]
            Jac = torch.cat([dH, dF], 2)
            grad += torch.einsum('pk,pkn->kn', d * (1 - T[sl] / mm[sl]), Jac).double()
            F += torch.einsum('pk,pka,pkb->kab', d / mm[sl], Jac, Jac).double()
            # the threshold: the score's standard deviation at f = 0 (current H), with the Pearson dispersion
            Fi0 += torch.einsum('pk,pkj->kj', d / e[sl].clamp_min(1e-12), dF * dF).double()
        self.dispersion = float((d * (T - m) ** 2 / mm).sum(dtype=torch.float64) / T.numel())
        self.lam1 = _l1_threshold(Fi0, self.dispersion, self.z).T.to(T.dtype)          # (J, K)
        grad[:, R:] += self.lam1.T.double()
        V = torch.cat([self.H.T, f.T], 1)                                             # (K, R + J)

        def per_bin_loss(Vn):
            Hn, fn = Vn[:, :R].T, Vn[:, R:].T
            mn = self.parts(H=Hn, f=fn)[0]
            return deviance_terms(mn, T, d).sum(0, dtype=torch.float64) + (self.lam1 * fn).sum(0).double()
        V = _projected_newton_rows(V, grad, F, per_bin_loss, cap=(R, CONTAM_MAX_SHARE))
        self.H, self.f = V[:, :R].T.contiguous(), V[:, R:].T.contiguous()

    def kappa_step(self):
        if not self.J or not bool((self.f > 0).any()):
            return
        m, e, beta, s = self.parts()
        T, d, W, f = self.T, self.d, self.W, self.f
        mm = m.clamp_min(1e-12)
        # dm/dkappa_jr = -f_jk beta_pj W_pr
        Jk = -(f[None, :, :, None] * (beta[:, :, None, None] * W[:, None, None, :]))   # (P, J, K, R)
        Jk = Jk.permute(0, 2, 1, 3).reshape(T.shape[0], self.K, -1)
        grad = torch.einsum('pk,pkn->n', d * (1 - T / mm), Jk).double()
        F = torch.einsum('pk,pka,pkb->ab', d / mm, Jk, Jk).double()
        x0 = self.kappa.flatten().double()
        l0 = self.loss(); lam = 1e-3
        for _ in range(8):
            step = torch.linalg.solve(F + lam * torch.diag(torch.diagonal(F).clamp_min(1e-12)), grad)
            k_new = (x0 - step).clamp_min(0).reshape(self.J, self.R).to(T.dtype)
            if self.loss(kappa=k_new) < l0:
                self.kappa = k_new; return
            lam *= 10

    def fit(self, rounds=20, verbose=True, tol=1e-7):
        hist = []
        prev = None
        for it in range(rounds):
            self.pixel_step(); self.bin_step(); self.kappa_step()
            l = self.loss()
            hist.append(dict(it=it, loss=l, active=[int((self.f[j] > 0).sum()) for j in range(self.J)],
                             kappa=self.kappa.flatten().tolist(), dispersion=self.dispersion))
            if verbose:
                print(f"  A {it}: loss {l:.2f} active {hist[-1]['active']} kappa {[round(v, 4) for v in hist[-1]['kappa']]} "
                      f"disp {self.dispersion:.3f}", flush=True)
            if prev is not None and abs(prev - l) <= tol * abs(l):
                break
            prev = l
        return hist


def _projected_newton_rows(V, grad, F, row_loss, cap=None):
    """One projected Newton step per row of V (rows independent): entries at zero with a positive gradient are held,
    the others take the Newton step, entries are clipped at zero, and each row backtracks on row_loss. cap = (start,
    max) bounds the sum of the entries from column `start` on (the contamination shares)."""
    dt = V.dtype
    n = V.shape[1]
    cur = V.double()
    active = (cur <= 0) & (grad > 0)
    keep = (~active).double()
    eye = torch.eye(n, device=V.device, dtype=torch.float64)
    jitter = 1e-10 * torch.diagonal(F, dim1=1, dim2=2).abs().mean(1).clamp_min(1e-30)[:, None, None] * eye
    Fm = (F + jitter) * keep[:, :, None] * keep[:, None, :] + torch.diag_embed(active.double())
    rhs = torch.where(active, torch.zeros_like(grad), grad)
    step = torch.linalg.solve(Fm, rhs[:, :, None])[:, :, 0]
    base = row_loss(V)
    t = torch.ones(V.shape[0], device=V.device, dtype=torch.float64)
    done = torch.zeros_like(t, dtype=torch.bool)
    best = cur.clone()
    for _ in range(12):
        new = (cur - t[:, None] * step).clamp_min(0)
        if cap is not None:
            c0, cmax = cap
            tot = new[:, c0:].sum(1, keepdim=True)
            new[:, c0:] = torch.where(tot > cmax, new[:, c0:] * cmax / tot.clamp_min(1e-30), new[:, c0:])
        l = row_loss(new.to(dt))
        ok = (l <= base) & ~done
        best[ok] = new[ok]; done |= ok
        if bool(done.all()):
            break
        t = torch.where(done, t, 0.5 * t)
    return best.to(dt)


# ================================================================================================ stage B
IC_TAU_FLOOR = 1e-7         # the Ikeda-Carpenter kernel's smallest slowing-down time a0 + a1 lambda (Angstrom)
IC_TAU_SOFT_FLOOR = False   # True applies IC_TAU_FLOOR as a smooth floor (softplus), and False as the hard clamp. The hard
                            # clamp has no derivative below the floor, so a0 = a1 = 0 can trap a fit (2026-12-01). The
                            # smooth floor did not recover the side-64 weld phantom's kernel from a generic start, and it
                            # ended with a higher loss there and on the Ni cylinder (q1624, q1625; 2026-12-02)
IC_OVERSAMPLE = 4          # the Ikeda-Carpenter kernel's offset grid: this many points per fine wavelength bin
IC_MARGIN = 20             # fine bins of offset grid beyond the band on each side


def bin_intervals(lam):
    lam = np.asarray(lam, dtype=np.float64)
    d = np.diff(lam); med = np.median(d)
    half_right = np.where(d > 1.5 * med, 0.5 * med, 0.5 * d)
    return lam - np.concatenate([[0.5 * med], half_right]), lam + np.concatenate([half_right, [0.5 * med]])


class WindowPlan:
    """A WindowPlan holds what FitB.window_plan works out in advance for one material and one chunk of rays
    (FitB.lean_syncs). With it, Hybrid2._ray_spectrum need not wait for the GPU. width is the window width in fine bins,
    and it is at least the chunk's own width. With width None, the chunk's own width is read from the GPU. floor is True
    when a ray of the chunk could reach CUBIC4_FLOOR. With floor None, the chunk's rays are checked on the GPU. Any plan
    also makes the window's edge steps use torch.where. start (shared_window) is each edge's first window bin over all
    rays of the pass, (n_e,), or None; with it, every chunk of the pass uses the same window bins. rows_out (FitB's
    window_split) holds the chunk's rays whose edges reach beyond the window, as a long tensor of row indices, or None.
    rows_in holds the other rows, and order puts the rows of the two evaluations (rows_in first) back in place.
    dense_out is True when rows_out also holds rays that could reach CUBIC4_FLOOR (FitB's floor_split). The rows_out
    then take the sum over every bin. full is True when the window covers every fine bin, so that no part of the sum is
    taken in closed form below the window. Rays that could reach CUBIC4_FLOOR use it, and it keeps their derivatives
    in closed form."""
    __slots__ = ("width", "floor", "start", "rows_in", "rows_out", "order", "dense_out", "full")

    def __init__(self, width=None, floor=None, start=None, rows_in=None, rows_out=None, order=None, dense_out=False,
                 full=False):
        self.width, self.floor, self.start = width, floor, start
        self.rows_in, self.rows_out, self.order = rows_in, rows_out, order
        self.dense_out, self.full = dense_out, full


def _rows(x, idx):
    """Returns the rows idx of a per-ray argument of Hybrid2._ray_spectrum: None, a tensor, a RayTexture or a pair of
    tensors (a spread and its third cumulant)."""
    if x is None:
        return None
    if isinstance(x, RayTexture):
        return RayTexture(x.views[idx], [None if q is None else q[idx] for q in x.Q])
    if isinstance(x, tuple):
        return tuple(_rows(v, idx) for v in x)
    return x[idx]


def _join_rows(a, b, order):
    """Joins the results a (rows_in) and b (rows_out) of two _ray_spectrum evaluations, tensors or tuples of tensors
    (or None entries), into the chunk's row order."""
    if isinstance(a, tuple):
        return tuple(_join_rows(u, v, order) for u, v in zip(a, b))
    if a is None:
        return None
    return torch.cat([a, b], 0).index_select(0, order)


def _functorch_wrapped(t):
    """Returns True when the tensor t is wrapped by a torch.func transform, such as torch.func.jvp."""
    try:
        return bool(torch._C._functorch.is_functorch_wrapped_tensor(t))
    except AttributeError:
        return False


class _Keys:
    """A record of the tensors that a kept result depends on (FitB.lean_syncs). It notes each tensor's identity and its
    version. It holds weak references, so it does not keep a tensor in memory after the tensor's last other use."""
    __slots__ = ("refs", "versions")

    def __init__(self, items):
        self.refs = [None if t is None else weakref.ref(t) for t in items]
        self.versions = [None if t is None else t._version for t in items]

    def match(self, items):
        """Returns True when items holds the same tensors in the same order, and none of them has changed since."""
        if len(items) != len(self.refs):
            return False
        for t, ref, v in zip(items, self.refs, self.versions):
            if (t is None) != (ref is None):
                return False
            if t is not None and (ref() is not t or t._version != v):
                return False
        return True


MIX_BISECT = 80         # bisection steps for the two-point part's variance (each halves the interval)
MIX_REACH = 10.0        # a ray whose two points lie farther than this many standard deviations from its mean takes the
                        # Gaussian alone
DIV_FLOOR = 1e-300      # the floor on float64 divisors whose zeros a mask already excludes


class MixSpread:
    """Each ray's strain along the beam as a two-point distribution plus a Gaussian (TomoFit.edge_mix). Pass it as the
    spread sd of Hybrid2.spectra, spectra_da, spectra_de and edge_terms. A ray's attenuation is linear in its
    distribution of strain, so its spectrum is then the sum of two Gaussian-spread spectra, one at each point, weighted
    by the points' probabilities. The parameters are each (rays, R). p is the first point's probability. d1 and d2 are
    the two points less the ray's mean strain. s is the first point's Gaussian standard deviation. s2 is the second
    point's, which is s unless given (spike_and_slab). bt, or None, is the slope of the ray's strain trace on its strain
    along the beam. Each point then moves the ray's mean trace by bt times its offset."""

    def __init__(self, p, d1, d2, s, bt=None, s2=None):
        self.p, self.d1, self.d2, self.s, self.bt = p, d1, d2, s, bt
        self.s2 = s if s2 is None else s2

    def rows(self, sl):
        """Returns the parameters of the rays sl (a slice or an index tensor)."""
        return MixSpread(self.p[sl], self.d1[sl], self.d2[sl], self.s[sl], None if self.bt is None else self.bt[sl],
                         self.s2[sl])

    def points(self, eps, R):
        """Returns ((eps1, s1), (eps2, s2)): the ray strains eps (rays, R or 2R) at each point, with the point's
        Gaussian standard deviation."""
        return (_shifted(eps, self.d1, R, self.bt), self.s), (_shifted(eps, self.d2, R, self.bt), self.s2)

    def both(self, eps, R, views):
        """Returns the rays of both points as one batch: the strains (2 P, R or 2R), the Gaussian widths (2 P, R), the
        views twice (_twice) and P. The first P rows are the first point's."""
        (e1, s1), (e2, s2) = self.points(eps, R)
        return torch.cat([e1, e2]), torch.cat([s1, s2]), _twice(views), e1.shape[0]

    def mixed(self, out, P, r=None):
        """Returns the mix of the batch out's first P rows and its other rows, with the probabilities p, or with
        material r's p[:, r] when r is given. out is a tensor or a tuple of tensors, whose None entries stay None.
        Returns None when out is None."""
        if out is None:
            return None
        p = self.p if r is None else self.p[:, r]
        if isinstance(out, tuple):
            return tuple(None if x is None else _mix(p, x[:P], x[P:]) for x in out)
        return _mix(p, out[:P], out[P:])

    def tensors(self):
        """Returns the model's tensors, with None for a missing bt (FitB._kept_items and FitB._state_key)."""
        return [self.p, self.d1, self.d2, self.s, self.bt, self.s2]


def mix_parameters(c2, k3, k4, live, reach=MIX_REACH):
    """Returns MixSpread's parameters p, d1, d2 and s for rays with the strain variance c2 and the third and fourth
    cumulants k3 and k4. All are float64 tensors of one shape, and live marks the rays that cross material. The other
    rays get one point at their mean and no spread. The function also returns the two-point part's variance v and the
    mask of the rays whose points lie farther than reach standard deviations from their mean. Those rays take the
    Gaussian alone.

    The two-point part has the variance v and the skewness gam. Its cumulants are k3 = gam v^1.5 and
    k4 = (gam^2 - 2) v^2, and the Gaussian takes the rest of the variance, c2 - v. Eliminating gam gives
    2 v^3 + k4 v - k3^2 = 0, and v is its root in [0, c2]. Moments that break Pearson's inequality
    (k4 >= k3^2 / c2 - 2 c2^2) have no root there, and v is then c2."""
    zero = torch.zeros_like(c2)
    c2 = torch.where(live, c2.clamp_min(0), zero)
    k3 = torch.where(live, k3, zero)
    k4 = torch.where(live, k4, zero)
    lo, hi = zero.clone(), c2.clone()
    for _ in range(MIX_BISECT):
        mid = 0.5 * (lo + hi)
        up = 2 * mid ** 3 + k4 * mid - k3 * k3 > 0
        hi = torch.where(up, mid, hi)
        lo = torch.where(up, lo, mid)
    v = 0.5 * (lo + hi)
    gam = torch.where(v > 0, k3 / v.clamp_min(DIV_FLOOR) ** 1.5, zero)
    q = 1 / (gam * gam + 4)                                   # p (1 - p) of the two points
    p = 0.5 * (1 - torch.sign(gam) * (1 - 4 * q).clamp_min(0).sqrt())
    d1 = v.sqrt() * (1 - p) / q.sqrt()
    d2 = -v.sqrt() * p / q.sqrt()
    s = (c2 - v).clamp_min(0).sqrt()
    far = live & (torch.maximum(d1.abs(), d2.abs()) > reach * c2.sqrt())
    p = torch.where(far, torch.ones_like(p), p)
    d1 = torch.where(far, zero, d1)
    d2 = torch.where(far, zero, d2)
    s = torch.where(far, c2.sqrt(), s)
    v = torch.where(far, zero, v)
    return p, d1, d2, s, v, far


def spike_and_slab(c2, k4, far, p, d1, d2, s):
    """Returns MixSpread's p, d1, d2, s and s2, with each far ray (mix_parameters' mask far) given a spike at its mean
    and a Gaussian about it in place of the Gaussian alone. The Gaussian has the probability p = 3 c2^2 / (k4 + 3 c2^2)
    and the variance c2 / p, and the spike has no width. The pair matches the ray's variance c2 and fourth cumulant k4,
    and its third cumulant is zero. A far ray with k4 <= 0, and every other ray, keeps p, d1, d2 and s, with s2 = s."""
    use = far & (k4 > 0)
    zero = torch.zeros_like(c2)
    slab = 3 * c2 * c2 / (k4 + 3 * c2 * c2).clamp_min(DIV_FLOOR)
    p = torch.where(use, slab, p)
    s = torch.where(use, (c2 / slab.clamp_min(DIV_FLOOR)).sqrt(), s)
    s2 = torch.where(use, zero, s)
    return p, torch.where(use, zero, d1), torch.where(use, zero, d2), s, s2


def _shifted(eps, d, R, bt=None):
    """Returns eps (rays, R or 2R) with each material's strain along the beam (its first R columns) moved by d (rays,
    R). The mean traces in columns R..2R stay. With bt (rays, R) given, they move by bt d instead."""
    if bt is None or eps.shape[1] == R:
        return torch.cat([eps[:, :R] + d.to(eps.dtype), eps[:, R:]], 1)
    return torch.cat([eps[:, :R] + d.to(eps.dtype), eps[:, R:] + (bt * d).to(eps.dtype)], 1)


def _mix(p, a, b):
    """Returns p a + (1 - p) b, with p broadcast over a's trailing axes, or None when a is None."""
    if a is None:
        return None
    p = p.to(a.dtype).reshape(tuple(p.shape) + (1,) * (a.dim() - p.dim()))
    return p * a + (1 - p) * b


def _twice(views):
    """Returns the views (P,) or the RayTexture of P rays repeated once, for both points of a MixSpread. None stays
    None."""
    if views is None:
        return None
    if isinstance(views, RayTexture):
        return RayTexture(_twice(views.views), [_twice(q) for q in views.Q])
    return torch.cat([views, views])


class Hybrid2:
    """Structure of the stage-B model: grids, the banded resolution operator, materials and the parameter layout.
    Global parameter vector g: per material [a, h (n_e), c0, c1, smooth block (n_smooth)], then res (s0, s1, t0, t1),
    then kappa (J x R). The smooth (non-Bragg) part of each spectrum is a polynomial of degree smooth_degree in the
    wavelength: c0 + c1 x, and the smooth block's terms above the linear one as Legendre polynomials, with a curvature
    penalty (FitB.spline_penalty). A physical form (absorption, incoherent and Debye phonon cross-sections) was tried on
    2026-10-23 and dropped: the same strain on NCrystal phantoms, too rigid on measured multi-material data."""
    BAND = (-240, 220)                                   # fine-grid offsets of a bin's band: the tail is on the left
    floor_dense_rays = 0      # rays whose spectra took the sum over every bin because a texture factor nears the floor

    def __init__(self, lam, dose_per_bin, lattices, smooth_degree=LEGENDRE_DEGREE, n_contam=2, device="cuda", dtype=torch.float32,
                 pad=0.1, edge_slope=False, shape_model=None, texture_basis=1, rebin=None):
        """rebin describes data whose bins each join several adjacent measured bins, as a dict: 'lam' (the measured
        bins' wavelengths), 'dose_per_bin' (their doses) and 'starts' (the first measured bin of each data bin). The
        fine grid then keeps the measured bins' spacing, the dose weights come from the measured bins, and each data
        bin's interval runs from its first measured bin's lower edge to its last one's upper edge. A data bin's model
        is then the dose-weighted mean of the model over its measured bins, as its counts are their sum. None: the data
        bins are the measured bins."""
        self.dev, self.dt = device, dtype
        lam = np.asarray(lam, dtype=np.float64)
        if rebin is None:
            lo, hi = bin_intervals(lam)
            lam_m, dose_m = lam, np.asarray(dose_per_bin, dtype=np.float64)
        else:
            lam_m, dose_m = np.asarray(rebin['lam'], np.float64), np.asarray(rebin['dose_per_bin'], np.float64)
            starts = np.asarray(rebin['starts'], np.int64)
            lo_m, hi_m = bin_intervals(lam_m)
            lo, hi = lo_m[starts], hi_m[np.r_[starts[1:], len(lam_m)] - 1]
        hf = float(np.median(np.diff(lam_m)))
        lamf = np.arange(lam_m[0] - pad, lam_m[-1] + pad + 0.5 * hf, hf)
        phi = np.interp(lamf, lam_m, dose_m)
        f64 = dict(device=device, dtype=torch.float64)
        self.hf = hf
        self.f0 = float(lamf[0])        # The fine grid's first wavelength. Using this Python number needs no GPU read.
        self.dense_spectra = False      # True: spectra sums every edge over every fine bin (a check on _ray_spectrum)
        self.lam = torch.as_tensor(lam, **f64); self.lamf = torch.as_tensor(lamf, **f64)
        self.lam_lo = torch.as_tensor(lo, **f64); self.lam_hi = torch.as_tensor(hi, **f64)
        self.phi = torch.as_tensor(phi / phi.max(), **f64)
        self.d = torch.as_tensor(np.asarray(dose_per_bin, dtype=np.float64), device=device, dtype=dtype)
        self.K, self.Kf = lam.size, lamf.size
        jk = np.rint((lam - lamf[0]) / hf).astype(np.int64)
        offs = np.arange(self.BAND[0], self.BAND[1] + 1)
        idx = np.clip(jk[:, None] + offs[None, :], 0, self.Kf - 1)
        self.band_idx = torch.as_tensor(idx, device=device)                         # (K, bw) fine indices
        self.band_valid = torch.as_tensor((jk[:, None] + offs[None, :] >= 0) & (jk[:, None] + offs[None, :] < self.Kf), device=device)
        self.lam_ref = float(lam.mean())
        t = 2 * (lamf - lamf[0]) / (lamf[-1] - lamf[0]) - 1
        B = legendre_columns(t, smooth_degree)
        self.B = torch.as_tensor(B, device=device, dtype=dtype); self.n_smooth = B.shape[1]
        # the curvature penalty's matrix: second derivatives in x = lam / lam_ref over the measured range, times
        # sqrt(dx), so that |B_curv b|^2 is the integral of the squared curvature
        x = lamf / float(lam.mean()); dx = float(x[1] - x[0])
        inner = ((lamf >= lo[0]) & (lamf <= hi[-1]))[1:-1]
        d2 = (B[2:] - 2 * B[1:-1] + B[:-2]) / dx ** 2
        self.B_curv = torch.as_tensor(d2[inner] * math.sqrt(dx), device=device, dtype=torch.float64)
        self.R = len(lattices); self.J = n_contam
        self.mats = []
        for lt, (a_lo, a_hi) in lattices:
            ns = reflections(lt, a_hi, float(lamf[0]) * a_lo / a_hi, float(lamf[-1]) * a_hi / a_lo)[0]
            self.mats.append(dict(lattice=lt, ns=torch.as_tensor(ns, device=device, dtype=torch.float64), a_range=(a_lo, a_hi),
                                  mult=torch.as_tensor(multiplicities(lt, ns), device=device, dtype=torch.float64),
                                  k4=torch.as_tensor(cubic_k4(lt, ns), device=device, dtype=torch.float64)))
            if shape_model in ("cubic46",) + HIGH_TEXTURES:
                self.mats[-1]["k6"] = torch.as_tensor(cubic_k6(lt, ns), device=device, dtype=torch.float64)
            if shape_model in HIGH_TEXTURES:     # each degree's crystal-side values (degrees, edges)
                kl = [cubic_k4(lt, ns), cubic_k6(lt, ns)] + [cubic_kl(lt, ns, l_) for l_ in TEXTURE_DEGREES[shape_model][2:]]
                self.mats[-1]["k_deg"] = torch.as_tensor(kl, device=device, dtype=torch.float64)
        if shape_model not in SHAPE_MODELS:
            raise ValueError(f"shape_model must be one of {SHAPE_MODELS}, not {shape_model!r}")
        self.shape_model = shape_model
        self.kernel = "ikeda_carpenter"                                    # the only resolution kernel (user 2026-11-22)
        self.slices, off = [], 0
        self.tex_nb = int(texture_basis)                                     # smooth texture field: basis functions (1: global)
        if self.tex_nb > 1 and shape_model not in VIEW_TEXTURES:
            raise ValueError(f"a texture field (texture_basis > 1) needs a shape_model in {VIEW_TEXTURES}")
        # the number of texture coefficients per material and basis function (0 without a view-dependent texture)
        self.n_tex = TEXTURE_COEFFS.get(shape_model, 0)
        nx = self.n_tex * self.tex_nb if shape_model in VIEW_TEXTURES else 2  # the linked shape block's width
        for m in self.mats:
            ne = len(m["ns"]); o = off + 1 + 2 * ne
            sl = dict(a=off, h=(off + 1, off + 1 + ne), t=(off + 1 + ne, o), x=(o, o + nx), c=(o + nx, o + nx + 2),
                      s=(o + nx + 2, o + nx + 2 + self.n_smooth))
            self.slices.append(sl); off = sl["s"][1]
        self.view_dirs = None            # cubic4: each view's beam direction in the sample frame (views, 3)
        self.res_sl = (off, off + 8); off += 8
        self.kap_sl = (off, off + self.J * self.R); off += self.J * self.R
        self.n_global = off
        lb = np.full(off, -np.inf); ub = np.full(off, np.inf)
        for m, sl in zip(self.mats, self.slices):
            lb[sl["a"]], ub[sl["a"]] = m["a_range"]
            lb[sl["h"][0]:sl["h"][1]] = 0.0
            # per-reflection first-order shape (extinction, texture): t in [-1, 1] keeps the term >= 0 below the edge
            lb[sl["t"][0]:sl["t"][1]] = -1.0 if edge_slope else 0.0
            ub[sl["t"][0]:sl["t"][1]] = 1.0 if edge_slope else 0.0
            # linked shape models, one block per material: extinction (strength, unused) or texture (r, psi)
            if shape_model == "extinction":
                lb[sl["x"][0]], ub[sl["x"][0]] = 0.0, 1e4
                lb[sl["x"][0] + 1] = ub[sl["x"][0] + 1] = 0.0
            elif shape_model == "texture":
                lb[sl["x"][0]], ub[sl["x"][0]] = 0.3, 3.0
                lb[sl["x"][0] + 1], ub[sl["x"][0] + 1] = 0.0, math.pi / 2
            elif shape_model == "cubic4":
                # the texture's 9 degree-4 coefficients in the sample frame (0: a random powder)
                lb[sl["x"][0]:sl["x"][1]] = -CUBIC4_BOUND; ub[sl["x"][0]:sl["x"][1]] = CUBIC4_BOUND
            elif shape_model == "cubic46":
                # the 9 degree-4 coefficients, then the 13 degree-6 ones, each for every basis function of the field
                x4 = sl["x"][0] + CUBIC4_COEFFS * self.tex_nb
                lb[sl["x"][0]:x4] = -CUBIC4_BOUND; ub[sl["x"][0]:x4] = CUBIC4_BOUND
                lb[x4:sl["x"][1]] = -CUBIC6_BOUND; ub[x4:sl["x"][1]] = CUBIC6_BOUND
            elif shape_model in HIGH_TEXTURES:
                # each degree's coefficients in turn (texture_blocks), each for every basis function of the field
                lb[sl["x"][0]:sl["x"][1]] = -CUBIC4_BOUND; ub[sl["x"][0]:sl["x"][1]] = CUBIC4_BOUND
            else:
                lb[sl["x"][0]:sl["x"][1]] = ub[sl["x"][0]:sl["x"][1]] = 0.0
        # the Ikeda-Carpenter kernel's slots (s0, s1, a0, a1, lam_R, t_s): Gaussian sqrt(s0^2 + (s1 lam)^2); the
        # moderator's slowing-down pulse gamma-shaped, x^2 exp(-x / tau) with tau = a0 + a1 lam; its storage part an
        # exponential of length t_s with the share R = exp(-(lam_R / lam)^2) (Ikeda and Carpenter 1985), all in
        # wavelength units. The last two slots are unused and held at 0.
        lb[self.res_sl[0]:self.res_sl[1]] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0002, 0.0, 0.0]
        ub[self.res_sl[0]:self.res_sl[1]] = [0.006, 0.002, 0.01, 0.004, 10.0, 0.04, 0.0, 0.0]
        lb[self.kap_sl[0]:self.kap_sl[1]] = 0.0
        self.lb = torch.as_tensor(lb, **f64); self.ub = torch.as_tensor(ub, **f64)

    def set_dec(self, r, alpha, beta):
        """Each reflection of material r sees its own lattice strain (user 2026-11-22: elastic anisotropy): the edge e
        moves by alpha_e eps + beta_e tau, with eps the strain along the beam and tau the strain's trace, from the
        diffraction elastic constants (alpha 1, beta 0 for an elastically isotropic material). The fit then carries each
        ray's mean trace in eps's columns R..2R (TomoFit.rays)."""
        self.mats[r]["alpha"] = torch.as_tensor(alpha, dtype=torch.float64, device=self.dev)
        self.mats[r]["beta"] = torch.as_tensor(beta, dtype=torch.float64, device=self.dev)

    def _lattice_strain(self, r, eps):
        """Material r's strain per edge (Pc, n_e or 1) from eps (Pc, R), or (Pc, 2R) with each ray's mean trace in
        columns R..2R; and each edge's factor on the strain's spread (alpha, or 1)."""
        m = self.mats[r]; e_r = eps[:, r:r + 1]
        if "alpha" not in m:
            return e_r, 1.0
        al, be = m["alpha"].to(eps.dtype), m["beta"].to(eps.dtype)
        tau = eps[:, self.R + r:self.R + r + 1] if eps.shape[1] == 2 * self.R else torch.zeros_like(e_r)
        return al[None, :] * e_r + be[None, :] * tau, al[None, :]

    def set_tabulated(self, r, nonbragg=None):
        """Use a tabulated non-Bragg cross-section (fine grid, Kf) for material r (user 2026-11-22: the physical
        non-Bragg part): its smooth part becomes c0 x the table's shape + c1 x lambda / lambda_ref (absorption beyond the
        table, e.g. from alloying), and the free spline is fixed at zero."""
        if getattr(self, "nb_shape", None) is None:
            self.nb_shape = [None] * self.R
        if nonbragg is not None:
            t = torch.as_tensor(nonbragg, dtype=torch.float64, device=self.dev)
            self.nb_shape[r] = t / float(t[self.Kf // 2])
            s0, s1 = self.slices[r]["s"]
            self.lb[s0:s1] = 0.0; self.ub[s0:s1] = 0.0

    # -- spectra and their parameter derivatives
    def spectra(self, g, eps=None, views=None, tex=None, sd=None, plan=None):
        """mu (R, Kf), float64; or (Pc, R, Kf) in the model's dtype with per-pixel dilations eps (Pc, R): the edge
        positions are computed in float64, the per-pixel arrays (pixels x edges x bins) in the model's dtype. With
        shape_model 'cubic4' and views (Pc,) (each pixel's view), each pixel's edges carry its view's texture factor
        (texture_factor; tex: given factors per material (views, edges, Kf), e.g. a phantom's true textures, which
        are then summed over every bin); without views the spectra are a random
        powder's. sd (Pc, R): each ray's spread of strain along the beam; each edge is then the sum of the ray's shifted
        edges (edge_step). plan is one WindowPlan per material for these rays (FitB.window_plan), or None.
        sd may also be a pair (spread, third cumulant), both (Pc, R). The edges then carry edge_step's skew term.
        sd may also be a MixSpread. One call then takes both points' rays with their own plans, so plan is not used."""
        if isinstance(sd, MixSpread):
            e, s, v, P = sd.both(eps, self.R, views)
            return sd.mixed(self.spectra(g, e, v, tex, s, self._mix_plans(g, e, s, views, tex, range(self.R))), P)
        x = self.lamf / self.lam_ref
        out = []
        for r, (m, sl) in enumerate(zip(self.mats, self.slices)):
            a = g[sl["a"]]; h = g[sl["h"][0]:sl["h"][1]]; t = g[sl["t"][0]:sl["t"][1]]
            xp = g[sl["x"][0]:sl["x"][1]]
            c = g[sl["c"][0]:sl["c"][1]]; s = g[sl["s"][0]:sl["s"][1]]
            e = 2.0 * a / torch.sqrt(m["ns"])
            nbs = self.nb_shape[r] if getattr(self, "nb_shape", None) is not None and self.nb_shape[r] is not None else 1.0
            smooth = c[0] * nbs + c[1] * x + self.B.double() @ s
            if eps is None:
                step = ((e[None, :] - (self.lamf[:, None] - 0.5 * self.hf)) / self.hf).clamp(0, 1)
                shape = 1 + t[None, :] * (self.lamf[:, None] - e[None, :]) / e[None, :]          # (Kf, n_e)
                shape = shape * self.linked_shape(self.lamf[:, None], e[None, :], h[None, :], m["mult"][None, :], xp)
                out.append(x * x * ((step * shape) @ h) + smooth)
            else:
                fast = None if self.dense_spectra or tex is not None else \
                    self._ray_spectrum(g, r, eps, views, sd, x, smooth, plan=None if plan is None else plan[r])
                if fast is not None:
                    out.append(fast)
                    continue
                # the exact dense sum, DENSE_ROWS rays at a time (its arrays are rays x edges x fine bins)
                P = eps.shape[0]
                out.append(torch.cat([self._dense_spectrum(g, r, e, t, h, xp, x, smooth, eps[i:i + DENSE_ROWS],
                                                           _row_part(views, i, i + DENSE_ROWS),
                                                           _row_part(sd, i, i + DENSE_ROWS), tex)
                                      for i in range(0, P, DENSE_ROWS)], 0) if P > DENSE_ROWS else
                           self._dense_spectrum(g, r, e, t, h, xp, x, smooth, eps, views, sd, tex))
        return torch.stack(out, 0) if eps is None else torch.stack(out, 1)

    def _dense_spectrum(self, g, r, e, t, h, xp, x, smooth, eps, views, sd, tex):
        """Material r's spectra (rays, Kf) under per-ray dilations eps by the exact dense sum over every edge and fine
        bin (spectra's path when the windowed sum does not apply). The other arguments are spectra's parts."""
        m = self.mats[r]
        dt = self.dt
        e_r, af = self._lattice_strain(r, eps)
        off, ee = self._edge_offsets(e, e_r)
        width, skew = self._edge_spread(r, ee, af, sd)
        step = edge_step(off, self.hf, None if width is None else width[:, :, None],
                         skew=None if skew is None else skew[:, :, None])
        shape = 1 - t.to(dt)[None, :, None] * (off - 0.5 * self.hf) / ee[:, :, None]       # 1 + t (lam - ee) / ee
        shape = shape * self.linked_shape(self.lamf.to(dt)[None, None, :], ee[:, :, None], h.to(dt)[None, :, None],
                                          m["mult"].to(dt)[None, :, None], xp).to(dt)
        if isinstance(views, RayTexture):                                 # a texture field: per ray
            shape = shape * self.texture_factor_rays(g, r, views.views, views.Q[r])
        elif self.shape_model in VIEW_TEXTURES and views is not None:
            shape = shape * (self.texture_factor(g, r) if tex is None else tex[r])[views]
        return (x * x).to(dt) * torch.einsum('pek,e->pk', step * shape, h.to(dt)) + smooth.to(dt)

    def _ray_edges(self, g, r, eps, sd):
        """Returns material r's unstrained edges e (n_e,) in float64. It also returns, under the per-ray dilations eps
        (Pc, R), each ray's strain per edge (Pc, n_e or 1), the ray's edges ee (Pc, n_e) in the model's dtype, and the
        spreads of the ray's edges (Pc, n_e). The spreads are None without sd.
        The fifth value is the third cumulant of each edge's position (Pc, n_e), or None (_edge_spread)."""
        m, sl = self.mats[r], self.slices[r]; dt = self.dt
        e = 2.0 * g[sl["a"]] / torch.sqrt(m["ns"])                                      # unstrained edges (n_e,)
        e_r, af = self._lattice_strain(r, eps)
        ee = (e[None, :] * (1 + e_r.double())).to(dt)                                   # (Pc, n_e)
        width, skew = self._edge_spread(r, ee, af, sd)
        return e, e_r, ee, width, skew

    def _edge_spread(self, r, ee, af, sd):
        """Returns the standard deviation (Pc, n_e) of each of material r's ray edges ee (Pc, n_e) and the third cumulant
        (Pc, n_e) of its position. af is each edge's factor on the strain (_lattice_strain), and sd is spectra's
        argument of that name. The standard deviation is ee af times the strain's, and the third cumulant is (ee af)^3
        times the strain's. Either value is None when sd does not give it."""
        sd, k3 = _spread_parts(sd)
        if sd is None:
            return None, None
        dt = self.dt
        width = ee * af * sd[:, r:r + 1].to(dt)
        return width, (None if k3 is None else (ee * af) ** 3 * k3[:, r:r + 1].to(dt))

    def _texture_term(self, g, r, views):
        """Returns each ray's cubic4 texture term A (Pc,) in float64 for material r. The term is the sum over the
        degree-4 harmonics of the ray's view times the ray's mean coefficients. It is None without a view-dependent
        texture or without views. Shape models 'cubic46', 'cubic468' and 'cubic46810' give one term per degree (Pc,
        degrees)."""
        sl = self.slices[r]
        if self.shape_model in HIGH_TEXTURES:
            return None if views is None else self._texture_terms_high(g, r, views)
        if self.shape_model == "cubic46" and views is not None:
            return self._texture_terms46(g, r, views)
        if isinstance(views, RayTexture):
            x0 = sl["x"][0]
            return ((self._harmonics_views()[views.views] @ g[x0:x0 + 9 * self.tex_nb].reshape(9, self.tex_nb))
                    * views.Q[r].double()).sum(1)
        if self.shape_model in VIEW_TEXTURES and views is not None:
            x0 = sl["x"][0]
            return (self._harmonics_views() @ g[x0:x0 + 9])[views]
        return None

    def _texture_terms46(self, g, r, views):
        """Returns each ray's degree-4 and degree-6 texture terms (Pc, 2) in float64 for material r under shape_model
        'cubic46'. Each term is the sum over its degree's harmonics of the ray's view times the ray's mean coefficients.
        views is each ray's view (Pc,) or a RayTexture."""
        x0 = self.slices[r]["x"][0]; nb = self.tex_nb; n4 = CUBIC4_COEFFS
        beta = g[x0:x0 + self.n_tex * nb].reshape(self.n_tex, nb)
        if isinstance(views, RayTexture):
            Y = self._harmonics_views()[views.views]; Q = views.Q[r].double()
            return torch.stack([((Y[:, :n4] @ beta[:n4]) * Q).sum(1), ((Y[:, n4:] @ beta[n4:]) * Q).sum(1)], 1)
        Y = self._harmonics_views(); c = beta[:, 0]
        return torch.stack([Y[:, :n4] @ c[:n4], Y[:, n4:] @ c[n4:]], 1)[views]

    def _texture_terms_high(self, g, r, views):
        """Returns each ray's texture term per degree (Pc, degrees) in float64 for material r under shape_model 'cubic468'
        or 'cubic46810'. A degree's term is the sum over its harmonics of the ray's view times the ray's mean
        coefficients. views is each ray's view (Pc,) or a RayTexture."""
        x0 = self.slices[r]["x"][0]; nb = self.tex_nb
        beta = g[x0:x0 + self.n_tex * nb].reshape(self.n_tex, nb)
        blocks = texture_blocks(self.shape_model)
        if isinstance(views, RayTexture):
            Y = self._harmonics_views()[views.views]; Q = views.Q[r].double()
            return torch.stack([((Y[:, a:b] @ beta[a:b]) * Q).sum(1) for a, b in blocks], 1)
        Y = self._harmonics_views(); c = beta[:, 0]
        return torch.stack([Y[:, a:b] @ c[a:b] for a, b in blocks], 1)[views]

    def _hi_parts(self, r, st):
        """Returns material r's crystal-side values and Legendre curves of the degrees above 4: (k6 (n_e,), P6(st)
        (n_e, Kf)) for 'cubic46', or (k_l (D, n_e), P_l(st) (D, n_e, Kf)) for 'cubic468' and 'cubic46810'. With st None
        the curves are None."""
        if self.shape_model in HIGH_TEXTURES:
            kh = self.mats[r]["k_deg"][1:]
            return kh, None if st is None else torch.stack([legendre_l(st, l) for l in TEXTURE_DEGREES[self.shape_model][1:]])
        return self.mats[r]["k6"], None if st is None else legendre_p6(st)

    def _hi_slope(self, st):
        """Returns the derivatives of the Legendre curves of _hi_parts at st."""
        if self.shape_model in HIGH_TEXTURES:
            return torch.stack([legendre_l_slope(st, l) for l in TEXTURE_DEGREES[self.shape_model][1:]])
        return legendre_p6_slope(st)

    def _factor_high(self, r, st, A):
        """Returns material r's texture factor (rows, edges, Kf) under shape_model 'cubic468' or 'cubic46810' in the
        model's dtype: 1 + the sum over degrees l of k_l(hkl) P_l(sin theta) A_l, held at CUBIC4_FLOOR or above. st
        (edges, Kf) is sin(theta), and A (rows, degrees) holds each row's texture terms."""
        kd = self.mats[r]["k_deg"]
        fac = 1.0
        for i, l in enumerate(TEXTURE_DEGREES[self.shape_model]):
            fac = fac + kd[i][None, :, None] * legendre_l(st, l)[None] * A[:, i, None, None]
        return fac.clamp_min(CUBIC4_FLOOR).to(self.dt)

    def floor_rays(self, r, A):
        """Returns a bool tensor (Pc,) for the texture terms A (Pc,) of material r. It is True for each ray whose cubic4
        factor could reach CUBIC4_FLOOR at some wavelength."""
        if A.dim() == 2 and self.shape_model in HIGH_TEXTURES:
            # degrees 4 to 10: the factor's smallest value on a grid of sin(theta), less a margin for its slope between
            # grid points (rays near the floor take the sum over every bin, which is exact)
            xs = torch.linspace(0, 1, FLOOR_GRID, dtype=torch.float64, device=A.device)
            P = torch.stack([legendre_l(xs, l) for l in TEXTURE_DEGREES[self.shape_model]])        # (degrees, grid)
            kA = self.mats[r]["k_deg"].T[None] * A.detach()[:, None, :]                         # (Pc, edges, degrees)
            return ((1 + kA @ P).amin(-1) <= CUBIC4_FLOOR + FLOOR_GRID_MARGIN).any(1)
        if A.dim() == 2:                       # cubic46: the degree-4 and degree-6 terms (Pc, 2)
            a = (self.mats[r]["k4"][None, :] * A[:, :1]).detach(); b = (self.mats[r]["k6"][None, :] * A[:, 1:]).detach()
            return (cubic46_min(a, b) <= CUBIC4_FLOOR).any(1)
        kA = (self.mats[r]["k4"][None, :] * A[:, None]).detach()
        return ((1 + torch.minimum(kA * P4_MIN, kA)) <= CUBIC4_FLOOR).any(1)

    def _edge_extent(self, e, ee, width):
        """Returns three float64 tensors (n_e,). They are the smallest and the largest position of each edge over the
        rays, and the largest spread of each edge."""
        eed = ee.detach().double()
        wd = torch.zeros_like(e) if width is None else width.detach().double().amax(0)
        return eed.amin(0), eed.amax(0), wd

    def _window_bins(self, lo_e, hi_e, wd, f0):
        """Returns each edge's window from its extent (_edge_extent) as two long tensors k0 and k1 (n_e,). k0 is the
        window's first fine bin, and k1 is the bin just past its last. f0 is the fine grid's first wavelength."""
        Kf = self.Kf
        # A non-finite extent (a trial state with a NaN or infinite strain) would make the window's index out of range,
        # which stops the run on a GPU. It is mapped into the grid here, and the trial's loss, which is not finite,
        # makes the line search reject it (TomoFit._loss_and_rays warns).
        f_end = f0 + Kf * self.hf
        lo = torch.nan_to_num(lo_e - 0.5 * self.hf - EDGE_SPREAD_REACH * wd, nan=f0, posinf=f_end, neginf=f0)
        hi = torch.nan_to_num(hi_e + 0.5 * self.hf + EDGE_SPREAD_REACH * wd, nan=f_end, posinf=f_end, neginf=f0)
        k0 = (torch.floor((lo - f0) / self.hf) - 1).clamp(0, Kf).long()
        k1 = (torch.ceil((hi - f0) / self.hf) + 2).clamp(0, Kf).long()
        return k0, torch.maximum(k1, k0)

    def window_extent(self, g, r, eps, sd=None):
        """Returns material r's window extent over the rays with dilations eps (Pc, R) and spreads sd. The extent is
        the smallest and the largest position of each edge and the largest spread of each edge, as float64 tensors
        (n_e,). FitB.window_plan combines the extents of all rays into one window width."""
        with torch.no_grad():
            e, _, ee, width, _ = self._ray_edges(g, r, eps, sd)
            return self._edge_extent(e, ee, width)

    def window_width(self, lo_e, hi_e, wd):
        """Returns the widest window over the edges, in fine bins, for an extent from window_extent. The value is a
        tensor, so computing it needs no read from the GPU."""
        k0, k1 = self._window_bins(lo_e, hi_e, wd, self.f0)
        return (k1 - k0).max()

    def _full_rows(self, g, r, eps, views, sd, x, smooth, with_da=False, with_de=False):
        """Returns what _ray_spectrum returns for material r and the rays eps, with a window over every fine bin, so
        that rays whose texture factor could reach CUBIC4_FLOOR take the sum over every bin. Their derivatives (with_da,
        with_de) stay in closed form. The rays are taken DENSE_ROWS at a time, as in spectra's dense sum. FitB's
        floor_split uses it for those rays of a chunk."""
        self.floor_dense_rays += eps.shape[0]
        full = WindowPlan(self.Kf, False, full=True)
        parts = [self._ray_spectrum(g, r, eps[i:i + DENSE_ROWS], _row_part(views, i, i + DENSE_ROWS),
                                    _row_part(sd, i, i + DENSE_ROWS), x, smooth, with_da, full, with_de)
                 for i in range(0, eps.shape[0], DENSE_ROWS)]
        if len(parts) == 1:
            return parts[0]
        if torch.is_tensor(parts[0]):
            return torch.cat(parts, 0)
        return tuple(None if parts[0][k] is None else torch.cat([q[k] for q in parts], 0)
                     for k in range(len(parts[0])))

    def _ray_spectrum(self, g, r, eps, views, sd, x, smooth, with_da=False, plan=None, with_de=False):
        """Material r's spectra (Pc, Kf) under per-ray dilations eps, equal to spectra's per-edge sum but without
        per-edge arrays over all fine bins. Each edge has a window: the bins its rays' edges reach (their spread over the
        rays, plus EDGE_SPREAD_REACH widths of the strain's spread). Below the window every ray's edge is fully present,
        and there the sum over edges is a few matrix products (the slope is linear in 1 / edge and the cubic4 factor in
        the ray's texture term). Within the window the edges are summed bin by bin. Returns None, so that spectra sums
        every bin, for a shape model linked to the heights (extinction, texture) or when a ray's cubic4 factor could
        reach CUBIC4_FLOOR. with_da=True also returns the spectra's derivative with respect to the lattice parameter a
        (Pc, Kf), in closed form: every edge moves in proportion to a. plan is a WindowPlan for these rays
        (FitB.lean_syncs), or None. A window wider than the rays' own gives the same sums, because its extra bins are
        masked. with_de=True also returns the spectra's derivatives with respect to each ray's strain along the beam and
        its mean trace, in closed form (_strain_slopes)."""
        if self.shape_model in ("extinction", "texture") or (self.shape_model in HIGH_TEXTURES and not HIGH_WINDOWED):
            return None
        if plan is not None and plan.rows_out is not None:
            # FitB.window_split: the bulk's rows with the plan's window, the rows beyond it with their own
            a = self._ray_spectrum(g, r, eps[plan.rows_in], _rows(views, plan.rows_in), _rows(sd, plan.rows_in), x,
                                   smooth, with_da, WindowPlan(plan.width, plan.floor, plan.start), with_de)
            if plan.dense_out:                         # FitB.floor_split: the rows beyond the window or near the floor
                b = self._full_rows(g, r, eps[plan.rows_out], _rows(views, plan.rows_out), _rows(sd, plan.rows_out),
                                    x, smooth, with_da, with_de)
            else:
                b = self._ray_spectrum(g, r, eps[plan.rows_out], _rows(views, plan.rows_out), _rows(sd, plan.rows_out),
                                       x, smooth, with_da, WindowPlan(None, plan.floor, None), with_de)
            return None if a is None or b is None else _join_rows(a, b, plan.order)
        m, sl = self.mats[r], self.slices[r]; dt = self.dt
        h = g[sl["h"][0]:sl["h"][1]]; t = g[sl["t"][0]:sl["t"][1]]
        e, e_r, ee, width, skew = self._ray_edges(g, r, eps, sd)
        k3 = None if skew is None else skew[:, :, None].to(dt)
        A = self._texture_term(g, r, views)                                               # each ray's texture term
        st = p4 = None                                                                     # the texture's parts, with a texture only
        if A is not None:
            st = (self.lamf[None, :] / e[:, None]).clamp(0.0, 1.0)
            p4 = (35 * st ** 4 - 30 * st ** 2 + 3) / 8                                     # (n_e, Kf)
        if A is not None:
            if plan is not None and plan.floor is not None:
                if plan.floor:
                    self.floor_dense_rays += A.shape[0]
                    return None
            elif bool(self.floor_rays(r, A).any()):
                self.floor_dense_rays += A.shape[0]
                return None
        A6 = p6 = kh = None
        if A is not None and A.dim() == 2:                         # cubic46 (and higher): the degree-4 and higher terms
            A, A6 = A[:, 0], (A[:, 1:] if self.shape_model in HIGH_TEXTURES else A[:, 1])
            kh, p6 = self._hi_parts(r, st)                                                 # (n_e, Kf), or (D, n_e, Kf)
        shared = (plan is not None and plan.start is not None and plan.width is not None and not with_da
                  and not torch.is_grad_enabled() and not _functorch_wrapped(g) and not _functorch_wrapped(eps))
        if shared:
            return self._ray_spectrum_shared(g, r, eps, e, e_r, ee, width, k3, A, A6, p4, p6, x, smooth, plan, with_de)
        with torch.no_grad():
            f0 = float(self.lamf[0]) if plan is None else self.f0; Kf = self.Kf
            if plan is not None and plan.full:                    # every fine bin is in the window
                k0 = torch.zeros(e.shape[0], dtype=torch.long, device=e.device)
                k1 = torch.full_like(k0, Kf)
            else:
                k0, k1 = self._window_bins(*self._edge_extent(e, ee, width), f0)
            if plan is None or plan.width is None:
                wb = max(int((k1 - k0).max()), 1)
            else:
                wb = plan.width
                # The plan's width holds the window of every chunk of its pass. A narrower width would drop bins, so the
                # GPU stops the run in that case. The check is left out inside a torch.func transform (forward-mode
                # derivatives). In FitB's passes, the same rays are first evaluated without derivatives, and that
                # evaluation makes the check.
                if not _functorch_wrapped(k1):
                    torch._assert_async((k1 - k0).max() <= wb)
            idx = k0[:, None] + torch.arange(wb, device=k0.device)[None, :]               # (n_e, wb)
            valid = idx < k1[:, None]
            idx = idx.clamp(max=Kf - 1)
            below = (torch.arange(Kf, device=k0.device)[None, :] < k0[:, None]).double()   # (n_e, Kf)
        lam = self.lamf
        if not torch.is_grad_enabled() and not with_da and not with_de:
            # no derivatives wanted: one fused (compiled) assembly of every part
            q = 1 / ee
            Bq = ((t * h)[:, None] * lam[None, :] * below).to(dt)
            C1 = BqA = kp4 = Ad = None
            if A is not None:
                k4 = m["k4"]; Ad = A.to(dt)
                C1 = (((1 - t) * h * k4) @ (below * p4)).to(dt)
                BqA = ((t * h * k4)[:, None] * lam[None, :] * below * p4).to(dt)
                kp4 = (k4[:, None] * p4.gather(1, idx)).to(dt)
            extra = ()
            if A6 is not None:                                     # cubic46 (and higher): the degree-6 and higher parts
                extra = (_hi_C((1 - t) * h * kh, below, p6).to(dt),
                         ((t * h * kh)[..., None] * lam[None, :] * below * p6).to(dt), A6.to(dt),
                         (kh[..., None] * _hi_gather(p6, idx)).to(dt))
            lw = lam[idx]
            off = (e[:, None] - lw + 0.5 * self.hf).to(dt)[None] + (e[None, :] * e_r.double()).to(dt)[:, :, None]
            w3 = torch.zeros_like(off[..., :1]) if width is None else width[:, :, None].to(dt)
            return _assemble_kernel(off.is_cuda)(
                (((1 - t) * h) @ below).to(dt), Bq, q, C1, BqA, Ad, off, w3, float(self.hf), t.to(dt), ee, h.to(dt),
                valid.to(dt), kp4, idx.reshape(-1), (x * x).to(dt), smooth.to(dt), k3, *extra)
        out = ((1 - t) * h) @ below                                                      # (Kf,)
        Bq = ((t * h)[:, None] * lam[None, :] * below)                                   # (n_e, Kf)
        q = 1 / ee
        out = out.to(dt)[None, :] + q @ Bq.to(dt)
        if A is not None:
            k4 = m["k4"]
            C1 = ((1 - t) * h * k4) @ (below * p4)
            BqA = ((t * h * k4)[:, None] * lam[None, :] * below * p4)
            Ad = A.to(dt)
            out = out + Ad[:, None] * C1.to(dt)[None, :] + (Ad[:, None] * q) @ BqA.to(dt)
        BqA6 = None
        if A6 is not None:                                         # cubic46 (and higher): the degree-6 and higher parts
            C6 = _hi_C((1 - t) * h * kh, below, p6)
            BqA6 = ((t * h * kh)[..., None] * lam[None, :] * below * p6)
            A6d = A6.to(dt)
            out = out + _hi_lin(A6d, C6.to(dt)) + _hi_q(A6d, q, BqA6.to(dt))
        # the windows, bin by bin as in spectra
        lw = lam[idx]                                                                    # (n_e, wb)
        off = (e[:, None] - lw + 0.5 * self.hf).to(dt)[None] + (e[None, :] * e_r.double()).to(dt)[:, :, None]
        w3 = None if width is None else width[:, :, None].to(dt)
        step = edge_step(off, self.hf, w3, where=plan is not None, skew=k3)
        shape0 = 1 - t.to(dt)[None, :, None] * (off - 0.5 * self.hf) / ee[:, :, None]
        shape = shape0
        if A is not None:
            fac_raw = 1 + (m["k4"][:, None] * p4.gather(1, idx)).to(dt)[None] * A.to(dt)[:, None, None]
            if A6 is not None:
                fac_raw = fac_raw + _hi_fac((kh[..., None] * _hi_gather(p6, idx)).to(dt), A6.to(dt))
            fac = fac_raw.clamp_min(CUBIC4_FLOOR)
            shape = shape0 * fac
        win = (h.to(dt)[None, :, None] * step * shape) * valid.to(dt)[None]
        out = out.index_add(1, idx.reshape(-1), win.reshape(win.shape[0], -1))
        mu = (x * x).to(dt)[None, :] * out + smooth.to(dt)[None, :]
        if with_de:
            return (mu,) + self._strain_slopes(r, eps, e, q, Bq, None if A is None else BqA, A, off, w3, step, shape0,
                                               None if A is None else fac, lw, h, t, valid, idx, x, plan is not None,
                                               k3, BqA6=BqA6, A6=A6)
        if not with_da:
            return mu
        with torch.no_grad():
            a = g[sl["a"]].detach()
            qa = -q.detach() / a.to(dt)                                                  # d(1 / edge) / da
            dout = qa @ Bq.detach().to(dt)
            hd, td = h.detach(), t.detach()
            if A is not None:
                k4 = m["k4"]; Ad = A.detach().to(dt)
                inside = (self.lamf[None, :] / e.detach()[:, None]) < 1
                dp4 = (140 * st ** 3 - 60 * st) / 8 * (-st / a) * inside                     # d P4(lambda / e) / da
                dC1 = ((1 - td) * hd * k4) @ (below * dp4)
                dBqA = ((td * hd * k4)[:, None] * lam[None, :] * below * dp4)
                dout = dout + Ad[:, None] * dC1.to(dt)[None, :] + (Ad[:, None] * qa) @ BqA.detach().to(dt) \
                    + (Ad[:, None] * q.detach()) @ dBqA.to(dt)
            if A6 is not None:                                     # cubic46 (and higher): the degree-6 and higher parts
                A6d = A6.detach().to(dt)
                dp6 = self._hi_slope(st) * (-st / a) * inside                                # d P_l(lambda / e) / da
                dC6 = _hi_C((1 - td) * hd * kh, below, dp6)
                dBqA6 = ((td * hd * kh)[..., None] * lam[None, :] * below * dp6)
                dout = dout + _hi_lin(A6d, dC6.to(dt)) + _hi_q(A6d, qa, BqA6.detach().to(dt)) \
                    + _hi_q(A6d, q.detach(), dBqA6.to(dt))
            s_off, s_w, *s_k = edge_step_slopes(off.detach(), self.hf, None if w3 is None else w3.detach(),
                                                where=plan is not None, skew=None if k3 is None else k3.detach())
            ad = a.to(dt)
            dstep = s_off * (ee.detach() / ad)[:, :, None]                                   # the edge moves by edge / a
            if w3 is not None:
                dstep = dstep + s_w * (w3.detach() / ad)                                     # and its spread with it
            if k3 is not None:
                dstep = dstep + s_k[0] * (3 * k3.detach() / ad)                              # and its third cumulant
            dshape = td.to(dt)[None, :, None] * lw.to(dt)[None] * qa[:, :, None]             # t lambda d(1 / edge) / da
            dwin = dstep * shape0.detach() + step.detach() * dshape
            if A is not None:
                dp4w = dp4.gather(1, idx).to(dt)
                dfac = (m["k4"][:, None].to(dt) * dp4w)[None] * Ad[:, None, None] * (fac_raw.detach() > CUBIC4_FLOOR).to(dt)
                if A6 is not None:
                    dfac = dfac + _hi_fac((kh[..., None] * _hi_gather(dp6, idx)).to(dt), A6d) \
                        * (fac_raw.detach() > CUBIC4_FLOOR).to(dt)
                dwin = dwin * fac.detach() + step.detach() * shape0.detach() * dfac
            dwin = (hd.to(dt)[None, :, None] * dwin) * valid.to(dt)[None]
            dout = dout.index_add(1, idx.reshape(-1), dwin.reshape(dwin.shape[0], -1))
        return mu, (x * x).to(dt)[None, :] * dout

    def _shared_parts(self, g, r, plan, A, A6, p4, p6):
        """Returns the parts of material r's windowed spectrum that depend on g and the plan's window only, not on the
        rays (shared_window). They are computed once and kept while g is the same tensor, unchanged, and the plan has
        the same window."""
        key = (r, id(g), g._version, id(plan.start), plan.width, self.dt, A is None, A6 is None)
        memo = getattr(self, "_shared_memo", None)
        if memo is None or memo[0][0] is not g or memo[0][1:] != (g._version, self.dt):      # g is held: its id stays unique
            memo = self._shared_memo = ((g, g._version, self.dt), {})
        kept = memo[1].get(key)
        if kept is not None:
            return kept
        m, sl = self.mats[r], self.slices[r]; dt = self.dt
        h = g[sl["h"][0]:sl["h"][1]]; t = g[sl["t"][0]:sl["t"][1]]
        e = 2.0 * g[sl["a"]] / torch.sqrt(m["ns"])
        Kf, lam, wb = self.Kf, self.lamf, plan.width
        k0 = plan.start
        idx = k0[:, None] + torch.arange(wb, device=k0.device)[None, :]                       # (n_e, wb)
        valid = idx < Kf
        idx = idx.clamp(max=Kf - 1)
        below = (torch.arange(Kf, device=k0.device)[None, :] < k0[:, None]).double()           # (n_e, Kf)
        lw = lam[idx]
        parts = dict(base=(((1 - t) * h) @ below).to(dt), Bq=((t * h)[:, None] * lam[None, :] * below),
                     idx=idx, valid=valid, below=below, lw=lw, h=h, t=t, start=k0,  # start: held, so that its id stays unique
                     off0=(e[:, None] - lw + 0.5 * self.hf).to(dt)[None], e=e)
        parts["Bqd"] = parts["Bq"].to(dt)
        parts.update(tdt=t.to(dt), hdt=h.to(dt), vdt=valid.to(dt), idx_flat=idx.reshape(-1),
                     xx=((self.lamf / self.lam_ref) * (self.lamf / self.lam_ref)).to(dt))   # x x, x as in spectra
        if A is not None:
            k4 = m["k4"]
            parts["C1"] = (((1 - t) * h * k4) @ (below * p4)).to(dt)
            parts["BqA"] = ((t * h * k4)[:, None] * lam[None, :] * below * p4)
            parts["kp4"] = (k4[:, None] * p4.gather(1, idx)).to(dt)
        if A6 is not None:
            kh = self._hi_parts(r, None)[0]
            parts["C6"] = _hi_C((1 - t) * h * kh, below, p6).to(dt)
            parts["BqA6"] = ((t * h * kh)[..., None] * lam[None, :] * below * p6)
            parts["kp6"] = (kh[..., None] * _hi_gather(p6, idx)).to(dt)
        memo[1][key] = parts
        return parts

    def _ray_spectrum_shared(self, g, r, eps, e, e_r, ee, width, k3, A, A6, p4, p6, x, smooth, plan, with_de):
        """_ray_spectrum with shared_window: every chunk of a pass uses the plan's window (plan.start, plan.width), so
        the parts that depend on g alone are kept across chunks (_shared_parts). The window holds every ray's edges,
        so the sums equal _ray_spectrum's to rounding. Without with_de it returns the spectra (Pc, Kf), and with it
        also their strain derivatives, as _ray_spectrum does."""
        m = self.mats[r]; dt = self.dt
        S = self._shared_parts(g, r, plan, A, A6, p4, p6)
        h, t, idx, valid, lw = S["h"], S["t"], S["idx"], S["valid"], S["lw"]
        q = 1 / ee
        off = S["off0"] + (e[None, :] * e_r.double()).to(dt)[:, :, None]
        if not with_de:
            Ad = None if A is None else A.to(dt)
            extra = () if A6 is None else (S["C6"], S["BqA6"].to(dt), A6.to(dt), S["kp6"])
            w3 = torch.zeros_like(off[..., :1]) if width is None else width[:, :, None].to(dt)
            sm = S.get("smooth")
            if sm is None:                                         # smooth depends on g alone (spectra)
                sm = S["smooth"] = smooth.to(dt)
            return _assemble_kernel(off.is_cuda)(
                S["base"], S["Bqd"], q, None if A is None else S["C1"], None if A is None else S["BqA"].to(dt), Ad, off,
                w3, float(self.hf), S["tdt"], ee, S["hdt"], S["vdt"], None if A is None else S["kp4"],
                S["idx_flat"], S["xx"], sm, k3, *extra)
        out = S["base"][None, :] + q @ S["Bqd"]
        if A is not None:
            Ad = A.to(dt)
            out = out + Ad[:, None] * S["C1"][None, :] + (Ad[:, None] * q) @ S["BqA"].to(dt)
        if A6 is not None:
            A6d = A6.to(dt)
            out = out + _hi_lin(A6d, S["C6"]) + _hi_q(A6d, q, S["BqA6"].to(dt))
        w3 = None if width is None else width[:, :, None].to(dt)
        step = edge_step(off, self.hf, w3, where=True, skew=k3)
        shape0 = 1 - t.to(dt)[None, :, None] * (off - 0.5 * self.hf) / ee[:, :, None]
        shape, fac = shape0, None
        if A is not None:
            fac_raw = 1 + S["kp4"][None] * A.to(dt)[:, None, None]
            if A6 is not None:
                fac_raw = fac_raw + _hi_fac(S["kp6"], A6.to(dt))
            fac = fac_raw.clamp_min(CUBIC4_FLOOR)
            shape = shape0 * fac
        win = (h.to(dt)[None, :, None] * step * shape) * valid.to(dt)[None]
        out = out.index_add(1, idx.reshape(-1), win.reshape(win.shape[0], -1))
        mu = (x * x).to(dt)[None, :] * out + smooth.to(dt)[None, :]
        return (mu,) + self._strain_slopes(r, eps, e, q, S["Bq"], S.get("BqA"), A, off, w3, step, shape0, fac, lw, h,
                                           t, valid, idx, x, True, k3, BqA6=S.get("BqA6"), A6=A6)

    def spectra_da(self, g, eps, r, views=None, sd=None, plan=None):
        """Material r's per-ray spectra and their derivative with respect to its lattice parameter a, both (Pc, Kf), in
        closed form; None when the windowed sum does not apply (see _ray_spectrum). plan has the same meaning as in
        spectra. sd may be a MixSpread, as in spectra."""
        if isinstance(sd, MixSpread):
            e, s, v, P = sd.both(eps, self.R, views)
            return sd.mixed(self.spectra_da(g, e, r, v, s, self._mix_plans(g, e, s, views, None, (r,))), P, r)
        if self.dense_spectra:
            return None
        sl = self.slices[r]
        x = self.lamf / self.lam_ref
        c = g[sl["c"][0]:sl["c"][1]]; s_ = g[sl["s"][0]:sl["s"][1]]
        nbs = self.nb_shape[r] if getattr(self, "nb_shape", None) is not None and self.nb_shape[r] is not None else 1.0
        smooth = c[0] * nbs + c[1] * x + self.B.double() @ s_
        return self._ray_spectrum(g, r, eps, views, sd, x, smooth, with_da=True, plan=None if plan is None else plan[r])

    def spectra_de(self, g, eps, r, views=None, sd=None, plan=None, with_sd=False):
        """Returns material r's per-ray spectra (Pc, Kf) and their derivatives (Pc, Kf) with respect to each ray's
        strain along the beam, eps[:, r], and with respect to its mean trace, eps[:, R + r], in closed form. The third
        value is None when eps has no trace columns. The function returns None when the windowed sum does not apply (see
        _ray_spectrum). Use it in place of forward-mode differentiation of spectra (FitB.closed_form_strain). plan has
        the same meaning as in spectra. with_sd=True adds a fourth value: the derivative with respect to each ray's
        strain spread sd[:, r] (None without a spread). sd may be a MixSpread, as in spectra. The fourth value is then
        None, because the model's parameters are not one spread."""
        if isinstance(sd, MixSpread):
            e, s, v, P = sd.both(eps, self.R, views)
            out = sd.mixed(self.spectra_de(g, e, r, v, s, self._mix_plans(g, e, s, views, None, (r,))), P, r)
            return out if out is None or not with_sd else out + (None,)
        if self.dense_spectra:
            return None
        sl = self.slices[r]
        x = self.lamf / self.lam_ref
        c = g[sl["c"][0]:sl["c"][1]]; s_ = g[sl["s"][0]:sl["s"][1]]
        nbs = self.nb_shape[r] if getattr(self, "nb_shape", None) is not None and self.nb_shape[r] is not None else 1.0
        smooth = c[0] * nbs + c[1] * x + self.B.double() @ s_
        out = self._ray_spectrum(g, r, eps, views, sd, x, smooth, plan=None if plan is None else plan[r], with_de=True)
        return out if out is None or with_sd else out[:3]

    def _strain_slopes(self, r, eps, e, q, Bq, BqA, A, off, w3, step, shape0, fac, lw, h, t, valid, idx, x, where,
                       k3=None, BqA6=None, A6=None):
        """Returns the derivatives (Pc, Kf) of material r's windowed spectrum (_ray_spectrum) with respect to each ray's
        strain along the beam, with respect to its mean trace and with respect to its strain spread (FitB.eps_sd). The
        second derivative is None unless eps carries the traces in columns R..2R. The third is None without a spread. Each edge's lattice strain is alpha eps + beta tau (Hybrid2.set_dec), and without
        set_dec it is eps. A unit of lattice strain moves the edge by e, its unstrained position. That changes 1 / edge
        below the window. Within the window it moves the edge step, the step's spread and the slope term. The texture
        factor does not depend on the strain. The other arguments are _ray_spectrum's parts, with the names used there.
        where has the same meaning as in edge_step. k3 is the third cumulant of each edge's position (Pc, n_e, 1), or
        None. It scales with the edge's position cubed. BqA6 and A6 are the degree-6 analogues of BqA and A
        (shape_model 'cubic46'), or None."""
        m = self.mats[r]; dt = self.dt
        with torch.no_grad():
            ed = e.detach().to(dt)
            qd = q.detach()
            dq = -ed[None, :] * qd * qd                                                  # d(1 / edge) per unit strain
            s_off, s_w, *s_k = edge_step_slopes(off.detach(), self.hf, None if w3 is None else w3.detach(), where=where,
                                                skew=None if k3 is None else k3.detach())
            dstep = s_off * ed[None, :, None]                                            # the edge moves by e
            if w3 is not None:
                dstep = dstep + s_w * (w3.detach() * (ed[None, :] * qd)[:, :, None])     # and its spread with it
            if k3 is not None:
                dstep = dstep + s_k[0] * (3 * k3.detach() * (ed[None, :] * qd)[:, :, None])  # and its third cumulant
            dshape = t.detach().to(dt)[None, :, None] * lw.to(dt)[None] * dq[:, :, None]  # t lambda d(1 / edge)
            dwin = dstep * shape0.detach() + step.detach() * dshape
            if fac is not None:
                dwin = dwin * fac.detach()
            dwin = (h.detach().to(dt)[None, :, None] * dwin) * valid.to(dt)[None]
            Bqd = Bq.detach().to(dt)
            BqAd = None if BqA is None else BqA.detach().to(dt)
            Ad = None if A is None else A.detach().to(dt)
            anis = "alpha" in m
            coefs = [m["alpha"] if anis else torch.ones_like(e)]                        # per edge, per unit of eps
            if eps.shape[1] == 2 * self.R:
                coefs.append(m["beta"] if anis else torch.zeros_like(e))                # per edge, per unit of trace
            out = []
            for c in coefs:
                cd = c.detach().to(dt)
                dqc = dq * cd[None, :]
                d = dqc @ Bqd
                if Ad is not None:
                    d = d + (Ad[:, None] * dqc) @ BqAd
                if A6 is not None:
                    d = d + _hi_q(A6.detach().to(dt), dqc, BqA6.detach().to(dt))
                win = dwin * cd[None, :, None]
                d = d.index_add(1, idx.reshape(-1), win.reshape(win.shape[0], -1))
                out.append((x * x).to(dt)[None, :] * d)
            d_sd = None
            if w3 is not None:
                # Each edge's spread is ee af times the ray's strain spread (_edge_spread), so a unit of the ray's spread
                # widens the edge by ee af = af / q. Only the edge step depends on the spread.
                dw = (coefs[0].detach().to(dt)[None, :] / qd.to(dt))[:, :, None]
                win = s_w * dw * shape0.detach()
                if fac is not None:
                    win = win * fac.detach()
                win = (h.detach().to(dt)[None, :, None] * win) * valid.to(dt)[None]
                d_sd = torch.zeros(win.shape[0], x.shape[0], device=win.device, dtype=dt)
                d_sd = (x * x).to(dt)[None, :] * d_sd.index_add(1, idx.reshape(-1), win.reshape(win.shape[0], -1))
            return out[0], (out[1] if len(out) > 1 else None), d_sd

    def edge_terms(self, g, eps, r, sd=None):
        """Material r's edge terms under per-pixel dilations eps (Pc, R): (Pc, n_edges, Kf) in the model's dtype, each the
        spectrum's derivative with respect to that edge's height when there is no linked shape model. sd may be a
        MixSpread, as in spectra."""
        if isinstance(sd, MixSpread):
            e, s, _, P = sd.both(eps, self.R, None)
            return sd.mixed(self.edge_terms(g, e, r, s), P, r)
        m, sl = self.mats[r], self.slices[r]
        with torch.no_grad():
            dt = self.dt
            a = g[sl["a"]]; t = g[sl["t"][0]:sl["t"][1]].to(dt)
            x = (self.lamf / self.lam_ref).to(dt)
            e_r, af = self._lattice_strain(r, eps)
            off, ee = self._edge_offsets(2.0 * a / torch.sqrt(m["ns"]), e_r)
            width, skew = self._edge_spread(r, ee, af, sd)
            step = edge_step(off, self.hf, None if width is None else width[:, :, None],
                             skew=None if skew is None else skew[:, :, None])
            shape = 1 - t[None, :, None] * (off - 0.5 * self.hf) / ee[:, :, None]
            return x * x * step * shape

    def _mix_plans(self, g, eps, sd, views, tex, materials):
        """Returns one WindowPlan per material (None for those not in materials) for both points' rays of a MixSpread:
        MixSpread.both's strains eps and widths sd. views are the views of one point's rays. Returns None when the
        spectra would not use plans: with a given texture tex, with the dense sum, or with a shape model that the
        windowed sum does not serve (as FitB.window_plan decides). FitB's plans do not cover the two points, so a call
        with a MixSpread makes its own."""
        if tex is not None or self.dense_spectra or self.shape_model in ('extinction', 'texture') or (
                self.shape_model in HIGH_TEXTURES and not HIGH_WINDOWED):
            return None
        floors = [None if m is None else torch.cat([m, m]) for m in self._mix_floor_masks(g, views, materials)]
        return self._mix_point_plans(g, eps, sd, floors, materials)

    def _mix_floor_masks(self, g, views, materials):
        """Returns, for each material (None for those not in materials), the mask (rays,) of the rays whose texture
        factor could reach CUBIC4_FLOOR, or None when the rays have no view-dependent texture. The mask depends on the
        rays' views and not on their strains, so both points of a ray share it."""
        out = [None] * self.R
        with torch.no_grad():
            for r in materials:
                A = self._texture_term(g.detach(), r, views)
                out[r] = None if A is None else self.floor_rays(r, A)
        return out

    def _mix_point_plans(self, g, eps, sd, floors, materials):
        """Returns one WindowPlan per material (None for those not in materials) for one call's rays: the strains eps
        (rays, R or 2R) with the Gaussian widths sd (rays, R). floors holds _mix_floor_masks' masks, repeated for both
        points. The plans split the rays as FitB.window_split and floor_split do. The bulk of the rays takes one
        spectral window. It spans each edge's positions between the order statistics at the WINDOW_BULK_QUANTILE and
        1 - WINDOW_BULK_QUANTILE shares of the rays (over at most about WINDOW_BULK_SAMPLE rays, evenly spaced), widened
        by the upper one of their widths. A ray whose own window reaches beyond it takes its own window. A ray whose
        texture factor could reach CUBIC4_FLOOR takes the sum over every bin, with the bulk's derivatives in closed
        form. The plans change the spectra only by rounding. Each call adds its counts to mix_window_stats."""
        plans = [None] * self.R
        P = eps.shape[0]
        if P == 0:
            return plans
        with torch.no_grad():
            gd = g.detach()
            stride = max(1, -(-P // WINDOW_BULK_SAMPLE))
            for r in materials:
                _, _, ee, width, _ = self._ray_edges(gd, r, eps, sd)
                ee = ee.detach().double()
                wd = torch.zeros_like(ee) if width is None else width.detach().double()
                es, _ = ee[::stride].sort(0)
                ws, _ = wd[::stride].sort(0)
                i0 = int(WINDOW_BULK_QUANTILE * (es.shape[0] - 1))
                i1 = es.shape[0] - 1 - i0
                k0_b, k1_b = self._window_bins(es[i0], es[i1], ws[i1], self.f0)       # the bulk's window
                k0, k1 = self._window_bins(ee, ee, wd, self.f0)                      # each ray's own window
                win = ((k0 < k0_b) | (k1 > k1_b)).any(1)
                fl = torch.zeros_like(win) if floors[r] is None else floors[r]
                out = win | fl
                keep = (~out)[:, None]
                big = torch.tensor(float('inf'), dtype=ee.dtype, device=ee.device)
                lo = torch.where(keep, ee, big).amin(0)
                hi = torch.where(keep, ee, -big).amax(0)
                lo, hi = torch.where(torch.isfinite(lo), lo, es[i0]), torch.where(torch.isfinite(hi), hi, es[i0])
                wide = self.window_width(ee.amin(0), ee.amax(0), wd.amax(0))         # the window without a plan
                bulk = self.window_width(lo, hi, torch.where(keep, wd, torch.zeros_like(wd)).amax(0))
                n_win, n_fl, n_out, wide, bulk = torch.stack([win.sum(), fl.sum(), out.sum(), wide, bulk]).tolist()
                self._count_mix_windows(P, n_win, n_fl, wide, bulk)
                if n_out == 0 or n_out == P:
                    plans[r] = WindowPlan(None, n_fl > 0)
                    continue
                rows_in, rows_out = (~out).nonzero().flatten(), out.nonzero().flatten()
                order = torch.empty(P, dtype=torch.long, device=eps.device)
                order[torch.cat([rows_in, rows_out])] = torch.arange(P, device=eps.device)
                plans[r] = WindowPlan(None, False, None, rows_in, rows_out, order, dense_out=n_fl > 0)
        return plans

    def _count_mix_windows(self, rays, beyond, floor_rays, wide, bulk):
        """Adds one plan's counts to the statistics that mix_window_stats returns."""
        st = getattr(self, '_mix_windows', None) or dict(calls=0, rays=0, wide=0, bulk=0, beyond=0, floor_calls=0,
                                                         floor_call_rays=0, floor_rays=0)
        st['calls'] += 1
        st['rays'] += rays
        st['wide'] = max(st['wide'], int(wide))
        st['bulk'] = max(st['bulk'], int(bulk))
        st['beyond'] += int(beyond)
        if floor_rays:
            st['floor_calls'] += 1
            st['floor_call_rays'] += rays
            st['floor_rays'] += int(floor_rays)
        self._mix_windows = st

    def mix_window_stats(self):
        """Returns the statistics of the window plans that calls with a MixSpread made since the last call, as a dict,
        or None when none were made, and starts new ones. calls counts the plans (one per material and evaluation, over
        both points' rays), and rays their rays. wide is the widest window, in fine bins, that an evaluation without a
        plan would have taken, and bulk the widest window that the plans gave the bulk. beyond counts the rays whose own
        window reached beyond the bulk's. floor_calls counts the plans with a ray whose texture factor could reach
        CUBIC4_FLOOR. Without a plan, all floor_call_rays of those would have taken the sum over every bin, and with one
        only the floor_rays did."""
        st = getattr(self, '_mix_windows', None)
        self._mix_windows = None
        return st

    def _edge_offsets(self, e, eps):
        """For edges e (n_e,) under per-pixel dilations eps (Pc, 1): each dilated edge's position less each fine bin's
        lower end, (Pc, n_e, Kf), and the dilated edges (Pc, n_e), in the model's dtype. The edge-to-bin offsets
        and the dilation's shift are formed in float64 and added in the model's dtype: near an edge both are small, so
        float32 keeps their precision where the difference of two wavelengths near 4 A would lose it."""
        dt = self.dt
        base = (e[:, None] - self.lamf[None, :] + 0.5 * self.hf).to(dt)               # (n_e, Kf)
        shift = (e[None, :] * eps.double()).to(dt)                                    # (Pc, n_e)
        return base[None] + shift[:, :, None], (e[None, :] * (1 + eps.double())).to(dt)

    def linked_shape(self, lam, edge, h, mult, xp):
        """Per-reflection shape factor below each edge from a few shared parameters (shapes broadcast; lam the
        wavelength, edge = 2 d, h the reflection's fitted height, mult its multiplicity).

        extinction (Sabine 1988): E = E_L cos^2(theta) + E_B sin^2(theta), E_B = 1 / sqrt(1 + x), E_L its series
        (x <= 1) or asymptotic form, with x = strength * (lam / lam_ref)^3 * |F|^2 / sin(2 theta) and |F|^2 taken from
        the fitted height (h is proportional to mult * |F|^2 * d), so no structure factor is assumed.
        texture (March-Dollase, axis at angle psi from the beam): the pole density
        (r^2 cos^2 alpha + sin^2 alpha / r)^(-3/2) averaged over the cone of plane normals that diffract at the
        Bragg angle (normals at 90 deg - theta from the beam); r = 1 is a random powder."""
        if self.shape_model not in ("extinction", "texture"):
            return torch.ones((), dtype=torch.float64, device=self.dev)
        sin_t = (lam / edge).clamp(1e-6, 1 - 1e-9)                                     # sin(theta) = lam / (2 d)
        cos_t = torch.sqrt(1 - sin_t * sin_t)
        if self.shape_model == "extinction":
            F2 = h / (mult * edge / self.lam_ref).clamp_min(1e-30)
            xx = xp[0] * (lam / self.lam_ref) ** 3 * F2 / (2 * sin_t * cos_t).clamp_min(1e-6)
            EB = 1 / torch.sqrt(1 + xx)
            xs = xx.clamp(max=1.0); xl = xx.clamp(min=1.0)
            EL_small = 1 - xs / 2 + xs ** 2 / 4 - 5 * xs ** 3 / 48 + 7 * xs ** 4 / 192
            EL_large = torch.sqrt(2 / (math.pi * xl)) * (1 - 1 / (8 * xl) - 3 / (128 * xl ** 2) - 15 / (1024 * xl ** 3))
            EL = torch.where(xx <= 1, EL_small, EL_large)
            return EL * cos_t ** 2 + EB * sin_t ** 2
        r_md, psi = xp[0], xp[1]
        phi = torch.linspace(0, 2 * math.pi, 49, dtype=torch.float64, device=self.dev)[:-1]
        # beam along z, axis a = (sin psi, 0, cos psi); normals n = (cos t cos phi, cos t sin phi, sin t)
        cos_a = (cos_t[..., None] * torch.cos(phi) * torch.sin(psi) + sin_t[..., None] * torch.cos(psi))
        P = (r_md ** 2 * cos_a ** 2 + (1 - cos_a ** 2) / r_md) ** -1.5
        return P.mean(-1)

    def texture_factor_rays(self, g, r, views, Q):
        """Material r's cubic4 texture factor per ray (Pc, edges, Kf) in the model's dtype, for a texture that varies
        over the sample: 1 + k4(hkl) P4(sin theta) sum_j Y4_j(beam) cbar_j, where cbar_j = sum_b beta_jb Q_b is the
        ray's density-weighted average of coefficient j's field (beta: the x block as (9, nb); Q (Pc, nb): the rays'
        basis weights). With nb = 1 and Q = 1 it equals texture_factor. For shape_model 'cubic46', the factor also has
        the degree-6 term (texture_factor)."""
        m, sl = self.mats[r], self.slices[r]; x0 = sl["x"][0]
        e = 2.0 * g[sl["a"]] / torch.sqrt(m["ns"])
        st = (self.lamf[None, :] / e[:, None]).clamp(0.0, 1.0)
        p4 = (35 * st ** 4 - 30 * st ** 2 + 3) / 8                                            # (edges, Kf)
        if self.shape_model == "cubic46":
            return self._factor46(r, st, self._texture_terms46(g, r, RayTexture(views, [Q] * self.R)))
        if self.shape_model in HIGH_TEXTURES:
            return self._factor_high(r, st, self._texture_terms_high(g, r, RayTexture(views, [Q] * self.R)))
        A = ((self._harmonics_views()[views] @ g[x0:x0 + 9 * self.tex_nb].reshape(9, self.tex_nb)) * Q.double()).sum(1)
        return (1 + m["k4"][None, :, None] * p4[None] * A[:, None, None]).clamp_min(CUBIC4_FLOOR).to(self.dt)

    def _factor46(self, r, st, A):
        """Returns material r's cubic46 texture factor (rows, edges, Kf) in the model's dtype: 1 + k4 P4(sin theta) A4 +
        k6 P6(sin theta) A6, held at CUBIC4_FLOOR or above. st (edges, Kf) is sin(theta), and A (rows, 2) holds the
        degree-4 and degree-6 texture terms of each row (a view or a ray)."""
        m = self.mats[r]
        p4 = (35 * st ** 4 - 30 * st ** 2 + 3) / 8
        fac = 1 + m["k4"][None, :, None] * p4[None] * A[:, 0, None, None] \
            + m["k6"][None, :, None] * legendre_p6(st)[None] * A[:, 1, None, None]
        return fac.clamp_min(CUBIC4_FLOOR).to(self.dt)

    def _harmonics_views(self):
        """The degree-4 harmonics at each view's beam direction (views, 9), float64, computed once. For shape_model
        'cubic46', the degree-4 and then the degree-6 harmonics (views, 22)."""
        c = getattr(self, "_y4_cache", None)
        if c is None or c[0] is not self.view_dirs:
            u = torch.as_tensor(self.view_dirs, dtype=torch.float64, device=self.dev)
            y = harmonics4(u) if self.shape_model not in ("cubic46",) + HIGH_TEXTURES else torch.cat(
                [harmonics4(u), harmonics6(u)] + [harmonics_l(u, l_) for l_ in TEXTURE_DEGREES[self.shape_model][2:]], 1)
            c = (self.view_dirs, y)
            self._y4_cache = c
        return c[1]

    def texture_factor(self, g, r):
        """Material r's texture factor (views, edges, fine bins) in the model's dtype, for shape_model 'cubic4': for each
        view and reflection, 1 + k4(hkl) P4(sin theta) sum_j c_j Y4_j(beam). This is the lowest-order texture of a cubic
        crystal (harmonics4, cubic_k4). P4(sin theta) is the average of a degree-4 harmonic over the diffraction cone
        (Funk-Hecke). The cone closes on the beam at the edge. For shape_model 'cubic46', the factor also has the
        degree-6 term k6(hkl) P6(sin theta) sum_j d_j Y6_j(beam) (harmonics6, cubic_k6)."""
        m, sl = self.mats[r], self.slices[r]; x0 = sl["x"][0]
        e = 2.0 * g[sl["a"]] / torch.sqrt(m["ns"])                                              # unstrained edges
        st = (self.lamf[None, :] / e[:, None]).clamp(0.0, 1.0)                                  # sin(theta), (edges, Kf)
        p4 = (35 * st ** 4 - 30 * st ** 2 + 3) / 8
        if self.shape_model == "cubic46":
            return self._factor46(r, st, self._texture_terms46(g, r, torch.arange(len(self.view_dirs), device=self.dev)))
        if self.shape_model in HIGH_TEXTURES:
            return self._factor_high(r, st, self._texture_terms_high(g, r, torch.arange(len(self.view_dirs), device=self.dev)))
        A = harmonics4(torch.as_tensor(self.view_dirs, dtype=torch.float64, device=self.dev)) @ g[x0:x0 + 9]
        return (1 + m["k4"][None, :, None] * p4[None] * A[:, None, None]).clamp_min(CUBIC4_FLOOR).to(self.dt)

    def band(self, g):
        """Banded operator values (K, bw), float64, rows normalized: the Ikeda-Carpenter kernel's."""
        s0, s1, a0, a1, lam_R, t_s = [g[self.res_sl[0] + i] for i in range(6)]
        return self._band_ikeda_carpenter(s0, s1, a0, a1, lam_R, t_s)

    def _band_ikeda_carpenter(self, s0, s1, a0, a1, lam_R, t_s):
        """The Ikeda-Carpenter kernel: for each fine wavelength, the distribution of the measured minus the true
        wavelength is a Gaussian convolved with the moderator's emission (a gamma-shaped slowing-down pulse, and its
        convolution with an exponential storage decay, mixed with the storage share), built from its exact Fourier
        transform on an offset grid IC_OVERSAMPLE times finer than the wavelength grid, centred on its median, and
        integrated over each data bin."""
        dx = self.hf / IC_OVERSAMPLE
        lo = (self.BAND[0] - IC_MARGIN) * self.hf; n = int(round((self.BAND[1] - self.BAND[0] + 2 * IC_MARGIN) * self.hf / dx))
        x = lo + dx * torch.arange(n, device=self.dev, dtype=torch.float64)          # measured - true wavelength
        nfft = 2 * n
        w = 2 * math.pi * torch.fft.rfftfreq(nfft, d=dx).to(self.dev)                  # angular frequency
        lamf = self.lamf[:, None]
        sigma = torch.sqrt(s0 * s0 + (s1 * lamf) ** 2).clamp_min(1e-6)
        tau = a0 + a1 * lamf
        if IC_TAU_SOFT_FLOOR:              # a floor that keeps the derivative, so a0 and a1 can leave their bound of 0
            tau = torch.nn.functional.softplus(tau, beta=1.0 / IC_TAU_FLOOR)
        else:
            tau = tau.clamp_min(IC_TAU_FLOOR)
        R = torch.exp(-(lam_R / lamf) ** 2)
        iw = 1j * w[None, :]
        emit = (1 + iw * tau) ** -3 * ((1 - R) + R / (1 + iw * t_s.clamp_min(1e-7)))
        ft = emit * torch.exp(-0.5 * (sigma * w[None, :]) ** 2) * torch.exp(iw * lo)    # samples from the grid's start
        pdf = torch.fft.irfft(ft, n=nfft, dim=1)[:, :n] / dx                           # (Kf, n), a density on x
        cdf = torch.cumsum(pdf, 1) * dx
        cdf = cdf / cdf[:, -1:].clamp_min(1e-30)
        with torch.no_grad():                                                           # the median, held fixed for derivatives
            j = torch.searchsorted(cdf.detach().contiguous(), torch.full((cdf.shape[0], 1), 0.5, device=self.dev, dtype=torch.float64))
            j = j.clamp(1, n - 1)
            c0 = cdf.gather(1, j - 1); c1 = cdf.gather(1, j)
            med = (x[j - 1] + dx * (0.5 - c0) / (c1 - c0).clamp_min(1e-30))[:, 0]       # (Kf,)

        flat = cdf.reshape(-1)

        def at(xq, rows):                                                              # cdf of fine rows at offsets xq
            t = ((xq - lo) / dx).clamp(0, n - 1 - 1e-9)
            i0 = t.floor().long(); f = t - i0
            base = rows * n
            return (1 - f) * flat[base + i0] + f * flat[base + (i0 + 1).clamp(max=n - 1)]
        lamj = self.lamf[self.band_idx]
        medj = med[self.band_idx]
        hi = at(self.lam_hi[:, None] - lamj + medj, self.band_idx)
        loc = at(self.lam_lo[:, None] - lamj + medj, self.band_idx)
        Rb = (hi - loc).clamp_min(0) * self.phi[self.band_idx] * self.band_valid
        return Rb / Rb.sum(1, keepdim=True).clamp_min(1e-30)

    def sparse(self, Rb, dtype=None):
        """The band as a sparse (K, Kf) CSR matrix (duplicate indices at the grid's ends add up)."""
        dtype = self.dt if dtype is None else dtype
        rows = torch.arange(self.K, device=self.dev).repeat_interleave(Rb.shape[1])
        coo = torch.sparse_coo_tensor(torch.stack([rows, self.band_idx.reshape(-1)]), Rb.reshape(-1).to(dtype),
                                      (self.K, self.Kf)).coalesce()
        return coo.to_sparse_csr()

    def band_matrix(self, Rb, dtype=None):
        """The band as a dense (K, Kf) matrix. A dense product is several times faster on a GPU than the sparse one
        (the band covers about a sixth of the fine grid), and the matrix is small (K x Kf)."""
        return self.sparse(Rb, dtype).to_dense()

    def apply_band(self, E, Rb):
        """sum_i Rt_ki E_pi for E (Pc, Kf); Rb the band values (K, bw), its sparse matrix, or its dense matrix."""
        if Rb.layout == torch.sparse_csr:
            return (Rb @ E.T).T
        S = Rb if Rb.shape == (self.K, self.Kf) else self.band_matrix(Rb, E.dtype)
        return E @ S.T.to(E.dtype)

    def kappa(self, g):
        return g[self.kap_sl[0]:self.kap_sl[1]].reshape(self.J, self.R)


class _BandLater:
    """A Jacobian row before the resolution band, held so that all rows of a chunk pass the band in one product."""
    __slots__ = ("x",)

    def __init__(self, x):
        self.x = x


class FitB:
    """Stage-B fit: per-pixel maps (and strain), global parameters by Levenberg-Marquardt Fisher scoring with
    derivatives by the chain rule through the banded operator, contamination per bin."""
    floor_passes = 0          # passes over the rays to find those whose texture factor could reach the floor (_floor_hits)

    def __init__(self, model, T, g, W, f, eps=None, chunk=1024, ridge=None, z=None, alpha=0.05, inflation=1.0,
                 ray_mask=None, t_storage=T_STORAGE_AUTO, t_dtype=None, t_prefetch=True):
        """ray_mask (rays,) bool: only the rays where it is True enter the likelihood (use it to leave out detector
        regions the model does not describe, such as a sample holder); None uses every ray.
        t_storage says where the transmission T is kept. 'auto' (the default) keeps T in pinned host memory when the
        fit computes on a GPU, T is given in host memory and pinning works within T_HOST_MAX_SHARE of the free host
        memory. Otherwise T goes to the GPU, or stays in pageable host memory when the GPU has no room, and a
        FallbackWarning says so (transmission_buffer). A T on a GPU, or a fit on the CPU, keeps T as given. 'device'
        keeps T as it is given, and the fit computes on T's device. 'host' keeps T in host memory, pinned when the
        model computes on a GPU, and the fit computes on the model's device. Each pass over the rays then copies its
        chunks of T to that device. The results are the same, and the GPU memory falls by the size of T. Use 'host'
        when T does not fit on the GPU next to the fit. A pinned host T in the storage's dtype, such as one from
        pinned_empty, is kept as it is. Any other T is copied into a tensor from pinned_empty, which pins only T's own
        pages. Host memory must hold T.
        t_dtype None (the default) keeps T's own dtype. T_HALF ('float16') stores T in float16 on the storage that
        t_storage says (the model's device for 'device'), which halves T's memory and its copies. Each chunk is then
        converted to the model's dtype before use. This is not exact: the rounding is about 2^-11 of T, so its share
        of the error grows with the counts per bin (half_rounding, logged in t_half_info). Keep the default for
        noiseless data and very high counts.
        t_prefetch True, with t_storage 'host' on a GPU, starts the copy of the next chunk on a side stream while the
        current one is in use, so that the copies overlap the computation. The numbers are the same. It is on by
        default, and it acts only with pinned host storage on a GPU."""
        if t_storage not in T_STORAGES + (T_STORAGE_AUTO,):
            raise ValueError(f"t_storage must be one of {T_STORAGES + (T_STORAGE_AUTO,)}, not {t_storage!r}")
        if t_dtype not in (None, T_HALF):
            raise ValueError(f"t_dtype must be None or {T_HALF!r}, not {t_dtype!r}")
        self.M = model; self.t_dtype = t_dtype
        self._t_target = None            # With 'auto', this holds T's storage until _store fills it.
        if t_storage == T_STORAGE_AUTO:
            if _compute_device(model.dev).type != "cuda" or T.is_cuda:
                t_storage = "device"     # T is kept as it is given, as with 'device'.
            else:
                stored = torch.float16 if t_dtype == T_HALF else T.dtype
                self._t_target, t_storage = transmission_buffer(T.shape, stored, model.dev,
                                                                given=T if T.dtype == stored else None)
        self.t_storage = t_storage
        # The default storage keeps T as it is given.
        self._t_default = t_storage == "device" and t_dtype is None and self._t_target is None
        self._device = T.device if self._t_default else _compute_device(model.dev)
        self._T_ratio = None             # Outside the default, T_chunk applies a shared open beam's ratio O / b.
        self.t_half_info = None          # This holds half_rounding's statistics when T is converted to float16.
        self._t_prefetch_asked = bool(t_prefetch)   # The T setter turns t_prefetch on only with pinned host storage.
        self._pending = None             # _fetch keeps the prefetched rows, their copy, its event and T's version here.
        # group: the rays per detector pixel. 1 (the default) is one ray per pixel. With group G > 1
        # (set_transmission_average), the ray maps (W, eps, eps_sd, eps_k3, tex_Q, ray_view, ray_weight) hold G rays
        # per pixel, one after the other, and T keeps one row per pixel. The model of a pixel is the mean of its rays'
        # models, the mean of their transmissions, and the likelihood compares that mean with the pixel's T.
        self.group = 1
        self.T = T; self.g = g.clone(); self.W = W.clone(); self.f = f.clone()
        self.ray_weight = None if ray_mask is None else ray_mask.to(self.device, self._t_cdt)
        self.n_points = int(all_sum_float((self.P if ray_mask is None else int(ray_mask.sum())) * T.shape[1], self.device))
        # variance inflation of pixel sums from spatially correlated counts (noise.py); scales score variances
        self.inflation = float(inflation)
        self.eps = None if eps is None else eps.clone()
        self.ray_view = None             # (rays,) each ray's view, for a view-dependent spectrum (cubic4)
        self.ray_dose = None             # (rays,) each ray's dose relative to M.d (set_ray_dose), or None for 1
        self.open_beam_obs = None        # the open beam's counts over the sample's at T = 1 (None: an exact open beam)
        self.shared_open_beam = None     # set_shared_open_beam: one measured open beam shared by every view
        self.detector_gain = None        # set_detector_gain: a fitted detector gain per view and pixel
        self.eps_sd = None               # (rays, R) each ray's spread of strain along the beam (TomoFit.refresh_spread)
        # eps_k3 (rays, R) is each ray's third central moment of the strain along the beam, or None. TomoFit sets it with
        # edge_skew. The edges then carry edge_step's skew term.
        self.eps_k3 = None
        # eps_mix (MixSpread) is each ray's two-point model of the strain along the beam, or None. TomoFit sets it with
        # edge_mix. While eps_sd is set, it then takes the place of eps_sd and eps_k3 in the model (_sd).
        self.eps_mix = None
        self.tex_Q = None                # texture field: per material, the rays' basis weights (rays, nb) (TomoFit.sync)
        self.chunk = chunk
        self.ridge = (1e-3 * all_sum_float(self.P, self.device) * float(model.d.mean())) if ridge is None else ridge
        self.z = norm.isf(alpha / (2 * model.K)) if z is None else z
        self.lam1 = torch.zeros_like(self.f); self.dispersion = 1.0
        self.history = []
        # fisher_every > 1: the global step recomputes its Fisher information only every this many calls and uses the
        # gradient alone in between (about 3 times cheaper; the steps are still accepted only if the loss falls).
        # A free resolution kernel, whose band enters that gradient without derivatives, moves only on the Fisher steps
        # (with all other parameters), and on every step while its last move exceeds KERNEL_LAG_SE.
        self.fisher_every = 1
        self._fisher = None
        # With fisher_rays above 0, the global step takes its Fisher information from a fixed subset of this many rays
        # (fisher_subset), and each sampled ray stands for the rays of its stratum. The gradient still comes from all
        # rays, so the steps reach the optimum of all the data. The resolution kernel then moves on every step.
        # FISHER_RAYS_AUTO takes FISHER_RAYS_PER_PARAMETER rays per free global parameter. 0 uses all rays.
        # FISHER_RAYS_AUTO is the default. The global step uses all rays when the subset would hold
        # FISHER_RAYS_MAX_SHARE of them, or when it misjudges a parameter (_sampled_system).
        self.fisher_rays = FISHER_RAYS_AUTO
        self.fisher_subset_info = None   # fisher_subset records here the rays it sampled, asked for and could use.
        self._fisher_sel = None          # fisher_subset keeps its selection here with the inputs it was made from.
        # _fisher_fallback holds the subset key whose check failed. Its global steps then use all rays.
        self._fisher_fallback = None
        # For each subset key, this holds the (parameter, informed by the subset) pairs that a check with all rays
        # confirmed.
        self._fisher_checked = {}
        self.last_kernel_step_se = float('inf')   # the resolution kernel's last move, RMS in standard errors
        # contamination_newton: the contamination step takes a full Newton step on the atom coefficients
        # (contamination_atoms_step); use it for a converged fit, as the diagonal step converges slowly
        self.contamination_newton = False
        self.last_step_se = float('inf')      # the last global step's RMS in standard errors (global_step)
        # With lean_syncs, the passes over the rays wait less often for the GPU. The resolution band and the spectra
        # without strain are kept from one pass to the next while g does not change. Each pass works out the window
        # widths and the cubic4 floor of all its chunks at once (window_plan). The option serves the tomographic passes
        # and the 2-D fit's pixel_step. The results are the same up to rounding. It is on by default.
        self.lean_syncs = True
        # With closed_form_strain, ray_jacobian takes the spectra's strain derivatives in closed form
        # (Hybrid2.spectra_de) in place of forward-mode differentiation, and it reuses the same spectra for the mean.
        # The results are the same up to rounding. A chunk with a ray at CUBIC4_FLOOR is differentiated by forward mode,
        # as with the option off. It is on by default.
        self.closed_form_strain = True
        # With lean_passes, the fit and its TomoFit skip the passes over the rays and the projections whose results they
        # already have. A contamination step's trials reuse each chunk's model parts n and beta (mean) from the step's
        # first pass, and that first pass reuses the parts that the global step's accepted trial computed. The parts are
        # kept only within keep_gb, and the other chunks are computed again. The results are the same. It is on by
        # default.
        self.lean_passes = True
        self.keep_gb = LEAN_KEEP_GB
        self._kept = None                 # _keep_start records the kept model parts here.
        # rays_evaluated counts the rays whose model mean has computed since the fit was made (pass_count).
        self.rays_evaluated = 0
        # The next five options make the global step faster. Each is off by default (global_settle: GLOBAL_SETTLE), and
        # the step is then unchanged.
        # global_settle: the global step skips its calls once its steps have settled (_settle_skip). A step whose
        # predicted move is below GLOBAL_SETTLED_SE standard errors is not tried, so it costs no loss evaluations.
        self.global_settle = GLOBAL_SETTLE
        self._settle = None              # _settle_record keeps the settled count and the rays' maps of the last step.
        self.global_skipped = False      # True when the last call of global_step skipped the step
        # global_batched: each Jacobian pass computes its columns in fewer and larger products, and it sums the gradient
        # and the Fisher information as matrix products (global_jacobian). The results are the same up to rounding.
        self.global_batched = False
        # global_subset_grad: with the fisher_rays subset in use, the gradient comes from the subset too, while the
        # subset's sampling error is small next to the step (GLOBAL_SUBSET_GRAD_TOL). A step is still taken only when
        # the loss of all rays falls. Near the optimum the gradient comes from all rays, so the optimum is the same.
        self.global_subset_grad = False
        self._subset_noise = None        # subset_fisher keeps here the subset gradient's sampling covariance.
        self.subset_grad_used = False    # True when the last global step took its gradient from the subset
        # global_cache: the resolution band's derivatives with respect to the kernel's slots are kept while the slots do
        # not change, so that the Fisher information and the gradient of one step compute them once. The results are
        # the same.
        self.global_cache = False
        self._band_jac = None            # global_cache keeps the band's derivatives here with the slots' values.
        # fisher_dtype: None (the default) computes the fisher_rays subset's Fisher pass in the model's dtype. torch.bfloat16 or
        # torch.float16 computes that pass's band and matrix products in it, with float64 sums. Use it on a GPU, where
        # these products are faster. The gradient and the loss keep the model's dtype, so the optimum is the same.
        self.fisher_dtype = None
        # global_chunk_rays: None (the default) or the number of rays per chunk of the Fisher passes (global_chunk).
        # Larger chunks launch fewer GPU kernels and need more memory. The results are the same up to rounding.
        self.global_chunk_rays = None
        # With the rays split over processes, ray_index (rays,) numpy holds the global index of each of this process's
        # rays (warmup sets it). fisher_subset then draws its rays from the global indices, so the subset does not
        # depend on the split. None draws from this process's rays.
        self.ray_index = None

    # -- The measured transmission T (rays, bins). The passes read it one chunk at a time through T_chunk. They take the
    # number of rays from P and the compute device from device. So the storage of T can change without changing them.
    @property
    def T(self):
        """T returns the transmission (rays, bins) as it is stored. Passes over the rays read it through T_chunk."""
        return self._T

    @T.setter
    def T(self, value):
        # T_chunk returns chunks in this dtype. It is T's own dtype, or the model's dtype with float16 storage.
        self._t_cdt = value.dtype if self.t_dtype is None else self.M.dt
        self._pending = None                 # A chunk that was prefetched from an earlier T must not be used.
        self._T = self._store(value)
        # Prefetch overlaps a copy with the computation only from pinned host memory on a GPU.
        self.t_prefetch = getattr(self, "_t_prefetch_asked", False) and getattr(self, "t_pinned", False)

    def _store(self, value):
        """_store returns value (rays, bins) in the form that this fit keeps. The default storage keeps value itself.
        The other storages need a certain place and dtype. With t_storage 'host', the place is host memory, pinned when
        the fit computes on a GPU. With t_dtype T_HALF, the dtype is float16. _store keeps a value that already has
        the storage's place and dtype, and it copies any other value into a new tensor (pinned_empty for pinned
        memory). When pinning fails, a host value in the storage's dtype is kept without a copy. With t_storage 'auto',
        the first value goes into the storage that transmission_buffer chose."""
        if self._t_default:
            return value
        dtype = torch.float16 if self.t_dtype == T_HALF else value.dtype
        if dtype == torch.float16 and value.dtype != torch.float16:
            self.t_half_info = half_rounding(value, self.M.d)
        target, self._t_target = getattr(self, "_t_target", None), None
        if target is not None:
            if target is not value:
                for i in range(0, value.shape[0], STORE_BLOCK_RAYS):
                    target[i:i + STORE_BLOCK_RAYS].copy_(value[i:i + STORE_BLOCK_RAYS])
            self.t_pinned = bool(target.is_pinned())
            return target
        host = self.t_storage == "host"
        where = torch.device("cpu") if host else self._device
        pin = host and self._device.type == "cuda"
        if not (value.device == where and value.dtype == dtype and (not pin or value.is_pinned())):
            out = (_pin_or_none(value.shape, dtype, self._device) if pin
                   else torch.empty(value.shape, dtype=dtype, device=where))
            if out is None:                          # Pinning failed, so a pageable copy would only double host memory.
                _storage_warning("host", "pinning", _nbytes(value.shape, dtype))
                keep = value.device.type == "cpu" and value.dtype == dtype
                out = value if keep else torch.empty(value.shape, dtype=dtype)
            if out is not value:
                for i in range(0, value.shape[0], STORE_BLOCK_RAYS):
                    out[i:i + STORE_BLOCK_RAYS].copy_(value[i:i + STORE_BLOCK_RAYS])
            value = out
        self.t_pinned = pin and bool(value.is_pinned())     # Without pinning, each chunk's copy is synchronous.
        return value

    def T_chunk(self, sl):
        """T_chunk returns the transmission of the rays sl on the device where the fit computes: one row per detector
        pixel, so (rays / group, bins)."""
        sl = self._pixels(sl)
        x = self._T[sl] if self._t_default else self._T_stored(sl)
        dg = getattr(self, "detector_gain", None)
        if dg is not None:                   # the data over the detector gain (dose multiplies the counts by it)
            x = (x.double() / dg["gain"][sl][:, None]).to(x.dtype)
        return x

    def _T_stored(self, sl):
        """Returns the stored transmission of the detector pixels sl (rows of T) on the compute device, for T_chunk
        outside the default storage."""
        ts = sl if isinstance(sl, slice) else sl.to(self._T.device)      # ray indices on T's own device
        x = self._fetch(sl) if self.t_prefetch else self._T[ts].to(self._device, non_blocking=True)
        if x.dtype != self._t_cdt:           # With float16 storage, the device converts the chunk after the copy.
            x = x.to(self._t_cdt)
        if self._T_ratio is not None:        # With a shared open beam, this repeats refresh_open_beam's expression.
            x = (x.double() * self._T_ratio[self.shared_open_beam["pix"][sl]]).to(self._t_cdt)
        return x

    def _fetch(self, sl):
        """_fetch returns the stored rows sl, copied to the compute device, for t_prefetch. If the previous call
        prefetched these rows from the same, unchanged T, _fetch waits for that copy instead of copying again. Before
        it returns, it starts to copy the next rows on a side stream. The next rows are as many rows as sl holds, and
        they follow sl. At the end of T, the next rows are the first chunk of the next pass. A tensor of ray indices is
        copied at once, with no prefetch."""
        if not isinstance(sl, slice):                      # The indices go to T's own device first.
            return self._T[sl.to(self._T.device)].to(self._device, non_blocking=True)
        main = torch.cuda.current_stream(self._device)
        rows = self._T.shape[0]
        start, stop, step = sl.indices(rows)
        pending, self._pending = self._pending, None
        if pending is not None and step == 1 and pending[0] == (start, stop) and pending[3] == self._T._version:
            x, done = pending[1], pending[2]
            main.wait_event(done)                 # The computation on x starts after its copy has finished.
            x.record_stream(main)                 # x's memory is not reused before the main stream is done with it.
        else:
            x = self._T[sl].to(self._device, non_blocking=True)
        if step != 1:
            return x
        first = max(1, self.chunk // getattr(self, "group", 1))        # the rows of the first chunk of a pass
        nxt = (stop, min(2 * stop - start, rows)) if stop < rows else (0, min(first, rows))
        side = _copy_stream(self._device)
        with torch.cuda.stream(side):
            y = self._T[nxt[0]:nxt[1]].to(self._device, non_blocking=True)
            done = torch.cuda.Event()
            done.record(side)
        self._pending = (nxt, y, done, self._T._version)
        return x

    @property
    def P(self):
        """P returns the number of rays: the rows of T times group."""
        return self._T.shape[0] * getattr(self, "group", 1)

    @property
    def ray_weight(self):
        """Each ray's weight in the likelihood (rays,), or None for every ray. A mask given per detector pixel (one
        entry per row of T) is spread to the pixel's rays when group > 1."""
        return getattr(self, "_ray_weight", None)

    @ray_weight.setter
    def ray_weight(self, value):
        G = getattr(self, "group", 1)
        if value is not None and G > 1 and value.shape[0] * G == self.P:
            value = value.repeat_interleave(G, 0)
        self._ray_weight = value

    def _pixels(self, sl):
        """Returns the rows of T (detector pixels) of the rays sl. sl is a slice or an index tensor that holds whole
        pixels."""
        G = getattr(self, "group", 1)
        if G == 1:
            return sl
        if isinstance(sl, slice):
            a, b, step = sl.indices(self.P)
            if step != 1 or a % G or b % G:
                raise ValueError(f"rays {sl} do not hold whole detector pixels of {G} rays")
            return slice(a // G, b // G)
        idx = sl.reshape(-1, G)
        if not bool((idx == idx[:, :1] + torch.arange(G, device=idx.device)).all()) or bool((idx[:, 0] % G).any()):
            raise ValueError(f"ray indices do not hold whole detector pixels of {G} rays")
        return idx[:, 0] // G

    def group_mean(self, x):
        """Returns x (rays, ...) averaged over each detector pixel's group of rays, as (pixels, ...). With group 1 it
        returns x itself."""
        G = getattr(self, "group", 1)
        return x if G == 1 else x.reshape(-1, G, *x.shape[1:]).mean(1)

    def _spread(self, x):
        """Returns x (pixels, ...) shared equally by each pixel's group of rays, as (rays, ...). Each ray gets x / group."""
        G = getattr(self, "group", 1)
        return x if G == 1 else (x / G).repeat_interleave(G, 0)

    def _pixel_count(self):
        """Returns the number of detector pixels (rows of T) in the likelihood."""
        w, G = self.ray_weight, getattr(self, "group", 1)
        return self._T.shape[0] if w is None else int((w[::G] > 0).sum()) if G > 1 else int(w.sum())

    def set_group(self, G):
        """Give each detector pixel G rays (TomoFit.set_transmission_average). The per-ray arrays that do not come from
        the volumes (ray_view, ray_weight) are spread to the rays. The maps (W, eps, eps_sd, eps_k3, tex_Q) must be made
        again by the caller (TomoFit.sync, refresh_spread). ray_index, with the rays split over processes, keeps one
        global index per detector pixel. Only from group 1, and not with a shared open beam."""
        G = int(G)
        if G == getattr(self, "group", 1):
            return
        if getattr(self, "group", 1) != 1:
            raise ValueError("set_group changes a fit's group only from 1")
        if self.shared_open_beam is not None:
            raise NotImplementedError("transmission averaging (group > 1) does not support a shared open beam")
        w = self._ray_weight
        self.group = G
        if self.ray_view is not None:
            self.ray_view = self.ray_view.repeat_interleave(G, 0)
        if self.ray_dose is not None:
            self.ray_dose = self.ray_dose.repeat_interleave(G, 0)
        self._ray_weight = None if w is None else w.repeat_interleave(G, 0)
        self.eps_sd = None; self.eps_k3 = None; self.eps_mix = None; self.tex_Q = None
        self._fisher_sel = None; self._kept = None; self._pending = None; self._data_memo = None

    @property
    def device(self):
        """device returns the device on which the fit computes."""
        return self._T.device if self._t_default else self._device

    def _data_tensors(self):
        """_data_tensors returns the tensors that hold the data. The state key of the remembered data loss includes
        them. So a new tensor, or an in-place change of one, makes the remembered loss stale."""
        data = (self._T,) if self._t_default else (self._T, self._T_ratio)
        dg = getattr(self, "detector_gain", None)
        data = data if dg is None else data + (dg["gain"],)
        return data if self.ray_dose is None else data + (self.ray_dose,)

    def dose(self, sl):
        """The counts per bin of the rays sl, (K,) or (Pc, K): zero for the rays left out by ray_mask. With a shared open
        beam, each ray's expected counts at T = 1 from the current estimate of its pixel's open beam."""
        ob = self.shared_open_beam
        d = self.M.d if ob is None else (ob["s"][sl, None] * ob["b"][ob["pix"][sl]]).to(self.M.d.dtype)
        gain = self._ray_gain(sl)
        if gain is not None:
            d = (d if d.dim() == 2 else d[None, :]) * gain[:, None].to(d.dtype)
        if self.ray_dose is not None:
            d = (d if d.dim() == 2 else d[None, :]) * self.ray_dose[sl, None].to(d.dtype)
        if self.ray_weight is None:
            return d
        return (d if d.dim() == 2 else d[None, :]) * self.ray_weight[sl, None]

    # -- one measured open beam shared by every view (user 2026-11-22: the exact model). Each detector pixel p and bin k
    # has open-beam counts O ~ Poisson(b) and, in view v, sample counts S_v = s_v O T_v ~ Poisson(s_v b m_v), with b the
    # true open beam (a nuisance) and s_v the view's exposure relative to the open beam. Profiling b out gives
    # b = (O + sum_v S_v) / (1 + sum_v s_v m_v) and the negative log-likelihood
    # (O + sum_v S_v) log(1 + sum_v s_v m_v) - sum_v S_v log m_v. The log is concave, so its tangent at the current state
    # bounds it from above: the bound is a Poisson likelihood with dose s_v b and counts S_v (transmission T O / b).
    # refresh_open_beam moves the bound to the current state; minimising the bound never raises the exact objective
    # (majorize-minimize), and its fixed point is the exact optimum.
    def set_shared_open_beam(self, open_beam, pixel, exposure):
        """Use a measured open beam shared by every view. open_beam (pixels, K): its counts per detector pixel and bin
        (divided by the counts' dispersion, like the dose); pixel (rays,) long: each ray's detector pixel; exposure
        (rays,): each ray's view exposure relative to the open beam. self.T must be the measured transmission, the
        sample counts over exposure x open beam."""
        if getattr(self, "group", 1) > 1:
            raise NotImplementedError("a shared open beam is not supported with transmission averaging (group > 1)")
        if self.ray_dose is not None:
            raise ValueError("a shared open beam gives each ray its exposure: use it without set_ray_dose")
        dev = self.device
        O = torch.as_tensor(open_beam, device=dev, dtype=torch.float64)
        pix = torch.as_tensor(pixel, device=dev, dtype=torch.long)
        s_ = torch.as_tensor(exposure, device=dev, dtype=torch.float64)
        self.T_measured = self.T
        S_sum = torch.zeros_like(O)                                             # sum over the views of the sample counts
        for sl in self.chunks():
            S = self.T_chunk(sl).double() * s_[sl, None] * O[pix[sl]]
            if self.ray_weight is not None:
                S = S * self.ray_weight[sl, None]
            S_sum.index_add_(0, pix[sl], S)
        all_sum(S_sum)                                  # with the rays split over processes, every process's views
        self.shared_open_beam = dict(O=O, pix=pix, s=s_, S_sum=S_sum, b=O.clone())
        self.refresh_open_beam()

    def set_ray_dose(self, scale):
        """Give each ray its own dose: scale (rays,) times the model's dose per bin M.d. Use it when the rays come from
        series with different exposures, so that each ray's weight in the likelihood follows its own counts. A shared
        open beam already gives each ray its own exposure, so it does not take this."""
        if self.shared_open_beam is not None:
            raise ValueError("set_ray_dose: a shared open beam already gives each ray its exposure")
        self.ray_dose = torch.as_tensor(scale, device=self.device, dtype=torch.float64)
        assert self.ray_dose.shape == (self.P,), (self.ray_dose.shape, self.P)
        self._fisher_sel = None; self._kept = None; self._pending = None; self._data_memo = None

    def set_ray_mask(self, ray_mask):
        """Change the rays in the likelihood during a fit to those where ray_mask (rays,) bool is True (None: every
        ray). Use it to add rays that were left out, for example to finish a fit on every view after its prior was
        chosen from held-out views. With a shared open beam, its sums over the views are taken again over the new rays."""
        self.ray_weight = None if ray_mask is None else ray_mask.to(self.device, self._t_cdt)
        self.n_points = int(all_sum_float(self._pixel_count() * self.T.shape[1], self.device))
        ob = self.shared_open_beam
        if ob is not None:                   # set_shared_open_beam needs the measured transmission
            self._T_ratio = None
            if self._t_default:
                self.T = self.T_measured
            self.set_shared_open_beam(ob["O"], ob["pix"], ob["s"])

    def refresh_open_beam(self):
        """Moves the Poisson bound of the shared open beam's likelihood to the current state: the open beam's estimate b
        per pixel and bin, each ray's dose s_v b, and the transmission T O / b. A no-op without a shared open beam.
        With t_storage 'host' or t_dtype T_HALF, T stays the measured transmission, and T_chunk multiplies each chunk by
        O / b. With the attribute hold_open_beam True, it keeps the current estimate (a diagnostic that holds the open
        beam while the rest of the fit moves)."""
        ob = self.shared_open_beam
        if ob is None or getattr(self, "hold_open_beam", False):
            return
        key = tuple((t, t._version if torch.is_tensor(t) else None)
                    for t in (self.g, self.W, self.eps, self.f, self.ray_weight) + tuple(self.tex_Q or ()))
        old = ob.get("key")
        if old is not None and len(old) == len(key) and all(a[0] is b[0] and a[1] == b[1] for a, b in zip(old, key)):
            return                                                              # the state has not changed
        ob["key"] = key
        A = torch.zeros_like(ob["O"])                                          # sum over the views of s_v m_v
        cache = self._state(self.g)
        with torch.no_grad():
            for sl in self.chunks():
                m = self.mean(sl, cache=cache)[0].double() * ob["s"][sl, None]
                if self.ray_weight is not None:
                    m = m * self.ray_weight[sl, None]
                A.index_add_(0, ob["pix"][sl], m)
        all_sum(A)                                      # with the rays split over processes, every process's views
        ob["b"] = (ob["O"] + ob["S_sum"]) / (1 + A)
        ob["A"] = A
        ratio = (ob["O"] / ob["b"].clamp_min(1e-12))
        if not self._t_default:              # T_chunk applies the ratio to each chunk, so no second full T is built.
            self._T_ratio = ratio
            return
        T = torch.empty_like(self.T_measured)
        for sl in self.chunks():
            T[sl] = (self.T_measured[sl].double() * ratio[ob["pix"][sl]]).to(T.dtype)
        self.T = T

    def open_beam_deviance(self):
        """The exact deviance of the shared open beam's likelihood at the current state (b profiled out): twice the sum
        over the counts y (the open beam's and the views') of y log(y / its fitted mean). It equals the deviance of the
        Poisson bound right after refresh_open_beam, plus the open beam's own term."""
        ob = self.shared_open_beam
        self.refresh_open_beam()
        xlogy = lambda y, mu: torch.where(y > 0, y * torch.log(y.clamp_min(1e-300) / mu.clamp_min(1e-300)), torch.zeros_like(y))
        # With the rays split over processes, the first process adds the open beam's own term, so it counts once.
        tot = float(xlogy(ob["O"], ob["b"]).sum()) if rank() == 0 else 0.0
        cache = self._state(self.g)
        with torch.no_grad():
            for sl in self.chunks():
                d = self.dose(sl)
                mu = self.mean(sl, cache=cache)[0].double() * d
                y = self.T_chunk(sl).double() * d
                tot += float(xlogy(y, mu).sum())
        return 2 * all_sum_float(tot, self.device)

    # -- a detector gain that drifts during the experiment (user 2026-12-06). The model transmission of view v's detector
    # pixel p is multiplied by exp(c[v, tile(p)] + a[v] s[p]): a pattern s fixed on the detector, scaled by a level a per
    # view, and a level c per view and detector tile. The object's shadow moves with the rotation and the pattern does
    # not, which separates the pattern from the volume. The gains are kept in the data: the transmission is divided by
    # the gain and the counts at T = 1 are multiplied by it, which leaves the Poisson likelihood exactly that of the
    # model times the gain.
    def set_detector_gain(self, view, pixel, n_views, n_pixels, tile=None, extra_rows=None, series=None):
        """Fit a detector gain that drifts during the experiment, from the transmission alone, with detector_gain_step.
        view (rows of T,) long: each detector pixel's view; pixel (rows,) long: its place on the detector, the same for
        every view and series (0 to n_pixels - 1); tile (n_pixels,) long: each place's detector tile, which has its own
        level per view (None: one tile). extra_rows (rows,) bool marks rows outside the likelihood, such as held-out
        views: their views get their own levels from their own rows, and the pattern is fitted without them. The gauge:
        the pattern's mean over each tile is 0, the views' levels a have mean 0 and root mean square 1 over the views in
        the likelihood, and the pattern's largest value is positive. series (n_views,) long names each view's rotation
        series: the levels a then have mean 0 within each series, so the gain cannot give one series its own brightness
        (None: mean 0 over all views). The gain starts at 1. Not with a shared open beam or open_beam_obs."""
        self._detector_gain_check()
        dev, rows = self.device, self._T.shape[0]
        view = torch.as_tensor(view, device=dev, dtype=torch.long)
        pixel = torch.as_tensor(pixel, device=dev, dtype=torch.long)
        if view.shape != (rows,) or pixel.shape != (rows,):
            raise ValueError(f"view and pixel need one entry per row of T ({rows})")
        tile = (torch.zeros(n_pixels, dtype=torch.long, device=dev) if tile is None
                else torch.as_tensor(tile, device=dev, dtype=torch.long))
        extra = None if extra_rows is None else torch.as_tensor(extra_rows, device=dev).reshape(-1).bool()
        G = getattr(self, "group", 1)
        if extra is not None and extra.shape[0] == rows * G and G > 1:
            extra = extra[::G]
        n_tiles = int(tile.max()) + 1
        series = (torch.zeros(int(n_views), dtype=torch.long, device=dev) if series is None
                  else torch.as_tensor(series, device=dev, dtype=torch.long))
        if series.shape != (int(n_views),):
            raise ValueError(f"series needs one entry per view ({int(n_views)})")
        self.detector_gain = dict(view=view, pixel=pixel, tile=tile, extra=extra, n_views=int(n_views), series=series,
                                  n_pixels=int(n_pixels), n_tiles=n_tiles,
                                  a=torch.zeros(n_views, dtype=torch.float64, device=dev),
                                  s=torch.zeros(n_pixels, dtype=torch.float64, device=dev),
                                  c=torch.zeros(n_views, n_tiles, dtype=torch.float64, device=dev),
                                  gain=torch.ones(rows, dtype=torch.float64, device=dev), started=False)

    def _detector_gain_check(self):
        if self.shared_open_beam is not None:
            raise NotImplementedError("the detector gain does not support a shared open beam")
        if getattr(self, "open_beam_obs", None) is not None:
            raise NotImplementedError("the detector gain does not support open_beam_obs (the negative-binomial likelihood)")

    def _ray_gain(self, sl):
        """Returns the detector gain of the rays sl (one per ray), or None without one."""
        dg = getattr(self, "detector_gain", None)
        if dg is None:
            return None
        g = dg["gain"][self._pixels(sl)]
        G = getattr(self, "group", 1)
        return g if G == 1 else g.repeat_interleave(G, 0)

    def _gain_sums(self):
        """Returns, per row of T, the counts Y (summed over the bins) and the model's counts M at gain 1, in float64."""
        rows, G = self._T.shape[0], getattr(self, "group", 1)
        Y = torch.zeros(rows, dtype=torch.float64, device=self.device); Mr = torch.zeros_like(Y)
        d = self.M.d.double()
        gain = self.detector_gain["gain"]
        cache = self._state(self.g)
        with torch.no_grad():
            for sl in self.chunks():
                r = self._pixels(sl)
                mm = self.group_mean(self.mean(sl, cache=cache)[0]).double().clamp_min(MODEL_FLOOR)
                Y[r] = (self.T_chunk(sl).double() * d).sum(1) * gain[r]
                Mr[r] = (mm * d).sum(1)
        return Y, Mr

    def _row_weight(self):
        """Returns each row's weight in the likelihood (rows of T,), float64."""
        w = self.ray_weight
        G = getattr(self, "group", 1)
        if w is None:
            return torch.ones(self._T.shape[0], dtype=torch.float64, device=self.device)
        return (w[::G] if G > 1 else w).double()

    def detector_gain_step(self, iters=DETECTOR_GAIN_ITERS):
        """Fit the detector gain (set_detector_gain) to the data at the current state of the rest of the fit: iters
        alternations of a Newton step on the pattern and one on the views' levels, each kept only when the negative
        log-likelihood does not rise. Call it between the other steps, for example once per iteration. Returns a dict with
        the decrease of the data loss (data_loss) and the largest log gain."""
        self._detector_gain_check()
        dg = self.detector_gain
        dev, nV, nP, nT = self.device, dg["n_views"], dg["n_pixels"], dg["n_tiles"]
        v, p = dg["view"], dg["pixel"]
        t = dg["tile"][p]
        vt = v * nT + t
        Y, Mr = self._gain_sums()
        w = self._row_weight()
        live_rows = w > 0
        views_per_pixel = torch.zeros(nP, dtype=torch.float64, device=dev).index_add_(0, p, live_rows.double())
        live_v = torch.zeros(nV, dtype=torch.float64, device=dev).index_add_(0, v, live_rows.double())
        all_sum(views_per_pixel); all_sum(live_v)
        live_v = live_v > 0
        if int(live_v.sum()) < DETECTOR_GAIN_MIN_VIEWS:
            _warn_once(self, "detector_gain_views",
                       f"The detector gain needs at least {DETECTOR_GAIN_MIN_VIEWS} views in the likelihood, and it has "
                       f"{int(live_v.sum())}. So the gain stays as it is (1 at the start), and the fit is the same as "
                       f"without it. Fit it with more views, or leave it off.")
            return dict(loss_drop=0.0, max_abs_log_gain=float(dg["gain"].log().abs().max()))
        ok_p = views_per_pixel >= DETECTOR_GAIN_MIN_VIEWS
        few = int(((views_per_pixel > 0) & ~ok_p).sum())
        if few:
            _warn_once(self, "detector_gain_pixels",
                       f"{few} detector pixels are in the likelihood in fewer than {DETECTOR_GAIN_MIN_VIEWS} views, so "
                       f"their pattern value is held at 0: their rays get only their views' levels. The other pixels' "
                       f"gains are fitted as usual. Fit more views to give these pixels a pattern value.")
        extra = dg["extra"]
        extra_v = torch.zeros(nV, dtype=torch.float64, device=dev)
        if extra is not None:
            extra_v.index_add_(0, v, extra.double()); all_sum(extra_v)
        extra_v = (extra_v > 0) & ~live_v
        # the views' levels use each view's own rows: the likelihood's for its views, the extra rows for the others
        q = torch.where(live_v[v], w, extra.double() if extra is not None else torch.zeros_like(w))
        a, s, c = dg["a"].clone(), dg["s"].clone(), dg["c"].clone()
        sr = dg["series"]                             # the levels' mean is held at 0 within each series
        nS = int(sr.max()) + 1
        group_sum = lambda x: torch.zeros(nS, dtype=torch.float64, device=dev).index_add_(0, sr, x)
        n_live = group_sum(live_v.double()).clamp_min(1)
        if not dg["started"]:                         # start the views' levels at random values, centred and scaled
            gen = torch.Generator().manual_seed(DETECTOR_GAIN_SEED)
            a = torch.randn(nV, generator=gen, dtype=torch.float64).to(dev) * live_v
            a = self._gain_gauge(a - group_sum(a * live_v)[sr] / n_live[sr] * live_v, None, live_v)[0]
            dg["started"] = True

        def log_gain(a_, s_, c_):
            return c_.reshape(-1)[vt] + a_[v] * s_[p]

        def nll(a_, s_, c_, wt):
            ell = log_gain(a_, s_, c_)
            return all_sum_float(float((wt * (torch.exp(ell) * Mr - Y * ell)).sum()), dev)

        def parts(a_, s_, c_, wt):
            mu = torch.exp(log_gain(a_, s_, c_)) * Mr
            return wt * (mu - Y), wt * mu                     # the gradient and the Fisher information in the log gain

        def search(old, new, wt):
            """Returns the first of new(1), new(1/2), ... whose loss is not above old's, or old."""
            f0 = nll(*old, wt)
            for k in range(DETECTOR_GAIN_HALVINGS + 1):
                trial = new(0.5 ** k)
                if nll(*trial, wt) <= f0:
                    return trial
            return old

        f_start = nll(a, s, c, w)
        for _ in range(iters):
            # the pattern: one value per pixel, its mean over each tile held at 0 (a multiplier per tile)
            gr, fi = parts(a, s, c, w)
            Gp = torch.zeros(nP, dtype=torch.float64, device=dev).index_add_(0, p, a[v] * gr)
            Fp = torch.zeros(nP, dtype=torch.float64, device=dev).index_add_(0, p, a[v] ** 2 * fi)
            all_sum(Gp); all_sum(Fp)
            ok = ok_p & (Fp > 0)
            inv = torch.where(ok, 1 / Fp.clamp_min(MODEL_FLOOR), torch.zeros_like(Fp))
            tile = dg["tile"]
            sums = lambda x: torch.zeros(nT, dtype=torch.float64, device=dev).index_add_(0, tile, x)
            lam = (sums(Gp * inv) - sums(s * ok)) / sums(inv).clamp_min(MODEL_FLOOR)
            ds = torch.where(ok, -(Gp - lam[tile]) * inv, torch.zeros_like(s))
            a, s, c = search((a, s, c), lambda k: (a, s + k * ds, c), w)
            # the views: each view's tile levels and its pattern level, the pattern levels' mean held at 0
            gr, fi = parts(a, s, c, q)
            sp = s[p]
            H = torch.zeros(nV, nT + 1, nT + 1, dtype=torch.float64, device=dev)
            Gv = torch.zeros(nV, nT + 1, dtype=torch.float64, device=dev)
            Hf, Gf = H.reshape(nV, -1), Gv
            Hf.index_put_((v, t * (nT + 1) + t), fi, accumulate=True)
            Hf.index_put_((v, t * (nT + 1) + nT), sp * fi, accumulate=True)
            Hf.index_put_((v, nT * (nT + 1) + t), sp * fi, accumulate=True)
            Hf.index_put_((v, torch.full_like(v, nT * (nT + 1) + nT)), sp ** 2 * fi, accumulate=True)
            Gf.index_put_((v, t), gr, accumulate=True)
            Gf.index_put_((v, torch.full_like(v, nT)), sp * gr, accumulate=True)
            all_sum(H); all_sum(Gv)
            diag = torch.diagonal(H, dim1=1, dim2=2)
            diag += (diag <= 0).double()                         # an empty tile or a zero pattern: no move
            Hi = torch.linalg.inv(H)
            HG = (Hi @ Gv[..., None])[..., 0]
            hia = Hi[:, nT, nT] * live_v
            mu_ = (group_sum(HG[:, nT] * live_v) - group_sum(a * live_v)) / group_sum(hia).clamp_min(MODEL_FLOOR)
            dx = -(HG - mu_[sr][:, None] * Hi[:, :, nT] * live_v[:, None])
            for views, wt in ((live_v, w), (extra_v, q * extra_v[v])):     # separately: the extra rows move only
                d_ = dx * views[:, None]                                    # their own views
                a, s, c = search((a, s, c), lambda k: (a + k * d_[:, nT], s, c + k * d_[:, :nT]), wt)
            a, s = self._gain_gauge(a, s, live_v)
        f_end = nll(a, s, c, w)
        dg["a"], dg["s"], dg["c"] = a, s, c
        dg["gain"] = torch.exp(log_gain(a, s, c))              # a new tensor: the remembered data loss is stale
        return dict(loss_drop=f_start - f_end, max_abs_log_gain=float(log_gain(a, s, c).abs().max()))

    @staticmethod
    def _gain_gauge(a, s, live_v):
        """Returns the views' levels a scaled to root mean square 1 over the views in the likelihood, and the pattern s
        scaled the other way, with the pattern's largest value positive. Their products are the same."""
        k = float(torch.sqrt((a[live_v] ** 2).mean())) if bool(live_v.any()) else 0.0
        if k <= 0:
            return a, s
        a = a / k
        if s is None:
            return a, s
        s = s * k
        if float(s[s.abs().argmax()]) < 0:
            a, s = -a, -s
        return a, s

    # -- the likelihood. With open_beam_obs set (the open beam's counts over the sample's at T = 1), the transmission was
    # divided by a measured open beam, whose counting noise makes each count's variance d m (1 + m / n): the residual
    # and the Fisher weight of the Poisson likelihood are multiplied by n / (m + n) (deviance_terms).
    def _open_beam_factor(self, mm):
        n = getattr(self, "open_beam_obs", None)
        return None if n is None else n / (mm + n)

    def _pixel_dose(self, sl):
        """Returns the counts per bin of the detector pixels of the rays sl, as dose gives them per ray."""
        d = self.dose(sl)
        G = getattr(self, "group", 1)
        return d if G == 1 or d.dim() == 1 else d[::G]

    def deviance_terms(self, sl, m, T):
        """Each ray and bin's share of the negative log-likelihood of the rays sl at the model m. With group > 1 each
        pixel's term (at its rays' mean model) is shared equally by its rays."""
        if getattr(self, "group", 1) == 1:
            return deviance_terms(m, T, self.dose(sl), getattr(self, "open_beam_obs", None))
        t = deviance_terms(self.group_mean(m), T, self._pixel_dose(sl), getattr(self, "open_beam_obs", None))
        return self._spread(t)

    def deviance_sum(self, sl, m, T, dim=None):
        """The deviance of the rays sl at the model m, summed in float64 over all rays and bins (dim None) or over the
        bins of each ray (dim 1). With the attribute deviance_compile True (DEVIANCE_COMPILE) on a GPU, the terms and
        their sum are one compiled kernel, and the sum then differs from the uncompiled one at the level of rounding."""
        d, n = self._pixel_dose(sl), getattr(self, "open_beam_obs", None)
        m = self.group_mean(m)
        if getattr(self, "deviance_compile", DEVIANCE_COMPILE) and m.is_cuda:
            out = _deviance_kernel(dim)(m, T, d, n)
        else:
            t = deviance_terms(m, T, d, n)
            out = t.sum(dtype=torch.float64) if dim is None else t.sum(dim, dtype=torch.float64)
        return out if dim is None else self._spread(out)

    def residual(self, sl, T, mm):
        """The likelihood's derivative with respect to the model mm (clamped away from 0) for the rays sl. With
        group > 1, a ray's derivative is its pixel's (at the rays' mean model) over group, which is exact, since the
        pixel's model is the mean of its rays'."""
        mm = self.group_mean(mm)
        r = self._pixel_dose(sl) * (1 - T / mm)
        q = self._open_beam_factor(mm)
        return self._spread(r if q is None else r * q)

    def weight(self, sl, mm):
        """The likelihood's Fisher information with respect to the model mm for the rays sl. With group > 1, each ray
        gets its pixel's weight (at the rays' mean model) over group. The Fisher information this gives leaves out the
        products of different rays of a pixel. It is exact when the pixel's rays are alike, and the steps that use it
        are accepted only when the exact loss falls."""
        mm = self.group_mean(mm)
        w = self._pixel_dose(sl) / mm
        q = self._open_beam_factor(mm)
        return self._spread(w if q is None else w * q)

    def pearson_sum(self, sl, T, m, mm):
        """Returns the Pearson statistic of the rays sl in float64. It is the sum of weight x (T - m)^2 over their
        pixels and bins, with each pixel's model the mean over its rays."""
        mm = self.group_mean(mm)
        w = self._pixel_dose(sl) / mm
        q = self._open_beam_factor(mm)
        w = w if q is None else w * q
        return (w * (T - self.group_mean(m)) ** 2).sum(dtype=torch.float64)

    def _sd(self, sl):
        """The strain spread of the rays sl (Pc, R), or None."""
        # With eps_k3, the value is the pair (spread, third cumulant), and the edges carry edge_step's skew term.
        if self.eps_sd is None:
            return None
        # With eps_mix, the value is the rays' MixSpread, and each ray's spectrum mixes its two points' spectra.
        mix = getattr(self, "eps_mix", None)
        if mix is not None:
            return mix.rows(sl)
        k3 = getattr(self, "eps_k3", None)
        return self.eps_sd[sl] if k3 is None else (self.eps_sd[sl], k3[sl])

    def chunks(self):
        P, G = self.P, getattr(self, "group", 1)
        c = max(G, self.chunk // G * G)            # whole detector pixels
        return [slice(i, min(i + c, P)) for i in range(0, P, c)]

    def _chunk_total(self, t):
        """Returns one chunk's share of a sum over a pass, given as a 0-dim float64 tensor t. By default the share is
        read from the GPU at once, as a Python float. With lean_syncs, the share stays on the device, and the pass reads
        its total once, at its end. The total is the same either way, because float64 additions in the same order give
        the same result on the host and on the device."""
        return t.detach() if getattr(self, "lean_syncs", False) else float(t)

    def _texture(self, g):
        """The texture factors per material at g (cubic4), computed once per state of g and kept; None when g carries
        derivatives (automatic differentiation then goes through the factor) or there is no view-dependent texture."""
        if self.M.shape_model not in VIEW_TEXTURES or self.ray_view is None or g.requires_grad or self.M.tex_nb > 1:
            return None
        try:
            if torch._C._functorch.is_functorch_wrapped_tensor(g):
                return None
        except AttributeError:
            pass
        c = getattr(self, "_tex_cache", None)
        if c is not None and c[0] is g and c[1] == g._version:
            return c[2]
        with torch.no_grad():
            tex = [self.M.texture_factor(g, r) for r in range(self.M.R)]
        self._tex_cache = (g, g._version, tex)
        return tex

    def _spectra_tex(self, g):
        """The texture factors to pass to Hybrid2.spectra: the cached ones when spectra sums every bin, else None (the
        windowed sum computes each ray's texture term from g itself)."""
        return self._texture(g) if self.M.dense_spectra else None

    def _views(self, sl):
        """The views of the rays sl, or None (a view-dependent spectrum needs them; see Hybrid2.texture_factor). With a
        texture field, a RayTexture that also carries the rays' basis weights (tex_Q, set by TomoFit.sync)."""
        if self.ray_view is None:
            return None
        if self.M.tex_nb > 1:                       # before the field's weights exist: no views, so a random powder
            return None if self.tex_Q is None else RayTexture(self.ray_view[sl], [Q[sl] for Q in self.tex_Q])
        return self.ray_view[sl]

    def _state(self, g):
        M = self.M
        if getattr(self, "lean_syncs", False):
            return self._state_kept(g)
        return M.spectra(g).to(M.dt), M.band_matrix(M.band(g)), M.kappa(g).to(M.dt)

    @staticmethod
    def _traced(g):
        """Returns True when g carries derivatives, so that nothing computed from it may be kept. That is the case under
        automatic differentiation, inside a torch.func transform, and for a forward-mode dual tensor."""
        if g.requires_grad or _functorch_wrapped(g):
            return True
        return torch.autograd.forward_ad.unpack_dual(g).tangent is not None

    @staticmethod
    def _model_parts(M):
        """Returns a list of the model's tensors, other than g, that the spectra and the edge positions depend on and
        that a caller may replace. These are each material's tabulated non-Bragg shape and its elastic factors
        (Hybrid2.set_tabulated, set_dec). A kept result is used again only while these are the same tensors and have
        not changed."""
        nbs = getattr(M, "nb_shape", None) or [None] * M.R
        return list(nbs) + [m.get(k) for m in M.mats for k in ("alpha", "beta")]

    def _state_kept(self, g):
        """This is _state with lean_syncs. The spectra without strain and the contamination's attenuations are kept
        while g is the same tensor and has not changed. The band is kept while the resolution kernel's values do not
        change."""
        M = self.M
        if self._traced(g):
            return M.spectra(g).to(M.dt), M.band_matrix(M.band(g)), M.kappa(g).to(M.dt)
        key = [g] + self._model_parts(M)
        kept = getattr(self, "_state_memo", None)
        if kept is not None and kept[0] is M and kept[1].match(key):
            return kept[2]
        state = (M.spectra(g).to(M.dt), self._band_kept(g), M.kappa(g).to(M.dt))
        self._state_memo = (M, _Keys(key), state)
        return state

    def _band_kept(self, g):
        """Returns the band as a dense matrix (Hybrid2.band_matrix) at g (lean_syncs). The band is computed again only
        when the resolution kernel's values or the model's dtype change. Reading the kernel's values waits for the GPU
        once."""
        M = self.M
        key = (M.dt, tuple(g[M.res_sl[0]:M.res_sl[1]].detach().tolist()))
        kept = getattr(self, "_band_memo", None)
        if kept is not None and kept[0] is M and kept[1] == key:
            return kept[2]
        with torch.no_grad():
            band = M.band_matrix(M.band(g.detach()))
        self._band_memo = (M, key, band)
        return band

    def window_plan(self, sl, g, eps_all):
        """Returns one WindowPlan per material for the rays sl, to pass to Hybrid2.spectra, or None without
        lean_syncs. eps_all holds the strains of all rays, and the rays sl are a part of them. The window width is then
        the widest over all rays, so one width serves every chunk of a pass. With eps_all None, each chunk finds its
        own width."""
        M = self.M
        if not getattr(self, "lean_syncs", False) or M.dense_spectra or M.shape_model in ("extinction", "texture") or (
                M.shape_model in HIGH_TEXTURES and not HIGH_WINDOWED):
            return None
        widths = None if eps_all is None else self._window_widths(g, eps_all)
        starts = getattr(self, "_window_starts", None) if widths is not None and self._shared_window() else None
        outs = getattr(self, "_window_outliers", None) if widths is not None else None
        hits = self._floor_hits(g)
        plan = []
        # A tensor of ray indices (fisher_subset) has no span, so each of its chunks checks its own rays for the floor.
        # When no ray at all can reach the floor, no ray of the tensor can either, and that check is left out.
        span = isinstance(sl, slice)
        start, stop, _ = sl.indices(self.P) if span else (None, None, None)
        for r in range(M.R):
            floor = None
            if hits[r] is not None and span:
                h = hits[r]; floor = bool(np.searchsorted(h, start) < np.searchsorted(h, stop))
            elif hits[r] is not None and hits[r].size == 0:
                floor = False
            w_, st_ = None if widths is None else widths[r], None if starts is None or widths is None or widths[r] is None else starts[r]
            rows = None
            if outs is not None and outs[r] is not None and outs[r].size and w_ is not None:
                if not span:                       # a tensor of ray indices: its rays find their own window
                    w_, st_ = None, None
                else:
                    rows = self._split_rows(r, start, stop, outs[r])
                    if rows is not None and rows[0].numel() == 0:   # every ray of the chunk is beyond the bulk
                        w_, st_, rows = None, None, None
            if floor and getattr(self, "floor_split", FLOOR_SPLIT):
                o = outs[r] if outs is not None and outs[r] is not None and w_ is not None else None
                split = self._floor_split_rows(r, start, stop, hits[r], o)
                if split is not None:              # some of the chunk's rays keep the windowed sum
                    plan.append(WindowPlan(w_, False, st_, *split, dense_out=True))
                    continue
            plan.append(WindowPlan(w_, floor, st_) if rows is None else WindowPlan(w_, floor, st_, *rows))
        return plan

    def _floor_split_rows(self, r, start, stop, hits, out):
        """Returns (rows_in, rows_out, order) for the chunk of rays start..stop of material r (floor_split). rows_out
        holds the rays that could reach CUBIC4_FLOOR (the sorted indices hits) and the rays beyond the window (the sorted
        indices out, or None). The function returns None when every ray of the chunk is in rows_out. The tensors are
        kept while hits and out are the same arrays."""
        memo = getattr(self, "_floor_split_memo", None)
        if memo is None:
            memo = self._floor_split_memo = {}
        kept = memo.get((r, start, stop))
        if kept is not None and kept[0] is hits and kept[1] is out:
            return kept[2]
        n = stop - start
        mask = np.zeros(n, dtype=bool)
        for idx in (hits, out):
            if idx is not None:
                mask[idx[np.searchsorted(idx, start):np.searchsorted(idx, stop)] - start] = True
        rows = None
        if not mask.all():
            rows_in, rows_out = np.flatnonzero(~mask), np.flatnonzero(mask)
            order = np.empty(n, dtype=np.int64); order[np.concatenate([rows_in, rows_out])] = np.arange(n)
            rows = tuple(torch.as_tensor(v, device=self.device) for v in (rows_in, rows_out, order))
        memo[(r, start, stop)] = (hits, out, rows)
        return rows

    def _split_rows(self, r, start, stop, out):
        """Returns (rows_in, rows_out, order) for the chunk of rays start..stop of material r (window_split), or None when
        none of its rays is among the sorted outlier indices out. The tensors are kept while the widths are kept."""
        a, b = np.searchsorted(out, start), np.searchsorted(out, stop)
        if a == b:
            return None
        memo = self._split_memo
        key = (r, start, stop)
        if key not in memo:
            n = stop - start
            mask = np.zeros(n, dtype=bool); mask[out[a:b] - start] = True
            rows_in, rows_out = np.flatnonzero(~mask), np.flatnonzero(mask)
            order = np.empty(n, dtype=np.int64); order[np.concatenate([rows_in, rows_out])] = np.arange(n)
            memo[key] = tuple(torch.as_tensor(v, device=self.device) for v in (rows_in, rows_out, order))
        return memo[key]

    def _window_widths(self, g, eps_all):
        """Returns, per material, a window width in fine bins that holds the window of any chunk of the rays with
        strains eps_all (all rays) and the current spreads. The width is the widest window over all rays, plus
        WINDOW_SLACK, rounded up to a multiple of WINDOW_BUCKET. It is kept while g, eps_all and the spreads do not
        change, and computing it waits for the GPU once. A material whose shared width would exceed
        WINDOW_PLAN_MAX_RATIO times the widest chunk's own width gets None, so that each chunk finds its own width."""
        M = self.M; sd = self.eps_sd
        key = [g, eps_all, sd] + self._model_parts(M)
        kept = getattr(self, "_width_memo", None)
        if kept is not None and kept[0] is M and kept[1].match(key):
            return kept[2]
        gd = g.detach()
        self._window_outliers = None; self._split_memo = {}
        if getattr(self, "window_split", WINDOW_SPLIT):
            return self._window_widths_split(M, key, gd, eps_all, sd)
        if self._shared_window():
            return self._window_widths_batched(M, key, gd, eps_all, sd)
        with torch.no_grad():
            wide, own = [], []
            for r in range(M.R):
                lo = hi = wd = ow = None
                for s in self.chunks():
                    l_, h_, w_ = M.window_extent(gd, r, eps_all[s], None if sd is None else sd[s])
                    lo = l_ if lo is None else torch.minimum(lo, l_)
                    hi = h_ if hi is None else torch.maximum(hi, h_)
                    wd = w_ if wd is None else torch.maximum(wd, w_)
                    w_own = M.window_width(l_, h_, w_)                  # This is the chunk's own width.
                    ow = w_own if ow is None else torch.maximum(ow, w_own)
                wide.append(M.window_width(lo, hi, wd))
                own.append(ow)
            wide, own = torch.stack([torch.stack(wide), torch.stack(own)]).tolist()   # The plan waits for the GPU here.
        return self._set_widths(M, key, wide, own)

    def _window_widths_split(self, M, key, gd, eps_all, sd):
        """This is _window_widths with window_split: per material, the bulk window (WINDOW_BULK_QUANTILE) from a sample
        of the rays, the rays whose own window reaches beyond it (kept in _window_outliers as sorted numpy indices), and
        the widths and first bins (_window_starts) from the other rays only. It waits for the GPU once per material."""
        P = self.P
        stride = max(1, -(-P // WINDOW_BULK_SAMPLE))
        q = torch.tensor([WINDOW_BULK_QUANTILE, 1 - WINDOW_BULK_QUANTILE], dtype=torch.float64, device=gd.device)
        wide, own, starts, outs = [], [], [], []
        with torch.no_grad():
            for r in range(M.R):
                ee_s, wd_s = [], []
                for s in self.chunks():                     # the sample: every stride-th ray of the pass
                    i0 = (-s.start) % stride
                    sub = slice(s.start + i0, s.stop, stride)
                    if sub.start >= sub.stop:
                        continue
                    _, _, ee, width, _ = M._ray_edges(gd, r, eps_all[sub], None if sd is None else _rows(sd, sub))
                    ee_s.append(ee.detach().double())
                    wd_s.append(torch.zeros_like(ee_s[-1]) if width is None else width.detach().double())
                ee_s, wd_s = torch.cat(ee_s), torch.cat(wd_s)
                # one edge at a time (torch.quantile takes at most 2^24 values)
                lo_b, hi_b = (torch.stack([torch.quantile(ee_s[:, j], q[i]) for j in range(ee_s.shape[1])]) for i in (0, 1))
                wd_b = torch.stack([torch.quantile(wd_s[:, j], q[1]) for j in range(wd_s.shape[1])])
                k0_b, k1_b = M._window_bins(lo_b, hi_b, wd_b, M.f0)
                del ee_s, wd_s
                lo = hi = wd = ow = None
                flags = []
                for s in self.chunks():
                    _, _, ee, width, _ = M._ray_edges(gd, r, eps_all[s], None if sd is None else _rows(sd, s))
                    eed = ee.detach().double()
                    wdt = torch.zeros_like(eed) if width is None else width.detach().double()
                    k0, k1 = M._window_bins(eed, eed, wdt, M.f0)                       # each ray's own window
                    out = ((k0 < k0_b) | (k1 > k1_b)).any(1)
                    flags.append(out)
                    keep = ~out[:, None]
                    big = torch.tensor(float('inf'), dtype=eed.dtype, device=eed.device)
                    l_ = torch.where(keep, eed, big).amin(0); h_ = torch.where(keep, eed, -big).amax(0)
                    w_ = torch.where(keep, wdt, torch.zeros_like(wdt)).amax(0)
                    # a chunk whose rays are all beyond the bulk has an empty extent: its width counts as 0
                    l_ = torch.where(torch.isfinite(l_), l_, lo_b); h_ = torch.where(torch.isfinite(h_), h_, lo_b)
                    lo = l_ if lo is None else torch.minimum(lo, l_)
                    hi = h_ if hi is None else torch.maximum(hi, h_)
                    wd = w_ if wd is None else torch.maximum(wd, w_)
                    w_own = M.window_width(l_, h_, w_)
                    ow = w_own if ow is None else torch.maximum(ow, w_own)
                wide.append(M.window_width(lo, hi, wd))
                own.append(ow)
                starts.append(M._window_bins(lo, hi, wd, M.f0)[0])
                outs.append(torch.cat(flags).nonzero().flatten().cpu().numpy())   # The plan waits for the GPU here.
            wide, own = torch.stack([torch.stack(wide), torch.stack(own)]).tolist()
        self._window_starts = starts
        self._window_outliers = outs
        self.window_outlier_share = [float(o.size) / max(P, 1) for o in outs]
        return self._set_widths(M, key, wide, own)

    def _shared_window(self):
        """Returns True when the passes over the rays use one window per material for all chunks (shared_window)."""
        return bool(getattr(self, "shared_window", SHARED_WINDOW)) and getattr(self, "lean_syncs", False)

    def _window_widths_batched(self, M, key, gd, eps_all, sd):
        """This is _window_widths for shared_window: the extents of all rays come from one evaluation, and each
        chunk's own width from reductions over the chunks. It also keeps each material's first window bin over all
        rays (_window_starts), for the plans."""
        P, c = self.P, self.chunk
        n_ch = -(-P // c)
        pad = n_ch * c - P
        with torch.no_grad():
            wide, own, starts = [], [], []
            for r in range(M.R):
                e, _, ee, width, _ = M._ray_edges(gd, r, eps_all, sd)
                eed = ee.detach().double()
                wdt = torch.zeros_like(eed) if width is None else width.detach().double()
                if pad:                                          # the last chunk's rows, repeated, fill the last chunk
                    eed = torch.cat([eed, eed[-1:].expand(pad, -1)]); wdt = torch.cat([wdt, wdt[-1:].expand(pad, -1)])
                eb, wb = eed.reshape(n_ch, c, -1), wdt.reshape(n_ch, c, -1)
                lo_c, hi_c, wd_c = eb.amin(1), eb.amax(1), wb.amax(1)            # (chunks, n_e)
                lo, hi, wd = lo_c.amin(0), hi_c.amax(0), wd_c.amax(0)
                k0, k1 = M._window_bins(lo_c, hi_c, wd_c, M.f0)
                wide.append(M.window_width(lo, hi, wd))
                own.append((k1 - k0).max())
                starts.append(M._window_bins(lo, hi, wd, M.f0)[0])
            wide, own = torch.stack([torch.stack(wide), torch.stack(own)]).tolist()   # The plan waits for the GPU here.
        self._window_starts = starts
        return self._set_widths(M, key, wide, own)

    def _set_widths(self, M, key, wide, own):
        """Returns and keeps the window widths per material from the widest window over all rays (wide) and over any
        one chunk (own), both in fine bins (see _window_widths)."""
        widths = []
        for r, (w, o) in enumerate(zip(wide, own)):
            plan, chunk_max = self._bucket(w), self._bucket(o)
            if plan > WINDOW_PLAN_MAX_RATIO * chunk_max:
                widths.append(None)
                _warn_once(self, "lean_syncs",
                           f"The passes over the rays size the spectral window of {self._material_name(r)} chunk by "
                           f"chunk, because the rays' strains differ much more across the sample than within any chunk "
                           f"(one shared window would be {plan} fine bins wide, against at most {chunk_max} for any "
                           f"chunk). The fit's "
                           f"results are the same, and each pass waits for the GPU once more for each chunk of rays. "
                           f"No action is needed.")
            else:
                widths.append(plan)
        self._width_memo = (M, _Keys(key), widths)
        return widths

    @staticmethod
    def _bucket(w):
        """_bucket returns the window width w in fine bins plus WINDOW_SLACK, rounded up to a multiple of
        WINDOW_BUCKET."""
        return WINDOW_BUCKET * math.ceil((max(int(w), 1) + WINDOW_SLACK) / WINDOW_BUCKET)

    def _floor_hits(self, g):
        """Returns, per material, the sorted indices (numpy) of the rays whose cubic4 factor could reach CUBIC4_FLOOR.
        An entry is None for a material without a texture term. The indices are kept while g, the views and the
        texture's ray weights do not change, and finding them waits for the GPU once."""
        M = self.M
        if M.shape_model not in VIEW_TEXTURES or self.ray_view is None:
            return [None] * M.R                     # There is no texture term (Hybrid2._texture_term returns None).
        tq = list(self.tex_Q) if self.tex_Q is not None else []
        y4 = M._harmonics_views() if M.view_dirs is not None else None
        key = [g, self.ray_view, y4] + tq
        kept = getattr(self, "_floor_memo", None)
        if kept is not None and kept[0] is M and kept[1].match(key):
            return kept[2]
        gd = g.detach()
        self.floor_passes += 1
        self._floor_split_memo = {}
        with torch.no_grad():
            flags = [[] for _ in range(M.R)]
            for s in self.chunks():
                views = self._views(s)
                for r in range(M.R):
                    A = M._texture_term(gd, r, views)
                    flags[r].append(None if A is None else M.floor_rays(r, A))
            hits = [None if not f or f[0] is None else torch.nonzero(torch.cat(f)).flatten().cpu().numpy() for f in flags]
        self._floor_memo = (M, _Keys(key), hits)
        return hits

    def mean(self, sl, g=None, W=None, f=None, eps=None, cache=None, eps_all=None, spectra=None):
        """Returns the model (Pc, K) of the rays sl and its parts (E, n, beta, s) at the given parameters. The current
        parameters are the default. eps_all is used with lean_syncs. It holds all rays' strains when eps is their slice
        sl (window_plan). spectra holds the rays' spectra (Pc, R, Kf) at these parameters when they are already
        computed (closed_form_strain)."""
        M = self.M; g = self.g if g is None else g
        W = self.W[sl] if W is None else W; f = self.f if f is None else f
        self.rays_evaluated = getattr(self, "rays_evaluated", 0) + W.shape[0]
        own = eps is None
        if eps is None and self.eps is not None:
            eps = self.eps[sl]
        mu, Rb, kap = self._state(g) if cache is None else cache
        if spectra is not None:
            X = torch.einsum('pr,prk->pk', W, spectra.to(M.dt))
        else:
            X = W @ mu if eps is None else torch.einsum('pr,prk->pk', W, M.spectra(
                g, eps, self._views(sl), self._spectra_tex(g), self._sd(sl),
                plan=self.window_plan(sl, g, self.eps if own else eps_all)).to(M.dt))
        E = torch.exp(-X)
        n = M.apply_band(E, Rb)
        beta = torch.exp(-W @ kap.T)
        s = 1 - f.sum(0)
        return s * n + beta @ f, E, n, beta, s

    def pass_count(self):
        """Returns the passes over the rays that mean has made since the fit was made: rays_evaluated over the number of
        rays. A pass that reuses kept model parts (lean_passes) does not count."""
        return getattr(self, "rays_evaluated", 0) / max(self.P, 1)

    # -- lean_passes: the model parts n and beta (mean) of each chunk at one state, kept for a later pass at the same
    # state. They do not depend on the contamination shares f, so the contamination step's passes can reuse them.
    def _kept_items(self, g):
        """Returns the tensors that the model parts n and beta depend on at g, besides the model's own settings."""
        tex = list(self.tex_Q) if self.tex_Q is not None else [None]
        mix = getattr(self, "eps_mix", None)
        return [g, self.W, self.eps, self.eps_sd, getattr(self, "eps_k3", None), self.ray_view] + tex \
            + ([None] if mix is None else mix.tensors()) + self._model_parts(self.M)

    def drop_kept(self):
        """Frees the model parts that lean_passes kept."""
        self._kept = None

    def _keep_start(self, g, cache=None):
        """Frees the kept model parts and starts a new record of them at g, for lean_passes. cache is the state at g
        (_state), or None to compute it when it is needed. Returns the record, or None when g carries derivatives."""
        self._kept = None
        if self._traced(g):
            return None
        M = self.M
        cap = getattr(self, "keep_gb", LEAN_KEEP_GB) * GB
        free = device_free_bytes(self.device)
        budget = min(cap, LEAN_KEEP_FREE_SHARE * free)
        self._kept = dict(model=M, chunk=self.chunk, rays=self.P, keys=_Keys(self._kept_items(g)), parts={},
                          bytes=0, cache=cache, budget=budget)
        per_ray = (M.K + M.J) * torch.empty(0, dtype=M.dt).element_size()
        need = self.P * per_ray
        if LEAN_KEEP_FREE_SHARE * free < cap and budget < need:
            n_chunks = -(-self.P // self.chunk)
            k = min(n_chunks, int(budget // (self.chunk * per_ray)))
            kind = "GPU" if self.device.type == "cuda" else "host"
            where = "a GPU" if self.device.type == "cuda" else "a computer"
            if need <= cap:
                remedy = (f"To keep them all, free {kind} memory or use {where} with at least "
                          f"{need / LEAN_KEEP_FREE_SHARE / GB:.1f} GB free.")
            else:                                    # keep_gb alone would still keep only part of them.
                remedy = (f"To keep up to {cap / GB:.1f} GB of them (the fit's keep_gb), free {kind} memory or use "
                          f"{where} with at least {cap / LEAN_KEEP_FREE_SHARE / GB:.1f} GB free. To keep them all, "
                          f"also raise the fit's keep_gb to {need / GB:.1f}.")
            _warn_once(self, "lean_passes",
                       f"Between the global step and the contamination step, the fit keeps the model values of {k} of "
                       f"{n_chunks} chunks of rays ({min(k * self.chunk, self.P) * per_ray / GB:.2f} of "
                       f"{need / GB:.2f} GB), because "
                       f"only {free / GB:.2f} GB of {kind} memory is free. The fit's results are the same, and the "
                       f"contamination step computes the other {n_chunks - k} chunks again on each of its passes. "
                       f"{remedy}")
        return self._kept

    def _keep_part(self, kept, sl, n, beta):
        """Adds the model parts n and beta of the rays sl to the record kept, if the record then stays within the
        record's budget (keep_gb, and LEAN_KEEP_FREE_SHARE of the free memory)."""
        size = n.numel() * n.element_size() + beta.numel() * beta.element_size()
        if kept["bytes"] + size <= kept.get("budget", getattr(self, "keep_gb", LEAN_KEEP_GB) * GB):
            kept["parts"][sl.start] = (n, beta)
            kept["bytes"] += size

    def _kept_now(self):
        """Returns the record of kept model parts when it was made at the current state, else None."""
        k = getattr(self, "_kept", None)
        if k is None or k["model"] is not self.M or k["chunk"] != self.chunk or k["rays"] != self.P:
            return None
        return k if k["keys"].match(self._kept_items(self.g)) else None

    def _kept_mean(self, sl, kept, f=None):
        """Returns the model (Pc, K) of the rays sl at the contamination shares f (the current ones by default) and its
        parts n and beta, as mean does at the current state. The parts come from the record kept when it holds them.
        Otherwise mean computes them, and they are added to the record within keep_gb."""
        f = self.f if f is None else f
        part = kept["parts"].get(sl.start)
        if part is None:
            if kept["cache"] is None:
                kept["cache"] = self._state(self.g)
            m, _, n, beta, _ = self.mean(sl, f=f, cache=kept["cache"])
            self._keep_part(kept, sl, n, beta)
            return m, n, beta
        n, beta = part
        s = 1 - f.sum(0)                                   # mean's own expression, so the model is the same
        return s * n + beta @ f, n, beta

    def spline_penalty(self, g):
        """The spline's smoothness and magnitude penalty; with ``kappa_prior`` (a standard deviation) a weak prior on the
        contamination's attenuation toward 0; and, when ``scale_anchor`` is set, a stiff quadratic pin of
        each material's spectrum at one fine-grid index: (index, targets (R,), weight). The pin removes the scale that
        maps and spectra otherwise trade freely (X = W mu is unchanged by mu -> s mu, W -> W / s). With ``height_prior``
        (dict: 'targets' {material: tabulated heights}, 'sd' a relative standard deviation), a prior holding each
        material's edge heights near its table times one common scale."""
        tot = 0.0
        scale = getattr(self, "spline_scale", None)
        for r, sl in enumerate(self.M.slices):
            b = g[sl["s"][0]:sl["s"][1]]
            w = self.ridge * LEGENDRE_CURVATURE * (1.0 if scale is None else float(scale[r]))
            tot = tot + w * ((self.M.B_curv @ b.double()) ** 2).sum()
        kp = getattr(self, "kappa_prior", None)
        if kp is not None:
            # a weak Gaussian prior on the contamination's attenuation by the sample, centred on 0 (contamination
            # that passes the sample): kp is its standard deviation. It keeps kappa determined when a contamination
            # component is small, where the data say little about it
            kap = g[self.M.kap_sl[0]:self.M.kap_sl[1]]
            tot = tot + 0.5 * (kap * kap).sum() / kp ** 2
        hp = getattr(self, "height_prior", None)
        if hp is not None:
            # tabulated edge heights (user 2026-11-22: the physical heights): each material's heights stay close to
            # its table's times one common scale (profiled out), with relative standard deviation hp['sd']
            for r, tgt in hp["targets"].items():
                sl = self.M.slices[r]; h = g[sl["h"][0]:sl["h"][1]]
                t = torch.as_tensor(tgt, dtype=h.dtype, device=h.device); live = t > 0
                ratio = h[live] / t[live]
                k = (ratio * t[live] ** 2).sum() / (t[live] ** 2).sum()             # the scale (least squares on h)
                tot = tot + 0.5 * (((h[live] - k * t[live]) / (hp["sd"] * k.clamp_min(1e-30) * t[live])) ** 2).sum()
        anchor = getattr(self, "scale_anchor", None)
        if anchor is not None:
            k, targets, weight = anchor                  # weight: one number, or one per material
            tot = tot + (weight * (self.M.spectra(g)[:, k] - targets) ** 2).sum()
        return tot

    def rescale_material(self, r, factor):
        """Multiply material r's spectrum by factor (its edge heights, smooth part and spline) and its contamination
        attenuations, for a density divided by factor: the predicted data are unchanged, and so are the penalties (the
        spline penalty's weight and the scale anchor's are divided by factor squared, its target multiplied)."""
        M = self.M; sl = M.slices[r]
        with torch.no_grad():
            for key in ("h", "c", "s"):
                self.g[sl[key][0]:sl[key][1]] *= factor
            for j in range(M.J):
                self.g[M.kap_sl[0] + j * M.R + r] *= factor
            if getattr(self, "spline_scale", None) is None:
                self.spline_scale = torch.ones(M.R, dtype=torch.float64)
            self.spline_scale[r] /= factor ** 2
            if getattr(self, "scale_anchor", None) is not None:
                k, targets, weight = self.scale_anchor
                w = (weight if torch.is_tensor(weight) else torch.full((M.R,), float(weight), dtype=torch.float64, device=targets.device)).clone()
                targets = targets.clone(); targets[r] *= factor; w[r] /= factor ** 2
                self.scale_anchor = (k, targets, w)

    # -- the data loss at the current state, remembered from the passes that compute it anyway (the derivative passes
    # and the accepted trials of the line searches), so a step's starting loss and a driver's log cost no pass. It is
    # tied to the state's tensors and their version counters, so any change to them makes it stale. It holds the
    # tensors by weak references, so a tensor that the fit replaces is freed.
    def _state_key(self):
        tex = tuple(self.tex_Q) if self.tex_Q is not None else (None,)     # the texture's ray weights change the loss too
        spread = (getattr(self, "eps_sd", None), getattr(self, "eps_k3", None))  # the rays' strain spread changes it too
        mix = getattr(self, "eps_mix", None)                                       # and so does its two-point model
        spread = spread + ((None,) if mix is None else tuple(mix.tensors()))
        return tuple((weakref.ref(t) if torch.is_tensor(t) else t, t._version if torch.is_tensor(t) else None)
                     for t in (self.g, self.W, self.eps, self.f) + self._data_tensors() + (self.ray_weight,) + tex + spread)

    def remember_data_loss(self, value):
        """Record value as the data loss (the deviance, no penalties) at the current state."""
        self._data_memo = (self._state_key(), float(value))

    def recall_data_loss(self):
        """The data loss at the current state if a pass recorded it since the state last changed, else None (always
        None with use_memo False, which recomputes every loss as before, for checks)."""
        memo = getattr(self, "_data_memo", None)
        if memo is None or not getattr(self, "use_memo", True):
            return None
        key, value = memo
        deref = lambda x: x() if isinstance(x, weakref.ref) else x
        same = all(deref(a[0]) is deref(b[0]) and a[1] == b[1] for a, b in zip(key, self._state_key()))
        return value if same else None

    def data_loss(self, g=None, W=None, f=None, eps=None, keep=False):
        """The deviance of all rays (no penalties) at the given parameters, the current ones by default. keep=True, with
        lean_passes and the current maps (W and eps None), keeps each chunk's model parts at g within keep_gb, for a
        contamination step that follows at g (global_step's trials)."""
        current = g is None and W is None and f is None and eps is None
        if current:
            v = self.recall_data_loss()
            if v is not None:
                return v
        g = self.g if g is None else g; f = self.f if f is None else f
        cache = self._state(g); tot = 0.0
        lean_keep = keep and getattr(self, "lean_passes", False) and W is None and eps is None
        kept = self._keep_start(g, cache) if lean_keep else None
        with torch.no_grad():
            for sl in self.chunks():
                Ws = None if W is None else W[sl]; es = None if eps is None else eps[sl]
                if kept is None:
                    m = self.mean(sl, g, Ws, f, es, cache, eps_all=eps)[0]
                else:
                    m, _, n, beta, _ = self.mean(sl, g, Ws, f, es, cache, eps_all=eps)
                    self._keep_part(kept, sl, n, beta)
                tot += self._chunk_total(self.deviance_sum(sl, m, self.T_chunk(sl)))
        tot = all_sum_float(float(tot), self.device)
        if current:
            self.remember_data_loss(tot)
        return tot

    def penalties(self, g=None, f=None):
        """The spline penalty and the contamination's L1 penalty at the given parameters, the current ones by default."""
        g = self.g if g is None else g; f = self.f if f is None else f
        pen_c = float((self.lam_c * self.c).sum()) if hasattr(self, "lam_c") else float((self.lam1 * f).sum())
        return float(self.spline_penalty(g)) + pen_c

    def loss(self, g=None, W=None, f=None, eps=None):
        return self.data_loss(g, W, f, eps) + self.penalties(g, f)

    # -- maps (and strain): per-pixel projected Newton
    def pixel_step(self):
        M = self.M; R = M.R
        if getattr(self, "group", 1) > 1:
            raise NotImplementedError("the per-pixel step fits each ray's maps on its own, which transmission averaging "
                                      "(group > 1) does not allow; use the tomographic steps")
        self.refresh_open_beam()                           # a shared open beam: the bound at the current state
        cache = self._state(self.g); mu, Rb, kap = cache
        # With lean_syncs, the window widths come from a copy of the strains taken before the step. The step writes each
        # chunk's new strains into self.eps, and the copy keeps one window width for the whole step. Each chunk is
        # evaluated before its own strains change, so the copy's width holds the window of every chunk.
        snap = self.eps.clone() if self.eps is not None and getattr(self, "lean_syncs", False) else None
        for sl in self.chunks():
            T = self.T_chunk(sl); W = self.W[sl]
            if snap is None:
                m, E, n, beta, s = self.mean(sl, cache=cache)
            else:
                m, E, n, beta, s = self.mean(sl, cache=cache, eps=self.eps[sl], eps_all=snap)
            mm = m.clamp_min(1e-12)
            cols = []
            plan = self.window_plan(sl, self.g, snap)
            mus = mu if self.eps is None else M.spectra(self.g, self.eps[sl], sd=self._sd(sl), plan=plan).to(M.dt)
            for r in range(R):
                mur = mus[r] if self.eps is None else mus[:, r]
                cols.append(-s * M.apply_band(E * mur, Rb) - torch.einsum('jk,pj,j->pk', self.f, beta, kap[:, r]))
            if self.eps is not None:
                for r in range(R):
                    tg = torch.zeros_like(self.eps[sl]); tg[:, r] = 1
                    _, dmu = torch.func.jvp(lambda e_: M.spectra(self.g, e_, sd=self._sd(sl), plan=plan), (self.eps[sl].double(),), (tg.double(),))
                    dX = W[:, r:r + 1] * dmu[:, r].to(M.dt)
                    cols.append(-s * M.apply_band(E * dX, Rb))
            Jac = torch.stack(cols, 2)
            grad = torch.einsum('pk,pkn->pn', self.residual(sl, T, mm), Jac).double()
            F = torch.einsum('pk,pka,pkb->pab', self.weight(sl, mm), Jac, Jac).double()
            V = W if self.eps is None else torch.cat([W, self.eps[sl]], 1)
            nonneg = torch.zeros(V.shape[1], dtype=torch.bool, device=V.device); nonneg[:R] = True

            def row_loss(Vn):
                Wn = Vn[:, :R]; en = None if self.eps is None else Vn[:, R:]
                return self.deviance_sum(sl, self.mean(sl, W=Wn, eps=en, cache=cache)[0], T, dim=1)
            V = _projected_newton_mixed(V, grad, F, row_loss, nonneg)
            self.W[sl] = V[:, :R]
            if self.eps is not None:
                self.eps[sl] = V[:, R:]

    def ray_system(self, sl, cache, deviance=None, spread=None, spread_fisher=None):
        """Gradient (Pc, 2R) and Fisher information (Pc, 2R, 2R) of the deviance of the rays sl with respect to
        (W, U), where U = W * eps is the projected strain (the ray's mean strain times its projected density). Used by
        a tomographic fit, where W and U are projections of volumes. Needs per-ray strain (eps not None). deviance: a
        list to which the rays' deviance at the current state is appended (it costs nothing extra here). The value is
        a Python float, or a 0-dim tensor on the device with lean_syncs (_chunk_total). spread: a list to which the
        gradient (Pc, R) of the deviance with respect to each ray's strain spread (eps_sd) is appended, or None.
        spread_fisher: a list to which the Fisher information that involves the strain spread is appended, or None.
        Each entry is a pair. Its first part (Pc, nc, R) couples the gradient's nc ray quantities with the spread. Its
        second part (Pc, R, R) is the spread's own. An entry is None when the rays have no spread. With eps_mix set,
        it gives no gradient or Fisher information through the spread, and the entries it appends are None."""
        if getattr(self, "eps_mix", None) is not None and (spread is not None or spread_fisher is not None):
            _warn_once(self, "mix_spread_gradient",
                       "FitB.ray_system: a step asked for the data loss's gradient through the rays' strain spread, "
                       "which the two-point model (eps_mix, TomoFit.edge_mix) does not give. The step goes on with "
                       "each ray's spread held, as with TomoFit.spread_gradient off. Set tf.spread_gradient = False to "
                       "make that choice explicit.")
            out = self.ray_system(sl, cache, deviance)
            for parts in (spread, spread_fisher):
                if parts is not None:
                    parts.append(None)
            return out
        M = self.M
        Jac, m, *Js = self.ray_jacobian(sl, cache, with_sd=spread is not None or spread_fisher is not None)
        Js = Js[0] if Js else None
        mm = m.clamp_min(1e-12); T = self.T_chunk(sl)
        res = self.residual(sl, T, mm)
        if spread is not None:
            spread.append(None if Js is None else torch.einsum('pk,pkn->pn', res, Js).double())
        grad = torch.einsum('pk,pkn->pn', res, Jac).double()
        weight = self.weight(sl, mm)
        F = torch.einsum('pk,pka,pkb->pab', weight, Jac, Jac).double()
        if spread_fisher is not None:
            spread_fisher.append(None if Js is None else (torch.einsum('pk,pka,pkn->pan', weight, Jac, Js).double(),
                                                          torch.einsum('pk,pkm,pkn->pmn', weight, Js, Js).double()))
        if deviance is not None:
            deviance.append(self._chunk_total(self.deviance_sum(sl, m, T)))
        return grad, F

    def global_derivatives(self, idx):
        """The spectra's and the band's derivatives for the global parameters idx at the current state: (cache, dmu,
        dRb), the inputs of global_jacobian."""
        M = self.M
        g0 = self.g.clone()
        cache = self._state(g0)
        dmu = {}
        mat_idx = [i for i in idx if i < M.res_sl[0]]
        if mat_idx:
            jac = torch.func.jacfwd(lambda gg: M.spectra(gg))(g0)                    # (R, Kf, n_global)
            for i in mat_idx:
                dmu[i] = jac[..., i].to(M.dt)
        dRb = {}
        if any(M.res_sl[0] <= i < M.res_sl[1] for i in idx):
            r0, r1 = M.res_sl

            kept = self._band_jacobian(g0) if getattr(self, "global_cache", False) else None
            if kept is not None:
                dRb = dict(kept[1])
            else:
                def band_of(res):
                    return M.band(torch.cat([g0[:r0], res, g0[r1:]]))
                jb = torch.func.jacfwd(band_of)(g0[r0:r1])                                # (K, bw, 8)
                for q in range(r1 - r0):
                    dRb[q] = M.band_matrix(jb[..., q])
        return cache, dmu, dRb

    def penalty_system(self, idx):
        """Gradient and exact Hessian of the global penalties (spline_penalty) for the parameters idx."""
        gp = self.g.clone().requires_grad_(True)
        pen = self.spline_penalty(gp)
        n = len(idx)
        if not torch.is_tensor(pen):
            z = torch.zeros(n, device=self.g.device, dtype=torch.float64)
            return z, torch.zeros(n, n, device=self.g.device, dtype=torch.float64)
        gpen, = torch.autograd.grad(pen, gp, create_graph=True)
        Hpen = torch.stack([torch.autograd.grad(gpen[i], gp, retain_graph=True)[0] for i in idx])[:, idx]
        return gpen.detach()[idx], Hpen.detach()

    def joint_system(self, idx, chunk=None):
        """For a joint step over the rays' (W, U) and the global parameters idx: per ray the gradient (P, 2R) and Fisher
        information (P, 2R, 2R) for (W, U) and their cross information with the global parameters (P, 2R, n); and the
        global gradient (n) and Fisher information (n, n), penalties included. Needs per-ray strain."""
        M = self.M; R = M.R
        cache, dmu, dRb = self.global_derivatives(idx)
        P = self.P; n = len(idx); dev = self.device
        gch = chunk or max(64, self.chunk // 4)
        G = torch.zeros(P, 2 * R, device=dev, dtype=torch.float64); Fw = torch.zeros(P, 2 * R, 2 * R, device=dev, dtype=torch.float64)
        C = torch.zeros(P, 2 * R, n, device=dev, dtype=torch.float32)
        gg = torch.zeros(n, device=dev, dtype=torch.float64); Fg = torch.zeros(n, n, device=dev, dtype=torch.float64)
        for sl in [slice(i, min(i + gch, P)) for i in range(0, P, gch)]:
            Jw, m = self.ray_jacobian(sl, cache)                                      # (Pc, K, 2R)
            Jg, _ = self.global_jacobian(sl, cache, idx, dmu, dRb)                     # (n, Pc, K)
            mm = m.clamp_min(1e-12); T = self.T_chunk(sl)
            r_ = self.residual(sl, T, mm); w_ = self.weight(sl, mm)
            G[sl] = torch.einsum('pk,pkn->pn', r_, Jw).double()
            Fw[sl] = torch.einsum('pk,pka,pkb->pab', w_, Jw, Jw).double()
            C[sl] = torch.einsum('pk,pka,npk->pan', w_, Jw, Jg)
            gg += torch.einsum('pk,npk->n', r_, Jg).double()
            Fg += torch.einsum('pk,apk,bpk->ab', w_, Jg, Jg).double()
            del Jw, Jg
        all_sum(gg); all_sum(Fg)
        gp, Hp = self.penalty_system(idx)
        return G, Fw, C, gg + gp, Fg + Hp

    def ray_jacobian(self, sl, cache, with_sd=False):
        """d m / d (W, U) of the rays sl, (Pc, K, 2R), and the mean m (Pc, K). With each ray's mean trace in eps's columns
        R..2R (elastic anisotropy, Hybrid2.set_dec): d m / d (W, U, U_tr), (Pc, K, 3R), U_tr the projected trace.
        With closed_form_strain, the strain derivatives come in closed form (_ray_jacobian_closed). with_sd=True adds
        a third value: d m / d eps_sd, (Pc, K, R), the derivative with respect to each ray's strain spread, or None
        without a spread."""
        M = self.M; R = M.R
        if getattr(self, "closed_form_strain", False):
            closed = self._ray_jacobian_closed(sl, cache, with_sd)
            if closed is not None:
                return closed
            if M.shape_model in VIEW_TEXTURES and not M.dense_spectra:     # A ray of the chunk is at CUBIC4_FLOOR.
                _warn_once(self, "closed_form_strain",
                           "Some chunks of rays take their strain derivatives by the slower general method, because "
                           "the fitted texture is strong enough that some rays' texture factor could reach its "
                           "lower limit at some wavelength. The fit's results are the same, and those chunks' "
                           "derivative passes cost as much as with closed_form_strain off. No action is needed.")
        W = self.W[sl]; eps = self.eps[sl]
        m, E, n, beta, s = self.mean(sl, cache=cache)
        _, Rb, kap = cache
        plan = self.window_plan(sl, self.g, self.eps)
        mus = M.spectra(self.g, eps, self._views(sl), self._spectra_tex(self.g), self._sd(sl), plan=plan).to(M.dt)  # (Pc, R, Kf)
        cols_w, cols_u, cols_t = [], [], []
        packed = eps.shape[1] == 2 * R                                                # each ray's mean trace in R..2R
        spec = lambda e_: M.spectra(self.g, e_, self._views(sl), self._spectra_tex(self.g), self._sd(sl), plan=plan)
        for r in range(R):
            tg = torch.zeros_like(eps); tg[:, r] = 1
            _, dmu = torch.func.jvp(spec, (eps.double(),), (tg.double(),))
            dmu = dmu[:, r].to(M.dt)                                                  # d mu_r / d eps, (Pc, Kf)
            # X = sum_r W_r mu_r(U_r / W_r, Ut_r / W_r): dX/dU_r = mu_r', dX/dUt_r = mu_r^t',
            # dX/dW_r (U, Ut fixed) = mu_r - eps_r mu_r' - tau_r mu_r^t'
            colw = mus[:, r] - eps[:, r:r + 1] * dmu
            if packed:
                tt = torch.zeros_like(eps); tt[:, R + r] = 1
                _, dmt = torch.func.jvp(spec, (eps.double(),), (tt.double(),))
                dmt = dmt[:, r].to(M.dt)
                colw = colw - eps[:, R + r:R + r + 1] * dmt
                cols_t.append(-s * M.apply_band(E * dmt, Rb))
            cols_w.append(-s * M.apply_band(E * colw, Rb) - torch.einsum('jk,pj,j->pk', self.f, beta, kap[:, r]))
            cols_u.append(-s * M.apply_band(E * dmu, Rb))
        out = (torch.stack(cols_w + cols_u + cols_t, 2), m)
        if not with_sd:
            return out
        sd = self._sd(sl)
        if sd is None:
            return out + (None,)
        k3 = sd[1] if isinstance(sd, tuple) else None
        sd0 = (sd[0] if isinstance(sd, tuple) else sd).double()
        spec_sd = lambda s_: M.spectra(self.g, eps, self._views(sl), self._spectra_tex(self.g), s_ if k3 is None else (s_, k3),
                                       plan=plan)
        cols_s = []
        for r in range(R):
            tg = torch.zeros_like(sd0); tg[:, r] = 1
            _, dms = torch.func.jvp(spec_sd, (sd0,), (tg,))
            cols_s.append(-s * M.apply_band(E * (W[:, r:r + 1] * dms[:, r]).to(M.dt), Rb))   # X = sum_r W_r mu_r
        return out + (torch.stack(cols_s, 2),)

    def _ray_jacobian_closed(self, sl, cache, with_sd=False):
        """This is ray_jacobian with the strain derivatives in closed form (Hybrid2.spectra_de). One evaluation of each
        material's spectra gives the derivatives and the mean. The function returns None when a material of the chunk
        needs the dense sum (a ray at CUBIC4_FLOOR). ray_jacobian then uses forward-mode differentiation, as by
        default. with_sd adds d m / d eps_sd, as in ray_jacobian."""
        M = self.M; R = M.R
        W = self.W[sl]; eps = self.eps[sl]
        plan = self.window_plan(sl, self.g, self.eps)
        views, sd = self._views(sl), self._sd(sl)
        parts = []
        with torch.no_grad():
            for r in range(R):
                p = M.spectra_de(self.g, eps, r, views, sd, plan=plan, with_sd=True)
                if p is None:
                    return None
                parts.append(p)
        m, E, n, beta, s = self.mean(sl, cache=cache, spectra=torch.stack([p[0] for p in parts], 1))
        _, Rb, kap = cache
        packed = eps.shape[1] == 2 * R                                                # each ray's mean trace in R..2R
        cols_w, cols_u, cols_t, cols_s = [], [], [], []
        for r, (mu_r, dmu, dmt, dms) in enumerate(parts):
            # the same columns as ray_jacobian: dX/dW_r (U, Ut fixed) = mu_r - eps_r mu_r' - tau_r mu_r^t'
            colw = mu_r - eps[:, r:r + 1] * dmu
            if packed:
                colw = colw - eps[:, R + r:R + r + 1] * dmt
                cols_t.append(-s * M.apply_band(E * dmt, Rb))
            cols_w.append(-s * M.apply_band(E * colw, Rb) - torch.einsum('jk,pj,j->pk', self.f, beta, kap[:, r]))
            cols_u.append(-s * M.apply_band(E * dmu, Rb))
            if with_sd and dms is not None:
                cols_s.append(-s * M.apply_band(E * (W[:, r:r + 1].to(dms.dtype) * dms), Rb))   # X = sum_r W_r mu_r
        out = (torch.stack(cols_w + cols_u + cols_t, 2), m)
        return out if not with_sd else out + (torch.stack(cols_s, 2) if cols_s else None,)

    def texture_curve(self, sl, r, eps=None, terms=None, fac=None, order=0):
        """Material r's derivative of the spectrum with respect to a ray's mean texture term A = sum_j Y_j cbar_j,
        (Pc, Kf) in the model's dtype: sum over edges of height x k4 x P4(sin theta) x the edge term, where the factor is
        above its floor. With a texture field or per-voxel texture, d mu_r / d cbar_j = Y_j(view) times this curve.
        terms and fac: the rays' edge terms (Hybrid2.edge_terms) and texture factors, when already computed.
        order 1 gives the curve of the degree-6 term (shape_model 'cubic46'), with k6 and P6 in place of k4 and P4."""
        M = self.M; slr = M.slices[r]
        eps = self.eps[sl] if eps is None else eps
        tq = self._views(sl)
        if terms is None:
            terms = M.edge_terms(self.g, eps, r, self._sd(sl))
        if fac is None:
            fac = M.texture_factor_rays(self.g, r, tq.views, tq.Q[r])
        e_ = 2.0 * self.g[slr["a"]] / torch.sqrt(M.mats[r]["ns"])
        st = (M.lamf[None, :] / e_[:, None]).clamp(0.0, 1.0)
        p4 = ((35 * st ** 4 - 30 * st ** 2 + 3) / 8).to(M.dt)
        h = self.g[slr["h"][0]:slr["h"][1]].to(M.dt); k4 = M.mats[r]["k4"].to(M.dt)
        if M.shape_model in HIGH_TEXTURES:             # order o: the o-th degree of TEXTURE_DEGREES
            p4 = legendre_l(st, TEXTURE_DEGREES[M.shape_model][order]).to(M.dt); k4 = M.mats[r]["k_deg"][order].to(M.dt)
        elif order == 1:
            p4 = legendre_p6(st).to(M.dt); k4 = M.mats[r]["k6"].to(M.dt)
        return ((h * k4)[None, :, None] * terms * p4[None] * (fac > CUBIC4_FLOOR).to(M.dt)).sum(1)

    def ray_loss(self, sl, W, eps, cache, eps_all=None):
        """Deviance of each ray in sl at maps W and strains eps (no penalties). eps_all has the same meaning as in
        mean."""
        return self.deviance_sum(sl, self.mean(sl, W=W, eps=eps, cache=cache, eps_all=eps_all)[0], self.T_chunk(sl), dim=1)

    # -- the strain-level edge model (TomoFit.edge_levels): each ray's attenuation is a sum over fixed strain levels
    def level_mean(self, sl, Wl, mus, cache):
        """Returns the model (Pc, K) of the rays sl and its parts (E, n, beta, s) under the strain-level edge model.
        Wl (Pc, R, L) holds each ray's projected density at each of L strain levels. mus (L, R, Kf) holds each
        material's spectrum at each level, as seen by these rays. A ray's attenuation is the sum over the materials and
        the levels of Wl times the level's spectrum. The contamination's transmission uses each ray's total projected
        density, which is the sum of Wl over the levels. cache is the state at the current parameters (_state). Use it
        for a tomographic fit that sums every voxel's shifted edge along each ray (TomoFit.edge_levels)."""
        M = self.M
        _, Rb, kap = cache
        X = torch.einsum('prl,lrk->pk', Wl.to(M.dt), mus.to(M.dt))
        E = torch.exp(-X)
        n = M.apply_band(E, Rb)
        beta = torch.exp(-Wl.sum(2).to(M.dt) @ kap.T)
        s = 1 - self.f.sum(0)
        return s * n + beta @ self.f, E, n, beta, s

    def level_system(self, sl, Wl, mus, cache, deviance=None, slopes=None):
        """Returns the gradient (Pc, R L) and the Fisher information (Pc, R L, R L) of the deviance of the rays sl with
        respect to their projected densities at the strain levels, Wl (Pc, R, L) (level_mean). The unknowns are ordered
        material by material, and the levels run fastest. deviance is a list to which the rays' deviance at Wl is
        appended, or None.

        With slopes (S, R, Kf), the unknowns are instead S channels per material that add slopes[s, r] times their
        value to the ray's attenuation, and the contamination does not depend on them. TomoFit.edge_levels passes the
        differences of neighbouring levels' spectra over the levels' spacing. A change of strain moves density between
        two neighbouring levels, so these channels give the strain's derivatives without the cancellation of two
        nearly equal level columns."""
        M = self.M
        m, E, n, beta, s = self.level_mean(sl, Wl, mus, cache)
        _, Rb, kap = cache
        Pc, R, L = Wl.shape
        if slopes is not None:
            # The model's derivative with respect to channel (r, s) is -s band(E_p slopes_sr).
            S = slopes.shape[0]
            prod = (E[:, None, None, :] * slopes.to(M.dt).permute(1, 0, 2)[None]).reshape(Pc * R * S, -1)
            Jac = (-s * M.apply_band(prod, Rb)).reshape(Pc, R * S, -1)
        else:
            # The model's derivative with respect to Wl[p, r, l] is -s band(E_p mu_lr) - sum_j f_j beta_pj kappa_jr.
            prod = (E[:, None, None, :] * mus.to(M.dt).permute(1, 0, 2)[None]).reshape(Pc * R * L, -1)
            Jac = -s * M.apply_band(prod, Rb).reshape(Pc, R, L, -1)
            Jac = (Jac - torch.einsum('jk,pj,jr->prk', self.f, beta, kap)[:, :, None, :]).reshape(Pc, R * L, -1)
        mm = m.clamp_min(1e-12); T = self.T_chunk(sl)
        grad = torch.einsum('pk,pnk->pn', self.residual(sl, T, mm), Jac).double()
        F = torch.einsum('pk,pak,pbk->pab', self.weight(sl, mm), Jac, Jac).double()
        if deviance is not None:
            deviance.append(self._chunk_total(self.deviance_terms(sl, m, T).sum(dtype=torch.float64)))
        return grad, F

    # -- contamination on a multiscale dictionary: f_j = A c_j, c >= 0, each atom switched on by its own score test
    def build_atoms(self, widths=(1, 8, 32, 128)):
        """Nonnegative atoms over the measured bins: single bins and cubic B-spline bumps of the given widths (in
        bins, spaced by half a width), each normalized to a peak of 1. Generic: any contamination shape is a sum of
        them, and the broad ones pool evidence over neighbouring bins."""
        M = self.M; K = M.K
        cols = []
        for w in widths:
            if w == 1:
                cols.append(torch.eye(K, device=M.dev, dtype=M.dt)); continue
            k = torch.arange(K, device=M.dev, dtype=torch.float64)
            centres = torch.arange(-w // 2, K + w // 2, max(1, w // 2), device=M.dev, dtype=torch.float64)
            u = (k[:, None] - centres[None, :]) / (w / 2)                             # cubic B-spline on [-2, 2]
            au = u.abs()
            bsp = torch.where(au < 1, 2 / 3 - au ** 2 + au ** 3 / 2, torch.where(au < 2, (2 - au) ** 3 / 6, torch.zeros_like(au)))
            bsp = bsp / (2 / 3)
            keep = bsp.sum(0) > 0
            cols.append(bsp[:, keep].to(M.dt))
        self.A = torch.cat(cols, 1)                                                   # (K, n_atoms)
        self.c = torch.zeros(M.J, self.A.shape[1], device=M.dev, dtype=M.dt)
        self.z_atoms = norm.isf(0.05 / (2 * self.A.shape[1] * max(M.J, 1)))
        self.freeze_threshold = False

    def contamination_atoms_step(self, iters=4):
        """One step on the contamination atoms' coefficients c (f = c A^T), with the L1 thresholds lam_c and c >= 0.
        The default step uses each atom's own curvature only. The atoms overlap (single bins and bumps of several
        widths), so that step overshoots and is halved repeatedly, and the contamination converges slowly. With
        contamination_newton, the step minimizes the full quadratic model in all atoms of all components (the bin-wise
        Fisher information, including the coupling between the components) by FISTA, then takes the same line search."""
        self.refresh_open_beam()                           # a shared open beam: the bound at the current state
        M = self.M; J = M.J
        lean = getattr(self, "lean_passes", False)
        if not J:
            if lean:
                self.drop_kept()
            return
        if not hasattr(self, "A"):
            self.build_atoms()
        # With lean_passes, the model parts come from the global step's accepted trial when it was made at this state.
        # Otherwise this pass computes them and keeps them for the trials below.
        kept = (self._kept_now() or self._keep_start(self.g)) if lean else None
        cache = None if kept is not None else self._state(self.g)
        grad = torch.zeros(M.K, J, device=M.dev, dtype=torch.float64)
        Fx = torch.zeros(M.K, J, J, device=M.dev, dtype=torch.float64)
        Fi0 = torch.zeros(M.K, J, device=M.dev, dtype=torch.float64)
        pear = 0.0; dev = 0.0
        with torch.no_grad():
            for sl in self.chunks():
                T = self.T_chunk(sl)
                if kept is not None:
                    m, n, beta = self._kept_mean(sl, kept)
                else:
                    m, E, n, beta, s = self.mean(sl, cache=cache)
                mm = m.clamp_min(1e-12)
                dev += self._chunk_total(self.deviance_terms(sl, m, T).sum(dtype=torch.float64))
                Dm = beta[:, None, :] - n[:, :, None]
                grad += torch.einsum('pk,pkj->kj', self.residual(sl, T, mm), Dm).double()
                Fx += torch.einsum('pk,pka,pkb->kab', self.weight(sl, mm), Dm, Dm).double()
                # the price of a unit share: the score's standard deviation at f = 0 against a fixed reference
                # contrast, a fully penetrating contaminant (beta = 1), so a contaminant that imitates the neutrons
                # (beta near n, a vanishing score variance) is not free
                Fi0 += (self.weight(sl, n.clamp_min(1e-12)) * (1 - n) ** 2).sum(0).double()[:, None].expand(-1, J)
                pear += self._chunk_total(self.pearson_sum(sl, T, m, mm))
        all_sum(grad); all_sum(Fx); all_sum(Fi0); pear = all_sum_float(float(pear), M.dev); dev = all_sum_float(float(dev), M.dev)
        self.remember_data_loss(dev)
        Fd = torch.diagonal(Fx, dim1=1, dim2=2)
        self.dispersion = pear / self.n_points
        A = self.A.double()
        if not (self.freeze_threshold and hasattr(self, "lam_c")):
            self.lam_c = (self.z_atoms * torch.sqrt(self.dispersion * self.inflation * ((A * A).T @ Fi0))).T.to(M.dt)   # (J, n_atoms)
        gc = (A.T @ grad).T                                                           # (J, n_atoms)
        c_old = self.c.double()
        if self.contamination_newton:
            c_new = self._contamination_newton(A, gc, Fx, c_old)
        else:
            Hc = ((A * A).T @ Fd).T.clamp_min(1e-30)
            c_new = (c_old - (gc + self.lam_c.double()) / Hc).clamp_min(0)
        # the starting loss from this step's own pass when the current f is the current c's (as every step leaves it)
        l0 = (dev + float((self.lam_c * self.c).sum())) if torch.equal(self._contamination_f(self.c), self.f) else self.loss_c(self.c)
        dev_new = None
        for _ in range(10):
            d1 = self.loss_c_data(c_new.to(M.dt))
            if d1 + float((self.lam_c * c_new.to(M.dt)).sum()) <= l0:
                self.c = c_new.to(M.dt); dev_new = d1; break
            c_new = 0.5 * (c_new + c_old)
        self.f = self._contamination_f(self.c)
        if dev_new is not None:
            self.remember_data_loss(dev_new)
        if lean:
            self.drop_kept()

    def _contamination_newton(self, A, gc, Fx, c0):
        """The minimizer over c >= 0 of the contamination loss's quadratic model at c0 plus the L1 thresholds, by FISTA:
        gradient gc (J, n_atoms), bin-wise Fisher information Fx (K, J, J)."""
        J, na = gc.shape
        H = torch.zeros(J * na, J * na, device=A.device, dtype=torch.float64)
        for a in range(J):
            for b in range(J):
                H[a * na:(a + 1) * na, b * na:(b + 1) * na] = A.T @ (Fx[:, a, b, None] * A)
        g, lam, c0 = gc.reshape(-1), self.lam_c.double().reshape(-1), c0.reshape(-1)
        v = torch.ones_like(c0)
        for _ in range(CONTAM_POWER_ITERS):
            v = H @ v; v = v / v.norm().clamp_min(1e-300)
        L = CONTAM_STEP_MARGIN * float(v @ (H @ v)) + 1e-300
        x = c0.clone(); y = x.clone(); t = 1.0
        for _ in range(CONTAM_INNER_ITERS):
            x_new = (y - (g + H @ (y - c0) + lam) / L).clamp_min(0)
            t_new = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
            y = x_new + ((t - 1) / t_new) * (x_new - x); x, t = x_new, t_new
        return x.reshape(J, na)

    def _contamination_f(self, c):
        """The contamination shares f = c A^T, scaled down where they would sum above CONTAM_MAX_SHARE."""
        f = c @ self.A.T
        tot = f.sum(0)
        return torch.where(tot[None] > CONTAM_MAX_SHARE, f * (CONTAM_MAX_SHARE / tot.clamp_min(1e-30))[None], f)

    def loss_c_data(self, c):
        """The deviance (no penalties) at the contamination coefficients c, the rest at the current state."""
        f = self._contamination_f(c)
        kept = self._kept_now() if getattr(self, "lean_passes", False) else None
        if kept is not None:                 # lean_passes: the kept model parts, with only the contamination term new
            dv = 0.0
            with torch.no_grad():
                for sl in self.chunks():
                    m = self._kept_mean(sl, kept, f)[0]
                    dv += self._chunk_total(self.deviance_terms(sl, m, self.T_chunk(sl)).sum(dtype=torch.float64))
            return all_sum_float(float(dv), self.device)
        cache = self._state(self.g); dv = 0.0
        with torch.no_grad():
            for sl in self.chunks():
                dv += self._chunk_total(self.deviance_terms(sl, self.mean(sl, f=f, cache=cache)[0], self.T_chunk(sl)).sum(dtype=torch.float64))
        return all_sum_float(float(dv), self.device)

    def loss_c(self, c):
        return self.loss_c_data(c) + float((self.lam_c * c).sum())

    # -- contamination: per bin, projected Newton with the L1 threshold
    def contamination_step(self):
        M = self.M; J = M.J
        self.refresh_open_beam()                           # a shared open beam: the bound at the current state
        if not J:
            return
        cache = self._state(self.g)
        grad = torch.zeros(M.K, J, device=M.dev, dtype=torch.float64)
        F = torch.zeros(M.K, J, J, device=M.dev, dtype=torch.float64)
        Fi0 = torch.zeros(M.K, J, device=M.dev, dtype=torch.float64)
        pear = 0.0
        with torch.no_grad():
            for sl in self.chunks():
                T = self.T_chunk(sl)
                m, E, n, beta, s = self.mean(sl, cache=cache)
                mm = m.clamp_min(1e-12)
                Dm = beta[:, None, :] - n[:, :, None]                                  # (Pc, K, J)
                grad += torch.einsum('pk,pkj->kj', self.residual(sl, T, mm), Dm).double()
                F += torch.einsum('pk,pka,pkb->kab', self.weight(sl, mm), Dm, Dm).double()
                Fi0 += torch.einsum('pk,pkj->kj', self.weight(sl, n.clamp_min(1e-12)), Dm * Dm).double()
                pear += self._chunk_total(self.pearson_sum(sl, T, m, mm))
        all_sum(grad); all_sum(F); all_sum(Fi0); pear = all_sum_float(float(pear), M.dev)
        self.dispersion = pear / self.n_points
        self.lam1 = _l1_threshold(Fi0, self.dispersion * self.inflation, self.z).T.to(M.dt)
        grad += self.lam1.T.double()

        def per_bin_loss(fT):
            tot = torch.zeros(M.K, device=M.dev, dtype=torch.float64)
            for sl in self.chunks():
                tot += self.deviance_terms(sl, self.mean(sl, f=fT.T, cache=cache)[0], self.T_chunk(sl)).sum(0, dtype=torch.float64)
            all_sum(tot)
            return tot + (self.lam1 * fT.T).sum(0).double()
        self.f = _projected_newton_rows(self.f.T.contiguous(), grad, F, per_bin_loss, cap=(0, CONTAM_MAX_SHARE)).T.contiguous()

    # -- globals: Levenberg-Marquardt Fisher scoring, derivatives by the chain rule
    def global_jacobian(self, sl, cache, idx, dmu, dRb, dtex=None, low=None):
        """dm/dg for the indices idx, (len(idx), Pc, K): materials through mu, resolution through the band, kappa
        through beta. With global_batched, the lattice parameters' spectra also serve as the model's spectra, and the
        resolution kernel's columns pass the band in one product. low is a lower precision dtype for the band products
        and the returned columns (fisher_dtype), or None for the model's dtype."""
        M = self.M
        mu, Rb, kap = cache
        W = self.W[sl]
        eps = None if self.eps is None else self.eps[sl]
        tex = self._texture(self.g); views = self._views(sl)
        plan = None if eps is None else self.window_plan(sl, self.g, self.eps)
        batched = getattr(self, "global_batched", False)
        da = {}                    # global_batched: each material's spectra and lattice derivative, computed once
        if batched and eps is not None and all(slr["a"] in idx for slr in M.slices):
            for r in range(M.R):
                da[r] = M.spectra_da(self.g, eps, r, views, self._sd(sl), plan=plan)
            if any(v is None for v in da.values()):
                da = {}
        if da:
            m, E, n, beta, s = self.mean(sl, cache=cache, spectra=torch.stack([da[r][0] for r in range(M.R)], 1))
        else:
            m, E, n, beta, s = self.mean(sl, cache=cache)
        terms = {}                                                                   # per material: x^2 step shape
        out = []
        kernel = []                # global_batched: the kernel slots' positions in out and their band derivatives
        for i in idx:
            if i < M.res_sl[0]:                                                      # a material parameter
                r = next(rr for rr, slc in enumerate(M.slices) if slc["a"] <= i < slc["s"][1])
                slr = M.slices[r]
                field = M.tex_nb > 1 and eps is not None and self._views(sl) is not None
                if field and ("E", r) not in terms:
                    # a texture field or per-voxel texture: the rays' edge terms and texture factors, computed once and
                    # shared by the heights and the texture parameters
                    tq = self._views(sl)
                    terms[("E", r)] = M.edge_terms(self.g, eps, r, self._sd(sl))
                    terms[("F", r)] = M.texture_factor_rays(self.g, r, tq.views, tq.Q[r])
                if field and slr["x"][0] <= i < slr["x"][1]:
                    # texture field: m depends on beta_jb through the factor 1 + k4 P4 sum_j Y_j cbar_j, so dm/dbeta_jb =
                    # Y_j(view) Q_b x sum_e h_e k4_e P4_e x (edge term) (the floor's clamp is ignored)
                    # (cubic46: the degree-6 coefficients j >= 9 take the degree-6 curve)
                    j, b = divmod(i - slr["x"][0], M.tex_nb)
                    o = int(j >= CUBIC4_COEFFS) if M.shape_model not in HIGH_TEXTURES else \
                        next(i_ for i_, (a_, b_) in enumerate(texture_blocks(M.shape_model)) if a_ <= j < b_)
                    if ("G", r, o) not in terms:
                        tq = self._views(sl)
                        terms[("G", r, o)] = self.texture_curve(sl, r, eps, terms[("E", r)], terms[("F", r)], order=o)
                        terms[("YQ", r)] = (M._harmonics_views()[tq.views].to(M.dt), tq.Q[r].to(M.dt))
                    Y, Q = terms[("YQ", r)]
                    dm = terms[("G", r, o)] * (Y[:, j] * Q[:, b])[:, None]
                    out.append(_BandLater(E * (W[:, r:r + 1] * dm.to(M.dt))))
                elif field and slr["h"][0] <= i < slr["h"][1]:
                    # a height under a texture field: its edge term times the rays' texture factor (cubic4 links no
                    # other shape to the heights), in place of a derivative of the whole spectrum per height
                    e_ = i - slr["h"][0]
                    dm = terms[("E", r)][:, e_] * terms[("F", r)][:, e_]
                    out.append(_BandLater(E * (W[:, r:r + 1] * dm.to(M.dt))))
                elif tex is not None and dtex is not None and eps is not None and (
                        slr["h"][0] <= i < slr["h"][1] or slr["x"][0] <= i < slr["x"][1]):
                    # cubic4: a height's derivative is its edge term times the view's factor; a texture parameter's
                    # is the sum over edges of height x edge term x the factor's derivative (dtex, computed once)
                    if r not in terms:
                        terms[r] = M.edge_terms(self.g, eps, r, self._sd(sl))
                    if slr["h"][0] <= i < slr["h"][1]:
                        e_ = i - slr["h"][0]
                        dm = terms[r][:, e_] * tex[r][views, e_]
                    else:
                        h = self.g[slr["h"][0]:slr["h"][1]].to(M.dt)
                        dm = (h[None, :, None] * terms[r] * dtex[r][i - slr["x"][0]][views]).sum(1)
                    out.append(_BandLater(E * (W[:, r:r + 1] * dm.to(M.dt))))
                elif eps is not None and M.shape_model is None and slr["h"][0] <= i < slr["h"][1]:
                    # a height under per-pixel strain, without a linked shape model: its derivative is its own edge
                    # term, so one evaluation serves all heights of the material
                    if r not in terms:
                        terms[r] = M.edge_terms(self.g, eps, r, self._sd(sl))
                    dm = terms[r][:, i - slr["h"][0]]
                    out.append(_BandLater(E * (W[:, r:r + 1] * dm.to(M.dt))))
                elif eps is not None and i == slr["a"] and \
                        (mu_da := da.get(r) or M.spectra_da(self.g, eps, r, self._views(sl), self._sd(sl), plan=plan)) is not None:
                    # the lattice parameter: its closed-form derivative (every edge moves in proportion to a)
                    dm = mu_da[1]
                    out.append(_BandLater(E * (W[:, r:r + 1] * dm.to(M.dt))))
                elif eps is not None and i < M.slices[r]["c"][0]:
                    # an edge parameter (a, h, t, x) under per-pixel strain: its derivative moves with each pixel's
                    # edges (the smooth part is not dilated, so the unstrained derivative serves for c and s)
                    tg = torch.zeros_like(self.g); tg[i] = 1
                    _, dm = torch.func.jvp(lambda gg: M.spectra(gg, eps, self._views(sl), sd=self._sd(sl), plan=plan)[:, r], (self.g,), (tg,))
                    out.append(_BandLater(E * (W[:, r:r + 1] * dm.to(M.dt))))
                else:
                    out.append(_BandLater(E * (W[:, r:r + 1] * dmu[i][r][None, :])))
            elif i < M.res_sl[1]:
                if batched or low is not None:
                    kernel.append((len(out), dRb[i - M.res_sl[0]])); out.append(None)
                else:
                    out.append(s * M.apply_band(E, dRb[i - M.res_sl[0]]))
            else:
                jr = i - M.kap_sl[0]; j, r = divmod(jr, M.R)
                out.append(-(self.f[j][None, :] * (beta[:, j:j + 1] * W[:, r:r + 1])))
        # the parameters through the band, all in one product: one sparse multiply per chunk, not one per parameter
        later = [k for k, o in enumerate(out) if isinstance(o, _BandLater)]
        if later:
            Pc = out[later[0]].x.shape[0]
            X = torch.cat([out[k].x for k in later], 0)
            B = M.apply_band(X, Rb) if low is None else M.apply_band(X.to(low), Rb.to(low))
            for n_, k in enumerate(later):
                out[k] = -s * B[n_ * Pc:(n_ + 1) * Pc]
        if kernel:                 # the kernel's columns: one product of E with every slot's band derivative
            dt = E.dtype if low is None else low
            S = torch.cat([b.to(dt) for _, b in kernel], 0)                              # (slots x K, Kf)
            B = (E.to(dt) @ S.T).reshape(E.shape[0], len(kernel), -1)
            for n_, (k, _) in enumerate(kernel):
                out[k] = s * B[:, n_]
        if low is not None:
            out = [o.to(low) for o in out]
        return torch.stack(out, 0), m

    def global_step(self, damping=1e-3, which=None, max_tries=8, system=None):
        """system: (grad, F) already computed at the current state for these indices, to reuse."""
        settle = getattr(self, "global_settle", GLOBAL_SETTLE)
        self.global_skipped = False
        if settle and system is None and self._settle_skip():
            self.refresh_open_beam()
            self._settle["skipped"] += 1
            self.global_skipped = True
            return self.loss(), damping
        out = self._global_step(damping, which, max_tries, system, settle)
        if settle:
            self._settle_record()
        return out

    def _settle_skip(self):
        """Returns True when global_settle may skip this call of global_step. That is the case after
        GLOBAL_SETTLE_PATIENCE settled steps in a row, while fewer than GLOBAL_SETTLE_EVERY - 1 calls in a row were
        skipped, and while the rays' maps have changed little since the last step (GLOBAL_SETTLE_W_CHANGE,
        GLOBAL_SETTLE_EPS_CHANGE)."""
        st = self._settle
        if st is None or st["count"] < GLOBAL_SETTLE_PATIENCE or st["skipped"] >= GLOBAL_SETTLE_EVERY - 1:
            return False
        W0, e0 = st["W"], st["eps"]
        if W0.shape != self.W.shape or (e0 is None) != (self.eps is None) or (e0 is not None and e0.shape != self.eps.shape):
            return False
        dev = self.device
        W = self.W.double(); dW = W - W0.double()
        w_change = math.sqrt(all_sum_float(float((dW * dW).sum()), dev)
                             / max(all_sum_float(float((W * W).sum()), dev), torch.finfo(torch.float64).tiny))
        if w_change > GLOBAL_SETTLE_W_CHANGE:
            return False
        if e0 is None:
            return True
        Wr = W.clamp_min(0).repeat(1, self.eps.shape[1] // W.shape[1])        # the traces' columns take W too
        de = self.eps.double() - e0.double()
        e_change = math.sqrt(all_sum_float(float((Wr * de * de).sum()), dev)
                             / max(all_sum_float(float(Wr.sum()), dev), torch.finfo(torch.float64).tiny))
        return e_change <= GLOBAL_SETTLE_EPS_CHANGE

    def _settle_record(self):
        """Records, for global_settle, a global step that ran: whether it settled (GLOBAL_SETTLED_SE) and the rays'
        maps it saw."""
        st = self._settle or dict(count=0)
        st["count"] = st["count"] + 1 if self.last_step_se < GLOBAL_SETTLED_SE else 0
        st["skipped"] = 0
        st["W"] = self.W.detach().clone()
        st["eps"] = None if self.eps is None else self.eps.detach().clone()
        self._settle = st

    def _move_se(self, dg, idx, idx_t, live, F):
        """Returns the move dg of the global parameters in standard errors, root mean square over the live parameters,
        with the data's Fisher information as global_step measures last_step_se."""
        moved = dg[idx_t[live]]
        if not len(moved):
            return 0.0
        lf = getattr(self, 'last_fisher_data', None)
        Fd = lf[1] if lf is not None and lf[0] == list(idx) else F
        return math.sqrt(max(float(moved @ (Fd[live][:, live] @ moved)), 0.0) / len(moved))

    def _global_step(self, damping, which, max_tries, system, settle):
        """This is global_step's step. settle True leaves out a step whose predicted move is below GLOBAL_SETTLED_SE
        standard errors (global_settle)."""
        self.refresh_open_beam()                           # a shared open beam: the bound at the current state
        M = self.M
        lean = getattr(self, "lean_passes", False)
        if lean:                       # The trials below keep new model parts, so older ones are freed before the passes.
            self.drop_kept()
        idx = list(range(M.n_global)) if which is None else list(which)
        idx = [i for i in idx if float(M.ub[i]) > float(M.lb[i])]                     # fixed parameters stay out
        if not idx:
            return self.loss(), damping
        if system is None:
            idx, *system = self._lagged_system(idx)
        grad, F = system
        g0 = self.g.clone()
        l0 = self.loss()
        lam_ = damping
        # parameters without information (an edge outside the measured range, the absorption of a contamination
        # component that is off) stay put: dividing their roundoff gradient by a zero curvature gave huge steps
        d = torch.diagonal(F)
        live = d > INFO_FLOOR * d.max()
        idx_t = torch.as_tensor(idx, device=self.g.device)
        # a parameter at a bound whose gradient points outward is held (projected Newton): solving for it and then
        # clipping it distorts the other parameters' steps through their coupling, so the step raises the loss and is
        # accepted only under heavy damping
        gi = g0[idx_t]
        live = live & ~(((gi <= M.lb[idx_t]) & (grad > 0)) | ((gi >= M.ub[idx_t]) & (grad < 0)))
        if not bool(live.any()):
            self.last_step_se = 0.0
            return l0, damping
        for _ in range(max_tries):
            A = F[live][:, live] + lam_ * torch.diag(d[live])
            step = torch.linalg.solve(A, grad[live])
            g_new = g0.clone(); g_new[idx_t[live]] = g0[idx_t[live]] - step
            g_new = torch.maximum(torch.minimum(g_new, M.ub), M.lb)
            if settle and self._move_se(g_new - g0, idx, idx_t, live, F) < GLOBAL_SETTLED_SE:
                self.last_step_se = 0.0                     # The predicted move is too small to try.
                return l0, damping
            d1 = self.data_loss(g=g_new, keep=lean)           # lean_passes: the parts serve the contamination step
            l1 = d1 + self.penalties(g=g_new)
            if l1 < l0:
                # the move's root mean square in standard errors, from its length in the Fisher metric (with all
                # correlations; a parameter held at a bound has not moved), for a stopping rule
                # measured with the data's Fisher information only: the penalties (the stiff scale anchor above all)
                # would count a move along a gauge the data cannot see as many standard errors
                moved = (g_new - g0)[idx_t[live]]
                Fd = F
                lf = getattr(self, 'last_fisher_data', None)
                if lf is not None and lf[0] == list(idx):
                    Fd = lf[1]
                self.last_step_se = math.sqrt(max(float(moved @ (Fd[live][:, live] @ moved)), 0.0) / len(moved)) if len(moved) else 0.0
                kern = (idx_t[live] >= M.res_sl[0]) & (idx_t[live] < M.res_sl[1])
                if bool(kern.any()):                         # the kernel's own move, with each parameter's Fisher scale
                    dF = torch.diagonal(Fd[live][:, live])[kern]
                    self.last_kernel_step_se = math.sqrt(max(float((moved[kern] ** 2 * dF).mean()), 0.0))
                self.g = g_new
                self.remember_data_loss(d1)
                return l1, max(lam_ / 3, 1e-9)
            lam_ *= 10
        self.last_step_se = 0.0
        if lean:                                         # No trial was taken, so its kept parts are stale.
            self.drop_kept()
        return l0, lam_

    def _lagged_system(self, idx):
        """The global step's parameters, gradient and Fisher information. Both are recomputed every fisher_every calls
        (and whenever the parameters change); in between, the gradient alone with the last Fisher information. A free
        resolution kernel moves only on the recomputing calls (the gradient in between holds its band fixed), and every
        call recomputes while the kernel's last move exceeds KERNEL_LAG_SE standard errors."""
        M = self.M
        res = [k for k, i in enumerate(idx) if M.res_sl[0] <= i < M.res_sl[1]]
        lag = self._fisher
        due = self.fisher_every <= 1 or lag is None or lag[0] != idx or lag[2] % self.fisher_every == 0
        if res and not self.last_kernel_step_se < KERNEL_LAG_SE:
            due = True
        # The Fisher information comes from a ray subset, and the gradient from all rays.
        if self.fisher_rays and self._fisher_sampled(len(idx)):
            return self._sampled_system(idx, lag, due)
        if getattr(self, "global_subset_grad", False):
            _warn_once(self, "global_subset_grad",
                       "The global step takes its gradient from all rays, although global_subset_grad is on, because "
                       "the Fisher information does not come from a ray subset (fisher_rays is 0, the subset would hold "
                       f"at least {FISHER_RAYS_MAX_SHARE:.0%} of the rays, or the subset misjudged a parameter). The "
                       "fit's results are the same, and each global step reads every ray for its gradient. To use a "
                       "subset, set fisher_rays to fewer rays than that share.")
        if due:
            grad, F = self.global_system(idx)
            self._fisher = (list(idx), F, 1)
            return idx, grad, F
        self._fisher = (lag[0], lag[1], lag[2] + 1)
        if not res:
            return idx, self.global_grad(idx), lag[1]
        keep = [k for k in range(len(idx)) if k not in set(res)]
        sub = [idx[k] for k in keep]
        kt = torch.as_tensor(keep, device=lag[1].device)
        return sub, self.global_grad(sub), lag[1][kt][:, kt]

    def global_grad(self, idx, rays=None):
        """The gradient of the loss (with the spline penalty) for the global parameters idx, by automatic
        differentiation: about two loss evaluations, against one Jacobian per parameter for global_system. When idx
        holds resolution kernel slots, each pass also sums the loss's derivative with respect to the band matrix, and
        band_grad turns that sum into the kernel's part of the gradient. rays is None for all rays, or a ray subset as
        fisher_subset returns it, whose rays each count for the rays they stand for."""
        M = self.M
        kernel = any(M.res_sl[0] <= i < M.res_sl[1] for i in idx)
        gp = self.g.clone().requires_grad_(True)
        with torch.no_grad():
            band = self._band_kept(self.g) if getattr(self, "lean_syncs", False) else M.band_matrix(M.band(self.g))
        if kernel:                         # The band matrix becomes a leaf, so that each pass gives its derivative.
            band = band.detach().requires_grad_(True)
            d_band = torch.zeros(band.shape, device=band.device, dtype=torch.float64)
        grad = torch.zeros_like(self.g); dev = 0.0
        for sl, count in ([(c, None) for c in self.chunks()] if rays is None else rays):
            cache = (M.spectra(gp).to(M.dt), band, M.kappa(gp).to(M.dt))
            m = self.mean(sl, g=gp, cache=cache)[0]
            dv = self.deviance_terms(sl, m, self.T_chunk(sl))
            dv = (dv if count is None else dv * count[:, None].double()).sum(dtype=torch.float64)
            if kernel:
                dg, db = torch.autograd.grad(dv, (gp, band))
                grad += dg; d_band += db.double()
            else:
                grad += torch.autograd.grad(dv, gp)[0]
            dev += self._chunk_total(dv)
        all_sum(grad)
        if kernel:
            all_sum(d_band)
            grad[M.res_sl[0]:M.res_sl[1]] += self.band_grad(d_band)
        if rays is None:
            self.remember_data_loss(all_sum_float(float(dev), self.device))
        pen = self.spline_penalty(gp)
        if torch.is_tensor(pen):
            grad += torch.autograd.grad(pen, gp)[0]
        return grad[idx].detach()

    def global_system(self, idx):
        """Gradient and Fisher information (with the spline penalty's exact Hessian) of the loss for the global
        parameters idx, at the current state. Used by global_step, and summed over datasets by a joint fit."""
        M = self.M
        g0 = self.g.clone()
        cache = self._state(g0)
        # parameter derivatives of the spectra (cheap: R x Kf outputs) and of the band (4 x K x bw)
        dmu = {}
        mat_idx = [i for i in idx if i < M.res_sl[0]]
        if mat_idx:
            jac = torch.func.jacfwd(lambda gg: M.spectra(gg))(g0)                    # (R, Kf, n_global)
            for i in mat_idx:
                dmu[i] = jac[..., i].to(M.dt)
        dRb = {}
        if any(M.res_sl[0] <= i < M.res_sl[1] for i in idx):
            # the band depends on the kernel slots only: differentiate those (memory ~ K x bw x 8, not x n_global)
            r0, r1 = M.res_sl

            kept = self._band_jacobian(g0) if getattr(self, "global_cache", False) else None
            if kept is not None:
                dRb = dict(kept[1])
            else:
                def band_of(res):
                    return M.band(torch.cat([g0[:r0], res, g0[r1:]]))
                jb = torch.func.jacfwd(band_of)(g0[r0:r1])                                # (K, bw, 8)
                for q in range(r1 - r0):
                    dRb[q] = M.band_matrix(jb[..., q])
        grad = torch.zeros(len(idx), device=M.dev, dtype=torch.float64)
        F = torch.zeros(len(idx), len(idx), device=M.dev, dtype=torch.float64)
        dtex = None
        if M.shape_model in VIEW_TEXTURES and self.ray_view is not None and M.tex_nb == 1:
            dtex = []
            for r in range(M.R):
                x0, x1 = M.slices[r]["x"]

                def fac(xx, r=r, x0=x0, x1=x1):
                    return M.texture_factor(torch.cat([g0[:x0], xx, g0[x1:]]), r)
                J = torch.func.jacfwd(fac)(g0[x0:x1])                                   # (views, edges, Kf, x params)
                dtex.append([J[..., k].to(M.dt) for k in range(x1 - x0)])
        P = self.P; gch = self.global_chunk(len(idx)); dev = 0.0
        for sl in [slice(i, min(i + gch, P)) for i in range(0, P, gch)]:
            Jg, m = self.global_jacobian(sl, cache, idx, dmu, dRb, dtex)
            mm = m.clamp_min(MODEL_FLOOR); T = self.T_chunk(sl)
            if getattr(self, "global_batched", False):
                grad += self._fisher_sums(Jg, self.residual(sl, T, mm), self.weight(sl, mm), F)
            else:
                grad += torch.einsum('pk,npk->n', self.residual(sl, T, mm), Jg).double()
                F += torch.einsum('pk,apk,bpk->ab', self.weight(sl, mm), Jg, Jg).double()
            dev += self._chunk_total(self.deviance_terms(sl, m, T).sum(dtype=torch.float64))
            del Jg
        all_sum(grad); all_sum(F)
        self.remember_data_loss(all_sum_float(float(dev), self.device))
        gp = g0.clone().requires_grad_(True)
        pen = self.spline_penalty(gp)
        if torch.is_tensor(pen):
            gpen, = torch.autograd.grad(pen, gp, create_graph=True)
            Hpen = torch.stack([torch.autograd.grad(gpen[i], gp, retain_graph=True)[0] for i in idx])[:, idx]
            self.last_fisher_data = (list(idx), F.clone())          # without the penalties, for the step measure
            grad += gpen.detach()[idx]; F += Hpen.detach()
        return grad, F

    def global_chunk(self, n_params=None):
        """Returns the number of rays per chunk of the global step's Fisher passes (global_system, subset_fisher):
        global_chunk_rays when it is set, else chunk / GLOBAL_CHUNK_SHARE and at least GLOBAL_CHUNK_MIN. With
        n_params, the number of parameters whose Jacobian columns the chunk holds, the chunk is cut so that those
        columns stay within GLOBAL_JAC_GB. The sums are the same, taken in more chunks."""
        rays = getattr(self, "global_chunk_rays", None)
        G = getattr(self, "group", 1)
        rays = int(rays) if rays is not None else max(GLOBAL_CHUNK_MIN, self.chunk // GLOBAL_CHUNK_SHARE)
        if n_params:
            M = self.M
            per_ray = n_params * (M.Kf + M.K) * torch.empty((), dtype=M.dt).element_size()
            rays = min(rays, int(GLOBAL_JAC_GB * 2 ** 30 // per_ray))
        return max(G, rays // G * G)               # whole detector pixels

    def band_grad(self, d_band):
        """Returns the loss's derivative with respect to the resolution kernel's slots (float64), given its derivative
        d_band (K, Kf) with respect to the dense band matrix at the current state. Each band value adds into the matrix
        at its fine-grid index (Hybrid2.band_matrix), so its derivative is d_band at that index. The band's derivatives
        with respect to the slots are forward-mode, as in global_system."""
        M = self.M; r0, r1 = M.res_sl
        g0 = self.g.detach().clone()
        if getattr(self, "global_cache", False):
            return torch.einsum('kj,kjq->q', d_band.gather(1, M.band_idx), self._band_jacobian(g0)[0])

        def band_of(res):
            return M.band(torch.cat([g0[:r0], res, g0[r1:]]))
        jb = torch.func.jacfwd(band_of)(g0[r0:r1])                                    # (K, bw, slots)
        return torch.einsum('kj,kjq->q', d_band.gather(1, M.band_idx), jb)

    def _band_jacobian(self, g0):
        """Returns (jb, dRb) for global_cache: the band's derivatives jb (K, bw, slots) with respect to the resolution
        kernel's slots at g0, and each slot's derivative as a dense band matrix, dRb {slot: (K, Kf)}. They are kept while
        the slots' values and the model's dtype stay the same."""
        M = self.M; r0, r1 = M.res_sl
        key = (M, M.dt, tuple(g0[r0:r1].detach().tolist()))
        kept = getattr(self, "_band_jac", None)
        if kept is not None and kept[0] == key:
            return kept[1]

        def band_of(res):
            return M.band(torch.cat([g0[:r0], res, g0[r1:]]))
        with torch.no_grad():
            jb = torch.func.jacfwd(band_of)(g0[r0:r1].detach())
        value = (jb, {q: M.band_matrix(jb[..., q]) for q in range(r1 - r0)})
        self._band_jac = (key, value)
        return value

    def _sampled_system(self, idx, lag, due):
        """This is _lagged_system with fisher_rays on. Every call takes the gradient from all rays, the resolution
        kernel's slots included (global_grad). A call that is due takes the Fisher information from the ray subset
        (subset_fisher). The other calls reuse the last Fisher information, and the kernel moves with the other
        parameters. A due call also computes the full Fisher information, and takes the step with it, when the subset
        informs or freezes a parameter in a way that no earlier check confirmed. That call switches to all rays for
        good when the subset misjudges a parameter (_subset_misjudged)."""
        sub = getattr(self, "global_subset_grad", False)
        if not due:
            grad = self._subset_grad(idx, lag[1]) if sub else None
            self.subset_grad_used = grad is not None
            if grad is None:
                grad = self.global_grad(idx)
            self._fisher = (lag[0], lag[1], lag[2] + 1)
            return idx, grad, lag[1]
        if sub:
            grad_s, F = self.subset_fisher(idx, with_grad=True)
        else:
            F = self.subset_fisher(idx)
        key = self._fisher_sel[0]
        d = torch.diagonal(F)
        informed = (d > INFO_FLOOR * d.max()).tolist()
        status = set(zip(idx, informed))
        checked = self.__dict__.setdefault("_fisher_checked", {}).setdefault(key, set())
        if status <= checked:
            grad = None
            if sub:
                grad = (self._subset_grad(idx, F) if grad_s is None
                        else grad_s if self._subset_grad_ok(idx, grad_s, F) else None)
            self.subset_grad_used = grad is not None
            if grad is None:
                grad = self.global_grad(idx)
            self._fisher = (list(idx), F, 1)
            return idx, grad, F
        grad, Ff = self.global_system(idx)           # It runs last, so last_fisher_data holds the full data's part.
        bad = self._subset_misjudged(F, Ff, idx)
        if bad:
            self._fisher_fallback = key
            info = self.fisher_subset_info
            owners, materials_only = self._parameter_owners(bad)
            few = ", which few rays may cross" if materials_only else ""
            _warn_once(self, "fisher_rays",
                       f"The global step takes its Fisher information from all {info['kept']:,} rays instead of a "
                       f"sample of {info['rays']:,}, because the sample misjudges how much the data tell about "
                       f"{owners}{few}. The fit's results are the same, and each global step that recomputes the "
                       f"Fisher information reads {info['kept']:,} rays instead of {info['rays']:,}. No action is "
                       f"needed.")
        else:
            checked |= status
        self._fisher = (list(idx), Ff, 1)
        return idx, grad, Ff

    def _fisher_sampled(self, n_params):
        """Returns True when the global step takes its Fisher information from the fisher_rays subset: the subset holds
        less than FISHER_RAYS_MAX_SHARE of the kept rays, and it has not failed _sampled_system's check."""
        self.fisher_subset(n_params)
        if getattr(self, "_fisher_fallback", None) == self._fisher_sel[0]:
            return False
        info = self.fisher_subset_info
        return info["rays"] < FISHER_RAYS_MAX_SHARE * info["kept"]

    @staticmethod
    def _subset_misjudged(sub, full, idx):
        """Returns the parameters of idx that carry information in full and whose diagonal entry in sub differs from
        full's by more than FISHER_CHECK_TOL, a zero included."""
        df, ds = torch.diagonal(full), torch.diagonal(sub)
        live = df > INFO_FLOOR * df.max()
        err = (ds / df.clamp_min(torch.finfo(df.dtype).tiny) - 1).abs()
        return [idx[k] for k in torch.nonzero(live & (err > FISHER_CHECK_TOL)).flatten().tolist()]

    def _material_name(self, r):
        """Returns material r (counted from 0) in words that the user knows: its position counted from 1 among the
        fit's materials, and its lattice type."""
        return f"material {r + 1} of {self.M.R} ({self.M.mats[r]['lattice']})"

    def _parameter_owners(self, params):
        """Returns (text, materials_only). text says in plain words what the global parameters params describe: their
        materials, the resolution kernel or other global parameters. materials_only is True when every one of them
        belongs to a material."""
        M = self.M
        names, materials_only = set(), True
        for i in params:
            mat = [r for r, sl in enumerate(M.slices) if sl["a"] <= i < sl["s"][1]]
            if mat:
                names.add(self._material_name(mat[0]))
            elif M.kap_sl[0] <= i < M.kap_sl[1]:
                names.add(self._material_name((i - M.kap_sl[0]) % M.R))
            elif M.res_sl[0] <= i < M.res_sl[1]:
                names.add("the resolution kernel"); materials_only = False
            else:
                names.add("other global parameters"); materials_only = False
        names = sorted(names)
        text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        return text, materials_only

    def fisher_subset(self, n_params):
        """Returns the rays for the Fisher information with fisher_rays on, as a list of chunks (rays, count). rays is a
        slice or a tensor of ray indices. count (rays,) holds the number of rays that each sampled ray stands for, or is
        None for 1. The rays that enter the likelihood are split in their stored order into equal strata, and each
        stratum gives one ray at a seeded random place. A tomographic fit stores its rays view by view and row by row,
        so every view and every detector row gets its share. When fisher_rays is at least the number of rays, the
        chunks are global_system's. n_params is the number of free global parameters, which sets the size for
        FISHER_RAYS_AUTO. The selection is kept while fisher_rays, the rays and ray_mask do not change."""
        asked = FISHER_RAYS_PER_PARAMETER * n_params if self.fisher_rays == FISHER_RAYS_AUTO else int(self.fisher_rays)
        if asked < 1:
            raise ValueError(f"fisher_rays must be a positive number of rays or {FISHER_RAYS_AUTO!r}, not {self.fisher_rays!r}")
        G = getattr(self, "group", 1)
        gch = self.global_chunk(n_params)
        key = (asked, self.P, gch)
        kept = self._fisher_sel
        if kept is not None and kept[0] == key and kept[1].match([self.ray_weight]):
            return kept[2]
        if G > 1:                                    # whole detector pixels are drawn, then given all their rays
            chunks = self._fisher_pixels(asked, gch)
            self._fisher_sel = (key, _Keys([self.ray_weight]), chunks)
            return chunks
        dev = self.device
        rays = None if self.ray_weight is None else torch.nonzero(self.ray_weight > 0).flatten()
        n_kept = self.P if rays is None else int(rays.numel())
        total = int(all_sum_float(n_kept, dev))                                # over the processes that share the rays
        index = getattr(self, "ray_index", None)
        if index is not None and asked < total:
            # The strata are drawn over the global indices of all processes' kept rays, so the subset is the same for
            # any split. Each process keeps the sampled rays that it holds.
            mine = np.asarray(index, dtype=np.int64)
            mine = mine if rays is None else mine[rays.cpu().numpy()]
            every = np.sort(np.concatenate(all_gather_objects(mine)))
            gen = torch.Generator().manual_seed(FISHER_RAYS_SEED)
            edge = torch.arange(asked + 1, dtype=torch.int64) * total // asked
            size = edge[1:] - edge[:-1]
            pos = edge[:-1] + (torch.rand(asked, generator=gen, dtype=torch.float64) * size).long()
            pos = torch.minimum(pos, edge[1:] - 1).numpy()
            picked = every[pos]
            hit = np.nonzero(np.isin(mine, picked))[0]
            n = int(hit.size)
            local = torch.as_tensor(hit, device=dev)
            pick = local if rays is None else rays[local]
            count = size[np.searchsorted(picked, mine[hit])].to(dev, self.M.dt)
            chunks = [(pick[i:i + gch], count[i:i + gch]) for i in range(0, n, gch)]
            self.fisher_subset_info = dict(rays=int(all_sum_float(n, dev)), asked=asked, kept=total)
            self._fisher_sel = (key, _Keys([self.ray_weight]), chunks)
            return chunks
        if asked >= total or not n_kept:
            n = n_kept
        else:                                     # This process's share of the subset, at least one ray.
            n = min(n_kept, max(1, round(asked * n_kept / total)))
        if n >= n_kept:
            if rays is None:
                chunks = [(slice(i, min(i + gch, self.P)), None) for i in range(0, self.P, gch)]
            else:
                chunks = [(rays[i:i + gch], None) for i in range(0, n_kept, gch)]
        else:
            gen = torch.Generator().manual_seed(FISHER_RAYS_SEED + rank())
            edge = torch.arange(n + 1, dtype=torch.int64) * n_kept // n         # the strata's boundaries
            size = edge[1:] - edge[:-1]
            pos = edge[:-1] + (torch.rand(n, generator=gen, dtype=torch.float64) * size).long()
            pos = torch.minimum(pos, edge[1:] - 1).to(dev)
            pick = pos if rays is None else rays[pos]
            count = size.to(dev, self.M.dt)
            chunks = [(pick[i:i + gch], count[i:i + gch]) for i in range(0, n, gch)]
        self.fisher_subset_info = dict(rays=int(all_sum_float(n, dev)), asked=asked, kept=total)
        self._fisher_sel = (key, _Keys([self.ray_weight]), chunks)
        return chunks

    def _fisher_pixels(self, asked, gch):
        """fisher_subset with group > 1: the strata and the draws are made over the detector pixels in the likelihood,
        as fisher_subset makes them over rays, and each drawn pixel brings all its rays, which count for its pixel's
        stratum. With the rays split over processes the draws use the pixels' global indices (ray_index), so the subset
        does not depend on the split."""
        G, dev = self.group, self.device
        Pn, gpx = self.P // G, max(1, gch // G)
        w = self.ray_weight
        pix = None if w is None else torch.nonzero(w[::G] > 0).flatten()
        n_kept = Pn if pix is None else int(pix.numel())
        total = int(all_sum_float(n_kept, dev))
        ar = torch.arange(G, device=dev)
        expand = lambda p: (p[:, None] * G + ar).reshape(-1)
        index = getattr(self, "ray_index", None)
        if index is not None and asked < total:
            mine = np.asarray(index, dtype=np.int64)
            mine = mine if pix is None else mine[pix.cpu().numpy()]
            every = np.sort(np.concatenate(all_gather_objects(mine)))
            gen = torch.Generator().manual_seed(FISHER_RAYS_SEED)
            edge = torch.arange(asked + 1, dtype=torch.int64) * total // asked
            size = edge[1:] - edge[:-1]
            pos = edge[:-1] + (torch.rand(asked, generator=gen, dtype=torch.float64) * size).long()
            pos = torch.minimum(pos, edge[1:] - 1).numpy()
            picked = every[pos]
            hit = np.nonzero(np.isin(mine, picked))[0]
            n = int(hit.size)
            local = torch.as_tensor(hit, device=dev)
            pick = local if pix is None else pix[local]
            count = size[np.searchsorted(picked, mine[hit])].to(dev, self.M.dt)
            chunks = [(expand(pick[i:i + gpx]), count[i:i + gpx].repeat_interleave(G)) for i in range(0, n, gpx)]
        else:
            if asked >= total or not n_kept:
                n = n_kept
            else:                                     # This process's share of the subset, at least one pixel.
                n = min(n_kept, max(1, round(asked * n_kept / total)))
            if n >= n_kept:
                if pix is None:
                    chunks = [(slice(i * G, min(i + gpx, Pn) * G), None) for i in range(0, Pn, gpx)]
                else:
                    chunks = [(expand(pix[i:i + gpx]), None) for i in range(0, n_kept, gpx)]
            else:
                gen = torch.Generator().manual_seed(FISHER_RAYS_SEED + rank())
                edge = torch.arange(n + 1, dtype=torch.int64) * n_kept // n         # the strata's boundaries
                size = edge[1:] - edge[:-1]
                pos = edge[:-1] + (torch.rand(n, generator=gen, dtype=torch.float64) * size).long()
                pos = torch.minimum(pos, edge[1:] - 1).to(dev)
                pick = pos if pix is None else pix[pos]
                count = size.to(dev, self.M.dt)
                chunks = [(expand(pick[i:i + gpx]), count[i:i + gpx].repeat_interleave(G)) for i in range(0, n, gpx)]
        n_all = int(all_sum_float(n, dev))
        self.fisher_subset_info = dict(rays=n_all * G, asked=asked, kept=total * G, pixels=n_all)
        return chunks

    def _fisher_sums(self, Jg, res, w, F, count=None, rows=False):
        """Adds one chunk's Fisher information to F (n, n) and returns its gradient (n,), both float64, as matrix
        products (global_batched). Jg (n, Pc, K) is the chunk's Jacobian, res and w (Pc, K) the likelihood's residual and
        weight, and count (Pc,) the rays each ray stands for, or None. A Jacobian in a lower precision (fisher_dtype)
        enters with its columns scaled to unit length, so that the products cannot overflow. rows=True also returns each
        ray's share of the gradient (Pc, n), in float64."""
        n = Jg.shape[0]
        if count is not None:
            w = w * count[:, None]; res = res * count[:, None]
        Jf = Jg.reshape(n, -1)
        if Jf.dtype in (torch.float16, torch.bfloat16):
            Jw = Jf.float() * w.reshape(1, -1).sqrt()
            scale = Jw.norm(dim=1).clamp_min(torch.finfo(torch.float32).tiny)
            Js = (Jw / scale[:, None]).to(Jf.dtype)
            F += (Js @ Js.T).double() * (scale[:, None] * scale[None, :]).double()
            Jr = Jf.float()
        else:
            F += (Jf @ (Jf * w.reshape(1, -1)).T).double()
            Jr = Jf
        if rows:
            per = torch.bmm(Jr.reshape(n, *res.shape).transpose(0, 1), res.to(Jr.dtype)[:, :, None])[:, :, 0].double()
            return per.sum(0), per
        return (Jr @ res.reshape(-1).to(Jr.dtype)).double()

    def subset_fisher(self, idx, with_grad=False):
        """Returns the Fisher information of the loss for the global parameters idx from the ray subset of fisher_rays
        (fisher_subset), plus the penalties' exact Hessian. Each sampled ray counts for the rays it stands for. Like
        global_system, it keeps the data's part in last_fisher_data for the step measure. Use global_system for the full
        Fisher information, for example for standard errors. with_grad=True (global_subset_grad) returns (grad, F), with
        grad the subset's estimate of the gradient, penalties included, and keeps its sampling covariance for
        _subset_grad_ok. That grad is None with fisher_dtype set: the gradient then keeps the model's dtype
        (_subset_grad)."""
        M = self.M
        cache, dmu, dRb = self.global_derivatives(idx)
        g0 = self.g.clone()
        dtex = None
        if M.shape_model in VIEW_TEXTURES and self.ray_view is not None and M.tex_nb == 1:
            dtex = []
            for r in range(M.R):
                x0, x1 = M.slices[r]["x"]

                def fac(xx, r=r, x0=x0, x1=x1):
                    return M.texture_factor(torch.cat([g0[:x0], xx, g0[x1:]]), r)
                J = torch.func.jacfwd(fac)(g0[x0:x1])                                   # (views, edges, Kf, x params)
                dtex.append([J[..., k].to(M.dt) for k in range(x1 - x0)])
        F = torch.zeros(len(idx), len(idx), device=M.dev, dtype=torch.float64)
        low = self._fisher_low()
        fast = getattr(self, "global_batched", False) or low is not None
        rows = with_grad
        grad = torch.zeros(len(idx), device=M.dev, dtype=torch.float64) if rows else None
        cov = torch.zeros_like(F) if rows else None
        prev = None                      # the last ray's share of the gradient, for the sampling covariance
        for sl, count in self.fisher_subset(len(idx)):
            Jg, m = self.global_jacobian(sl, cache, idx, dmu, dRb, dtex, low=low)
            mm = m.clamp_min(MODEL_FLOOR)
            w = self.weight(sl, mm)
            if rows:
                g_, per = self._fisher_sums(Jg, self.residual(sl, self.T_chunk(sl), mm), w, F, count, rows=True)
                grad += g_
                # Neighbouring strata estimate each stratum's spread: half the squared difference of their shares.
                chain = per if prev is None else torch.cat([prev, per], 0)
                diff = chain[1:] - chain[:-1]
                cov += 0.5 * diff.T @ diff
                prev = per[-1:]
            elif fast:
                self._fisher_sums(Jg, torch.zeros_like(w), w, F, count)
            else:
                F += torch.einsum('pk,apk,bpk->ab', w if count is None else w * count[:, None], Jg, Jg).double()
            del Jg
        all_sum(F)
        if rows:
            all_sum(grad); all_sum(cov)
        gp = g0.clone().requires_grad_(True)
        pen = self.spline_penalty(gp)
        if torch.is_tensor(pen):
            gpen, = torch.autograd.grad(pen, gp, create_graph=True)
            Hpen = torch.stack([torch.autograd.grad(gpen[i], gp, retain_graph=True)[0] for i in idx])[:, idx]
            self.last_fisher_data = (list(idx), F.clone())          # without the penalties, for the step measure
            F += Hpen.detach()
            if rows:
                grad += gpen.detach()[idx]
        if not with_grad:
            return F
        self._subset_noise = (list(idx), cov)
        return (None if low is not None else grad), F

    def _fisher_low(self):
        """Returns fisher_dtype, checked: None, torch.bfloat16 or torch.float16."""
        low = getattr(self, "fisher_dtype", None)
        if low not in (None, torch.float16, torch.bfloat16):
            raise ValueError(f"fisher_dtype must be None, torch.bfloat16 or torch.float16, not {low!r}")
        return low

    def _subset_grad_ok(self, idx, grad, F):
        """Returns True when the subset's gradient grad may stand for the gradient of all rays (global_subset_grad):
        its expected sampling error in the step, from the covariance that subset_fisher kept, is below
        GLOBAL_SUBSET_GRAD_TOL times the step, both in standard errors of the Fisher information F."""
        noise = getattr(self, "_subset_noise", None)
        if grad is None or noise is None or noise[0] != list(idx):
            return False
        d = torch.diagonal(F)
        live = d > INFO_FLOOR * d.max()
        if not bool(live.any()):
            return False
        Fl, gl, Cl = F[live][:, live], grad[live], noise[1][live][:, live]
        try:
            step2 = float(gl @ torch.linalg.solve(Fl, gl))
            err2 = float(torch.trace(torch.linalg.solve(Fl, Cl)))
        except RuntimeError:                      # a singular Fisher information: the gradient of all rays
            return False
        return 0.0 <= err2 < GLOBAL_SUBSET_GRAD_TOL ** 2 * step2

    def _subset_noise_se(self, idx, F):
        """Returns the subset gradient's expected sampling error in the step, in standard errors (root mean square over
        the live parameters of F), from the covariance that subset_fisher kept, or None without one."""
        noise = getattr(self, "_subset_noise", None)
        if noise is None or noise[0] != list(idx):
            return None
        d = torch.diagonal(F)
        live = d > INFO_FLOOR * d.max()
        if not bool(live.any()):
            return None
        try:
            err2 = float(torch.trace(torch.linalg.solve(F[live][:, live], noise[1][live][:, live])))
        except RuntimeError:
            return None
        return math.sqrt(max(err2, 0.0) / int(live.sum()))

    def _subset_grad(self, idx, F):
        """Returns the gradient for the global parameters idx from the fisher_rays subset by automatic differentiation
        (global_grad on the subset), when _subset_grad_ok accepts it with the Fisher information F, else None. It is not
        computed when the last step was too small for the subset's sampling error (GLOBAL_SUBSET_GRAD_TOL)."""
        err = self._subset_noise_se(idx, F)
        if err is None or self.last_step_se * GLOBAL_SUBSET_GRAD_TOL <= err:
            return None
        grad = self.global_grad(idx, rays=self.fisher_subset(len(idx)))
        return grad if self._subset_grad_ok(idx, grad, F) else None

    def lattice_search(self, r, half_width=LATTICE_HALF_WIDTH, step=LATTICE_COARSE_STEP, rel_tol=LATTICE_TOL):
        """Material r's lattice parameter: the loss on a grid of relative spacing `step` over a0 * (1 +- half_width),
        then a golden-section search between the best grid point's neighbours, to rel_tol. The loss is not convex in a
        (an edge sees no gradient far from its place), so the grid, whose spacing is about an edge's width, finds the
        basin, and the search refines within it with fewer evaluations than a fine grid. Keeps the current value
        unless a point is better. Returns (loss, a)."""
        M = self.M; ia = M.slices[r]["a"]
        a0 = float(self.g[ia])

        def L(a):
            gg = self.g.clone(); gg[ia] = a
            return self.loss(g=gg)
        n = int(round(2 * half_width / step)) + 1
        grid = np.linspace(a0 * (1 - half_width), a0 * (1 + half_width), n)
        vals = [L(a) for a in grid]
        k = int(np.argmin(vals))
        best = (self.loss(), a0)
        if vals[k] < best[0]:
            best = (vals[k], float(grid[k]))
        lo, hi = float(grid[max(k - 1, 0)]), float(grid[min(k + 1, n - 1)])
        x1, x2 = hi - GOLDEN * (hi - lo), lo + GOLDEN * (hi - lo)
        f1, f2 = L(x1), L(x2)
        while hi - lo > rel_tol * a0:
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - GOLDEN * (hi - lo); f1 = L(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + GOLDEN * (hi - lo); f2 = L(x2)
        for f_, x_ in ((f1, x1), (f2, x2)):
            if f_ < best[0]:
                best = (f_, x_)
        self.g[ia] = best[1]
        return best

    def lattice_scan(self, r, half_width=0.004, n=21):
        """Line search on material r's lattice parameter (non-convex: an edge sees no gradient far from its place):
        evaluate the loss on a grid of a about the current value and keep the best."""
        M = self.M; sl = M.slices[r]
        a0 = float(self.g[sl["a"]]); best = (self.loss(), a0)
        for a in np.linspace(a0 * (1 - half_width), a0 * (1 + half_width), n):
            gg = self.g.clone(); gg[sl["a"]] = a
            l = self.loss(g=gg)
            if l < best[0]:
                best = (l, a)
        self.g[sl["a"]] = best[1]
        return best


def _projected_newton_mixed(V, grad, F, row_loss, nonneg):
    """_projected_newton_rows with only the columns flagged in `nonneg` bounded at zero."""
    dt = V.dtype; n = V.shape[1]
    cur = V.double()
    active = (cur <= 0) & (grad > 0) & nonneg[None, :]
    keep = (~active).double()
    eye = torch.eye(n, device=V.device, dtype=torch.float64)
    jitter = 1e-10 * torch.diagonal(F, dim1=1, dim2=2).abs().mean(1).clamp_min(1e-30)[:, None, None] * eye
    Fm = (F + jitter) * keep[:, :, None] * keep[:, None, :] + torch.diag_embed(active.double())
    rhs = torch.where(active, torch.zeros_like(grad), grad)
    step = torch.linalg.solve(Fm, rhs[:, :, None])[:, :, 0]
    base = row_loss(V)
    t = torch.ones(V.shape[0], device=V.device, dtype=torch.float64)
    done = torch.zeros_like(t, dtype=torch.bool); best = cur.clone()
    for _ in range(12):
        new = cur - t[:, None] * step
        new = torch.where(nonneg[None, :], new.clamp_min(0), new)
        l = row_loss(new.to(dt))
        ok = (l <= base) & ~done
        best[ok] = new[ok]; done |= ok
        if bool(done.all()):
            break
        t = torch.where(done, t, 0.5 * t)
    return best.to(dt)


# ================================================================================================ starting values
def ls_init_material(M, g, r, target, a0):
    """Material r's starting coefficients (heights >= 0, c0, c1 and the smooth block) by bounded least squares of its
    instrument-smoothed spectrum on `target` (a spectrum on the measured bins), at lattice parameter a0. Writes into g (in place) and returns the residual rms."""
    from scipy.optimize import lsq_linear
    sl = M.slices[r]
    g[sl['a']] = a0
    with torch.no_grad():
        Rb = M.band(g).cpu().numpy(); idx = M.band_idx.cpu().numpy()
        Rt = np.zeros((M.K, M.Kf)); np.add.at(Rt, (np.repeat(np.arange(M.K), idx.shape[1]), idx.ravel()), Rb.ravel())
        lamf = M.lamf.cpu().numpy(); x = lamf / M.lam_ref; hf = M.hf
        e = 2 * a0 / np.sqrt(M.mats[r]['ns'].cpu().numpy())
        step = np.clip((e[None, :] - (lamf[:, None] - 0.5 * hf)) / hf, 0, 1)
        ne = len(e)
        nbs = getattr(M, "nb_shape", None)
        c0col = np.ones((M.Kf, 1)) if nbs is None or nbs[r] is None else nbs[r].cpu().numpy()[:, None]
        Bs = M.B.double().cpu().numpy() if nbs is None or nbs[r] is None else np.zeros_like(M.B.double().cpu().numpy())
        Dfine = np.concatenate([(x * x)[:, None] * step, c0col, x[:, None], Bs], 1)
        A = Rt @ Dfine
        sol = lsq_linear(A, np.asarray(target, dtype=np.float64),
                         bounds=(np.concatenate([np.zeros(ne), -np.inf * np.ones(2 + M.n_smooth)]), np.inf))
        g[sl['s'][0]:sl['s'][1]] = 0.0 if not (nbs is None or nbs[r] is None) else torch.as_tensor(sol.x[ne + 2:])
        rms = float(np.sqrt(np.mean((A @ sol.x - target) ** 2)))
        g[sl['h'][0]:sl['h'][1]] = torch.as_tensor(sol.x[:ne])
        g[sl['c'][0]:sl['c'][1]] = torch.as_tensor(sol.x[ne:ne + 2])
        return rms
