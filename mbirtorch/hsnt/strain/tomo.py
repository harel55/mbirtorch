"""Tomographic hybrid fit: the hybrid model (model.py) with the per-ray maps replaced by
projections of voxel volumes, so the views are coupled.

Unknowns: per material r, a density volume V_r >= 0 and a strain volume E_r; the global spectra, kernel and
contamination parameters of hybrid2. A ray's projected density is W = A V and its projected strain U = A (V E), with
A the package's parallel-beam projector; the ray's attenuation is sum_r W_r mu_r(lam; U_r / W_r), the spectrum dilated
by the density-weighted mean strain along the ray (exact to first order in the strain spread along the ray).

Steps: the volume step is a Gauss-Newton step on (V, E) through the projector, solved by preconditioned conjugate
gradients with V's active bound held, then a projected backtracking line search on the deviance. The global and
contamination steps are those of hybrid2.FitB on the rays. A weak Gaussian prior on the strain (standard deviation
STRAIN_PRIOR_SD) fixes E in voxels without material, and a smoothness prior on the strain differences between
the neighbours of each voxel (by default second differences, standard deviation STRAIN_SMOOTH2_SD) pools the strain over nearby voxels, as MBIR
does for densities.

Warm-up (the pipeline's, with the lattice types given): the package's bilinear factorization of the transmission
(hsnt.dehydrate), warm_start on its spectra for the given lattice types, least-squares initial spectra per material,
the dehydrated maps mapped onto them and refitted per ray to those spectra, and a least-squares tomographic reconstruction of those maps (conjugate gradients,
clipped to >= 0). Lattice parameters are fixed at their stress-free values (the d0 reference of strain imaging)."""
import math
import os
import sys
import time
import weakref

import numpy as np
import torch

from ...multiaxis_parallel import MultiAxisParallelModel
from .model import LEGENDRE_DEGREE, T_STORAGE_AUTO, Hybrid2, FitB, ls_init_material, resolve_t_storage, _Keys
from .model import pinned_empty
from .model import CUBIC4_COEFFS, VIEW_TEXTURES, TEXTURE_COEFFS, HIGH_TEXTURES, _warn_once, texture_blocks
from .model import DIV_FLOOR, MixSpread, mix_parameters, spike_and_slab
from .bragg import warm_start, BraggSpectrum
from ._dist import active, agree_, agree_float, all_sum, all_sum_float, broadcast_objects, rank
from .incompat import INC_NORM_WEIGHTS, incompatibility, incompatibility_T, incompatibility_rows
from .memory import chunk_items, host_slab_bytes, invert_bytes, ray_sum_bytes, texture_ray_bytes

STRAIN_PRIOR_SD = 1e-2          # standard deviation of the weak strain prior
STRAIN_SMOOTH_SD = 3e-4         # standard deviation of the strain difference between neighbouring voxels
DIFFERENCE_STENCILS = {1: (-1.0, 1.0), 2: (1.0, -2.0, 1.0), 3: (-1.0, 3.0, -3.0, 1.0),   # the smoothness prior's differences
                       4: (1.0, -4.0, 6.0, -4.0, 1.0)}   # along an axis, by order (3 and 4: near the voxel scale only)
INC_SD = 3.8e-4                 # the incompatibility prior's standard deviation per row of inc E (strain per voxel^2, at
                                # voxel_scale 1; MONSTR-MACE's s_E = 1 / INC_SD^2)
STRAIN_SMOOTH2_SD = 3.8e-4      # standard deviation of the strain's second difference (smooth_order=2), at voxel_scale 1: the
                                # Ni-Cu-Al spheres' strength with the first-order prior's noise and less bias (2026-10-25)
JOINT_CG_ITERS = 60             # conjugate-gradient iterations of the joint (volumes + global) step
MASK_FLOOR_REL = 0.1            # the material mask ('median'): the typical density is the median over the voxels whose
                                # density exceeds this fraction of the maximum
MASK_MEDIAN_REL = 0.5           # ... and the mask is the voxels whose density exceeds this fraction of it
OTSU_BINS = 256                 # histogram bins of the 'otsu' material mask
EDGE_SKEW_MAX = 1.0             # edge_skew: a ray's third cumulant of strain is clamped to this many times its spread cubed
EDGE_LEVELS = 31                # edge_levels=True: the number of strain levels of the exact edge model (the weld phantom's)
EDGE_LEVEL_PAD = 0.1            # edge_levels: the level grid reaches past the strain range by this fraction of the range
                                # at each end, so a step's line search mostly stays inside the grid
EDGE_LEVEL_MIN_SPAN = 1e-4      # edge_levels: the level grid spans at least this much strain (a uniform strain included),
                                # so a step from a uniform strain sees the edge's slope over a physical strain change
VOLUME_FRACTION_MAX = 1.0       # with fraction=True, a voxel holds at most all of a material (a physical bound)
SUPPORT_REL = 0.1               # the support: voxels whose 3 x 3 x 3 mean density exceeds this fraction of the maximum
EQUILIBRIUM_SD = 1e-5           # the equilibrium prior's standard deviation of div(stress) / Young's modulus per voxel
QGGMRF_P, QGGMRF_Q, QGGMRF_T = 2.0, 1.2, 1.0   # the edge-preserving density prior's exponents and threshold (the
#                                              package's q-GGMRF defaults)
CURVATURE_SLAB = 16              # _strain_wts, _strain_prior_value: the planes of strain differences treated at once
QGGMRF_FLOOR_REL = 1e-7         # The q-GGMRF priors raise each absolute difference to at least this fraction of
                                # QGGMRF_T times the prior's scale. The floor keeps the power q - p finite at a zero
                                # difference.
DENSITY_SMOOTH_REL = 0.2        # the density smoothness prior's standard deviation per neighbour difference, as a
                                # fraction of the material's typical density inside the sample (warm-up volume)
CG_ITERS = 30                   # conjugate-gradient iterations per volume step
PULL_CG_ITERS = 400             # pull map: the most conjugate-gradient iterations of each term's solve ...
PULL_CG_TOL = 1e-6              # ... which stops when its preconditioned residual falls below this, relative to the first
PULL_TERMS = ('data', 'density', 'ridge', 'smoothness', 'equilibrium', 'traction')   # the pull map's terms
LINE_ALPHA_RANGE = (0.05, 2.0)  # the volume step's line search: the step lengths its parabola's minimizer is clamped to
MOMENTUM_RANGE = (-1.0, 3.0)    # with momentum=True: the multiples of the previous step the volume step may add
TEXTURE_PROJ_CHANNELS = 13      # the per-voxel texture's projections take this many coefficients at a time (memory)
TEXTURE_RAY_CHUNK = 2 ** 20     # the texture step gathers each view's harmonics for at most this many rays at a time
VOLUME_PROJ_CHANNELS = 3        # with TomoFit.low_memory, _fwd and _back project the strain this many channels at a time
WARP_SLAB = 32                  # MultiProjector._warp builds its sampling grid this many planes at a time (memory)
SPREAD_CHECK_TRIES = 4          # with edge_spread: the volume step's chosen move, and then its halves, checked with the rays'
                                # strain spread refreshed at the moved state (the line search holds the spread fixed)
DAMP_TRIES = 6                  # volume_step, joint_step: the tries of a step's damping loop
DAMP_ACCEPT = 3.0               # volume_step, joint_step: an accepted move divides the damping (TomoFit.damp) by this
DAMP_REJECT = 10.0              # volume_step, joint_step: a rejected try multiplies the damping by this
DAMP_MIN = 1e-6                 # volume_step, joint_step: the damping's lower bound
GAIN_NEUTRAL = 0.5              # damp_rule='gain': the damping keeps its value at this gain ratio. The gain ratio is the
                                # loss's fall at the full step over the fall that the step's quadratic model predicts.
GAIN_POWER = 3                  # damp_rule='gain': an accepted move multiplies the damping by 1 - ((ratio - GAIN_NEUTRAL)
                                # / (1 - GAIN_NEUTRAL)) to this odd power, kept between 1 / DAMP_ACCEPT and DAMP_REJECT
TRY_LOG_ALPHAS = (0.25, 0.0625, 0.015625)   # with log_tries: the step lengths at which a rejected try's loss is also taken
TRY_LOG_THIN = 0.1              # with log_tries: a voxel counts as thin when its volume fraction is below this share of
                                # the largest volume fraction
RAY_SYMBOL_REFRESH = 5         # precond='fft_ray': the data's strain symbol is recomputed every this many volume steps
SYMBOL_IMAG_TOL = 1e-13         # fft_compact: the priors' Fourier symbol is stored as real numbers when, for every
                                # material, its largest imaginary part is at most this fraction of its largest real
                                # part (else as complex).  Double-precision FFT rounding gives about 1e-16.
SYMBOL_GRID = 32                # fft_compact: the strain priors' impulse responses are computed on a cube with this many
                                # voxels per side (the volume's side, if that is smaller).  The priors are stencils that
                                # reach a few voxels, so the responses are the same as on the whole volume.
FFT_HOST_SLAB = 32              # low_memory: the preconditioner's symbol, kept in host memory, is applied at most this
                                # many planes at a time
FFT_INVERT_BATCH = 2 ** 17      # fft_compact: the most spatial frequencies whose blocks are inverted at once (this bounds
                                # the inversion's temporary memory)
RAY_SUM_CHUNK = 2 ** 20         # fft_compact: the most rays summed at once for the data's strain block (this bounds its
                                # temporary memory)
# TEXTURE_RAY_CHUNK, FFT_HOST_SLAB, FFT_INVERT_BATCH and RAY_SUM_CHUNK are the most items a loop takes at once.
# memory.chunk_items takes fewer when the GPU has less memory free.
FULL_QUANTILE, FULL_REL = 0.99, 0.5  # normalize: a material's full level is the median volume fraction of the voxels above
                                    # FULL_REL of its FULL_QUANTILE quantile (the voxels that clearly hold it)
FREE_LATTICE_RANGE = 0.01       # free_lattice: each lattice parameter may move this fraction either way in the global step
MASK_CHECK_EVERY = 5            # with mask_freeze, the frozen material masks are checked every this many volume steps ...
MASK_IOU_MIN = 0.9              # ... and a material's is recomputed when it overlaps the current one (intersection over
                                # union) less than this: the warm-up's mask of a weak material can reach far beyond it
EVIDENCE_EVERY = 5              # prior_scaling='evidence': the strain-prior scales are re-estimated at most every this many
                                # volume steps, and only once the strain has settled for the current scales (its last
EVIDENCE_SETTLE = 0.05          # step below this fraction of its RMS): the update holds only at the strain's mode; ...
EVIDENCE_PROBES = 2             # ... from this many random probes of the curvature (Hutchinson's trace estimate), ...
EVIDENCE_CG_ITERS = 60          # ... each solved by this many conjugate-gradient iterations ...
EVIDENCE_MAX_STEP = 3.0         # ... and each scale moves at most this factor per update
PROBE_SEED = 20261024           # the probes' random signs (reproducible runs)
PRIOR_SCALING_POWER = 0.25      # prior_scaling='fisher': each material's strain-prior scale is its information ratio to
                                # this power (on the Ni-Cu-Al spheres, Al's error as low as with fixed priors, with
                                # less bias and more noise; 0.5 and 1 let too much noise through; 2026-10-25)
TRACTION_ALIGN_COS = 0.97        # traction_model='aligned': a face keeps its traction condition where the surface normal
                                # lies within this cosine (about 14 degrees) of the face's axis
CUTCELL_SUB = 8                 # traction_model='cutcell': sub-points per voxel edge for the plane cut (volume and faces)
CUTCELL_BISECT = 40             # traction_model='cutcell': bisection steps for the plane offset that matches a voxel's fill
EIGEN_CG_ITERS = 20             # eigenstrain_step: conjugate-gradient iterations of each Gauss-Newton step
EIGEN_RIDGE_SD = 1e-2           # eigenstrain_step: the damping of each step's move of the coefficients (strain units); it
                                # keeps the step's system well conditioned and does not move the fit's fixed points
EIGEN_LINE_ALPHAS = (1.0, 0.5)  # eigenstrain_step: the step lengths tried before the parabola's minimizer
EIGEN_LINE_MAX = 2.0            # eigenstrain_step: the longest step the parabola's minimizer may give
EIGEN_MIN_FILL = 0.5            # eigenstrain_step: voxels filled less than this fraction of the median carry no stiffness
                                # and no strain (as in the strain priors' masks); nearly empty voxels slow the elastic solves
EIGEN_MIN_PIECE = 64            # eigenstrain_step: separate pieces of the stiff voxels with fewer voxels carry no stiffness
                                # and no strain. Pieces of a few voxels are noise in the volume fractions (the measured Fe
                                # cube: 536 islands with 768 voxels in all), and a sphere of radius 4 voxels (about 270)
                                # is kept. A fraction of the largest piece would drop small spheres next to a big part.
EIGEN_SOLVE_TOL = 1e-5          # eigenstrain_step: the elastic solves' relative tolerance
EIGEN_MAP_DTYPE = 'float64'     # eigenstrain_step: the elastic solves' precision (TomoFit.eigen_map_dtype; 'float32' is faster)
STRESSFN_TRACTION_SD = 1e-3     # stressfn_step: the traction allowed on the sample's surface (units of Young's modulus); 1e-5 stalls the inner solve
STRESSFN_MULTIPLIER = True     # stressfn_step: impose the free surface by the method of multipliers instead of the penalty alone
STRESSFN_DIAGONAL = False      # stressfn_step: Maxwell stress functions (only the diagonal of Phi) instead of all six entries
STRESSFN_PRECOND = 'diag'       # stressfn_step: the conjugate gradients' preconditioner: 'none', 'diag' (the curvature's
                                # approximate diagonal) or 'fft' (the inverse of the stress function's normal operator)
EIGEN_INIT_CG_ITERS = 40        # eigenstrain_step: conjugate-gradient iterations of the least-squares start from the strain
EIGEN_PROJECT_CG_ITERS = 400    # eigen_project: conjugate-gradient iterations of the projection, at most
EIGEN_PROJECT_TOL = 1e-3        # ... until the normal equations' residual falls below this fraction of its start
STIFFNESS_RATIO_BOUNDS = (0.05, 20.0)  # stiffness_step: the fitted stiffness ratios stay in this range
POISSON_BOUNDS = (0.05, 0.49)   # stiffness_step: the fitted Poisson's ratios stay in this range
STIFFNESS_DAMPING = 1e-6        # stiffness_step: Levenberg damping, relative to the curvature's largest diagonal entry
STIFFNESS_ALPHAS = (1.0, 0.5, 0.25)   # stiffness_step: the step lengths tried, longest first
STIFFNESS_MAX_FACTOR = 2.0      # stiffness_step: one step changes a stiffness ratio by at most this factor
POISSON_MAX_STEP = 0.05         # stiffness_step: one step changes a Poisson's ratio by at most this much
STIFFNESS_PRIOR_REL = 0.1       # stiffness_step: a known material's stiffness ratio prior, the SD of its log
POISSON_PRIOR_SD = 0.02         # stiffness_step: a known material's Poisson's ratio prior SD
CURVATURE_MODES = 24            # strain_curvature_modes: the smallest eigenpairs returned
CURVATURE_LANCZOS_STEPS = 400   # ... from this many Lanczos steps (full reorthogonalization)
CURVATURE_POWER_STEPS = 40      # ... after this many power steps for the largest eigenvalue (the spectral shift)
CURVATURE_SHIFT_MARGIN = 1.05   # ... the shift, as a multiple of that largest eigenvalue
CURVATURE_SEED = 20261128       # ... the random start vectors (reproducible)
SPECTRAL_LANCZOS_STEPS = 120   # eigen_spectral_measure: Lanczos steps (the resolution of the spectral split)
BOUND_PROBES = 8                # eigen_noise_bound: random probes per strain component (Hutchinson trace estimates)
BOUND_CG_ITERS = 300            # ... conjugate-gradient iterations of each solve with the curvature
BOUND_CG_TOL = 1e-6             # ... the solves stop at this relative residual
HARD_EQ_CG_ITERS = 2000         # hard_equilibrium: conjugate-gradient iterations of each projection's (L L^T) solve
HARD_EQ_TOL = 1e-10             # ... and their tolerance on the residual norm, relative to the first
CG_DEVICE_SCALARS = False       # volume_step: keep the conjugate gradients' step lengths on the GPU (TomoFit.cg_device_scalars)
TIME_PARTS = False              # volume_step: time the step's parts into last_volume_parts (TomoFit.time_parts); waits for the GPU
CG_CURVATURE_FLOOR = 1e-30      # volume_step's conjugate gradients: the smallest curvature d . H d a step length divides by
EQ_COMPILE = False              # volume_step: compile the equilibrium prior's operator by torch.compile on a GPU
                                # (TomoFit.eq_compile: unset or None takes this value, True compiles on any device, and False never)
TRACTION_FLAT_REL = 0.06        # traction_sd='curvature': the traction's standard deviation on a flat face, as a fraction
                                # of the stress RMS on the material's surface voxels (the plane-fit traction of the weld
                                # phantom's true strain is 0.065 of it on its flat faces; smooth test fields 0.02-0.05)
TRACTION_CURV_REL = 0.45        # traction_sd='curvature': the standard deviation's growth with the surface's curvature
                                # (|k1| + |k2|, per voxel), as the same fraction (cylinder and torus test shapes, 2026-11-26)
TRACTION_OFFSET = 0.5           # traction_sd='grid': the traction's standard deviation is this many voxels (a face's
                                # distance from the true surface) times the strain smoothness prior's standard deviation
TRACTION_MODEL = 'planefit'     # TomoFit.traction_model's default (user 2026-12-04: the setting of every record fit since 11-25)
TRACTION_SD = 1e-4              # TomoFit.traction_sd's default: the traction's standard deviation (units of Young's modulus)
ANDERSON_DEPTH = 5              # AndersonMixing: the past iterations it combines
ANDERSON_RIDGE = 1e-8           # AndersonMixing: the least-squares ridge, relative to the mean squared residual change
INIT_CG_ITERS = 40              # conjugate-gradient iterations of the warm-up reconstruction
EPS_W_MIN = 1e-8                # rays with less projected density carry no strain
MIX_ORDER = 4                   # edge_mix: the highest moment of the strain along the beam that the model matches
MIX_MONOMIALS = 8               # edge_mix: products of strain components projected together (memory: voxels and rays
                                # times this)
MIX_FALLBACKS = ('gauss', 'scale')   # edge_mix_fallback's models of the rays beyond MIX_REACH: the Gaussian alone (the
                                     # default), or spike_and_slab
NORMALS = 3                     # the strain's first NORMALS components are its normal ones, and their sum is the trace
INIT_PIXEL_STEPS = 3            # per-ray map fits in the warm-up
MOUNT_FD = (0.05, 0.05, 0.1)    # finite-difference steps for the mount derivatives: degrees, voxels, detector channels
MOUNT_MAX_STEP = (0.5, 0.5, 0.5) # largest change per mount step: degrees, voxels, detector channels
VIEW_OFFSET_FD = 0.1            # finite-difference step (detector channels) for the per-view offsets' derivatives
VIEW_OFFSET_MAX_STEP = 0.5      # largest change of a view's own channel offset per step (detector channels)
VIEW_OFFSET_DAMP = 1e-2         # relative damping of the per-view offset step
VIEW_ANGLE_FD = math.radians(0.05)        # finite-difference step (radians) for the per-view angles' derivatives
VIEW_ANGLE_MAX_STEP = math.radians(0.5)   # largest change of a view's own angle per step (radians)
ANCHOR_STIFFNESS = 1e3          # the spectrum scale pin's weight, relative to the largest global Fisher diagonal entry


STACK_GAP = 2                    # empty slices between stacked volumes, so a fractional row offset cannot mix them


def detector_directions(angles):
    """Per view, the detector channel displacement of a unit shift of the volume along its rows and along its columns:
    (d_rows, d_cols), each (views,)."""
    from .geometry import beam_directions
    nd = beam_directions(np.asarray(angles))                    # (views, 2): n = (-t_y, t_x), t the detector direction
    return -nd[:, 0], nd[:, 1]


# The package reads these attributes of a projection function: whether to compile it, whether it adds into its output,
# and its memory use.
_BODY_ATTRIBUTES = ('_mbirtorch_no_compile', '_adds_into_output', '_view_batch_cost', '_view_peak_bytes')
_VIEW_OFFSET_BODIES = {}        # the projection functions of MultiAxisModelWithViewOffsets, one per package function


def _view_offset_body(body):
    """Returns a projection function for view parameters with a third column that holds each view's channel offset.
    It calls the package's projection function body with that offset added to det_channel_offset. The package's
    functions compute each view's channel positions from det_channel_offset, so they accept one offset per view. The
    function is made once per body, so the package's compile cache keeps one entry per body."""
    if body not in _VIEW_OFFSET_BODIES:
        def with_view_offsets(data, pixel_indices, view_params_batch, *, det_channel_offset, **kwargs):
            offsets = det_channel_offset + view_params_batch[:, 2:3]                   # (views, 1)
            return body(data, pixel_indices, view_params_batch[:, :2], det_channel_offset=offsets, **kwargs)
        for name in _BODY_ATTRIBUTES:
            if hasattr(body, name):
                setattr(with_view_offsets, name, getattr(body, name))
        with_view_offsets.__name__ = f'{body.__name__}_with_view_offsets'
        with_view_offsets.body = body
        _VIEW_OFFSET_BODIES[body] = with_view_offsets
    return _VIEW_OFFSET_BODIES[body]


def _elastic_profile(maps, before, t0):
    """The cost of one eigenstrain step for its diagnostics: the elastic solves of the maps (a list, None for a
    material without a map) since their counts were `before` (a list of the same length), summed over the maps, their
    conjugate-gradient iterations and seconds, and the step's seconds since t0."""
    pairs = [(emap, b) for emap, b in zip(maps, before) if emap is not None]
    for emap, _ in pairs:
        if emap.device.type == 'cuda':
            torch.cuda.synchronize(emap.device)
    step = time.perf_counter() - t0
    solves = sum(emap.stats['solves'] - b['solves'] for emap, b in pairs)
    iters = sum(emap.stats['iters'] - b['iters'] for emap, b in pairs)
    sec = sum(emap.stats['seconds'] - b['seconds'] for emap, b in pairs)
    return dict(elastic_solves=solves, elastic_cg_iters=iters, elastic_seconds=sec, step_seconds=step,
                elastic_share=sec / step if step > 0 else 0.0)


def _grid_differences(c):
    """The differences of neighbouring coefficients along each grid axis of c (m, m, m, C), flattened and joined (the
    eigenstrain step's smoothness prior)."""
    return torch.cat([(c[1:] - c[:-1]).reshape(-1), (c[:, 1:] - c[:, :-1]).reshape(-1),
                      (c[:, :, 1:] - c[:, :, :-1]).reshape(-1)])


def _stack_blocks(blocks, dim=0):
    """The materials' blocks joined along a new axis dim, like torch.stack. One block is returned as a view with the new
    axis, which keeps its memory layout, so a one-material fit computes exactly what it computed before blocks existed."""
    return blocks[0].unsqueeze(dim) if len(blocks) == 1 else torch.stack(blocks, dim)


def _grid_differences_adjoint(g, shape):
    """The transpose of _grid_differences at g, for coefficients of the given shape (m, m, m, C)."""
    m, C = shape[0], shape[-1]
    k = (m - 1) * m * m * C
    out = torch.zeros(shape, device=g.device, dtype=g.dtype)
    for axis in range(3):
        d = g[axis * k:(axis + 1) * k].reshape(*[m - 1 if a == axis else m for a in range(3)], C)
        lo = [slice(None)] * 3; hi = [slice(None)] * 3
        lo[axis] = slice(0, m - 1); hi[axis] = slice(1, m)
        out[tuple(lo)] -= d; out[tuple(hi)] += d
    return out

class MultiAxisModelWithViewOffsets(MultiAxisParallelModel):
    """A MultiAxisParallelModel whose views each have their own detector channel offset. Its view parameters ('angles',
    shape (views, 3)) hold each view's azimuth, elevation and channel offset. A view's channel offset adds to the
    model's det_channel_offset. Use it in place of one MultiAxisParallelModel per view, because it projects all views
    in one call."""

    def __init__(self, sinogram_shape, view_params, view_batch_size=None, compile_mode='auto'):
        # The parent's constructor accepts only two columns. This calls the constructor of TomographyModel with the
        # arguments that the parent's constructor passes to it.
        super(MultiAxisParallelModel, self).__init__(
            sinogram_shape, view_batch_size=view_batch_size, compile_mode=compile_mode, geometry_type=str(type(self)),
            view_params_name='angles', angles=np.asarray(view_params, dtype=np.float64), recon_slice_offset=0.0)

    def verify_valid_params(self):
        """Checks that the view parameters have one row per view and three columns."""
        super(MultiAxisParallelModel, self).verify_valid_params()
        views = self.get_params('sinogram_shape')[0]
        shape = np.shape(self.get_params('angles'))
        if shape != (views, 3):
            raise ValueError(f'angles must have shape ({views}, 3): azimuth, elevation and channel offset. Got {shape}.')

    def _view_batch_bodies(self):
        fwd_body, back_body = super()._view_batch_bodies()
        return _view_offset_body(fwd_body), _view_offset_body(back_body)

    def _project_points_batch(self, points, view_params):
        row, channel = super()._project_points_batch(points, view_params[:, :2])
        return row, channel + view_params[:, 2:3] / self.get_params('delta_det_channel')

def _cg_spd_solve(A, b, iters, tol):
    """x with A x = b for a symmetric positive definite operator A, by at most `iters` conjugate-gradient iterations
    from zero, stopping at relative residual `tol`. Returns (x, relative residual)."""
    x = torch.zeros_like(b); r = b.clone(); p = r.clone(); rr = float((r * r).sum()); b0 = rr ** 0.5
    for _ in range(iters):
        Ap = A(p); a = rr / float((p * Ap).sum())
        x = x + a * p; r = r - a * Ap
        rn = float((r * r).sum())
        if rn ** 0.5 <= tol * b0:
            return x, rn ** 0.5 / max(b0, 1e-300)
        p = r + (rn / rr) * p; rr = rn
    return x, rr ** 0.5 / max(b0, 1e-300)


def _noise_bounds(H, Jt, ridge, Q, Qt, rho, body, components, probes, iters, tol, gen):
    """The strain noise bounds of TomoFit.eigen_noise_bound from the data's curvature H in the coefficients, the transpose
    Jt of the strain map (coefficients to (n, n, n, 6)), the ridge weight, and the prior rho |Q c|^2 (Q None: no
    prior). Hutchinson estimates over the voxels of body for each component, from `probes` random sign vectors."""
    A1 = lambda d: H(d) + 2 * ridge * d
    A2 = (lambda d: A1(d) + 2 * rho * Qt(Q(d))) if Q is not None else A1
    n_body = int(body.sum())
    out, worst = {}, 0.0
    for comp in components:
        sums = {'crb': 0.0, 'map_noise': 0.0, 'bayes': 0.0}
        for _ in range(probes):
            z = torch.zeros(body.shape + (6,), device=body.device, dtype=torch.float64)
            z[..., comp] = (torch.randint(0, 2, body.shape, generator=gen, device=body.device).double() * 2 - 1) * body
            v = Jt(z)
            u1, r1 = _cg_spd_solve(A1, v, iters, tol)
            u2, r2 = _cg_spd_solve(A2, v, iters, tol) if Q is not None else (u1, r1)
            worst = max(worst, r1, r2)
            sums['crb'] += float((v * u1).sum()); sums['bayes'] += float((v * u2).sum())
            sums['map_noise'] += float((u2 * H(u2)).sum())
        out[comp] = {k: max(val, 0.0) / probes / n_body for k, val in sums.items()}
        out[comp] = {k: val ** 0.5 for k, val in out[comp].items()}
    out['cg_residual'] = worst
    return out



PROJECTOR_CACHE = True          # with_q keeps the projector it makes for each channel count (False: a new one per call)


def _args_key(args):
    """A key that is equal for equal constructor arguments: arrays by their dtype, shape and bytes, lists and tuples
    item by item."""
    if isinstance(args, np.ndarray):
        return ('array', args.dtype.str, args.shape, args.tobytes())
    if torch.is_tensor(args):
        return _args_key(args.detach().cpu().numpy())
    if isinstance(args, (list, tuple)):
        return tuple(_args_key(a) for a in args)
    return args


def _with_q_cached(owner, Q, args, make):
    """Returns make(), a projector for Q stacked volumes built from args, or the one owner made before for the same Q
    and equal args. A change of geometry changes args, so the projector is then built again. Projectors built from
    equal arguments give the same projections, so the cache changes only the time."""
    if not PROJECTOR_CACHE:
        return make()
    cache = owner.__dict__.setdefault('_q_cache', {})
    key = _args_key(args)
    hit = cache.get(Q)
    if hit is not None and hit[0] == key:
        return hit[1]
    p = make()
    cache[Q] = (key, p)
    return p


class Projector:
    """Parallel-beam projection of Q stacked volumes (n, n, n, Q) to rays (P, Q), P = views * n * n ordered (view,
    detector row, channel), and its adjoint. One package model projects all Q volumes at once (stacked slices).
    view_offsets (views,) adds a channel offset per view and row_offset a detector row offset: together they shift the
    object by a fraction of a voxel without resampling it (MultiAxisParallelModel at zero elevation, one model per view
    when the view offsets differ)."""

    def __init__(self, n, angles, Q, channel_offset=0.0, ror_mask=True, view_offsets=None, row_offset=0.0,
                 one_model_views=True, sub=1):
        """channel_offset: the projector's det_channel_offset (the rotation axis's offset from the detector centre);
        ror_mask=False lets the volume fill its square, for objects that reach past the inscribed circle.
        one_model_views=True projects views with their own channel offsets by one model for all views
        (MultiAxisModelWithViewOffsets) instead of one model per view. The projections are the same up to float
        rounding, and they take less time when there are many views. It is on by default. It applies only to views
        with their own channel offsets.
        sub > 1 gives the detector sub times as many rows and channels, each 1/sub of a voxel wide, so that each view
        has (sub n)^2 rays, ordered (detector row, channel). Lengths and offsets stay in voxels."""
        import mbirtorch
        self.n, self.V, self.Q, self.sub = n, len(angles), Q, int(sub)
        self.angles, self.channel_offset, self.ror_mask = np.asarray(angles), float(channel_offset), ror_mask
        self.view_offsets = None if view_offsets is None or not np.any(view_offsets) else np.asarray(view_offsets, float)
        self.row_offset = float(row_offset)
        self.one_model_views = bool(one_model_views)
        self.kind = self._kind(self.view_offsets, self.row_offset, self.sub)
        self.gap = 0 if self.kind == 'plain' else STACK_GAP
        h = n + self.gap
        rows, chans = Q * h * self.sub, n * self.sub
        if self.kind == 'plain':
            self.models = [mbirtorch.ParallelBeamModel((self.V, Q * n, n), angles)]
        elif self.kind == 'rows':
            self.models = [mbirtorch.MultiAxisParallelModel((self.V, rows, chans), np.stack([angles, np.zeros(self.V)], 1))]
        elif self.one_model_views:
            self.models = [MultiAxisModelWithViewOffsets((self.V, rows, chans), self._view_params(np.zeros(self.V)))]
        else:
            self.models = [mbirtorch.MultiAxisParallelModel((1, rows, chans), np.array([[a, 0.0]])) for a in angles]
        if self.sub > 1:
            # The detector's pitch is 1/sub of a voxel. The volume keeps its grid (side n, voxel 1), which the models
            # would otherwise derive from the detector.
            for m in self.models:
                m.set_params(delta_det_channel=1.0 / self.sub, delta_det_row=1.0 / self.sub, delta_voxel=1.0,
                             recon_shape=(n, n, Q * h))
        if active() and torch.cuda.is_available():
            # With the rays split, each process projects on its own GPU only: the models' automatic device choice
            # would otherwise spread a large volume over every visible GPU, the other processes' too.
            for m in self.models:
                m.configure_devices(devices=[f'cuda:{torch.cuda.current_device()}'])
        self._set_offsets()

    def set_angles(self, angles, channel_offset, view_offsets=None, row_offset=0.0):
        """Rebuild the projector with new view angles (radians) and offsets. Returns self."""
        self.__init__(self.n, angles, self.Q, channel_offset, self.ror_mask, view_offsets, row_offset,
                      self.one_model_views, self.sub)
        return self

    def _view_params(self, offsets):
        """The view parameters of MultiAxisModelWithViewOffsets: each view's angle, zero elevation and channel offset."""
        return np.stack([self.angles, np.zeros(self.V), np.asarray(offsets, float)], 1)

    @staticmethod
    def _kind(view_offsets, row_offset, sub=1):
        """'plain' (one parallel-beam model), 'rows' (one multi-axis model: a row offset, or a detector finer than the
        voxels) or 'views' (a model per view, or one model with one_model_views)."""
        return 'views' if view_offsets is not None else ('rows' if row_offset or sub > 1 else 'plain')

    def _set_offsets(self):
        if self.kind == 'plain':
            self.models[0].set_params(det_channel_offset=self.channel_offset, use_ror_mask=bool(self.ror_mask))
            return
        offs = self.channel_offset + (self.view_offsets if self.view_offsets is not None else np.zeros(self.V))
        if self.kind == 'rows':
            self.models[0].set_params(det_channel_offset=self.channel_offset, det_row_offset=self.row_offset,
                                      use_ror_mask=bool(self.ror_mask))
        elif self.one_model_views:
            # The model's own channel offset stays zero, so each view's offset is the same sum as in a model per view.
            self.models[0].set_params(angles=self._view_params(offs), det_channel_offset=0.0,
                                      det_row_offset=self.row_offset, use_ror_mask=bool(self.ror_mask))
        else:
            for m, o in zip(self.models, offs):
                m.set_params(det_channel_offset=float(o), det_row_offset=self.row_offset, use_ror_mask=bool(self.ror_mask))

    def with_q(self, Q):
        """The same geometry for Q stacked volumes."""
        if Q == self.Q:
            return self
        args = (self.n, self.angles, Q, self.channel_offset, self.ror_mask, self.view_offsets, self.row_offset,
                self.one_model_views, self.sub)
        return _with_q_cached(self, Q, args, lambda: Projector(*args))

    def set_geometry(self, channel_offset, view_offsets=None, row_offset=0.0):
        """Change the offsets: in place when the kind of model stays the same, else by rebuilding. Returns self."""
        vo = None if view_offsets is None or not np.any(view_offsets) else np.asarray(view_offsets, float)
        if self._kind(vo, row_offset, self.sub) != self.kind:
            self.__init__(self.n, self.angles, self.Q, channel_offset, self.ror_mask, vo, row_offset,
                          self.one_model_views, self.sub)
            return self
        self.channel_offset, self.view_offsets, self.row_offset = float(channel_offset), vo, float(row_offset)
        self._set_offsets()
        return self

    def _stack(self, vols):
        n, Q, g = self.n, self.Q, self.gap
        parts = []
        for q in range(Q):
            parts.append(vols[..., q])
            if g:
                parts.append(torch.zeros(n, n, g, device=vols.device, dtype=vols.dtype))
        return torch.cat(parts, 2).contiguous()

    def fwd(self, vols):
        k = self.sub
        n, Q, h = self.n * k, self.Q, (self.n + self.gap) * k                       # detector rows per volume: h
        stack = self._stack(vols)
        if len(self.models) == 1:
            s = self.models[0].forward_project(stack, output_sharded=True)          # (views, Q h, n)
        else:
            s = torch.cat([m.forward_project(stack, output_sharded=True) for m in self.models], 0)
        s = s.reshape(self.V, Q, h, n)[:, :, :n]
        return s.permute(1, 0, 2, 3).reshape(Q, -1).T.contiguous()

    def back(self, rays):
        k = self.sub
        n, Q, h = self.n, self.Q, self.n + self.gap
        nk = n * k                                                                  # detector rows and channels
        s = rays.T.reshape(Q, self.V, nk, nk).permute(1, 0, 2, 3)
        if self.gap:
            s = torch.cat([s, torch.zeros(self.V, Q, self.gap * k, nk, device=s.device, dtype=s.dtype)], 2)
        s = s.reshape(self.V, Q * h * k, nk).contiguous()
        if len(self.models) == 1:
            b = self.models[0].back_project(s, output_sharded=True)                  # (n, n, Q h)
        else:
            b = sum(m.back_project(s[v:v + 1].contiguous(), output_sharded=True) for v, m in enumerate(self.models))
        b = b.reshape(n, n, Q, h)[..., :n]
        # with the rays split over processes, each holds some views: the back-projection is the sum over processes
        return all_sum(b.permute(0, 1, 3, 2).contiguous())


class _AxisWeights:
    """The prior's per-axis weights, computed each time an axis is indexed, so that only one axis's weights exist at
    once (TomoFit.low_memory)."""

    def __init__(self, axis):
        self.axis = axis

    def __getitem__(self, d):
        return self.axis(d)

    def __len__(self):
        return 3


class MultiProjector:
    """Several rotation series of one sample: each series projects the sample volume permuted by its axis permutation
    (beam_geometry.PERMS) with its own angles. fwd stacks the series' rays (series-major); back sums the series'
    back-projections, permuted back to the sample frame. One series with the identity permutation is a Projector."""

    def __init__(self, n, series, Q, channel_offsets=None, ror_mask=True, view_extra=None, view_angle_extra=None,
                 one_model_views=True, sub=1):
        """series: a list of (axis, angles), axis a key of beam_geometry.PERMS, or (transform, angles) with transform =
        (perm, signs, shift[, rot]): the series' volume is the sample volume permuted (frame axis i = sample axis
        perm[i]), flipped where signs < 0, rotated by rot (degrees about the frame's axes 0, 1, 2, as a rotation vector,
        about the grid's centre, by trilinear interpolation) and shifted by shift voxels (a measured mount). The whole
        part of the shift rolls the volume (wrapping around); the fractional part moves the detector instead (a
        channel offset per view and a row offset), so the volume is not resampled. The beam directions
        (strain_weights) include rot. view_extra: per series, each view's own channel offset
        (detector channels; None means zeros), for a view that is shifted on the detector relative to the others.
        view_angle_extra: per series, each view's own angle offset (radians; None means zeros), for a view taken at a
        slightly different angle than its metadata says. The strain's beam-direction weights (strain_weights) include it.
        one_model_views is passed to each series' Projector, and it is on by default. It applies only to views with
        their own channel offsets. sub is passed to each series' Projector: sub > 1 gives (sub n)^2 rays per view, on a
        detector whose pitch is 1/sub of a voxel."""
        from .geometry import PERMS
        self.one_model_views = bool(one_model_views)
        self.sub = int(sub)
        self.n, self.Q, self.series = n, Q, list(series)
        offs = channel_offsets or [0.0] * len(self.series)
        self.offsets, self.ror_mask = [float(o) for o in offs], ror_mask
        self.view_extra = [np.zeros(len(ang)) if view_extra is None or view_extra[k] is None else np.asarray(view_extra[k], float)
                           for k, (_, ang) in enumerate(self.series)]
        self.view_angle_extra = [np.zeros(len(ang)) if view_angle_extra is None or view_angle_extra[k] is None
                                 else np.asarray(view_angle_extra[k], float) for k, (_, ang) in enumerate(self.series)]
        self.parts, self._dirs = [], []
        for k_, ((ax, ang), off) in enumerate(zip(self.series, self.offsets)):
            ang = np.asarray(ang, float) + self.view_angle_extra[k_]
            tr = (PERMS[ax], (1, 1, 1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) if isinstance(ax, str) else \
                (tuple(int(v) for v in ax[0]), tuple(int(v) for v in ax[1]), tuple(float(v) for v in ax[2]),
                 tuple(float(v) for v in ax[3]) if len(ax) > 3 else (0.0, 0.0, 0.0))
            self._dirs.append(None)
            vo, ro = self._view_offsets(len(self.parts), ang, tr[2])
            self.parts.append((tr, Projector(n, ang, Q, off, ror_mask, vo, ro, self.one_model_views, self.sub)))
        self.counts = [p.V * (n * self.sub) ** 2 for _, p in self.parts]
        self.V = sum(p.V for _, p in self.parts)

    def with_q(self, Q):
        if Q == self.Q:
            return self
        args = (self.n, self.series, Q, self.offsets, self.ror_mask, self.view_extra, self.view_angle_extra,
                self.one_model_views, self.sub)
        return _with_q_cached(self, Q, args, lambda: MultiProjector(*args))

    def _view_offsets(self, s, angles, shift):
        """Series s's per-view channel offsets (its fractional shift's and each view's own) and its row offset."""
        vo, ro = self._detector_shift(s, angles, shift)
        e = self.view_extra[s]
        if np.any(e):
            vo = e.copy() if vo is None else vo + e
        return vo, ro

    def set_view_angles(self, s, extra):
        """Set each view's own angle offset in series s (radians), rebuilding that series' projector."""
        self.view_angle_extra[s] = np.asarray(extra, float)
        tr, p = self.parts[s]
        angles = np.asarray(self.series[s][1], float) + self.view_angle_extra[s]
        self._dirs[s] = None
        vo, row = self._view_offsets(s, angles, tr[2])
        p.set_angles(angles, self.offsets[s], vo, row)

    def set_view_offsets(self, s, offsets):
        """Set each view's own channel offset in series s (detector channels)."""
        self.view_extra[s] = np.asarray(offsets, float)
        tr, p = self.parts[s]
        vo, row = self._view_offsets(s, p.angles, tr[2])
        p.set_geometry(self.offsets[s], vo, row)

    @staticmethod
    def _split(shift):
        """The whole part (rolled) and the fractional part (moved to the detector) of a shift."""
        whole = tuple(int(round(v)) for v in shift)
        return whole, tuple(v - w for v, w in zip(shift, whole))

    def _detector_shift(self, s, angles, shift):
        """Per-view channel offsets and the row offset that move series s's projections as a fractional shift of its
        volume (rows, cols, slices) would."""
        _, frac = self._split(shift)
        if not any(frac[:2]) and not frac[2]:
            return None, 0.0
        if self._dirs[s] is None:
            self._dirs[s] = detector_directions(angles)
        d_rows, d_cols = self._dirs[s]
        return frac[0] * d_rows + frac[1] * d_cols, frac[2]

    @staticmethod
    def _rotation(rot, device):
        """The 3 x 3 rotation matrix (float32) for a rotation vector rot in degrees."""
        from .geometry import rotation_matrix
        return torch.as_tensor(rotation_matrix(rot)).to(device, torch.float32)

    @staticmethod
    def _warp(v, shift, rot):
        """v (n, n, n, Q) -> its rotation by rot (degrees) about the grid's centre, then shift, by trilinear interpolation."""
        n = v.shape[0]; c = (n - 1) / 2
        R = MultiProjector._rotation(rot, v.device)
        ax = torch.arange(n, device=v.device, dtype=torch.float32) - c
        sh = torch.tensor(shift, device=v.device, dtype=torch.float32)
        src = v.permute(3, 0, 1, 2)[None]
        out = torch.empty_like(v, memory_format=torch.contiguous_format)    # (n, n, n, Q), filled a slab at a time
        for i0 in range(0, n, WARP_SLAB):                 # the sampling grid a slab of planes at a time (memory)
            P = torch.stack(torch.meshgrid(ax[i0:i0 + WARP_SLAB], ax, ax, indexing='ij'), -1)
            g = (2 * (P @ R.T + c - sh) / (n - 1) - 1).flip(-1)
            out[i0:i0 + WARP_SLAB] = torch.nn.functional.grid_sample(src, g[None], mode='bilinear', padding_mode='zeros',
                                                                     align_corners=True)[0].permute(1, 2, 3, 0)
        return out

    @staticmethod
    def _warp_adjoint(b, rot):
        """The exact adjoint of _warp(v, (0, 0, 0), rot), applied to b (n, n, n, Q). It works a slab of WARP_SLAB
        planes at a time, and each slab's adjoint is taken only on the box of voxels that the slab's samples reach. Use
        it in place of differentiating _warp, which holds several volume-sized arrays at once."""
        n, Q = b.shape[0], b.shape[-1]; c = (n - 1) / 2
        R = MultiProjector._rotation(rot, b.device)
        ax = torch.arange(n, device=b.device, dtype=torch.float32) - c
        out = torch.zeros_like(b)
        dst, gb = out.permute(3, 0, 1, 2), b.permute(3, 0, 1, 2)
        for i0 in range(0, n, WARP_SLAB):
            P = torch.stack(torch.meshgrid(ax[i0:i0 + WARP_SLAB], ax, ax, indexing='ij'), -1)
            idx = P @ R.T + c                                           # the samples' positions in voxels
            # The box holds every voxel that a sample's interpolation uses (one voxel of margin), cut to the grid.
            lo = [min(max(int(math.floor(float(idx[..., d].min()))) - 1, 0), n - 2) for d in range(3)]
            hi = [max(min(int(math.ceil(float(idx[..., d].max()))) + 1, n - 1), lo[d] + 1) for d in range(3)]
            m = torch.tensor([h - l for l, h in zip(lo, hi)], device=b.device, dtype=torch.float32)
            g = (2 * (idx - torch.tensor(lo, device=b.device, dtype=torch.float32)) / m - 1).flip(-1)
            z = torch.zeros(1, Q, *[h - l + 1 for l, h in zip(lo, hi)], device=b.device, dtype=b.dtype,
                            requires_grad=True)
            with torch.enable_grad():
                y = torch.nn.functional.grid_sample(z, g[None], mode='bilinear', padding_mode='zeros', align_corners=True)
                gz = torch.autograd.grad(y, z, gb[:, i0:i0 + WARP_SLAB][None])[0][0]
            dst[:, lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] += gz
            del y, gz, z
        return out

    @staticmethod
    def _to_series(vols, tr):
        """The series' volume: permuted, flipped, rotated, and rolled by the whole part of the shift (the fractional
        part is applied by the series' projector)."""
        perm, signs, shift, rot = tr
        v = vols.permute(*perm, 3)
        flips = [i for i, sg in enumerate(signs) if sg < 0]
        if flips:
            v = v.flip(flips)
        if any(rot):
            v = MultiProjector._warp(v.contiguous(), (0.0, 0.0, 0.0), rot)
        whole, _ = MultiProjector._split(shift)
        if any(whole):
            v = torch.roll(v, whole, (0, 1, 2))
        return v.contiguous()

    @staticmethod
    def _from_series(b, tr):
        perm, signs, shift, rot = tr
        whole, _ = MultiProjector._split(shift)
        if any(whole):
            b = torch.roll(b, tuple(-w for w in whole), (0, 1, 2))
        if any(rot):                                    # the adjoint of the interpolation
            b = MultiProjector._warp_adjoint(b, rot)
        flips = [i for i, sg in enumerate(signs) if sg < 0]
        if flips:
            b = b.flip(flips)
        inv = tuple(int(i) for i in np.argsort(perm))
        return b.permute(*inv, 3)

    def set_mount(self, s, shift=None, rot=None, offset=None):
        """Change series s's mount (shift in voxels, rot in degrees, as in __init__) and its centre-of-rotation offset."""
        (perm, signs, sh, ro), p = self.parts[s]
        tr = (perm, signs, tuple(float(v) for v in (sh if shift is None else shift)),
              tuple(float(v) for v in (ro if rot is None else rot)))
        if offset is not None:
            self.offsets[s] = float(offset)
        self.parts[s] = (tr, p)
        vo, row = self._view_offsets(s, p.angles, tr[2])
        p.set_geometry(self.offsets[s], vo, row)
        ax, ang = self.series[s]
        self.series[s] = ((perm, signs, tr[2], tr[3]), ang)

    def strain_weights(self):
        """(views, 6) weights of the strain components on each view's beam direction (geometry.series_weights), from
        the current mounts and view angles."""
        from .geometry import series_weights
        return series_weights([(tr, p.angles) for tr, p in self.parts])

    def project_series(self, s, vols):
        """Series s's rays for the sample volumes."""
        tr, p = self.parts[s]
        return p.fwd(self._to_series(vols, tr))

    def fwd(self, vols):
        return torch.cat([p.fwd(self._to_series(vols, tr)) for tr, p in self.parts], 0)

    def back(self, rays):
        out = None
        for (tr, p), r in zip(self.parts, torch.split(rays, self.counts, 0)):
            b = self._from_series(p.back(r.contiguous()), tr)                # in the sample frame
            out = b if out is None else out + b
        return out.contiguous()


def _series_transform(ax):
    """A series' (perm, signs, shift, rot), from a beam_geometry.PERMS key or a mount tuple as MultiProjector takes."""
    from .geometry import PERMS
    if isinstance(ax, str):
        return tuple(PERMS[ax]), (1, 1, 1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return (tuple(int(v) for v in ax[0]), tuple(int(v) for v in ax[1]), tuple(float(v) for v in ax[2]),
            tuple(float(v) for v in ax[3]) if len(ax) > 3 else (0.0, 0.0, 0.0))


def frame_displacement(ax, t):
    """The displacement in a series' frame (its rows, cols, slices, in voxels) of the sample volume's content moved by
    t (voxels along the sample volume's axes). ax is a series' axis key or mount, as MultiProjector takes."""
    perm, signs, _, rot = _series_transform(ax)
    w = np.radians(np.asarray(rot, float)); th = float(np.linalg.norm(w))
    k = w / max(th, 1e-30)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K           # MultiProjector._warp's rotation
    tf = np.array([signs[i] * float(t[perm[i]]) for i in range(3)])
    return R.T @ tf


def align_rows(series, factor=1):
    """Move the volume grid by a fraction of a voxel so that every series' detector rows line up with the grid's
    voxel slabs along its rotation axis. Returns the series with their mount shifts changed accordingly, and the move
    t (detector pixels along the sample volume's axes; the fitted volume shows the sample moved by -t).

    Use it when a series' mount shift leaves its rows between two voxel slabs (a fractional row offset near half a
    voxel). The projection then nearly cancels a one-voxel alternation along that series' rotation axis, and least
    squares fills that direction with ringing at sharp faces. series is a list of (axis, angles) as MultiProjector and
    FineProjector take, and factor is the volume grid's refinement (FineProjector's factor; rows line up in fine
    voxels). Rows can be lined up exactly when each series turns about a different sample axis. Otherwise the move is
    the least-squares best. The channel offsets are not changed."""
    trs = [_series_transform(ax) for ax, _ in series]
    A = np.array([[factor * frame_displacement(ax, e)[2] for e in np.eye(3)] for ax, _ in series])
    b = np.array([factor * tr[2][2] for tr in trs])
    best = None
    for ups in np.ndindex(*(2,) * len(trs)):                       # each series' row: the whole number below or above
        target = np.floor(b) + np.array(ups) - b
        t, *_ = np.linalg.lstsq(A, target, rcond=None)
        key = (round(float(np.abs(A @ t - target).max()), 9), float(np.linalg.norm(t)))
        if best is None or key < best[0]:
            best = (key, t)
    t = best[1]
    out = []
    for (ax, ang), tr in zip(series, trs):
        d = frame_displacement(ax, t)
        out.append(((tr[0], tr[1], tuple(float(s + v) for s, v in zip(tr[2], d)), tr[3]), ang))
    return out, t


class FineProjector:
    """A MultiProjector on a volume grid `factor` times finer than the detector: the volume has side factor * n, it is
    projected onto a detector factor times finer, and each detector pixel averages its factor^2 fine pixels, as a
    detector integrates over its pixel area (the phantom generator makes its data the same way). Use it so faces and
    interfaces can sit between the detector's pixel positions without forcing ringing into the densities; it costs
    factor^3 the voxels. Lengths are in units of the detector pixel, as for a MultiProjector of side n. Mount shifts
    (voxels of n) and channel offsets (detector pixels) are given as for a MultiProjector of side n, also to
    set_mount and in parts, so TomoFit.mount_step works on it. view_extra and view_angle_extra: per series, each view's
    own channel offset (detector pixels) and angle offset (radians), as for a MultiProjector. one_model_views is passed
    to each series' Projector, and it is on by default. It applies only to views with their own channel
    offsets.
    sub_rays=True returns the rays of every fine detector pixel instead of each detector pixel's mean: factor^2 rays
    per detector pixel, stored one after the other (view, row, column, then the fine row and column inside the pixel),
    in detector pixels. TomoFit.set_transmission_average uses it, so that the model can average each detector pixel's
    transmission over its fine pixels. It is off by default."""

    def __init__(self, n, series, Q, channel_offsets=None, ror_mask=True, factor=2, view_extra=None, view_angle_extra=None,
                 one_model_views=True, sub_rays=False):
        self.one_model_views = bool(one_model_views)
        self.sub_rays = bool(sub_rays)
        self.n_det, self.factor, self.Q = n, int(factor), Q
        self.series, self.ror_mask = list(series), ror_mask
        self.offsets = [float(o) for o in (channel_offsets or [0.0] * len(self.series))]
        self.view_extra = [np.zeros(len(ang)) if view_extra is None or view_extra[k] is None else np.asarray(view_extra[k], float)
                           for k, (_, ang) in enumerate(self.series)]
        self.view_angle_extra = [np.zeros(len(ang)) if view_angle_extra is None or view_angle_extra[k] is None
                                 else np.asarray(view_angle_extra[k], float) for k, (_, ang) in enumerate(self.series)]
        f = self.factor
        fine_series = []
        for ax, ang in self.series:
            if isinstance(ax, str):
                fine_series.append((ax, ang))
            else:
                tr = (ax[0], ax[1], tuple(float(v) * f for v in ax[2])) + ((tuple(ax[3]),) if len(ax) > 3 else ())
                fine_series.append((tr, ang))
        self.inner = MultiProjector(f * n, fine_series, Q, [o * f for o in self.offsets], ror_mask,
                                    [e * f for e in self.view_extra], self.view_angle_extra, self.one_model_views)
        self.n = f * n                                       # the volume's side
        self.V = self.inner.V
        g = f * f if self.sub_rays else 1                    # the rays per detector pixel
        self.rays_per_view = n * n * g
        self.counts = [c // f ** 2 * g for c in self.inner.counts]

    def with_q(self, Q):
        if Q == self.Q:
            return self
        args = (self.n_det, self.series, Q, self.offsets, self.ror_mask, self.factor, self.view_extra,
                self.view_angle_extra, self.one_model_views, self.sub_rays)
        return _with_q_cached(self, Q, args, lambda: FineProjector(*args))

    def with_sub_rays(self, on):
        """Returns this projector with sub_rays set to on. It returns the projector itself when sub_rays is already on."""
        if bool(on) == self.sub_rays:
            return self
        return FineProjector(self.n_det, self.series, self.Q, self.offsets, self.ror_mask, self.factor, self.view_extra,
                             self.view_angle_extra, self.one_model_views, bool(on))

    def _pool(self, rays):
        """Returns the fine detector's rays (views x (f n)^2, Q), given in fine-voxel lengths, as this projector returns
        them, in detector pixels. By default each detector pixel gets the mean of its fine pixels. With sub_rays each
        fine pixel is kept, in pixel order."""
        n, f, q = self.n_det, self.factor, rays.shape[-1]
        r = rays.reshape(-1, n, f, n, f, q)
        if self.sub_rays:
            return r.permute(0, 1, 3, 2, 4, 5).reshape(-1, q) / f
        return r.mean((2, 4)).reshape(-1, q) / f

    def _unpool(self, rays):
        """Returns the adjoint of _pool: it spreads rays, as this projector returns them, back over the fine detector's
        rays."""
        n, f, q = self.n_det, self.factor, rays.shape[-1]
        if self.sub_rays:
            r = rays.reshape(-1, n, n, f, f, q).permute(0, 1, 3, 2, 4, 5) / f
        else:
            r = rays.reshape(-1, n, 1, n, 1, q).expand(-1, n, f, n, f, q) / f ** 3
        return r.reshape(-1, q).contiguous()

    def set_view_angles(self, s, extra):
        """Set each view's own angle offset in series s (radians)."""
        self.view_angle_extra[s] = np.asarray(extra, float)
        self.inner.set_view_angles(s, self.view_angle_extra[s])

    def strain_weights(self):
        """(views, 6) weights of the strain components on each view's beam direction, as MultiProjector.strain_weights."""
        return self.inner.strain_weights()

    def set_view_offsets(self, s, offsets):
        """Set each view's own channel offset in series s (detector pixels)."""
        self.view_extra[s] = np.asarray(offsets, float)
        self.inner.set_view_offsets(s, self.view_extra[s] * self.factor)

    @property
    def parts(self):
        """Each series' mount and projector, with the shifts in voxels of n, as a MultiProjector of side n gives them."""
        f = self.factor
        return [((tr[0], tr[1], tuple(v / f for v in tr[2]), tr[3]), p) for tr, p in self.inner.parts]

    def set_mount(self, s, shift=None, rot=None, offset=None):
        """Changes series s's mount (shift in voxels of n, rot in degrees) and its centre-of-rotation offset (detector
        pixels), as MultiProjector.set_mount does."""
        f = self.factor
        self.inner.set_mount(s, shift=None if shift is None else [float(v) * f for v in shift], rot=rot,
                             offset=None if offset is None else float(offset) * f)
        if offset is not None:
            self.offsets[s] = float(offset)
        (perm, signs, sh, ro), _ = self.parts[s]
        self.series[s] = ((perm, signs, sh, ro), self.series[s][1])

    def project_series(self, s, vols):
        """Returns series s's rays (detector pixels) for the sample volumes on the fine grid."""
        return self._pool(self.inner.project_series(s, vols))

    def fwd(self, vols):
        return self._pool(self.inner.fwd(vols))                                       # inner: (views N N, Q)

    def back(self, rays):
        return self.inner.back(self._unpool(rays))


class DetectorSubRays(FineProjector):
    """A MultiProjector's volume grid (side n, the detector grid) whose rays are each detector pixel's factor^2 sub-pixel
    rays: the rays through the native pixels that the data's binning joined (factor = the binning), through the same
    voxels. TomoFit.set_transmission_average(factor) uses it on the detector grid, so that the model averages the
    transmission over the native pixels as the binned data do. Its rays come from a MultiProjector of side n whose
    detector is factor times finer (MultiProjector sub), so no finer copy of the volume is made. A mount's rotation
    therefore interpolates the volume on its own grid. Mount shifts, channel offsets and view offsets are given as for
    a MultiProjector of side n. sub_rays=False gives each detector pixel's mean path. The projections cost about
    factor^2 as much as the MultiProjector's."""

    def __init__(self, n, series, Q, channel_offsets=None, ror_mask=True, factor=2, view_extra=None,
                 view_angle_extra=None, one_model_views=True, sub_rays=True):
        self.one_model_views = bool(one_model_views)
        self.sub_rays = bool(sub_rays)
        self.n_det, self.factor, self.Q = n, int(factor), Q
        self.series, self.ror_mask = list(series), ror_mask
        self.offsets = [float(o) for o in (channel_offsets or [0.0] * len(self.series))]
        self.inner = MultiProjector(n, self.series, Q, self.offsets, ror_mask, view_extra, view_angle_extra,
                                    self.one_model_views, sub=self.factor)
        self.view_extra, self.view_angle_extra = self.inner.view_extra, self.inner.view_angle_extra
        self.n = n                                           # the volume's side: the detector grid's
        self.V = self.inner.V
        f = self.factor
        g = f * f if self.sub_rays else 1                    # the rays per detector pixel
        self.rays_per_view = n * n * g
        self.counts = [c // f ** 2 * g for c in self.inner.counts]

    @classmethod
    def from_multi(cls, proj, factor):
        """Returns the DetectorSubRays of a MultiProjector proj (its mounts, offsets and view offsets) for the binning
        factor."""
        return cls(proj.n, proj.series, proj.Q, proj.offsets, proj.ror_mask, factor, proj.view_extra,
                   proj.view_angle_extra, proj.one_model_views, True)

    def with_q(self, Q):
        if Q == self.Q:
            return self
        args = (self.n_det, self.series, Q, self.offsets, self.ror_mask, self.factor, self.view_extra,
                self.view_angle_extra, self.one_model_views, self.sub_rays)
        return _with_q_cached(self, Q, args, lambda: DetectorSubRays(*args))

    def with_sub_rays(self, on):
        if bool(on) == self.sub_rays:
            return self
        return DetectorSubRays(self.n_det, self.series, self.Q, self.offsets, self.ror_mask, self.factor,
                               self.view_extra, self.view_angle_extra, self.one_model_views, bool(on))

    def _pool(self, rays):
        """Returns the rays (views x n^2 x factor^2, Q) of the fine detector, which this projector returns in voxels,
        as each detector pixel's mean, or with sub_rays every fine pixel in pixel order."""
        n, f, q = self.n_det, self.factor, rays.shape[-1]
        r = rays.reshape(-1, n, f, n, f, q)
        if self.sub_rays:
            return r.permute(0, 1, 3, 2, 4, 5).reshape(-1, q)
        return r.mean((2, 4)).reshape(-1, q)

    def _unpool(self, rays):
        """Returns the adjoint of _pool."""
        n, f, q = self.n_det, self.factor, rays.shape[-1]
        if self.sub_rays:
            r = rays.reshape(-1, n, n, f, f, q).permute(0, 1, 3, 2, 4, 5)
        else:
            r = rays.reshape(-1, n, 1, n, 1, q).expand(-1, n, f, n, f, q) / f ** 2
        return r.reshape(-1, q).contiguous()

    @property
    def parts(self):
        """Each series' mount and projector, as a MultiProjector of side n gives them."""
        return self.inner.parts

    def set_mount(self, s, shift=None, rot=None, offset=None):
        """Changes series s's mount and its centre-of-rotation offset, as MultiProjector.set_mount does."""
        self.inner.set_mount(s, shift=shift, rot=rot, offset=offset)
        if offset is not None:
            self.offsets[s] = float(offset)
        self.series[s] = self.inner.series[s]

    def set_view_offsets(self, s, offsets):
        """Set each view's own channel offset in series s (detector pixels)."""
        self.inner.set_view_offsets(s, offsets)


def _geometry_key(proj):
    """Returns a value that describes the geometry of proj, a Projector, MultiProjector or FineProjector. The value
    covers the view angles, the detector offsets and the mounts. Two projectors with equal values give equal
    projections. TomoFit.refresh_spread uses it to tell whether the geometry has changed. A RayTraced (raytrace.py)
    gives its own value."""
    if hasattr(proj, 'geometry_key'):                                             # a RayTraced
        return proj.geometry_key()
    if hasattr(proj, 'inner'):                                                    # a FineProjector
        return ('fine', proj.factor, getattr(proj, 'sub_rays', False), _geometry_key(proj.inner))
    if hasattr(proj, 'parts'):                                                    # a MultiProjector
        return tuple((tr, _geometry_key(p)) for tr, p in proj.parts)
    vo = None if proj.view_offsets is None else proj.view_offsets.tobytes()
    return (proj.n, proj.kind, proj.angles.tobytes(), proj.channel_offset, vo, proj.row_offset, bool(proj.ror_mask),
            getattr(proj, 'sub', 1))


def _single_view_ops(proj, v, Q):
    """Returns two functions for view v (counted over all series) of proj, a Projector, MultiProjector or
    FineProjector, with Q stacked volumes. The first projects volumes (n, n, n, Q) to that view's rays (rays per view,
    Q), as proj.fwd's rows of view v would be. The second is its adjoint. TomoFit.edge_levels uses them, because each
    view projects volumes of its own. A RayTraced (raytrace.py) gives its own functions."""
    if hasattr(proj, 'view_ops'):                                                 # a RayTraced
        return proj.view_ops(v, Q)
    if hasattr(proj, 'inner'):                                                    # a FineProjector or DetectorSubRays
        fwd_i, back_i = _single_view_ops(proj.inner, v, Q)
        return (lambda vols: proj._pool(fwd_i(vols))), (lambda rays: back_i(proj._unpool(rays)))
    if hasattr(proj, 'parts'):                                                    # a MultiProjector
        for tr, p in proj.parts:
            if v < p.V:
                fwd_p, back_p = _single_view_ops(p, v, Q)
                return (lambda vols: fwd_p(MultiProjector._to_series(vols, tr)),
                        lambda rays: MultiProjector._from_series(back_p(rays), tr).contiguous())
            v -= p.V
        raise IndexError('view out of range')
    vo = None if proj.view_offsets is None else proj.view_offsets[v:v + 1]
    sub = Projector(proj.n, proj.angles[v:v + 1], Q, proj.channel_offset, proj.ror_mask, vo, proj.row_offset,
                    proj.one_model_views, getattr(proj, 'sub', 1))
    return sub.fwd, sub.back


def _spread_monomials(C, order):
    """Returns the distinct products of order strain components out of C, as a list of index tuples (c <= d <= ...),
    and the multiplicity of each product, which is the number of orderings of its indices. TomoFit.refresh_spread
    projects these products. The beam strain's power (sum_c w_c E_c)^order is the sum over the products of the
    multiplicity times w_c w_d ... times E_c E_d ...."""
    tuples = _sorted_tuples(C, order)
    mult = [math.factorial(order) / math.prod(math.factorial(cs.count(c)) for c in set(cs)) for cs in tuples]
    return tuples, mult


def _sorted_tuples(C, order, start=0):
    """Returns the nondecreasing index tuples of length order with entries in start..C-1."""
    if order == 0:
        return [()]
    return [(c,) + rest for c in range(start, C) for rest in _sorted_tuples(C, order - 1, c)]


def _weight_product(w, cs, k):
    """Returns k w_c w_d ... (rays,) for the view weights w (rays, C) and the index tuple cs. The factors are multiplied
    from the left, so a pair gives the same rounding as (k w_c) w_d."""
    out = k * w[:, cs[0]]
    for c in cs[1:]:
        out = out * w[:, c]
    return out


def _series_parts(tf, device):
    """Yields (rows, project) for each part of the rays of the fit tf. project maps float64 volumes (n, n, n, Q) to
    those rays (rows' count, Q) in float64. A RayTraced projector projects with a float64 copy of each series' matrix,
    made when its part is reached. Another projector projects in its own precision, with a warning."""
    proj = tf.proj
    if hasattr(proj, '_entry') and hasattr(proj, '_columns') and not getattr(proj, '_tangent', False):
        n, cols, start = proj._mp.n, proj._columns(device), 0
        for s, count in enumerate(proj.counts):
            A = proj._entry(s, device)[0].to(torch.float64)

            def project(vols, A=A):
                X = vols.reshape(n ** 3, -1)
                return A @ (X if cols is None else X[cols])
            yield slice(start, start + int(count)), project
            start += int(count)
        return
    _warn_once(tf, 'mix_float32', 'TomoFit.edge_mix: the fit\'s projector is not a RayTraced, so the rays\' moments '
               'come from its float32 projections. The fourth moment then loses precision on rays whose spread is '
               'small against their mean strain. Use a RayTraced projector (raytrace.py) for float64 moments.')
    yield slice(None), (lambda vols: proj.with_q(vols.shape[-1]).fwd(vols.float()).double())


def _trace_terms(tr, M, w, cs, k):
    """Adds the projection M (rays, R) of the product of the strain components cs (one or two) to the trace's sums tr
    (3, rays, R) of ray_moments. The sums are of the trace, of its product with the strain along the beam, and of its
    square. w (rays, C) holds the rays' view weights, and k is the product's multiplicity."""
    if len(cs) == 1:
        if cs[0] < NORMALS:
            tr[0] += M
        return
    if len(cs) != 2:
        return
    na, nb = float(cs[0] < NORMALS), float(cs[1] < NORMALS)
    if na or nb:
        tr[1] += M * (0.5 * k * (w[:, cs[0]] * nb + w[:, cs[1]] * na))[:, None]
        tr[2] += M * (k * na * nb)


def ray_moments(tf, trace=False):
    """Returns each ray's mean, variance, third and fourth central moments of the strain along the beam (rays, R) in
    float64, as a dict, with the mask (rays, R) of the rays that cross material. They come from the fit's volume
    fractions and strain (tf.V, tf.E) through its projector, as TomoFit.refresh_spread's do. The strain is centred on
    its volume-weighted mean before its powers are projected. Each ray's projected volume fraction is projected again
    in float64 for the moments' denominators, because the fit's float32 one would cost the fourth moment its
    precision. With trace, the dict also holds bt, the slope of the regression of each ray's strain trace on its strain
    along the beam, and r2, their squared correlation. The slope is held within the bound that a correlation of one
    sets."""
    fit, V, E, R, C = tf.fit, tf.V, tf.E, tf.R, tf.C
    n = V.shape[0]
    with torch.no_grad():
        Vd = V.double()
        # centre (R, C) is each material's volume-weighted mean strain.
        centre = (Vd[..., None] * E.double()).sum((0, 1, 2)) / Vd.sum((0, 1, 2)).clamp_min(DIV_FLOOR)[:, None]
        Ec = E.double() - centre
        w = tf.w_ray.double()
        W = torch.zeros(tuple(fit.W.shape), dtype=torch.float64, device=fit.W.device)
        terms = [(cs, k, o) for o in range(1, MIX_ORDER + 1) for cs, k in zip(*_spread_monomials(C, o))]
        acc = torch.zeros((MIX_ORDER,) + tuple(W.shape), dtype=torch.float64, device=W.device)
        tr = torch.zeros((3,) + tuple(W.shape), dtype=torch.float64, device=W.device) if trace else None
        for rows, project in _series_parts(tf, V.device):
            W[rows] = project(Vd)
            for i in range(0, len(terms), MIX_MONOMIALS):
                part = terms[i:i + MIX_MONOMIALS]
                vols = torch.stack([Vd * math.prod(Ec[..., c] for c in cs) for cs, _, _ in part], -1)  # (n, n, n, R, k)
                M = project(vols.reshape(n, n, n, R * len(part))).reshape(-1, R, len(part))
                del vols
                for j, (cs, k, o) in enumerate(part):
                    acc[o - 1, rows] += M[:, :, j] * _weight_product(w[rows], cs, k)[:, None]
                    if trace:
                        _trace_terms(tr[:, rows], M[:, :, j], w[rows], cs, k)
                del M
        live = (fit.W > EPS_W_MIN) & (W > EPS_W_MIN)
        m1, m2, m3, m4 = (torch.where(live, a / W.clamp_min(EPS_W_MIN), torch.zeros_like(a)) for a in acc)
        c2 = m2 - m1 ** 2
        c3 = m3 - 3 * m1 * m2 + 2 * m1 ** 3
        c4 = m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4
        mean = torch.where(live, m1 + w @ centre.T, torch.zeros_like(m1))
        out = dict(mean=mean, c2=c2, c3=c3, c4=c4, live=live)
        if trace:
            zero = torch.zeros_like(c2)
            mt, met, mtt = (torch.where(live, a / W.clamp_min(EPS_W_MIN), zero) for a in tr)
            cov = met - m1 * mt
            vt = (mtt - mt ** 2).clamp_min(0)
            spread = live & (c2 > 0)
            bound = (vt / c2.clamp_min(DIV_FLOOR)).sqrt()
            bt = torch.maximum(torch.minimum(cov / c2.clamp_min(DIV_FLOOR), bound), -bound)
            out['bt'] = torch.where(spread, bt, zero)
            out['r2'] = torch.where(spread & (vt > 0), cov * cov / (c2 * vt).clamp_min(DIV_FLOOR), zero).clamp(max=1)
    return out


def _gain_factor(ratio, predicted=None):
    """Returns the factor that TomoFit.damp_rule 'gain' applies to the volume step's damping after an accepted move.
    ratio is the step's gain ratio, or None when the step has none. The factor is 1 at GAIN_NEUTRAL and without a
    ratio. It falls to 1 / DAMP_ACCEPT as the ratio nears 1. It rises to DAMP_REJECT when the full step raised the
    loss by much. predicted is the fall of the loss that the step's quadratic model predicts at the full step, or
    None when it is not known. The factor is DAMP_REJECT when predicted is zero or negative, because the full step
    is then too long by its own model."""
    if predicted is not None and predicted <= 0:
        return DAMP_REJECT
    if ratio is None or math.isnan(ratio):
        return 1.0
    factor = 1.0 - ((ratio - GAIN_NEUTRAL) / (1.0 - GAIN_NEUTRAL)) ** GAIN_POWER
    return min(max(factor, 1.0 / DAMP_ACCEPT), DAMP_REJECT)


def _otsu_threshold(x):
    """Otsu's threshold of the values x: the cut of their histogram (OTSU_BINS bins) that maximizes the variance
    between the two classes."""
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return lo
    h = torch.histc(x.double(), bins=OTSU_BINS, min=lo, max=hi)
    c = lo + (torch.arange(OTSU_BINS, dtype=torch.float64, device=x.device) + 0.5) * (hi - lo) / OTSU_BINS
    w0 = torch.cumsum(h, 0); w1 = w0[-1] - w0
    m0 = torch.cumsum(h * c, 0) / w0.clamp_min(1e-30); m1 = ((h * c).sum() - torch.cumsum(h * c, 0)) / w1.clamp_min(1e-30)
    k = int(torch.argmax(w0 * w1 * (m0 - m1) ** 2))
    return lo + (k + 1) * (hi - lo) / OTSU_BINS


D0_SMOOTH_SD = 5e-5             # d0 field: the standard deviation of its step between neighbouring voxels
D0_RIDGE_SD = 1e-3              # d0 field: its standard deviation about 0 (fixes its level where equilibrium does not)
D0_CG_ITERS = 50                # d0 field: conjugate-gradient iterations of each d0 step
HEIGHT_PRIOR_SD = 0.05           # tabulated edge heights: their relative standard deviation about the table times a scale
TEXTURE_SMOOTH_SD = 0.1          # per-voxel texture: the standard deviation of a coefficient's step between neighbouring voxels
TEXTURE_RIDGE_SD = 1.0           # per-voxel texture: each coefficient's standard deviation about 0 (a random powder)
# per-voxel texture with shape_model 'cubic46': each degree-6 coefficient's standard deviation about 0. It has the value of
# TEXTURE_RIDGE_SD, and it is a separate setting so that the degree-6 part can be held more tightly.
TEXTURE6_RIDGE_SD = 1.0
TEXTURE_CG_ITERS = 20            # per-voxel texture: conjugate-gradient iterations of each texture step
TEXTURE_BLOCK = 1                # per-voxel texture: its grid's spacing in volume voxels (1: one texture per voxel)
TEXTURE_STEP_TRIES = (1.0, 0.5, 0.25, 0.125)   # per-voxel texture: step lengths tried by the line search

class TomoFit:
    """The volume part of the tomographic fit. Per material r: a density volume V (n, n, n, R) and strain volumes E
    (n, n, n, R, C), C = 1 (a scalar dilation, the same in every view) or 6 (the strain tensor, COMPONENTS order xx,
    yy, zz, xy, yz, xz with tensor shears). A view sees the weighted sum w_v . E: weights 1 for C = 1; for C = 6 the
    longitudinal ray transform n . eps . n of its beam direction n (beam_geometry.view_weights). A ray's strain is
    U / W with W = A V and U = sum_k w_k A(V E_k). Priors: a weak Gaussian on E (STRAIN_PRIOR_SD), a smoothness prior
    on E (smooth_sd per neighbour difference), optionally on V (density_smooth), and for C = 6 optionally 3D stress
    equilibrium (elastic: (Young's modulus, Poisson ratio) per material) on the voxels whose six neighbours hold the
    material, with standard deviation EQUILIBRIUM_SD of the divergence of stress / Young's modulus per voxel."""
    _EQ_COMPILED = {}                   # the compiled equilibrium operators (_compiled_eq), one per fit

    def __init__(self, fit, proj, V, E, weights=None, smooth_sd=STRAIN_SMOOTH2_SD, density_smooth=False, elastic=None,
                 eq_sd=EQUILIBRIUM_SD, cg_iters=CG_ITERS, support=False, precond='fft', density_prior='qggmrf',
                 voxel_scale=1.0, traction=True, mask_method='median', mask_freeze=True, fraction=False,
                 eq_stencil='corner', normalize=False, strain_prior='qggmrf', smooth_order=2, inc_sd=None):
        """traction=True (the default) adds traction-free faces to the equilibrium prior: on the voxels at the sample's
        free faces, the traction sigma . n / Young's modulus (n the outward normal) has standard deviation traction_sd;
        a face against another material is bonded and carries no condition. It needs elastic constants. The default
        model is TRACTION_MODEL ('planefit') with TRACTION_SD; see traction_model below for the others.
        smooth_order and smooth_sd: the strain smoothness prior's differences and their standard deviation. The default
        is second differences with STRAIN_SMOOTH2_SD. Give STRAIN_SMOOTH_SD with smooth_order=1.
        density_prior: 'qggmrf' (the default; edge-preserving: Gaussian for small neighbour differences, much weaker
        for large jumps, so sharp interfaces are kept) or 'quadratic' (a Gaussian prior on neighbour differences). voxel_scale: the voxel
        size relative to the grid the prior strengths are set for; the smoothness and equilibrium weights scale with it
        and the weak strain ridge with its cube, as discretized integrals over the volume, so the priors mean the same
        at any binning.
        mask_method: how the material's own voxels are found (for the equilibrium prior's interior and faces, the strain
        recentring and the density prior's scale): 'max' (density above half the maximum; a few overshooting voxels at
        the faces can leave it nearly empty), 'median' (the default: density above MASK_MEDIAN_REL of the typical density), or 'otsu'
        (density above Otsu's threshold of its histogram). mask_freeze=True (the default) computes the mask once,
        from the starting volume, so the objective stays the same from one iteration to the next.
        fraction=True: V is each material's volume fraction, bounded by 0 and VOLUME_FRACTION_MAX (the material's full
        attenuation is carried by its spectrum; see warmup), so a voxel cannot hold more than all of a material; call
        normalize_fractions after each volume step. It removes the density's ringing at faces off the voxel grid, but
        the model error behind the ringing then goes into the strain at the faces, so it is off by default.
        eq_stencil: where the equilibrium prior evaluates div(stress): 'central' (at the voxels, central differences,
        which cannot see a strain that alternates from voxel to voxel) or 'corner' (the default; at the voxel corners, from the
        differences between the voxels on either side, averaged over the four pairs around the corner: it sees
        patterns that alternate along one axis; patterns alternating along two or three axes stay invisible, as the
        hourglass modes of one-point finite elements) or 'both' (the two stencils' residuals together: the corner
        stencil barely sees oblique patterns near the voxel scale, which the central one sees; 2026-11-28) or
        'backward' (at the voxels, backward differences: the transpose of the incompatibility prior's forward
        differences, so that a strain with no incompatibility that is in equilibrium inside and free of traction is
        zero. Use it with strain_prior='inc'. The other stencils leave compatible strains that alternate along two
        or three axes invisible to both priors, and noise then fills them; 2026-12-01)."""
        self.fit = fit
        assert eq_stencil in ('central', 'corner', 'both', 'backward'), eq_stencil
        self.eq_stencil = eq_stencil
        self.v_max = VOLUME_FRACTION_MAX if fraction else float('inf')
        # normalize=True (implied by fraction=True): each volume step ends with normalize_fractions, which fixes the
        # scale that volume fractions and spectra trade (in place of warmup's spectrum pin, anchor_scale)
        self.normalize = bool(normalize) or bool(fraction)
        assert mask_method in ('max', 'median', 'otsu'), mask_method
        self.mask_method, self.mask_freeze, self._mask = mask_method, bool(mask_freeze), None
        assert density_prior in ('quadratic', 'qggmrf'), density_prior
        self.density_prior, self.voxel_scale = density_prior, float(voxel_scale)
        # the volume solves' preconditioner: 'jacobi' (each unknown's diagonal), 'block' (per voxel and material, the
        # inverse of the (1 + C) x (1 + C) block coupling its density and strain components), or 'fft' (Jacobi on the
        # densities; for the strain, the exact inverse of a translation-invariant stand-in for its Hessian block, applied
        # by FFT: use it with the equilibrium prior, whose stiff coupling of neighbouring voxels slows the others), or
        # 'fft_ray' ('fft' with the data's strain block as a function of spatial frequency, from the ray transform's
        # response to an impulse, in place of its average: the data constrain smooth strain far more than fine detail)
        assert precond in ('jacobi', 'block', 'fft', 'fft_ray'), precond
        self.precond = precond
        # fft_compact=True (precond='fft' only) builds the 'fft' preconditioner with less memory and time.  It stores
        # the inverse on half of the spectrum, as real numbers when the priors' Fourier symbol is real.  It gets the
        # data's strain block from one forward projection.  Its output is the default preconditioner's up to rounding.
        # It is on by default, and it applies only to precond fft.
        self.fft_compact = True
        # fft_single=True stores fft_compact's symbol and its inverse in single precision (each block is still
        # inverted in double precision) and applies it with single-precision FFTs. It halves the preconditioner's
        # memory (145 of the 256^3 cube fit's bytes per voxel, q1637) and only preconditions, so the step's solution
        # differs by the conjugate gradients' path alone. Off by default.
        self.fft_single = False
        # texture_ray_half=True stores the per-voxel texture's ray weights (texture_rays) in half precision, which halves
        # their memory.  The weights are averages of the texture coefficients, so they keep about 3 significant
        # digits.  Off by default.
        self.texture_ray_half = False
        # mask_refresh: with mask_freeze, volume_step replaces a frozen mask that no longer matches the volume
        # (refresh_mask). False keeps the first mask for the whole fit.
        self.mask_refresh = True
        # mask_iou_min: refresh_mask replaces a material's frozen mask when it overlaps the current mask (intersection
        # over union) less than this. A lower value replaces only masks that are far off.
        self.mask_iou_min = MASK_IOU_MIN
        # volume_block: the volume fractions are fitted on a grid this many times coarser than the strain's (constant
        # on blocks of volume_block^3 voxels; 1: on the strain's grid). Use it with a fine grid (FineProjector), so
        # that the volume fractions keep the detector's resolution while the strain gets the finer grid. The grid
        # side must be a multiple of it. Only volume_step honours it. Off (1) by default.
        self.volume_block = 1
        # spread_gradient: with edge_spread, the volume step's gradient includes how the rays' strain spread changes with
        # the volumes (_spread_chain). On by default. Off holds the spread fixed in the gradient, as fits before 12-07 did.
        self.spread_gradient = True
        # spread_curvature: with edge_spread and spread_gradient, the volume step's curvature also includes how the rays'
        # strain spread changes with the volumes (_spread_blocks). The step's quadratic model then describes the loss
        # whose spread follows the volumes, as the gradient does. Each conjugate-gradient product then projects 21 more
        # channels per material each way. The uncertainty probes and the pull map use the same curvature. Off by
        # default.
        self.spread_curvature = False
        # spread_trials: with edge_spread, the volume step's line search refreshes the rays' strain spread at every
        # trial. Each trial's loss is then the loss of its volumes, and the chosen move needs no separate check
        # (_spread_check). A trial also refreshes what else follows the volumes and has no path in the gradient: the
        # texture's ray weights, the third cumulant of edge_skew and the traction's fill fractions. None, the
        # default, takes spread_curvature's value.
        self.spread_trials = None
        # damp_rule: how the volume step's damping changes after an accepted move. 'fixed', the default, divides it by
        # DAMP_ACCEPT. 'gain' sets the factor from the gain ratio (GAIN_NEUTRAL, GAIN_POWER), so a step whose model
        # predicted the loss poorly raises the damping. A step whose model predicts no fall of the loss at the full
        # step multiplies the damping by DAMP_REJECT. 'gain' needs trials that give the loss of their volumes, which
        # is the case without edge_spread or with spread_trials. It does not work with hard_equilibrium. joint_step
        # shares the damping and keeps the fixed rule.
        self.damp_rule = 'fixed'
        # support=True: MONSTR's support prior in place of the weak strain ridge (strain held at 0 outside the sample)
        self.support = support
        self.R = fit.M.R
        self.V = V.clone()
        self.E = (E[..., None] if E.dim() == 4 else E).clone()
        self.C = self.E.shape[-1]
        n = V.shape[0]
        w = torch.ones(proj.V, 1, device=V.device) if weights is None else torch.as_tensor(weights, device=V.device, dtype=V.dtype)
        assert w.shape == (proj.V, self.C), (w.shape, proj.V, self.C)
        self.w_ray = w.repeat_interleave(getattr(proj, 'rays_per_view', n * n), 0)  # (P, C): rays are view-major
        self.proj = proj.with_q(self.R * (1 + self.C))
        vs = self.voxel_scale
        self.lam_E = 0.0 if support else vs ** 3 * 0.5 / STRAIN_PRIOR_SD ** 2    # negative log-likelihood scale
        # smooth_order: the strain smoothness prior acts on first differences (1, the default: it costs nothing only for a
        # constant strain) or second differences (2: nothing for a strain that varies linearly, so it flattens smooth
        # gradients much less at the same noise). smooth_sd is the standard deviation of that difference; the weight
        # scales with voxel_scale^(3 - 2 smooth_order), as the continuum prior's on a finer grid.
        assert smooth_order in DIFFERENCE_STENCILS, smooth_order
        self.smooth_order = smooth_order
        self.smooth_E = 0.0 if smooth_sd is None else self._smooth_vs() / smooth_sd ** 2
        # strain_prior: 'quadratic' (a Gaussian prior on neighbour differences) or 'qggmrf' (edge-preserving: the same for
        # differences well below smooth_sd, much weaker for larger jumps, so the strain may jump at material boundaries
        # and inclusion edges; as density_prior='qggmrf' for the volume fractions; the default) or 'inc' (the
        # incompatibility prior in place of the smoothness prior; see inc_sd)
        assert strain_prior in ('quadratic', 'qggmrf', 'inc'), strain_prior
        self.strain_prior = strain_prior
        # inc_sd: the incompatibility prior (incompat.incompatibility). It is the sum, over the rows of inc E whose
        # stencil lies inside the material, of (inc E / inc_sd)^2 / 2, and each shear row counts twice. With free faces
        # and no load, a strain in equilibrium is zero exactly when its incompatibility is zero. So the prior penalizes
        # the source of the residual stress, and it leaves the elastic response free. strain_prior='inc' uses it in
        # place of the smoothness prior, with inc_sd INC_SD by default. With another strain_prior, a given inc_sd adds
        # it to the smoothness prior. Its weight scales with voxel_scale^-1, as the second-order smoothness prior's.
        if strain_prior == 'inc':
            self.smooth_E = 0.0
            inc_sd = INC_SD if inc_sd is None else inc_sd
        self.inc_sd = inc_sd
        self.inc_w = 0.0 if inc_sd is None else self.voxel_scale ** -1 / float(inc_sd) ** 2
        self._inc_cache = None
        # the strain q-GGMRF's exponent q and threshold T (in units of smooth_sd); a smaller q or T lets the strain jump
        # more easily. Set them after construction to change them.
        self.strain_q, self.strain_T = QGGMRF_Q, QGGMRF_T
        # prior_scaling: 'fisher' (the default; each material's strain ridge and smoothness prior
        # scaled by its data's information about its strain relative to the best-measured material's, to the power
        # prior_scaling_power, so a weakly measured material is not overruled by the priors; measured at the first
        # volume step, then held) or 'fixed' (every material's strain ridge and smoothness prior alike). The
        # equilibrium and traction priors are not scaled: they state physics.
        self.prior_scaling, self.prior_scale = 'fisher', None
        # 'evidence' estimates the scales from the data instead (evidence_update); request_uncertainty(n) has the next
        # volume step estimate each strain unknown's standard deviation (strain_sd)
        self._uncertainty_probes, self.strain_sd, self.last_evidence = 0, None, None
        # prior_scaling_power: with 'fisher', each scale is the information ratio to this power (1: proportional; between
        # 0 and 1 a partial correction). probe_cg_iters and evidence_every: the probes' solve length and the evidence
        # update's interval (the trace in the evidence needs near-exact solves; see EVIDENCE_CG_ITERS)
        self.prior_scaling_power, self.probe_cg_iters, self.evidence_every = PRIOR_SCALING_POWER, EVIDENCE_CG_ITERS, EVIDENCE_EVERY
        # probe_cg_iters may be a list: the uncertainty map is then made at each solve length, with the same probes
        # (strain_sd_by_iters, probe_cost_by_iters; strain_sd is the last)
        # density smoothness, per material: 1 / sd^2 with sd = DENSITY_SMOOTH_REL x the median density over the
        # voxels above half the material's maximum
        self.smooth_V = torch.zeros(self.R, device=V.device, dtype=V.dtype)
        self.sigma_V = torch.full((self.R,), float('inf'), device=V.device, dtype=V.dtype)
        self.density_typ, self.density_rel = None, None     # each material's median density, and the relative SD
        if density_smooth:
            own = self.material_voxels(V)
            self.density_typ = []
            for r in range(self.R):
                v = V[..., r]; typ = v[own[..., r]].median() if bool(own[..., r].any()) else torch.ones(())
                self.density_typ.append(typ)
                self.sigma_V[r] = float(DENSITY_SMOOTH_REL * typ)
                self.smooth_V[r] = vs / float(DENSITY_SMOOTH_REL * typ) ** 2
            self.density_rel = DENSITY_SMOOTH_REL
        self.elastic = elastic if (elastic is not None and self.C == 6) else None
        self.traction = bool(traction) and self.elastic is not None
        self.eq_w = vs / eq_sd ** 2
        self.eq_sd, self.smooth_sd = eq_sd, smooth_sd
        # the traction-free faces' model: traction_model 'axis' (the stress times the axis normal at the centre of each
        # voxel with an empty neighbour) or 'normal' (the normal from the volume fraction's gradient, and the traction
        # carried from the voxel centre to the surface, placed by the voxel's fill fraction) or 'aligned' ('axis' on the
        # faces whose surface normal is within TRACTION_ALIGN_COS of their axis, none elsewhere) or 'planefit' ('normal'
        # with the normal from local plane fits to the sample's exposed voxel faces, as in MONSTR) or 'cutcell' (the stress
        # flux through the open parts of each boundary voxel's faces must sum to zero, since the free surface carries
        # none; a plane cut by the plane-fit normal and the voxel's fill fraction gives the open parts); traction_sd None (the
        # equilibrium prior's), 'grid' (TRACTION_OFFSET x smooth_sd: the error of a face off the true surface) or a
        # number, or 'curvature' (per surface voxel: the stress RMS on the material's surface voxels times TRACTION_FLAT_REL
        # plus TRACTION_CURV_REL times the surface's curvature there, never below the equilibrium prior's; with the
        # 'normal', 'planefit' and 'cutcell' models). Use 'grid' or 'normal' when the surfaces are not on the voxel faces
        # (curved or oblique faces). The defaults are TRACTION_MODEL and TRACTION_SD.
        self.traction_model, self.traction_sd = TRACTION_MODEL, TRACTION_SD
        # hard_equilibrium=True keeps the strain exactly in equilibrium (and, with traction, free of traction on the free
        # faces): each volume step's strain update is projected onto the null space of the equilibrium residual. Use it
        # when the data leave strain components undetermined that the soft equilibrium prior cannot pin. Set it after
        # construction; it needs elastic constants and no d0 field.
        self.hard_equilibrium = False
        self._wts = None
        # hold_strain=True keeps the strain where it is (the volume steps move the density only), e.g. for the first
        # iterations, so the spectrum and the density settle before the strain is fitted
        self.hold_strain = False
        self.pull_request = False        # True: the next volume step also computes the pull map (last_pull)
        # log_tries=True makes each volume step record every try of its damping loop in last_tries (see volume_step).
        # A rejected try then costs further passes over the rays.
        self.log_tries = False
        self.last_tries = None
        # hold_volume=True keeps the volume fractions where they are (the volume steps move the strain only), e.g. to
        # test how much of a strain error comes from errors in the volume fractions
        self.hold_volume = False
        self.cg_iters = cg_iters
        self.damp = 1e-3
        self.last_step_se = float('inf')     # the last volume step's RMS in standard errors (_step_se), for a stopping rule
        self.last_line = None                # the last volume step's line search: step length and curvature ratio
        # momentum=True: each volume step searches the plane of its Gauss-Newton step and the previous volume step, with
        # the loss's curvature measured in that plane (use it when successive steps keep one direction, so that the
        # Gauss-Newton step alone converges slowly)
        self.momentum = False
        self._prev_step = None
        # cg_warm=True: each volume step's conjugate-gradient solve starts from the previous volume step (where that
        # lowers the quadratic model) instead of from zero, so a solve cut short is continued by the next one
        self.cg_warm = False
        # zero_mean_step ('full', the default; True or 'deviatoric'; False): each volume step's strain step keeps every material's volume-fraction-weighted mean
        # deviatoric strain where it is (zero after recenter_strain(full=True)), so the step and the zero-mean-stress
        # constraint agree (the isotropic mean stays free, for recentring to move into the lattice parameter; 'full' holds
        # it too, for a fit whose global step fits the lattice parameter);
        # without it, a step that adds a mean strain is undone by the next recentring (2026-10-23, the real cube)
        self.zero_mean_step = 'full'
        self._volume_steps = 0
        self.last_recenter = None            # recenter_strain's removed means: isotropic and per component (strain units)
        self._ray_sym, self._ray_sym_age = None, 0
        # spread_grouped=True makes refresh_spread compute the same spread with much less memory. Use it for large
        # volumes and many rays. It is on by default, and it applies only with edge_spread.
        self.spread_grouped = True
        # edge_skew=True makes refresh_spread also compute each ray's third central moment of the strain along the beam
        # (fit.eps_k3). The model's edges then carry edge_step's skew term. It applies only with edge_spread. Each
        # refresh then projects 56 more products per material. It is off by default.
        self.edge_skew = False
        # edge_mix=True makes refresh_spread also set each ray's model of its strain along the beam as a two-point
        # distribution plus a Gaussian (fit.eps_mix, a MixSpread), matched to the strain's mean, variance, third and
        # fourth cumulants. The model's spectra then mix the two points' spectra. The model is a distribution, so its
        # spectra stay physical for every ray, which edge_skew's term does not promise. It applies only with
        # edge_spread, and it takes the place of edge_skew's term. Each refresh then projects 209 products per material
        # in float64 (ray_moments). It is off by default.
        self.edge_mix = False
        # edge_mix_trace=True makes each of the two points also move the ray's mean trace, by the point's offset times
        # the slope of the trace's regression on the strain along the beam over the ray's path. It needs the elastic
        # anisotropy (anisotropic). It is off by default.
        self.edge_mix_trace = False
        # edge_mix_fallback is the model of the rays whose two points would lie farther than MIX_REACH standard
        # deviations from their mean: 'gauss' (the Gaussian alone, the default) or 'scale' (spike_and_slab).
        self.edge_mix_fallback = MIX_FALLBACKS[0]
        # edge_levels=L (an int, or True for EDGE_LEVELS) makes eigenstrain_step and stressfn_step use the exact edge
        # model for the data term: each voxel's shifted edge is summed along each ray. Per view, each voxel's density is
        # split linearly between the two strain levels nearest its strain along that view's beam, the split densities
        # are projected per level, and each level has its own spectrum. The volume steps keep the mean-strain model.
        # It is None (off) by default. It needs isotropic elastic constants, no texture field and one process.
        self.edge_levels = None
        # edge_level_range fixes the levels' range (set_level_grid). It is None by default: the range follows the strain.
        self.edge_level_range = None
        # low_memory=True makes the volume step use less GPU memory, for the largest grids. The step's result is the same
        # to rounding, and it takes longer. The strain and the texture's coefficients are projected VOLUME_PROJ_CHANNELS
        # channels at a time. The prior's curvature weights are computed again each time they are used, one axis at a
        # time. The 'fft' preconditioner's symbol is kept in host memory. It is False by default.
        self.low_memory = False
        self.sync()

    # ---- projections
    def _fwd(self, V, VE, trace=False):
        """W (P, R) and the view-weighted U (P, R) from a density-like and a (density x strain)-like volume; with
        trace=True also the projected trace Ut (P, R) (elastic anisotropy: each reflection's strain depends on it)."""
        n, R, C = V.shape[0], self.R, self.C
        if getattr(self, 'low_memory', False):
            VEf = VE.reshape(n, n, n, R * C)
            W = self.proj.with_q(R).fwd(V.contiguous())
            S = torch.cat([self.proj.with_q(min(VOLUME_PROJ_CHANNELS, R * C - j0)).fwd(VEf[..., j0:j0 + VOLUME_PROJ_CHANNELS].contiguous())
                           for j0 in range(0, R * C, VOLUME_PROJ_CHANNELS)], 1).reshape(-1, R, C)
        else:
            out = self.proj.fwd(torch.cat([V, VE.reshape(n, n, n, R * C)], -1))
            W, S = out[:, :R], out[:, R:].reshape(-1, R, C)
        U = (S * self.w_ray[:, None, :]).sum(-1)
        return (W, U, S[..., :3].sum(-1)) if trace else (W, U)

    def _back(self, gW, gU, gT=None):
        """The adjoint of _fwd: volumes (n, n, n, R) and (n, n, n, R, C); gT the gradient with respect to the
        projected trace, or None."""
        P, R, C = gW.shape[0], self.R, self.C
        gS = gU[:, :, None] * self.w_ray[:, None, :]
        if gT is not None:
            gS = gS + gT[:, :, None] * torch.as_tensor([1.0] * 3 + [0.0] * (C - 3), device=gT.device, dtype=gT.dtype)
        if getattr(self, 'low_memory', False):
            gS = gS.reshape(P, R * C)
            bW = self.proj.with_q(R).back(gW.contiguous())
            bS = torch.empty(*bW.shape[:3], R * C, device=bW.device, dtype=bW.dtype)
            for j0 in range(0, R * C, VOLUME_PROJ_CHANNELS):
                g = gS[:, j0:j0 + VOLUME_PROJ_CHANNELS].contiguous()
                bS[..., j0:j0 + g.shape[1]] = self.proj.with_q(g.shape[1]).back(g)
            return bW, bS.reshape(*bW.shape[:3], R, C)
        b = self.proj.back(torch.cat([gW, gS.reshape(P, R * C)], 1))
        return b[..., :R], b[..., R:].reshape(*b.shape[:3], R, C)

    @property
    def anisotropic(self):
        """True when a material's reflections see their own lattice strains (model.Hybrid2.set_dec)."""
        return self.C >= 3 and any("alpha" in m for m in self.fit.M.mats)

    def set_texture_basis(self, k):
        """A smooth texture field (shape_model 'cubic4', Hybrid2 texture_basis = k^3): each coefficient is a tensor
        product of Bernstein polynomials of degree k - 1 along each axis of the volume. The basis sums to 1 in every voxel,
        so a field lies between its smallest and largest coefficient, and k = 1 is the global texture."""
        n = self.V.shape[0]
        t = torch.linspace(0, 1, n, device=self.V.device, dtype=torch.float64)
        b1 = torch.stack([math.comb(k - 1, i) * t ** i * (1 - t) ** (k - 1 - i) for i in range(k)], 1)   # (n, k)
        self.tex_basis = torch.einsum('ai,bj,ck->abcijk', b1, b1, b1).reshape(n, n, n, k ** 3).to(self.V.dtype)
        self.sync()

    def set_texture_voxels(self, smooth_sd=TEXTURE_SMOOTH_SD, ridge_sd=TEXTURE_RIDGE_SD, ridge6_sd=TEXTURE6_RIDGE_SD,
                           block=TEXTURE_BLOCK):
        """Per-voxel texture (shape_model 'cubic4' with Hybrid2 texture_basis = 9): each cubic material's 9 degree-4
        coefficients in every voxel, Tx (n, n, n, materials with a cubic texture, 9), starting as a random powder. The
        model's field weights are held at the identity, so each ray's Q is its density-weighted mean coefficients.
        The prior is quadratic: neighbouring voxels differ with standard deviation smooth_sd, and each coefficient has
        standard deviation ridge_sd about 0, which holds the combinations the views cannot see. texture_step updates Tx.
        With shape_model 'cubic46' (Hybrid2 texture_basis = 22), each voxel holds the 9 degree-4 and then the 13 degree-6
        coefficients, and the degree-6 ones have the standard deviation ridge6_sd about 0.
        With block > 1, Tx lives on a grid block times coarser than the volume's: each texture value covers block^3
        voxels, which saves memory on large volumes. The prior is then the prior above of that block-constant field.
        The volume's side must be a multiple of block."""
        fit = self.fit; M = fit.M
        nc = getattr(M, 'n_tex', 9)
        if nc == 0 or M.tex_nb != nc:
            raise ValueError(f'per-voxel texture needs a view-dependent texture model with texture_basis = {nc or 9}')
        eye = torch.eye(nc, dtype=torch.float64, device=fit.g.device).reshape(-1)
        for r in range(M.R):
            x0, x1 = M.slices[r]['x']
            fit.g[x0:x1] = eye; M.lb[x0:x1] = eye.to(M.lb.device); M.ub[x0:x1] = eye.to(M.ub.device)
        self.tex_r = [r for r in range(M.R) if float(M.mats[r]['k4'].abs().max()) > 0]
        n = self.V.shape[0]; block = int(block)
        if block < 1 or n % block:
            raise ValueError(f'set_texture_voxels: block {block} does not divide the volume side {n}')
        self.tex_block = block; nb = n // block
        self.Tx = torch.zeros(nb, nb, nb, len(self.tex_r), nc, device=self.V.device, dtype=self.V.dtype)
        self.tex_smooth_sd, self.tex_ridge_sd = float(smooth_sd), float(ridge_sd)
        self.tex_ridge6_sd = float(ridge6_sd)
        self.sync()

    def texture_fine(self, X):
        """Returns the per-voxel texture X (on the texture's grid, see set_texture_voxels) on the volume's grid: each
        texture value repeated over its block of voxels. X itself when the texture has one value per voxel."""
        b = getattr(self, 'tex_block', 1)
        if b == 1:
            return X
        return X.repeat_interleave(b, 0).repeat_interleave(b, 1).repeat_interleave(b, 2)

    def _texture_coarse(self, Y):
        """The adjoint of texture_fine: Y (on the volume's grid) summed over each texture block."""
        b = getattr(self, 'tex_block', 1)
        if b == 1:
            return Y
        n = Y.shape[0] // b
        return Y.reshape(n, b, n, b, n, b, *Y.shape[3:]).sum((1, 3, 5))

    def texture_rays(self, V, Tx, W):
        """Per material, each ray's density-weighted mean texture coefficients (P, 9): projection(V_r Tx_r) /
        projection(V_r); zeros for materials without a cubic texture and where a ray misses the material. Tx is on the
        texture's grid (set_texture_voxels).  The weights are in half precision with texture_ray_half."""
        nt = len(self.tex_r); P = W.shape[0]; nc = Tx.shape[-1]          # nc: 9 coefficients, or 22 with 'cubic46'
        dt = torch.float16 if getattr(self, 'texture_ray_half', False) else W.dtype
        out = [torch.zeros(P, nc, device=W.device, dtype=dt) for _ in range(W.shape[1])]
        if nt == 0:
            return out
        k = VOLUME_PROJ_CHANNELS if getattr(self, 'low_memory', False) else TEXTURE_PROJ_CHANNELS
        for i, r in enumerate(self.tex_r):
            Wr = W[:, r:r + 1]; hit = Wr > EPS_W_MIN; Wc = Wr.clamp_min(EPS_W_MIN)
            for j0 in range(0, nc, k):                             # each group of coefficients made fine on its own
                U = self._texture_fwd(V[..., r], Tx[..., i, j0:j0 + k])
                out[r][:, j0:j0 + k] = torch.where(hit, U / Wc, torch.zeros_like(Wc))
        return out

    def _texture_fwd(self, v, X):
        """Returns the projection (P, nc) of v (n, n, n) times each texture coefficient of X (on the texture's grid),
        TEXTURE_PROJ_CHANNELS coefficients at a time (VOLUME_PROJ_CHANNELS with low_memory), so that no array of all
        coefficients on the volume's grid is made."""
        nc = X.shape[-1]; cols = []
        k = VOLUME_PROJ_CHANNELS if getattr(self, 'low_memory', False) else TEXTURE_PROJ_CHANNELS
        for j0 in range(0, nc, k):
            Xj = X[..., j0:j0 + k]
            cols.append(self.proj.with_q(Xj.shape[-1]).fwd(v[..., None] * self.texture_fine(Xj)))
        return torch.cat(cols, 1)

    def _texture_back(self, v, Y):
        """The adjoint of _texture_fwd (texture's grid): Y (P, nc) back-projected, times v, summed over each texture
        block, TEXTURE_PROJ_CHANNELS coefficients at a time (VOLUME_PROJ_CHANNELS with low_memory)."""
        nc = Y.shape[-1]; parts = []
        k = VOLUME_PROJ_CHANNELS if getattr(self, 'low_memory', False) else TEXTURE_PROJ_CHANNELS
        for j0 in range(0, nc, k):
            Yj = Y[:, j0:j0 + k]
            parts.append(self._texture_coarse(self.proj.with_q(Yj.shape[-1]).back(Yj.contiguous()) * v[..., None]))
        return torch.cat(parts, -1)

    def set_texture_global(self, degrees):
        """Holds the per-voxel texture's coefficients of the given degrees (for example (8,) with shape_model
        'cubic468') the same in every voxel: those degrees describe the sample-mean texture only, and the other degrees
        vary per voxel. Their ridge applies once to the shared values, not once per voxel, and they have no
        smoothness term. An empty tuple (the default state) lets every degree vary. Call it after set_texture_voxels."""
        from .model import texture_blocks, TEXTURE_DEGREES
        M = self.fit.M
        degs = TEXTURE_DEGREES[M.shape_model]
        if any(d not in degs for d in degrees):
            raise ValueError(f'set_texture_global: degrees {degrees} not in the model\'s {degs}')
        mask = torch.zeros(self.Tx.shape[-1], dtype=torch.bool, device=self.Tx.device)
        for d, (a, b) in zip(degs, texture_blocks(M.shape_model)):
            if d in degrees:
                mask[a:b] = True
        self.tex_global = mask if bool(mask.any()) else None
        self.Tx = self._texture_global_project(self.Tx)
        self.sync()

    def _texture_global_project(self, X):
        """Returns X with the shared degrees' coefficients (set_texture_global) replaced by their mean over the voxels:
        the orthogonal projection onto textures whose shared degrees are the same in every voxel."""
        m = getattr(self, 'tex_global', None)
        if m is None:
            return X
        mean = X.mean((0, 1, 2), keepdim=True).expand_as(X)
        return torch.where(m, mean, X)

    def _texture_ridge_inv(self, X):
        """Each coefficient's ridge weight, 1 / its standard deviation^2, (coefficients,). The shared degrees'
        (set_texture_global) are divided by the number of the volume's voxels, so that their ridge counts once (the
        prior multiplies the ridge by the texture block's voxels)."""
        inv = torch.full((X.shape[-1],), 1.0 / self.tex_ridge_sd ** 2, device=X.device, dtype=torch.float64)
        if X.shape[-1] > CUBIC4_COEFFS:          # cubic46 and higher: the degree-6 and higher coefficients' own ridge
            inv[CUBIC4_COEFFS:] = 1.0 / self.tex_ridge6_sd ** 2
        m = getattr(self, 'tex_global', None)
        if m is not None:
            nvox = float(X.shape[0] * X.shape[1] * X.shape[2]) * getattr(self, 'tex_block', 1) ** 3   # the volume's voxels
            inv = torch.where(m, inv / nvox, inv)
        return inv

    def texture_prior(self, Tx):
        """The per-voxel texture's prior: 0.5 sum (neighbour differences / smooth_sd)^2 + 0.5 sum (Tx / ridge_sd)^2,
        with ridge6_sd for the degree-6 and higher coefficients, summed over the volume's voxels (with a texture block,
        over the block-constant field), and the shared degrees' ridge counted once (set_texture_global)."""
        b = getattr(self, 'tex_block', 1)
        tot = 0.0
        for d in range(3):           # a block-constant field differs only across block faces, each b^2 voxel pairs
            tot = tot + 0.5 * b ** 2 * float((Tx.diff(dim=d).double() ** 2).sum()) / self.tex_smooth_sd ** 2
        tot = tot + 0.5 * b ** 3 * float(((Tx.double() ** 2).sum((0, 1, 2, 3)) * self._texture_ridge_inv(Tx)).sum())
        return agree_float(tot, Tx.device)       # with the rays split, process 0's value (texture_step compares it)

    def _texture_prior_apply(self, X):
        """The prior's Hessian applied to X (its gradient at X): laplacian / smooth_sd^2 + X / ridge_sd^2, with the
        texture block's weights (see texture_prior)."""
        b = getattr(self, 'tex_block', 1)
        return b ** 2 * self.laplacian(X) / self.tex_smooth_sd ** 2 + b ** 3 * X * self._texture_ridge_inv(X).to(X.dtype)

    def set_d0_field(self, smooth_sd=D0_SMOOTH_SD, ridge_sd=D0_RIDGE_SD):
        """A stress-free lattice that varies over the sample (user 2026-11-22, D0_FIELD.md): each material's dilatation
        D (n, n, n, R) = its d0's relative change from the lattice parameter. The fitted strain E stays the lattice
        strain the data see; the elastic strain is E - D I, and only it enters the equilibrium prior. Equilibrium fixes
        D's gradient, and with traction its level at the free faces. D has a smoothness prior (smooth_sd per neighbour
        step) and a weak ridge (ridge_sd) and is updated by d0_step. It needs the equilibrium prior and the strain
        tensor, and not elastic anisotropy (whose lattice strains would scale D)."""
        if self.elastic is None or self.C != 6:
            raise ValueError('set_d0_field needs the equilibrium prior and the strain tensor')
        if self.anisotropic:
            raise ValueError('set_d0_field: not with elastic anisotropy')
        self.D = torch.zeros_like(self.V)
        self.d0_smooth_sd, self.d0_ridge_sd = float(smooth_sd), float(ridge_sd)

    def _elastic(self, E):
        """The elastic strain: E less the d0 field's dilatation on the normal components (E itself without one)."""
        D = getattr(self, 'D', None)
        if D is None:
            return E
        return E - torch.cat([D[..., None].expand(*D.shape, 3), torch.zeros(*D.shape, 3, device=D.device, dtype=E.dtype)], -1)

    def _d0_prior(self, D):
        """The d0 field's prior: (1/2) sum of (neighbour differences / d0_smooth_sd)^2 + (D / d0_ridge_sd)^2."""
        tot = 0.5 * (D / self.d0_ridge_sd).pow(2).sum()
        for ax in range(3):
            tot = tot + 0.5 * (D.diff(dim=ax) / self.d0_smooth_sd).pow(2).sum()
        return tot

    def d0_step(self, cg_iters=D0_CG_ITERS):
        """Solve for the d0 field D at the current strain E: minimize the equilibrium prior of E - D I plus D's own prior
        (both quadratic in D) by conjugate gradients from the current D, on the materials' own voxels. Returns the
        change's RMS. A no-op without a d0 field."""
        if getattr(self, 'D', None) is None:
            return 0.0
        mask = self._eq_mask()
        own = self.material_voxels().to(self.V.dtype)
        E = self.E.detach()

        def F(D):
            Dm = D * own
            r = self._eq_residual(E - torch.cat([Dm[..., None].expand(*Dm.shape, 3), torch.zeros(*Dm.shape, 3, device=Dm.device, dtype=E.dtype)], -1), mask)
            return 0.5 * self.eq_w * (r.double() ** 2).sum() + self._d0_prior(Dm.double())

        def grad(D):
            with torch.enable_grad():                          # also when the caller holds torch.no_grad()
                D = D.detach().requires_grad_(True)
                return torch.autograd.grad(F(D), D)[0] * own

        b = -grad(torch.zeros_like(self.D))                    # F is quadratic: grad F(D) = H D - b
        Hv = lambda v: grad(v) + b
        x = self.D.clone(); r = b - Hv(x); p = r.clone(); rr = float((r * r).sum()); r0 = rr
        for _ in range(cg_iters):
            if rr <= 1e-20 * max(r0, 1e-300):
                break
            q = Hv(p); al = rr / max(float((p * q).sum()), 1e-300)
            x = x + al * p; r = r - al * q; rn = float((r * r).sum())
            p = r + (rn / rr) * p; rr = rn
        change = float(((x - self.D) ** 2).mean().sqrt())
        self.D = (x * own).detach()
        return change

    def texture_step(self, cg_iters=TEXTURE_CG_ITERS):
        """One Gauss-Newton step on the per-voxel texture Tx with the volumes, strain and spectra fixed, by conjugate
        gradients on the normal equations, then a line search on the data loss plus the texture prior. Each ray's
        Fisher information in its mean coefficients is (Y Y^T) x B, with Y the view's degree-4 harmonics and B
        (materials x materials) from each material's texture curve (FitB.texture_curve). Returns the objective's change.
        With shape_model 'cubic46', the degree-4 and the degree-6 coefficients each have their own texture curve."""
        self.refresh_spread()                                  # the rays' strain spread at the current volumes
        self.fit.refresh_open_beam()                           # a shared open beam: the bound at the current state
        fit = self.fit; nt = len(self.tex_r)
        if nt == 0:
            return 0.0
        grad_data, A, At, fisher = self._texture_system()
        rhs = self._texture_global_project(-(grad_data + self._texture_prior_apply(self.Tx)))
        x = torch.zeros_like(self.Tx); r_cg = rhs.clone(); p_cg = r_cg.clone(); rr = float((r_cg * r_cg).sum())
        for _ in range(cg_iters):
            agree_(p_cg)                   # the summed product needs the same vector on every process (as H_data)
            q = self._texture_global_project(At(fisher(A(p_cg))) + self._texture_prior_apply(p_cg))
            al = rr / max(float((p_cg * q).sum()), 1e-30)
            x += al * p_cg; r_cg -= al * q; rn = float((r_cg * r_cg).sum())
            p_cg = r_cg + (rn / max(rr, 1e-30)) * p_cg; rr = rn
        agree_(x)                          # with the rays split, process 0's solution, so the trials agree everywhere
        old_Tx, old_Q = self.Tx, fit.tex_Q
        obj0 = float(fit.data_loss()) + self.texture_prior(old_Tx)
        for step in TEXTURE_STEP_TRIES:
            cand = old_Tx + step * x
            fit.tex_Q = self.texture_rays(self.V, cand, fit.W)
            obj = float(fit.data_loss()) + self.texture_prior(cand)
            if obj < obj0:
                self.Tx = cand
                if self.lean_passes:            # fit.tex_Q is already the ray weights of cand, so the maps are current.
                    self._lean_record()
                return obj - obj0
        fit.tex_Q = old_Q
        return 0.0

    def texture_gradient(self):
        """Returns the gradient of the data loss plus the texture prior with respect to the per-voxel texture Tx, at the
        current state, with Tx's shape. texture_step steps along the Gauss-Newton direction made from it. Use it to check
        the texture step."""
        self.refresh_spread()
        self.fit.refresh_open_beam()
        if len(self.tex_r) == 0:
            return torch.zeros_like(self.Tx)
        return self._texture_system()[0] + self._texture_prior_apply(self.Tx)

    def _texture_system(self):
        """Returns the parts of the texture step's normal equations at the current state: the data loss's gradient with
        respect to Tx, the map A from voxel coefficients to the rays' mean coefficients, its adjoint At, and the rays'
        Fisher information applied to mean coefficients (functions of tensors). See texture_step."""
        fit = self.fit; M = fit.M; nt = len(self.tex_r)
        nc = self.Tx.shape[-1]; no = 1 if nc == CUBIC4_COEFFS else 2      # the texture's orders: degree 4, and 6
        high = M.shape_model in HIGH_TEXTURES
        if high:                         # 'cubic468', 'cubic46810': one order per degree
            no = len(texture_blocks(M.shape_model))
        self._sync_if_needed(); cache = fit._state(fit.g); _, Rb, _ = cache
        P = fit.P; Y = M._harmonics_views().to(self.V.dtype)
        a = torch.zeros(P, nt * no, device=self.V.device, dtype=self.V.dtype)        # sum_k r d_r per ray
        B = torch.zeros(P, nt * no, nt * no, device=self.V.device, dtype=self.V.dtype)    # sum_k w d_r d_r' per ray
        # With lean_passes, this pass also sums the data loss, as data_loss would, so texture_step's obj0 costs no pass.
        devs = [] if self.lean_passes else None
        for sl in fit.chunks():
            m, E, n_, beta, s_ = fit.mean(sl, cache=cache)
            mm = m.clamp_min(1e-12); T = fit.T_chunk(sl)
            if devs is not None:
                devs.append(fit._chunk_total(fit.deviance_terms(sl, m, T).sum(dtype=torch.float64)))
            r_ = fit.residual(sl, T, mm); w_ = fit.weight(sl, mm)
            W = fit.W[sl]
            if no == 1:
                d = torch.stack([-s_ * M.apply_band(E * (W[:, r:r + 1] * fit.texture_curve(sl, r)), Rb) for r in self.tex_r], 2)
            else:                       # per material, the degree-4 and then the degree-6 curve
                d = torch.stack([-s_ * M.apply_band(E * (W[:, r:r + 1] * cv), Rb) for r in self.tex_r
                                 for cv in self._texture_curves(sl, r, no)], 2)
            a[sl] = torch.einsum('pk,pkr->pr', r_, d).to(a.dtype)
            B[sl] = torch.einsum('pk,pkr,pks->prs', w_, d, d).to(B.dtype)
        if devs is not None:
            fit.remember_data_loss(all_sum_float(float(sum(devs)), fit.device))
        views = fit.ray_view
        Wt = torch.stack([fit.W[:, r] for r in self.tex_r], 1)                      # (P, nt)
        inv_w = torch.where(Wt > EPS_W_MIN, 1.0 / Wt.clamp_min(EPS_W_MIN), torch.zeros_like(Wt))
        Vt = torch.stack([self.V[..., r] for r in self.tex_r], -1)                  # (n, n, n, nt)
        def A(X):                                        # texture coefficients -> rays' mean coefficients (P, nt, nc)
            return torch.stack([self._texture_fwd(Vt[..., i], X[..., i, :]) for i in range(nt)], 1) * inv_w[..., None]

        def At(Yr):                                      # its adjoint
            Z = Yr * inv_w[..., None]
            return torch.stack([self._texture_back(Vt[..., i], Z[:, i, :]) for i in range(nt)], -2)

        # Ym (views, no, nc): row o holds the view's harmonics of order o, so that Ym C gives a ray's texture term per
        # order and material.  It is kept per view, and each use gathers it for ray_chunk rays at a time.  ray_chunk is
        # TEXTURE_RAY_CHUNK, or fewer when the GPU has less memory free.
        Ym = torch.zeros(Y.shape[0], no, nc, device=Y.device, dtype=Y.dtype)
        ray_chunk = chunk_items(Y.device, texture_ray_bytes(Y.element_size(), nt, no, nc), TEXTURE_RAY_CHUNK,
                                owner=self, what='The texture step\'s gather of harmonics')
        if no == 1:
            Ym[:, 0] = Y
        elif high:                       # row o holds degree o's harmonics
            for o, (a_, b_) in enumerate(texture_blocks(M.shape_model)):
                Ym[:, o, a_:b_] = Y[:, a_:b_]
        else:                            # cubic46: the degree-4 harmonics in row 0, the degree-6 harmonics in row 1
            Ym[:, 0, :CUBIC4_COEFFS] = Y[:, :CUBIC4_COEFFS]; Ym[:, 1, CUBIC4_COEFFS:] = Y[:, CUBIC4_COEFFS:]

        def terms(C):                                    # (P, nt, nc) -> each ray's texture terms (P, nt, no)
            out = torch.empty(P, nt, no, device=C.device, dtype=C.dtype)
            for i in range(0, P, ray_chunk):
                s = slice(i, i + ray_chunk)
                out[s] = torch.einsum('poj,prj->pro', Ym[views[s]], C[s])
            return out

        def spread(c):                                   # the adjoint of terms: (P, nt, no) -> (P, nt, nc)
            out = torch.empty(P, nt, nc, device=c.device, dtype=c.dtype)
            for i in range(0, P, ray_chunk):
                s = slice(i, i + ray_chunk)
                out[s] = c[s] @ Ym[views[s]]
            return out

        def fisher(C):                                   # the Fisher information applied to mean coefficients (P, nt, nc)
            z = terms(C).reshape(P, nt * no)
            return spread(torch.einsum('pab,pb->pa', B, z).reshape(P, nt, no))

        return At(spread(a.reshape(P, nt, no))), A, At, fisher

    def _texture_curves(self, sl, r, no):
        """Returns material r's texture curves (FitB.texture_curve) of the rays sl for the orders 0 .. no - 1, with the
        rays' edge terms and texture factors computed once."""
        fit = self.fit; M = fit.M; eps = fit.eps[sl]; tq = fit._views(sl)
        terms = M.edge_terms(fit.g, eps, r, fit._sd(sl))
        fac = M.texture_factor_rays(fit.g, r, tq.views, tq.Q[r])
        return [fit.texture_curve(sl, r, eps, terms, fac, order=o) for o in range(no)]

    def texture_q(self, V, W):
        """Per material, the rays' basis weights (P, nb): the density-weighted ray averages of the texture field's
        basis functions, projection(V_r B_b) / projection(V_r); zero where a ray misses the material."""
        B = self.tex_basis; pr = self.proj.with_q(B.shape[-1])
        out = []
        for r in range(V.shape[-1]):
            P = pr.fwd(V[..., r:r + 1] * B)
            out.append(torch.where(W[:, r:r + 1] > EPS_W_MIN, P / W[:, r:r + 1].clamp_min(EPS_W_MIN), torch.zeros_like(P)))
        return out

    def refresh_spread(self):
        """Each ray's spread of strain along the beam (fit.eps_sd, (rays, R)), from the current volumes: the
        density-weighted mean square of the strain the ray's view sees, sum_cd w_c w_d proj(V E_c E_d) / W, less its
        mean squared. The model then sums each ray's shifted edges (model.edge_step) instead of placing one edge at the
        mean strain. It is held fixed within a step and recomputed at the start of each volume and texture step. A no-op
        unless edge_spread is set."""
        # With edge_skew, it also sets each ray's third central moment of that strain (fit.eps_k3, (rays, R)) from the
        # 56 products E_c E_d E_e, and the edges carry edge_step's skew term (_set_spread).
        # With edge_mix, it then sets each ray's two-point model (fit.eps_mix) from four moments (_refresh_mix).
        if not getattr(self, 'edge_spread', False):
            self._refresh_mix()
            return
        if getattr(self, 'spread_grouped', False):             # The option gives the same spread with less memory.
            self._refresh_spread_grouped()
            self._refresh_mix()
            return
        n, R, C = self.V.shape[0], self.R, self.C
        acc = {}
        with torch.no_grad():
            for order in ((2, 3) if getattr(self, 'edge_skew', False) else (2,)):
                iu, mult = _spread_monomials(C, order)
                EE = torch.stack([math.prod(self.E[..., c] for c in cs) for cs in iu], -1)       # (n, n, n, R, 21 or 56)
                M = self.proj.with_q(R * len(iu)).fwd((self.V[..., None] * EE).reshape(n, n, n, R * len(iu)))
                del EE
                M = M.reshape(-1, R, len(iu))
                w = self.w_ray
                ww = torch.stack([_weight_product(w, cs, k) for cs, k in zip(iu, mult)], -1)  # (P, 21 or 56)
                acc[order] = (M * ww[:, None, :]).sum(-1)
                del M
            self._set_spread(acc[2], acc.get(3))
        self._refresh_mix()

    def _refresh_mix(self):
        """Sets fit.eps_mix, each ray's two-point model of its strain along the beam (MixSpread), when edge_mix and
        edge_spread are set and fit.eps_sd is made. Otherwise it sets fit.eps_mix to None. The model matches the ray's
        mean, variance, third and fourth cumulants (ray_moments, mix_parameters). mix_stats records the refreshes,
        their time, the share of the variance in the two-point part (median over the rays with a spread), the share of
        such rays that take the Gaussian alone, and the first refresh's gap between the moments' mean and the fit's
        ray strain (micro-strain RMS). gaussian_alone counts the rays beyond MIX_REACH, which take spike_and_slab
        instead when edge_mix_fallback is 'scale'. far_volume is their share of the projected volume fraction. shape
        and far_shape give the median absolute skewness and the median excess kurtosis over the rays with a spread and
        over those beyond the reach. With edge_mix_trace, trace_r2 is the median squared correlation of the trace with
        the strain along the beam."""
        fit = self.fit
        if not (getattr(self, 'edge_mix', False) and getattr(self, 'edge_spread', False)) or fit.eps_sd is None:
            fit.eps_mix = None
            return
        t0 = time.time()
        fallback = getattr(self, 'edge_mix_fallback', MIX_FALLBACKS[0])
        if fallback not in MIX_FALLBACKS:
            raise ValueError(f'edge_mix_fallback must be one of {MIX_FALLBACKS}, not {fallback!r}')
        trace = bool(getattr(self, 'edge_mix_trace', False))
        if trace and not getattr(self, 'anisotropic', False):
            _warn_once(self, 'mix_trace_isotropic',
                       'TomoFit.edge_mix_trace is set, but the fit has no elastic anisotropy, so its rays carry no '
                       'mean trace and the edges do not depend on the trace. The fit is the same as without '
                       'edge_mix_trace. To use it, give the model its elastic factors (Hybrid2.set_dec).')
            trace = False
        mo = ray_moments(self, trace)
        c2 = mo['c2']
        k4 = mo['c4'] - 3 * c2 * c2
        p, d1, d2, s, v, far = mix_parameters(c2, mo['c3'], k4, mo['live'])
        s2 = s
        if fallback == 'scale':
            p, d1, d2, s, s2 = spike_and_slab(c2, k4, far, p, d1, d2, s)
        dt = fit.eps_sd.dtype
        fit.eps_mix = MixSpread(p.to(dt), d1.to(dt), d2.to(dt), s.to(dt), mo['bt'].to(dt) if trace else None, s2.to(dt))
        spread = mo['live'] & (c2 > 0)
        st = getattr(self, 'mix_stats', None) or dict(refreshes=0, seconds=0.0)
        if st['refreshes'] == 0:
            gap = (mo['mean'] - fit.eps[:, :self.R].double())[mo['live']]
            st['mean_gap_ue'] = round(1e6 * float(gap.pow(2).mean().sqrt()) if gap.numel() else 0.0, 4)
        st['refreshes'] += 1
        st['two_point_share'] = round(float((v[spread] / c2[spread]).median()) if bool(spread.any()) else 0.0, 4)
        st['gaussian_alone'] = round(float(far.sum()) / max(int(spread.sum()), 1), 6)
        Wf = fit.W.double()
        st['far_volume'] = round(float(Wf[far].sum() / Wf[spread].sum().clamp_min(DIV_FLOOR)), 6)
        skew = mo['c3'] / c2.clamp_min(DIV_FLOOR) ** 1.5
        kurt = k4 / (c2 * c2).clamp_min(DIV_FLOOR)
        for key, mask in (('shape', spread), ('far_shape', far)):
            st[key] = ([round(float(skew[mask].abs().median()), 3), round(float(kurt[mask].median()), 3)]
                       if bool(mask.any()) else None)
        st['fallback'] = fallback
        if trace:
            st['trace_r2'] = round(float(mo['r2'][spread].median()) if bool(spread.any()) else 0.0, 4)
        st['seconds'] = round(st['seconds'] + time.time() - t0, 2)
        self.mix_stats = st

    def _set_spread(self, acc2, acc3):
        """Sets fit.eps_sd from each ray's sums acc2 (rays, R) of w_c w_d proj(V E_c E_d) over the pairs (c, d). With
        acc3, the sums of w_c w_d w_e proj(V E_c E_d E_e) over the triples, it also sets fit.eps_k3 to each ray's third
        central moment of the strain along the beam, m3 - 3 eps m2 + 2 eps^3. That moment is clamped to EDGE_SKEW_MAX
        times eps_sd cubed. Without acc3, fit.eps_k3 is None."""
        fit = self.fit
        W, eps = fit.W, fit.eps[:, :self.R]
        live = W > EPS_W_MIN
        m2 = torch.where(live, acc2 / W.clamp_min(EPS_W_MIN), torch.zeros_like(W))
        fit.eps_sd = (m2 - eps ** 2).clamp_min(0).sqrt()
        if acc3 is None:
            fit.eps_k3 = None
            return
        m3 = torch.where(live, acc3 / W.clamp_min(EPS_W_MIN), torch.zeros_like(W))
        cap = EDGE_SKEW_MAX * fit.eps_sd ** 3
        fit.eps_k3 = torch.minimum(torch.maximum(m3 - 3 * eps * m2 + 2 * eps ** 3, -cap), cap)

    def _refresh_spread_grouped(self):
        """refresh_spread when spread_grouped is set. It gives the default path's spread up to float rounding with much
        less memory. It keeps its previous result when the volumes, the view weights, the ray maps and the
        projector's geometry have not changed since that result was made. spread_skips counts the calls that keep it."""
        if self._spread_kept():
            self.spread_skips = getattr(self, 'spread_skips', 0) + 1
            return
        fit, proj, n, R, C = self.fit, self.proj, self.V.shape[0], self.R, self.C
        # The products of two strain components come first. With edge_skew, the products of three follow. Each
        # product's sum goes to the accumulator of its order.
        orders = (2, 3) if getattr(self, 'edge_skew', False) else (2,)
        terms = [(cs, k, o) for o in orders for cs, k in zip(*_spread_monomials(C, o))]
        # The fit's own projector takes R * group channels. Each projection therefore carries group products per material.
        group = proj.Q // R
        # Each series is projected on its own. Only one series' rays are then held at a time.
        if hasattr(proj, 'project_series'):
            ends = np.cumsum([0] + list(proj.counts))
            parts = [(slice(int(ends[s]), int(ends[s + 1])), lambda v, s=s: proj.project_series(s, v))
                     for s in range(len(proj.counts))]
        else:
            parts = [(slice(None), proj.fwd)]
        with torch.no_grad():
            w = self.w_ray
            W, eps = fit.W, fit.eps[:, :R]
            # acc[o] holds each ray's sum over the products of o components of w_c w_d ... proj(V E_c E_d ...), for each
            # material.
            acc = {o: torch.zeros_like(W) for _, _, o in terms}
            for g0 in range(0, len(terms), group):
                part = terms[g0:g0 + group]
                # The channels are ordered as in the default path's stack. The last group's unused channels stay zero.
                vols = torch.zeros(n, n, n, R, group, device=self.V.device, dtype=self.V.dtype)
                for j, (cs, _, _) in enumerate(part):
                    vols[..., j] = self.V * math.prod(self.E[..., c] for c in cs)
                vols = vols.reshape(n, n, n, R * group)
                for sl, project in parts:
                    rays = project(vols).reshape(-1, R, group)
                    for j, (cs, k, o) in enumerate(part):
                        acc[o][sl] += rays[:, :, j] * _weight_product(w[sl], cs, k)[:, None]
                    del rays
                del vols
            self._set_spread(acc[2], acc.get(3))
        # Weak references let the old volumes be freed.
        tensors, key = self._spread_inputs()
        k3 = fit.eps_k3
        self._spread_state = ([weakref.ref(t) for t in tensors], key, weakref.ref(fit.eps_sd), fit.eps_sd._version,
                              None if k3 is None else (weakref.ref(k3), k3._version))

    def _spread_inputs(self):
        """Returns the inputs of refresh_spread's result: a list of the tensors it reads, and a key made of their
        versions, the projector's geometry and whether the ray maps are synced. The tensors are the volumes, the view
        weights and the ray maps fit.W and fit.eps. The ray maps are left out when sync made them from the current
        volumes with the current geometry. Two such syncs give the same maps up to float rounding."""
        geometry = _geometry_key(self.proj)
        made = getattr(self, '_synced_geometry', None)
        synced = self._is_synced() and made is not None and made[0] is self._synced and made[1] == geometry
        tensors = [self.V, self.E, self.w_ray] + ([] if synced else [self.fit.W, self.fit.eps])
        return tensors, (tuple(t._version for t in tensors), geometry, synced)

    def _spread_kept(self):
        """Returns True when fit.eps_sd is _refresh_spread_grouped's result for the current inputs."""
        old = getattr(self, '_spread_state', None)
        sd = self.fit.eps_sd
        if old is None or sd is None or old[2]() is not sd or old[3] != sd._version:
            return False
        # The kept result must also have the third moment that edge_skew asks for, unchanged since it was made.
        k3, kept = getattr(self.fit, 'eps_k3', None), old[4]
        if getattr(self, 'edge_skew', False) != (kept is not None) or (k3 is None) != (kept is None):
            return False
        if k3 is not None and (kept[0]() is not k3 or kept[1] != k3._version):
            return False
        tensors, key = self._spread_inputs()
        return key == old[1] and len(tensors) == len(old[0]) and all(r() is t for r, t in zip(old[0], tensors))

    def rays(self, V, E):
        """Each ray's projected density W (P, R) and mean strain along the beam eps (P, R); with elastic anisotropy eps
        (P, 2R) also carries each ray's mean strain trace in columns R..2R."""
        if self.anisotropic:
            W, U, Ut = self._fwd(V, V[..., None] * E, trace=True)
            U = torch.cat([U, Ut], 1); W2 = torch.cat([W, W], 1)
            eps = torch.where(W2 > EPS_W_MIN, U / W2.clamp_min(EPS_W_MIN), torch.zeros_like(U))
            return W.clamp_min(0), eps
        W, U = self._fwd(V, V[..., None] * E)
        eps = torch.where(W > EPS_W_MIN, U / W.clamp_min(EPS_W_MIN), torch.zeros_like(U))
        return W.clamp_min(0), eps

    def set_transmission_average(self, factor=None):
        """Average each detector pixel's model transmission over its fine pixels, as a detector does over its area,
        instead of taking the transmission of the pixel's mean path. Use it on a fine grid (a FineProjector of factor
        f): the fit then has f^2 rays per detector pixel (FineProjector sub_rays, FitB.set_group), and the likelihood
        compares the mean of their transmissions with the pixel's data. Near faces that split a detector pixel, the
        transmission of the mean path is too low, and the fit otherwise absorbs the difference in the fine grid's
        volume fractions. The ray model costs about f^2 times as much. Call it once, after the warm-up; the maps and
        the strain spread are made again. It works with rays split over processes and with the mount and per-view
        steps, but not with edge levels or a shared open beam. On the detector grid (a MultiProjector), factor gives the
        data's binning: each binned pixel's model is then the mean over its factor^2 native pixels' transmissions,
        through the same voxels (DetectorSubRays).
        On a fine grid, factor is ignored. It refuses a RayTraced projector (raytrace.py), which is made after this call."""
        proj, fit = self.proj, self.fit
        if getattr(proj, 'sub_rays', False):
            return
        if getattr(proj, 'traced', False):
            raise ValueError('set_transmission_average: make the RayTraced projector after this call, from the '
                             'projector that it makes')
        if not hasattr(proj, 'inner'):
            if factor is None or int(factor) < 2 or not hasattr(proj, 'parts'):
                raise ValueError('set_transmission_average needs a fine grid (a FineProjector), or a MultiProjector '
                                 'and the binning factor (2 or more)')
            proj = DetectorSubRays.from_multi(proj, int(factor))
        G = proj.factor ** 2
        fit.set_group(G)
        self.proj = proj.with_sub_rays(True)
        self.w_ray = self.w_ray.repeat_interleave(G, 0)
        self._spread_state = None
        self.sync()
        self.refresh_spread()

    def _no_transmission_average(self, what):
        """Raises an error when transmission averaging is on, for a step that does not support it."""
        if getattr(self.proj, 'sub_rays', False):
            raise NotImplementedError(f'{what} does not support transmission averaging (set_transmission_average)')

    def sync(self, rays=None):
        """Projects the current volumes to the fit's ray maps: fit.W, fit.eps and the texture's ray weights fit.tex_Q.
        rays holds the maps (W, eps) of the current volumes when they are already projected (lean_passes)."""
        self.fit.W, self.fit.eps = self.rays(self.V, self.E) if rays is None else rays
        if getattr(self, 'tex_basis', None) is not None:              # the texture field's ray weights follow the volume
            self.fit.tex_Q = self.texture_q(self.V, self.fit.W)
        elif getattr(self, 'Tx', None) is not None:                   # per-voxel texture: the rays' mean coefficients
            self.fit.tex_Q = self.texture_rays(self.V, self.Tx, self.fit.W)
        self._mark_synced()

    def _mark_synced(self):
        """Records that the fit's ray maps are the current volumes' (_is_synced). With lean_passes, it also records what
        the maps were made from (_lean_synced), and it frees the fit's kept model parts, which new maps make stale."""
        self._synced = (self.V, self.V._version, self.E, self.E._version, self.fit.W, self.fit.W._version,
                        self.fit.eps, self.fit.eps._version)
        if getattr(self, 'spread_grouped', False):
            # refresh_spread reads the geometry these maps were made with, to tell when it may keep its last result.
            self._synced_geometry = (self._synced, _geometry_key(self.proj))
        if self.lean_passes:
            self._lean_record()
            self.fit.drop_kept()

    @property
    def lean_passes(self):
        """True when the fit's lean_passes option is on (FitB.lean_passes). This fit then skips the projections and the
        passes over the rays whose results it already has. The results are the same. It is on by default."""
        return bool(getattr(getattr(self, 'fit', None), 'lean_passes', False))

    @lean_passes.setter
    def lean_passes(self, on):
        self.fit.lean_passes = bool(on)

    def _lean_inputs(self):
        """Returns two lists for lean_passes. The first holds the volume fractions, the view weights, the texture and
        the maps made from them (the projected densities and the texture's ray weights). The second holds the strain
        and the rays' mean strain."""
        fit = self.fit
        tq = list(fit.tex_Q) if fit.tex_Q is not None else [None]
        return ([self.V, fit.W, self.w_ray, getattr(self, 'Tx', None), getattr(self, 'tex_basis', None)] + tq,
                [self.E, fit.eps])

    def _lean_record(self):
        """Records the tensors of _lean_inputs and the projector's geometry, as the inputs of the current maps."""
        volume, strain = self._lean_inputs()
        self._lean_state = (_Keys(volume), _Keys(strain), _geometry_key(self.proj))

    def _lean_synced(self, strain=True):
        """Returns True when the fit's ray maps are still those that the last record (_lean_record) describes: no tensor
        of _lean_inputs is new or changed, and the geometry is the same. strain=False leaves out the strain and the rays'
        mean strain."""
        rec = getattr(self, '_lean_state', None)
        if rec is None:
            return False
        volume, strain_ = self._lean_inputs()
        return rec[0].match(volume) and (not strain or rec[1].match(strain_)) and rec[2] == _geometry_key(self.proj)

    def _sync_if_needed(self):
        """Makes the fit's ray maps those of the current volumes, at the start of a step. Without lean_passes it always
        projects them (sync). With lean_passes it projects them only when they are not current, and it frees the fit's
        kept model parts."""
        if not self.lean_passes:
            self.sync()
            return
        self.fit.drop_kept()
        if not self._lean_synced():
            self.sync()

    def _sync_strain(self):
        """sync after a change of the strain alone. With lean_passes, when the volume fractions, the texture, their maps
        and the geometry are the same as at the last sync, only the rays' mean strain is projected again. The projected
        densities and the texture's ray weights are kept. A new projection of the same volume fractions gives them
        again, exactly on the CPU and up to the rounding of the projector's atomic adds on a GPU. Otherwise it is sync."""
        if not (self.lean_passes and self._lean_synced(strain=False)):
            self.sync()
            return
        self.fit.eps = self.rays(self.V, self.E)[1]
        self._mark_synced()

    def _lean_deviances(self):
        """Returns a list for FitB.ray_system's deviance argument when a step's derivative pass should also sum the data
        loss: with lean_passes, and when the fit does not already hold the data loss of the current state. Else None."""
        if self.lean_passes and self.fit.recall_data_loss() is None:
            return []
        return None

    def _is_synced(self):
        """True when the fit's projected maps are this volume's: nothing changed since the last sync."""
        s = getattr(self, "_synced", None)
        return s is not None and s[0] is self.V and s[1] == self.V._version and s[2] is self.E and s[3] == self.E._version \
            and s[4] is self.fit.W and s[5] == self.fit.W._version and s[6] is self.fit.eps and s[7] == self.fit.eps._version

    # ---- priors
    @staticmethod
    def laplacian(E):
        """Sum over the six neighbours of (E_i - E_j), with no neighbours past the volume's faces (first 3 axes)."""
        out = torch.zeros_like(E)
        for d in range(3):
            df = E.diff(dim=d)                                                      # E_(k+1) - E_k
            n = E.shape[d]
            out.narrow(d, 0, n - 1).sub_(df); out.narrow(d, 1, n - 1).add_(df)
        return out

    def _smooth_vs(self):
        """The strain smoothness prior's voxel-size factor, voxel_scale^(3 - 2 smooth_order)."""
        return self.voxel_scale ** (3 - 2 * getattr(self, 'smooth_order', 1))

    def _sdiff(self, x, d):
        """The strain smoothness prior's differences of x along axis d (first or second, by smooth_order)."""
        return x.diff(dim=d, n=getattr(self, 'smooth_order', 1))

    def _smooth_apply(self, x, wts=None):
        """Sum over the axes of D^T W D x, with D the smoothness prior's differences and W its weights (None: 1)."""
        st = DIFFERENCE_STENCILS[getattr(self, 'smooth_order', 1)]
        out = torch.zeros_like(x)
        for d in range(3):
            df = self._sdiff(x, d)
            if wts is not None:
                df = df * wts[d]
            m = df.shape[d]
            for j, c in enumerate(st):
                out.narrow(d, j, m).add_(c * df)
        return out

    def _scale_E(self):
        """Each material's strain-prior scale, shaped to multiply a (..., R, C) strain field (1 without scaling)."""
        s = getattr(self, 'prior_scale', None)
        return 1.0 if s is None else s[:, None]

    def set_prior_scale(self, data_diag):
        """prior_scaling='fisher': each material's typical data information about its strain (the median over its own
        voxels of data_diag (n, n, n, R, C), averaged over the components) over the largest material's."""
        own = self.material_voxels()
        typ = torch.stack([data_diag[..., r, :].mean(-1)[own[..., r]].median() if bool(own[..., r].any())
                           else data_diag.new_zeros(()) for r in range(self.R)])
        ratio = (typ / typ.max().clamp_min(torch.finfo(typ.dtype).tiny)).clamp_min(1e-6)
        self.prior_scale = (ratio ** float(getattr(self, 'prior_scaling_power', PRIOR_SCALING_POWER))).to(self.E.dtype)
        return self.prior_scale

    def request_uncertainty(self, n_probes, kind='sampling', block=1):
        """Have the next volume step estimate each strain unknown's standard deviation (strain_sd, shaped as E) from
        n_probes random probes, by Hutchinson's estimator. kind='sampling' (the default) gives the spread of the fitted
        strain over noise realizations, the diagonal of H^-1 F H^-1 (H: the step's curvature, F: the data's part of it),
        which is what repeated measurements would show. kind='posterior' gives the diagonal of H^-1, the Bayesian
        posterior spread; where the data are weak it is the prior's own spread and much larger. Use it for the last
        iteration of a fit; a few dozen probes, averaged over neighbouring voxels, give a usable map. block=b > 1
        gives the standard deviation of the strain averaged over each b x b x b block of voxels instead (strain_sd then
        has the coarse grid's shape), for comparison with a fit scored on a coarser grid."""
        assert kind in ('sampling', 'posterior'), kind
        self._uncertainty_probes = int(n_probes); self.uncertainty_kind = kind; self.uncertainty_block = int(block)

    def _cg_solve(self, H, prec, bV, bE, iters, tol=0.0):
        """Preconditioned conjugate gradients for H x = b (the volume step's operator), from zero, for at most iters
        iterations, stopping when the preconditioned residual falls below tol relative to the first. last_cg_residual
        records the final preconditioned residual relative to the first."""
        xV, xE = torch.zeros_like(bV), torch.zeros_like(bE)
        rV, rE = bV.clone(), bE.clone()
        zV, zE = prec(rV, rE); dV, dE = zV.clone(), zE.clone()
        rz = float((rV * zV).sum() + (rE * zE).sum()); rz0 = max(rz, 1e-300)
        for _ in range(iters):
            if not rz > 0 or rz <= tol * tol * rz0:          # also NaN
                break
            hV, hE = H(dV, dE)
            a = rz / max(float((dV * hV).sum() + (dE * hE).sum()), 1e-300)
            xV += a * dV; xE += a * dE; rV -= a * hV; rE -= a * hE
            zV, zE = prec(rV, rE)
            rz_new = float((rV * zV).sum() + (rE * zE).sum())
            dV, dE = zV + (rz_new / rz) * dV, zE + (rz_new / rz) * dE; rz = rz_new
        self.last_cg_residual = math.sqrt(max(rz, 0.0) / rz0)
        return xV, xE

    def _cg_on_device(self, H, prec, lam_, dV_, dE_, xV, xE, rV, rE, zV, zE, dV, dE):
        """Runs the volume step's conjugate-gradient iterations (cg_iters) with their step lengths kept on the device,
        so that the host never waits for the GPU inside the loop (cg_device_scalars, CG_DEVICE_SCALARS). It updates
        xV, xE, rV and rE in place, as the loop in volume_step does, and returns the last r . z as a Python float.
        An iteration whose r . z is not positive (converged exactly, or NaN) leaves every vector as it is. The results
        differ from volume_step's loop at the level of rounding."""
        rz = (rV * zV).sum() + (rE * zE).sum()
        for _ in range(self.cg_iters):
            hV, hE = H(dV, dE)
            hV = hV + lam_ * dV_ * dV; hE = hE + lam_ * dE_ * dE
            live = rz > 0
            a = torch.where(live, rz / ((dV * hV).sum() + (dE * hE).sum()).clamp_min(CG_CURVATURE_FLOOR), 0.0)
            xV += a * dV; xE += a * dE; rV -= a * hV; rE -= a * hE
            zV, zE = prec(rV, rE)
            rz_new = (rV * zV).sum() + (rE * zE).sum()
            b = torch.where(live, rz_new / torch.where(live, rz, 1.0), 0.0)
            dV, dE = zV + b * dV, zE + b * dE
            rz = torch.where(live, rz_new, rz)
        return float(rz)

    def _run_probes(self, H, prec, proj_E, fE, wts, evidence, H_data=None):
        """Random sign probes z of the strain block of the volume step's curvature H, each solved H y = z. With evidence,
        each material's trace of L H^-1 (L: the smoothness prior's curvature at unit scale) for evidence_update; with an
        uncertainty request, the strain block's diagonal of H^-1 (uncertainty_kind 'posterior') or of H^-1 F H^-1
        (uncertainty_kind 'sampling', the default; F = H_data, the data's curvature, and a second solve per probe), as
        strain_sd. last_probe_cost records the probes' time, solves and peak GPU memory."""
        V, E = self.V, self.E
        n_un = self._uncertainty_probes
        n_ev = int(getattr(self, 'evidence_probes', EVIDENCE_PROBES))     # the evidence's probes (a setting)
        k = max(n_ev if evidence else 0, n_un)
        gen = torch.Generator(device=E.device).manual_seed(PROBE_SEED + getattr(self, '_volume_steps', 0))
        tr = torch.zeros(self.R, dtype=torch.float64, device=E.device)
        b = int(getattr(self, 'uncertainty_block', 1))
        coarse = (lambda X: X) if b == 1 else \
            (lambda X: X.reshape(X.shape[0] // b, b, X.shape[1] // b, b, X.shape[2] // b, b, *X.shape[3:]).mean((1, 3, 5)))
        spread = (lambda Z: Z) if b == 1 else \
            (lambda Z: Z.repeat_interleave(b, 0).repeat_interleave(b, 1).repeat_interleave(b, 2) / b ** 3)
        var = torch.zeros_like(coarse(E)) if n_un else None
        s = self._scale_E()
        L = lambda X: self.strain_lap(X, wts) / s
        zeroV = torch.zeros_like(V)
        iters = int(getattr(self, 'probe_cg_iters', EVIDENCE_CG_ITERS))
        sampling = getattr(self, 'uncertainty_kind', 'sampling') == 'sampling'
        t0, solves = time.time(), 0
        if E.is_cuda:
            torch.cuda.reset_peak_memory_stats(E.device)
        sign = lambda shape: (torch.randint(0, 2, shape, generator=gen, device=E.device) * 2 - 1).to(E.dtype)
        res = []
        for p in range(k):
            ev, un = evidence and p < n_ev, bool(n_un) and p < n_un
            if ev:
                z = proj_E(sign(E.shape) * fE)
                yV, yE = self._cg_solve(H, prec, zeroV, z, iters); solves += 1
                tr += (z * L(yE)).double().sum((0, 1, 2, 4))
            if un:
                zc = sign(var.shape)                          # on the block grid, spread evenly over each block
                yV, yE = self._cg_solve(H, prec, zeroV, proj_E(spread(zc) * fE), iters); solves += 1
                res.append(self.last_cg_residual)
                if sampling:
                    _, yE = self._cg_solve(H, prec, *H_data(yV, yE), iters); solves += 1
                    res.append(self.last_cg_residual)
                var += zc * coarse(yE)
        if evidence:
            self.evidence_update(tr / n_ev, L, fE); self._last_evidence_step = getattr(self, '_volume_steps', 0)
        if n_un:
            self.strain_sd = (var / n_un).clamp_min(0).sqrt(); self._uncertainty_probes = 0
        self.last_probe_cost = dict(seconds=time.time() - t0, solves=solves, cg_iters=iters, residual=float(np.mean(res)) if res else None,
                                    peak_gpu_gb=torch.cuda.max_memory_allocated(E.device) / 1e9 if E.is_cuda else None)

    def evidence_update(self, trace, L, fE):
        """Re-estimate each material's strain-prior scale by the evidence (type-II maximum likelihood, MacKay): the scale
        is gamma / (E^T L E), where gamma = M - scale tr(L H^-1) counts the strain unknowns the data determine (M: the
        material's free strain unknowns) and L is the smoothness prior's curvature at unit scale. A weakly measured
        material gets the prior its data support, neither the common strength nor a strength proportional to its
        information."""
        E = self.E
        s = (self.prior_scale if self.prior_scale is not None else torch.ones(self.R, device=E.device, dtype=E.dtype)).double()
        energy = (E * L(E)).double().sum((0, 1, 2, 4))
        M = fE.expand_as(E).double().sum((0, 1, 2, 4)) - self.C
        gamma = (M - s * trace).clamp_min(1.0)
        raw = gamma / energy.clamp_min(1e-300)
        new = torch.minimum(torch.maximum(raw, s / EVIDENCE_MAX_STEP), s * EVIDENCE_MAX_STEP)
        self.last_evidence = dict(scale=new.tolist(), unclamped=raw.tolist(), gamma=gamma.tolist(), unknowns=M.tolist(),
                                  trace=trace.tolist())
        self.prior_scale = new.to(E.dtype)

    @staticmethod
    def _qggmrf_rho(delta, sx, q=QGGMRF_Q, T=QGGMRF_T):
        """The q-GGMRF penalty of neighbour differences delta at scale sx, exponent q and threshold T (the value
        _strain_prior_value sums)."""
        return TomoFit._qggmrf_rho_floored(delta.abs().clamp_min(T * sx * QGGMRF_FLOOR_REL), sx, q, T)

    @staticmethod
    def _qggmrf_rho_floored(a, sx, q=QGGMRF_Q, T=QGGMRF_T):
        """The q-GGMRF penalty at scale sx, exponent q and threshold T of absolute differences a that are already at or
        above the floor. The function holds no clamp, so its derivatives at the floor do not depend on how torch
        differentiates a clamp at its boundary. Use it to differentiate the penalty."""
        ds = (a / (T * sx)) ** (q - QGGMRF_P)
        return a ** QGGMRF_P / (QGGMRF_P * sx ** QGGMRF_P) * ds / (1 + ds)

    @staticmethod
    def _qggmrf_rho2(a, sx, q=QGGMRF_Q, T=QGGMRF_T):
        """The second derivative of _qggmrf_rho_floored at absolute differences a (at or above the floor), in closed
        form. With r = q - p, ds = (a / (T sx))^r and g = ds / (1 + ds), the penalty is a^p g / (p sx^p), so its second
        derivative is ((p - 1) a^(p-2) g + 2 a^(p-1) g' + a^p g'' / p) / sx^p, with g' = r ds / (a (1 + ds)^2) and
        g'' = r ds / (a^2 (1 + ds)^2) (r - 1 - 2 r ds / (1 + ds)). It needs no automatic differentiation, so it keeps
        no graph of strain-sized arrays (the 256^3 cube fit's largest memory, q1636)."""
        p, r = QGGMRF_P, q - QGGMRF_P
        ds = (a / (T * sx)) ** r
        g = ds / (1 + ds)
        g1 = r * ds / (a * (1 + ds) ** 2)
        g2 = r * ds / (a ** 2 * (1 + ds) ** 2) * (r - 1 - 2 * r * ds / (1 + ds))
        return ((p - 1) * a ** (p - 2) * g + 2 * a ** (p - 1) * g1 + a ** p * g2 / p) / sx ** p

    def _strain_wts(self, E, curvature=False):
        """Per-axis neighbour weights of the q-GGMRF strain prior at E, per material and component, or None for the
        quadratic prior: rho'(d) / d (the surrogate, whose weighted Laplacian at E is the prior's gradient), or with
        curvature=True the penalty's second derivative rho''(d), floored at 0, for the volume step's curvature model (the
        surrogate misstates the curvature where differences are near the threshold, and the steps then zig-zag; 2026-10-25)."""
        if getattr(self, 'strain_prior', 'quadratic') in ('quadratic', 'inc') or self.smooth_sd is None:
            return None
        sx = float(self.smooth_sd)
        q, T = getattr(self, 'strain_q', QGGMRF_Q), getattr(self, 'strain_T', QGGMRF_T)
        if not curvature:
            from mbirtorch.qggmrf import b_tilde_by_definition
            return [self._smooth_vs() * 2 * b_tilde_by_definition(self._sdiff(E, d), sx, QGGMRF_P, q, T)
                    for d in range(3)]
        def axis(d):
            # rho is even, so rho''(d) = rho''(|d|); the floor keeps zero differences at the quadratic curvature. The
            # closed form is computed in float64 a slab of planes at a time, so only a slab's temporaries exist at once.
            diff = self._sdiff(E, d).detach()
            h = torch.empty_like(diff)
            for s0 in range(0, diff.shape[0], CURVATURE_SLAB):
                x = diff[s0:s0 + CURVATURE_SLAB].double().abs().clamp_min(T * sx * QGGMRF_FLOOR_REL)
                h[s0:s0 + CURVATURE_SLAB] = self._qggmrf_rho2(x, sx, q, T).clamp_min(0).to(h.dtype)
            del diff
            return self._smooth_vs() * h
        if getattr(self, 'low_memory', False):
            return _AxisWeights(axis)
        return [axis(d) for d in range(3)]

    def strain_lap(self, x, wts):
        """The strain smoothness prior's curvature (or, at x = E, its gradient) applied to x, with the incompatibility
        prior's when it is on."""
        if getattr(self, 'inc_w', 0.0):
            out = self._inc_apply(x)
            if self.smooth_E or wts is not None:
                out = out + (self.smooth_E * self._smooth_apply(x) if wts is None else self._smooth_apply(x, wts))
            return out * self._scale_E()
        if wts is None:
            return self.smooth_E * self._smooth_apply(x) * self._scale_E()
        return self._smooth_apply(x, wts) * self._scale_E()

    def _inc_rows(self):
        """(n, n, n, R, 6): the weight of each row of inc E in the incompatibility prior.  It is INC_NORM_WEIGHTS on
        the rows whose stencil lies inside the material (material_voxels), and 0 elsewhere.  It is kept until the
        material mask changes."""
        inside = self.material_voxels()
        if getattr(self, '_inc_cache', None) is None or self._inc_cache[0] is not inside:
            w = torch.tensor(INC_NORM_WEIGHTS, device=inside.device, dtype=self.E.dtype)
            self._inc_cache = (inside, incompatibility_rows(inside).to(self.E.dtype) * w)
        return self._inc_cache[1]

    def _inc_apply(self, x, rows=None, weight=None):
        """The incompatibility prior's curvature (or, at x = E, its gradient) applied to x, before the prior scaling.
        It is w inc^T (W inc x), with W the row weights (_inc_rows, or rows when given) and w the weight (inc_w, or
        weight when given)."""
        W = self._inc_rows() if rows is None else rows
        w = self.inc_w if weight is None else weight
        return w * incompatibility_T(W * incompatibility(x))

    def _inc_value(self, E, weight=None):
        """The incompatibility prior's value at E.  With weight given, it uses that weight in place of inc_w and no
        prior scaling."""
        z = (self._inc_rows() * incompatibility(E).pow(2)).double()
        if weight is not None:
            return 0.5 * weight * float(z.sum())
        s = getattr(self, 'prior_scale', None)
        tot = (z.sum((0, 1, 2, 4)) * s.double()).sum() if s is not None else z.sum()
        return 0.5 * self.inc_w * float(tot)

    def _inc_diag(self):
        """Per strain component (C,): the incompatibility prior's curvature diagonal in the interior.  It is the
        response to a unit impulse at the volume's centre with every row on, and it is computed once."""
        if getattr(self, '_inc_diag_cache', None) is None:
            n, C = self.E.shape[0], self.C
            c = (n // 2,) * 3
            rows = torch.tensor(INC_NORM_WEIGHTS, device=self.E.device, dtype=self.E.dtype).expand_as(self.E)
            d = torch.zeros(C, device=self.E.device, dtype=self.E.dtype)
            for k in range(C):
                X = torch.zeros_like(self.E); X[c + (0, k)] = 1.0
                d[k] = self._inc_apply(X, rows)[c + (0, k)]
            self._inc_diag_cache = d
        return self._inc_diag_cache

    def _smooth_impulse(self, X):
        """The strain smoothness and incompatibility priors' curvature applied to X, with every row on and no prior
        scaling.  The priors' Fourier symbol (_prior_symbol) uses it."""
        out = self.smooth_E * self._smooth_apply(X)
        if getattr(self, 'inc_w', 0.0):
            rows = torch.tensor(INC_NORM_WEIGHTS, device=X.device, dtype=X.dtype).expand_as(X)
            out = out + self._inc_apply(X, rows)
        return out

    def strain_diag(self, wts):
        """The diagonal of strain_lap: per unknown, the sum over its differences of the weight times its stencil
        coefficient squared (for the quadratic prior, the interior value)."""
        st = DIFFERENCE_STENCILS[getattr(self, 'smooth_order', 1)]
        if getattr(self, 'inc_w', 0.0):
            return self._inc_diag() * self._scale_E() + self._strain_diag_smooth(wts, st)
        return self._strain_diag_smooth(wts, st)

    def _strain_diag_smooth(self, wts, st):
        """The smoothness prior's part of strain_diag (st: its difference stencil)."""
        if wts is None:
            return 3 * sum(c * c for c in st) * self.smooth_E * self._scale_E()
        out = torch.zeros_like(self.E)
        for d in range(3):
            m = wts[d].shape[d]
            for j, c in enumerate(st):
                out.narrow(d, j, m).add_(c * c * wts[d])
        return out * self._scale_E()

    def _strain_prior_value(self, E):
        """The strain smoothness prior's value at E, with the incompatibility prior's when it is on."""
        if not getattr(self, 'inc_w', 0.0):
            return self._smooth_prior_value(E)
        if self.strain_prior == 'inc':
            return self._inc_value(E)
        return self._inc_value(E) + self._smooth_prior_value(E)

    def _smooth_prior_value(self, E):
        """The strain smoothness prior's value at E."""
        s = getattr(self, 'prior_scale', None)
        per = lambda t: (t.sum((0, 1, 2, 4)) * s.double()).sum() if s is not None else t.sum()   # per material, scaled
        if getattr(self, 'strain_prior', 'quadratic') == 'quadratic' or self.smooth_sd is None:
            tot = sum(per(self._sdiff(E, d).double() ** 2) for d in range(3))
            return 0.5 * self.smooth_E * float(tot)
        sx = float(self.smooth_sd); tot = 0.0
        q, T = getattr(self, 'strain_q', QGGMRF_Q), getattr(self, 'strain_T', QGGMRF_T)
        for d in range(3):                    # a slab of planes at a time, so only a slab's float64 temporaries exist
            diff = self._sdiff(E, d)
            for s0 in range(0, diff.shape[0], CURVATURE_SLAB):
                tot += float(per(self._qggmrf_rho(diff[s0:s0 + CURVATURE_SLAB].double(), sx, q, T)))
        return self._smooth_vs() * tot

    def set_smooth_sd(self, smooth_sd):
        """Set the strain smoothness prior's standard deviation to smooth_sd (None: no smoothness prior) during a fit.
        The prior's weight scales with the grid as it does at construction. Use it to change the prior's strength
        between iterations, as PriorPath does."""
        self.smooth_sd = smooth_sd
        self.smooth_E = 0.0 if smooth_sd is None else self._smooth_vs() / smooth_sd ** 2

    def set_density_rel(self, rel):
        """Set the volume-fraction smoothness prior's standard deviation to rel times each material's median volume
        fraction (as DENSITY_SMOOTH_REL does at construction, with the same median and the same scaling with the grid)
        during a fit. A smaller rel is a stronger prior. The fit must have been built with density_smooth=True. Use it
        to change the prior's strength between iterations, as PriorPath does."""
        assert self.density_typ is not None, 'set_density_rel needs a fit built with density_smooth=True'
        vs = self.voxel_scale
        for r, typ in enumerate(self.density_typ):
            self.sigma_V[r] = float(rel * typ)
            self.smooth_V[r] = vs / float(rel * typ) ** 2
        self.density_rel = rel

    def _dens_wts(self, V):
        """Per-axis neighbour weights of the q-GGMRF density prior at V (its surrogate curvature rho'(d) / d per
        neighbour pair), or None for the quadratic prior."""
        if self.density_prior == 'quadratic' or not bool(torch.isfinite(self.sigma_V).any()):
            return None
        from mbirtorch.qggmrf import b_tilde_by_definition
        out = []
        for d in range(3):
            df = V.diff(dim=d)
            w = torch.stack([2 * b_tilde_by_definition(df[..., r], float(self.sigma_V[r]), QGGMRF_P, QGGMRF_Q, QGGMRF_T)
                             if torch.isfinite(self.sigma_V[r]) else torch.zeros_like(df[..., r]) for r in range(self.R)], -1)
            out.append(self.voxel_scale * w)
        return out

    def dens_lap(self, x, wts):
        """The density prior's curvature (or, at x = V, its gradient) applied to x: a Laplacian, weighted per pair."""
        if wts is None:
            return self.smooth_V * self.laplacian(x)
        out = torch.zeros_like(x)
        for d in range(3):
            df = x.diff(dim=d) * wts[d]; k = x.shape[d]
            out.narrow(d, 0, k - 1).sub_(df); out.narrow(d, 1, k - 1).add_(df)
        return out

    def dens_diag(self, wts):
        """The diagonal of dens_lap: per voxel, the sum of its pairs' weights."""
        if wts is None:
            return 6 * self.smooth_V
        out = torch.zeros(*wts[0].shape[:0], *self.V.shape, device=self.V.device, dtype=self.V.dtype)
        for d in range(3):
            k = self.V.shape[d]
            out.narrow(d, 0, k - 1).add_(wts[d]); out.narrow(d, 1, k - 1).add_(wts[d])
        return out

    def _dens_prior_value(self, V):
        if self.density_prior == 'quadratic':
            sq = lambda X: sum((d.double() ** 2).sum((0, 1, 2)) for d in (X.diff(dim=0), X.diff(dim=1), X.diff(dim=2)))
            return 0.5 * float((self.smooth_V.double() * sq(V)).sum())
        tot = 0.0
        for r in range(self.R):
            sx = float(self.sigma_V[r])
            if not np.isfinite(sx):
                continue
            for d in range(3):
                a = V[..., r].diff(dim=d).double().abs().clamp_min(QGGMRF_T * sx * QGGMRF_FLOOR_REL)
                ds = (a / (QGGMRF_T * sx)) ** (QGGMRF_Q - QGGMRF_P)
                tot += float((a ** QGGMRF_P / (QGGMRF_P * sx ** QGGMRF_P) * ds / (1 + ds)).sum())
        return self.voxel_scale * tot

    def material_voxels(self, V=None):
        """(n, n, n, R) bool: each material's own voxels, by mask_method (see __init__); with mask_freeze, the mask of
        the first call is kept."""
        method, freeze = getattr(self, 'mask_method', 'max'), getattr(self, 'mask_freeze', False)
        if freeze and getattr(self, '_mask', None) is not None:
            return self._mask
        V = self.V if V is None else V
        if method == 'max':
            m = V > 0.5 * V.amax((0, 1, 2), keepdim=True)
        else:
            m = torch.zeros_like(V, dtype=torch.bool)
            for r in range(V.shape[-1]):
                v = V[..., r]
                if float(v.max()) <= 0:
                    continue
                if method == 'median':
                    m[..., r] = v > MASK_MEDIAN_REL * v[v > MASK_FLOOR_REL * v.max()].median()
                else:
                    m[..., r] = v > _otsu_threshold(v[v > 0])
        if freeze:
            self._mask = m
        return m

    def _eq_mask(self):
        """Per material, where the equilibrium prior applies, (n, n, n, R): with the central stencil, the voxels whose
        six neighbours all hold the material; with the corner stencil, the corners (indexed by the voxel at their low
        side) whose eight surrounding voxels all hold it."""
        inside = self.material_voxels()
        self._eq_inside = inside                                                    # for the traction-free faces
        if getattr(self, 'traction_model', 'axis') in ('planefit', 'cutcell'):
            self._refresh_plane_fit_normal(inside.any(-1))                          # here, outside torch.func transforms
        if getattr(self, 'traction_model', 'axis') == 'cutcell':
            self._refresh_cutcell_areas(inside)
        if getattr(self, 'traction_sd', None) == 'curvature' and getattr(self, 'traction', False):
            self._refresh_traction_sd(inside)
        stencil = getattr(self, 'eq_stencil', 'central')
        if stencil == 'both':                                                       # a mask per stencil
            return torch.stack([self._stencil_mask(inside, 'central'), self._stencil_mask(inside, 'corner')])
        return self._stencil_mask(inside, stencil)

    @staticmethod
    def _stencil_mask(inside, stencil):
        """(n, n, n, R): where the equilibrium prior applies with stencil 'central' (voxels whose six neighbours hold
        the material), 'corner' (corners whose eight surrounding voxels hold it) or 'backward' (voxels whose three
        low-side neighbours hold it)."""
        m = inside.clone()
        if stencil == 'corner':
            for shift in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)):
                m &= torch.roll(inside, tuple(-v for v in shift), (0, 1, 2))
            for d in range(3):
                m.narrow(d, m.shape[d] - 1, 1).zero_()
            return m
        if stencil == 'backward':
            for d in range(3):
                m &= torch.roll(inside, 1, d)
                m.narrow(d, 0, 1).zero_()
            return m
        for d in range(3):
            m &= torch.roll(inside, 1, d) & torch.roll(inside, -1, d)
            m.narrow(d, 0, 1).zero_(); m.narrow(d, m.shape[d] - 1, 1).zero_()
        return m                                                                    # (n, n, n, R)

    @staticmethod
    def _stress(e, nu):
        """Stress / Young's modulus from strain (isotropic elasticity), in COMPONENTS order xx, yy, zz, xy, yz, xz."""
        lam_, mu_ = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
        tr = e[..., 0] + e[..., 1] + e[..., 2]
        return [lam_ * tr + 2 * mu_ * e[..., k] for k in range(3)] + [2 * mu_ * e[..., k] for k in (3, 4, 5)]

    def _traction(self, E):
        """Traction / Young's modulus on the sample's free faces, (n, n, n, R, 3 normals, 3): for each volume axis, at a
        material's voxels with an empty neighbour along it (no material at all), the stress times that axis' unit
        normal. A face against another material is bonded, not free, so it carries no traction condition. With
        traction_model='aligned', a face keeps its condition only where the surface normal (_fill_normal) lies within
        TRACTION_ALIGN_COS of its axis: flat, grid-aligned faces get it, curved and oblique faces do not (there the
        staircase normal would add false stress)."""
        out = []
        inside = self._eq_inside
        occupied = inside.any(-1)
        aligned = getattr(self, 'traction_model', 'axis') == 'aligned'
        for r, (Em, nu) in enumerate(self.elastic):
            sxx, syy, szz, sxy, syz, sxz = self._stress(E[..., r, :], nu)
            ins = inside[..., r]
            nrm = self._fill_normal(r, ins)[0] if aligned else None
            faces = []
            for j, (ax, t) in enumerate(((1, (sxx, sxy, sxz)), (0, (sxy, syy, syz)), (2, (sxz, syz, szz)))):   # volume axes (y, x, z)
                face = ins & ~(torch.roll(occupied, 1, ax) & torch.roll(occupied, -1, ax))
                if aligned:
                    face = face & (nrm[..., j].abs() >= TRACTION_ALIGN_COS)
                faces.append(torch.stack(t, -1) * face[..., None])
            out.append(torch.stack(faces, -2))
        return torch.stack(out, -3)

    def _eq_residual(self, E, mask, surface=None):
        """The equilibrium prior's residual: div(sigma) / Young's modulus on the interior, and with traction=True the
        face tractions, flattened per voxel. surface is the traction's surface geometry from _surface_parts, or None to
        compute it here."""
        if getattr(self, 'eq_stencil', 'central') == 'both':
            div = torch.cat([self._divergence(E, mask[0], 'central').reshape(*E.shape[:3], -1),
                             self._divergence(E, mask[1], 'corner').reshape(*E.shape[:3], -1)], -1)
        else:
            div = self._divergence(E, mask).reshape(*E.shape[:3], -1)
        if not self.traction:
            return div
        model = getattr(self, 'traction_model', 'axis')
        t = self._traction_normal(E, surface) if model in ('normal', 'planefit') else self._traction_cutcell(E) \
            if model == 'cutcell' else self._traction(E)
        sc = self._traction_scale()
        if torch.is_tensor(sc):                                                     # per voxel and material
            t = t * sc.reshape(sc.shape + (1,) * (t.dim() - sc.dim())).to(t.dtype)
            sc = 1.0
        return torch.cat([div, sc * t.reshape(*E.shape[:3], -1)], -1)

    def _eq_residual_rms(self, E, mask):
        """The RMS of the equilibrium residual (_eq_residual) at strain E."""
        return float(self._eq_residual(self._elastic(E), mask).pow(2).mean().sqrt())

    def _project_equilibrium(self, X, mask):
        """X less the least change that makes its equilibrium residual zero, X - L^T (L L^T)^-1 L X, with L the
        equilibrium residual operator (_eq_residual: the divergence on mask and, with traction, the free faces'
        traction). L is linear in the strain, and L L^T is inverted by conjugate gradients (HARD_EQ_CG_ITERS,
        HARD_EQ_TOL). It needs no d0 field."""
        if getattr(self, 'D', None) is not None:
            raise ValueError('hard_equilibrium does not support a d0 field')
        X = X.detach()
        L = lambda Y: self._eq_residual(Y, mask)
        _, vjp = torch.func.vjp(L, torch.zeros_like(X))
        Lt = lambda y: vjp(y)[0]
        b = L(X); y = torch.zeros_like(b); res = b.clone(); d = res.clone()
        rr = float((res * res).sum()); rr0 = rr
        for _ in range(HARD_EQ_CG_ITERS):
            if rr <= HARD_EQ_TOL ** 2 * rr0 or rr0 == 0.0:
                break
            q = L(Lt(d)); al = rr / max(float((d * q).sum()), 1e-300)
            y += al * d; res -= al * q; rr_new = float((res * res).sum()); d = res + (rr_new / rr) * d; rr = rr_new
        self.last_projection = dict(residual_before=math.sqrt(rr0), residual_after=math.sqrt(max(rr, 0.0)))
        return X - Lt(y)

    def _traction_scale(self):
        """The traction residual's weight relative to the divergence's: the equilibrium prior's standard deviation over
        the traction's (traction_sd). With traction_sd='curvature' it is a tensor (n, n, n, R)."""
        sd = getattr(self, 'traction_sd', None)
        if sd is None:
            return 1.0
        if sd == 'curvature':
            if getattr(self, '_traction_sd_map', None) is None:
                self._refresh_traction_sd(self._eq_inside)
            return self.eq_sd / self._traction_sd_map
        if sd == 'grid':
            sd = TRACTION_OFFSET * self.smooth_sd
        return self.eq_sd / float(sd)

    @torch.no_grad()
    def _surface_curvature(self, occupied):
        """(n, n, n): the sample surface's curvature |k1| + |k2| (per voxel) at its boundary voxels, from the differences
        of the plane-fit normals between neighbouring boundary voxels, and zero elsewhere."""
        if getattr(self, '_plane_fit_cache', None) is None:
            self._refresh_plane_fit_normal(occupied)
        nn = self._plane_fit_cache[1]
        has = nn.abs().sum(-1) > 0
        J = torch.zeros(nn.shape[:3] + (3, 3), dtype=nn.dtype, device=nn.device)        # J[..., j, i] = dn_j / dx_i
        for i, ax in enumerate((1, 0, 2)):                                               # volume axes of x, y, z
            fwd, bwd = torch.roll(nn, -1, ax), torch.roll(nn, 1, ax)
            hf, hb = torch.roll(has, -1, ax), torch.roll(has, 1, ax)
            both = (hf & hb)[..., None]
            d = torch.where(both, 0.5 * (fwd - bwd), torch.where(hf[..., None], fwd - nn, torch.where(hb[..., None], nn - bwd, 0.0)))
            J[..., :, i] = d
        Jb, nb = J[has].double().cpu(), nn[has].double().cpu()                           # the boundary voxels only, on the CPU
        P = torch.eye(3, dtype=torch.float64) - nb[:, :, None] * nb[:, None, :]          # (a batched GPU eigensolver failed
        Jt = P @ Jb @ P                                                                  # on the whole grid, q1367)
        ev = torch.linalg.eigvalsh(0.5 * (Jt + Jt.transpose(-1, -2)))
        out = torch.zeros(nn.shape[:3], dtype=nn.dtype, device=nn.device)
        out[has] = ev.abs().sum(-1).to(nn.dtype).to(nn.device)                           # the third eigenvalue is ~0 (along n)
        return out

    @torch.no_grad()
    def _refresh_traction_sd(self, inside):
        """Store traction_sd='curvature''s standard deviation per voxel and material, (n, n, n, R): the stress RMS / Young's
        modulus on the material's boundary voxels at the current strain, times TRACTION_FLAT_REL + TRACTION_CURV_REL x the
        surface curvature, and at least the equilibrium prior's standard deviation. Call it outside torch.func transforms."""
        occupied = inside.any(-1)
        kappa = self._surface_curvature(occupied).to(self.E.dtype)
        sd = torch.full(inside.shape, float(self.eq_sd), dtype=self.E.dtype, device=self.E.device)
        E = self._elastic(self.E.detach())
        for r, (Em, nu) in enumerate(self.elastic):
            ins = inside[..., r]
            bnd = torch.zeros_like(ins)
            for ax in range(3):
                bnd |= ins & ~(torch.roll(occupied, 1, ax) & torch.roll(occupied, -1, ax))
            if not bool(bnd.any()):
                continue
            S = torch.stack(self._stress(E[..., r, :], nu), -1)
            rms = float((S[bnd] ** 2).sum(-1).mean().sqrt())
            sd[..., r] = torch.clamp(rms * (TRACTION_FLAT_REL + TRACTION_CURV_REL * kappa), min=float(self.eq_sd))
        self._traction_sd_map = sd

    def _fill_normal(self, r, ins):
        """(n, n, n, 3): material r's outward surface normal (x, y, z), minus the gradient of its fill fraction (its
        volume fraction over its median on the mask's voxels that hold it, clipped to [0, 1]); and the fill fraction."""
        v = self.V.detach()[..., r]
        held = ins & (v > 0)
        typ = v[held].median() if bool(held.any()) else torch.ones((), device=v.device, dtype=v.dtype)
        fill = (v / typ.clamp_min(torch.finfo(v.dtype).tiny)).clamp(0, 1)
        g = torch.stack([0.5 * (torch.roll(fill, -1, ax) - torch.roll(fill, 1, ax)) for ax in (1, 0, 2)], -1)
        return -g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12), fill

    def _refresh_plane_fit_normal(self, occupied):
        """Recompute the sample's outward surface normal (x, y, z) at its boundary voxels, (n, n, n, 3), from local plane
        fits to the exposed voxel faces of the occupied voxels (surface.plane_fit_normals, as in MONSTR), when the
        occupied voxels have changed.  Call it outside torch.func transforms, which cannot copy tensors to the host."""
        from .surface import plane_fit_normals
        occ = occupied.detach().cpu().numpy()
        key = hash(occ.tobytes())
        cache = getattr(self, '_plane_fit_cache', None)
        if cache is None or cache[0] != key:
            n = plane_fit_normals(occ.transpose(2, 0, 1)).transpose(1, 2, 0, 3)    # volume axes (y, x, z) <-> (z, y, x)
            self._plane_fit_cache = (key, torch.as_tensor(n, dtype=self.V.dtype, device=occupied.device))

    def _traction_normal(self, E, surface=None):
        """Traction / Young's modulus on the free surface, (n, n, n, R, 3), at the voxels of _traction's faces: the
        outward normal n is minus the gradient of the material's fill fraction (its volume fraction over its median on
        the voxels that hold it, clipped to [0, 1]); the surface lies (fill - 1/2) w voxels from the voxel centre along n (w = |n_x| + |n_y| +
        |n_z|, the voxel's width along n); and the traction there is sigma . n plus that distance times the normal
        derivative of sigma . n, by differences toward the material's interior. surface is the geometry from
        _surface_parts, or None to compute it here."""
        surface = self._surface_parts() if surface is None else surface
        out = []
        for r, (Em, nu) in enumerate(self.elastic):
            nrm, fill, bnd = surface[r]
            s = self._stress(E[..., r, :], nu)                                    # xx, yy, zz, xy, yz, xz
            out.append(self._normal_traction(s, nrm, fill, bnd))
        return torch.stack(out, -2)

    def _surface_parts(self):
        """Returns, per material, the surface geometry of _traction_normal: the outward normal (n, n, n, 3), the fill
        fraction (n, n, n) and the boundary voxels (n, n, n). They depend on the volume fractions and the material
        masks only, so a caller that applies the equilibrium prior many times at one state computes them once."""
        inside = self._eq_inside
        occupied = inside.any(-1)
        out = []
        for r in range(len(self.elastic)):
            ins = inside[..., r]
            bnd = torch.zeros_like(ins)
            for ax in range(3):
                bnd |= ins & ~(torch.roll(occupied, 1, ax) & torch.roll(occupied, -1, ax))
            nrm, fill = self._fill_normal(r, ins)
            if getattr(self, 'traction_model', 'axis') == 'planefit':
                if getattr(self, '_plane_fit_cache', None) is None:
                    self._refresh_plane_fit_normal(occupied)
                nrm = self._plane_fit_cache[1]
            out.append((nrm, fill, bnd))
        return out

    def _eq_operator(self, mask):
        """Returns the equilibrium prior's gradient as a function of the strain X, eq_w L^T L X, with L the equilibrium
        residual (_eq_residual) on mask. Use it to apply the prior many times at one state of the volume fractions, as
        the conjugate gradients of a volume step do. The traction's surface geometry is computed once, here, and the
        results are the same as computing it at each call. With eq_compile True, or unset on a GPU with EQ_COMPILE
        True, the function is compiled by torch.compile, which fuses its many small operations into a few kernels; its
        results then differ from the uncompiled ones at the level of rounding."""
        surface = self._surface_parts() if self.traction and getattr(self, 'traction_model', 'axis') in ('normal', 'planefit') \
            else None
        w = self.eq_w

        def apply(X):
            r, back = torch.func.vjp(lambda Y: self._eq_residual(Y, mask, surface), X)
            return w * back(r)[0]
        on = getattr(self, 'eq_compile', None)
        if on is None:                     # the default: compile on a GPU only (a CPU compile is slow to build)
            on = EQ_COMPILE and mask.is_cuda
        if not on:
            return apply
        key = (self._eq_compile_key(mask, surface), w)
        kept = getattr(self, '_eq_compiled', None)
        if kept is not None and kept[0] == key:
            return kept[1]
        fn = self._compiled_eq(mask, surface, w)
        self._eq_compiled = (key, fn)
        return fn

    @staticmethod
    def _eq_compile_key(mask, surface):
        """Returns the identities and versions of the tensors that the compiled equilibrium operator holds."""
        ts = [mask] + ([t for part in surface for t in part] if surface is not None else [])
        return tuple((id(t), t._version) for t in ts)

    def _compiled_eq(self, mask, surface, w):
        """Returns eq_w L^T L X (as _eq_operator) as a function compiled by torch.compile, with mask, the surface
        geometry and the weight w bound as inputs, so that the compiled code is reused while their shapes stay the
        same."""
        flat = [t for part in surface for t in part] if surface is not None else []
        n_mat = len(surface) if surface is not None else 0
        compiled = TomoFit._EQ_COMPILED.get(id(self))
        if compiled is None:
            def op(X, mask_, w_, *flat_):
                surf = [tuple(flat_[3 * i:3 * i + 3]) for i in range(n_mat)] if n_mat else None
                r, back = torch.func.vjp(lambda Y: self._eq_residual(Y, mask_, surf), X)
                return w_ * back(r)[0]
            compiled = torch.compile(op, dynamic=False)
            TomoFit._EQ_COMPILED[id(self)] = compiled
        wt = torch.tensor(float(w), device=mask.device, dtype=self.E.dtype)
        return lambda X: compiled(X, mask, wt, *flat)

    @staticmethod
    def _normal_traction(s, nrm, fill, bnd):
        """The traction (n, n, n, 3) of the stress s (a list of the six components (n, n, n), xx, yy, zz, xy, yz, xz) on
        the surface with outward normal nrm (n, n, n, 3), at the boundary voxels bnd (zero elsewhere). The surface lies
        (fill - 1/2) w voxels from the voxel centre along n (w = |n_x| + |n_y| + |n_z|), and the traction there is
        sigma . n plus that distance times the normal derivative of sigma . n, by differences toward the interior."""
        axes = (1, 0, 2)                                                          # volume axes of x, y, z
        d = (fill - 0.5) * nrm.abs().sum(-1)
        idx = ((0, 3, 5), (3, 1, 4), (5, 4, 2))
        ds = []
        for k in range(6):                                                        # normal derivative of each component
            acc = 0.0
            for j, ax in enumerate(axes):
                back = s[k] - torch.roll(s[k], 1, ax); fwd = torch.roll(s[k], -1, ax) - s[k]
                acc = acc + nrm[..., j] * torch.where(nrm[..., j] > 0, back, fwd)
            ds.append(acc)
        t = torch.stack([sum((s[idx[i][j]] + d * ds[idx[i][j]]) * nrm[..., j] for j in range(3)) for i in range(3)], -1)
        return t * bnd[..., None]

    @torch.no_grad()
    def _refresh_cutcell_areas(self, inside):
        """Store each material's open face areas for traction_model='cutcell', a list over materials of (n, n, n, 3): the
        open share of each voxel's + face along x, y and z. A boundary voxel (with a plane-fit normal n) is cut by the
        plane normal to n whose inside part holds the voxel's fill fraction (_fill_normal), and a face's open area is the
        share of its points on the inside. A face between two cut voxels takes the mean of their estimates. A face
        between two uncut voxels of the material, or against another material (bonded), is fully open, and any other
        face is closed. Call it outside torch.func transforms."""
        occupied = inside.any(-1)
        if getattr(self, '_plane_fit_cache', None) is None:
            self._refresh_plane_fit_normal(occupied)
        nn = self._plane_fit_cache[1]
        dev, dt = nn.device, nn.dtype
        g = (torch.arange(CUTCELL_SUB, device=dev, dtype=dt) + 0.5) / CUTCELL_SUB - 0.5
        P = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)     # (x, y, z) offsets in a voxel
        q = torch.stack(torch.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
        axes = (1, 0, 2)                                                              # volume axes of x, y, z
        out = []
        for r in range(inside.shape[-1]):
            ins = inside[..., r]
            fill = self._fill_normal(r, ins)[1].to(dt)
            cut = ins & (nn.abs().sum(-1) > 0)
            N = nn[cut]; F = fill[cut]
            proj = P @ N.T                                                            # (points, cut voxels)
            lo = torch.full_like(F, -1.0); hi = torch.full_like(F, 1.0)
            for _ in range(CUTCELL_BISECT):                                           # offset d with share(p . n <= d) = fill
                mid = 0.5 * (lo + hi)
                low = (proj <= mid).to(dt).mean(0) < F
                lo = torch.where(low, mid, lo); hi = torch.where(low, hi, mid)
            d = 0.5 * (lo + hi)
            areas = []
            for j, ax in enumerate(axes):
                o = [k for k in range(3) if k != j]
                est = []
                for sgn in (1.0, -1.0):                                               # the voxel's + and - face estimates
                    Q = torch.zeros(len(q), 3, device=dev, dtype=dt)
                    Q[:, j] = 0.5 * sgn; Q[:, o[0]] = q[:, 0]; Q[:, o[1]] = q[:, 1]
                    a = torch.full(ins.shape, float('nan'), device=dev, dtype=dt)
                    a[cut] = ((Q @ N.T) <= d[None]).to(dt).mean(0)
                    est.append(a)
                own, nbr = est[0], torch.roll(est[1], -1, ax)                         # the + neighbour's - face estimate
                both = torch.stack([own, nbr]).nanmean(0)
                other = occupied & ~ins                                               # voxels of another material
                open_pair = (ins & torch.roll(ins | other, -1, ax)) | (other & torch.roll(ins, -1, ax))
                areas.append(torch.where(torch.isnan(both), open_pair.to(dt), both))
            out.append(torch.stack(areas, -1))
        self._cutcell_areas = out

    def _traction_cutcell(self, E):
        """The cut-cell (weak-form) equilibrium residual / Young's modulus on the boundary voxels of _traction_normal,
        (n, n, n, R, 3): for each voxel, the sum over its six faces of the face's open area (_refresh_cutcell_areas)
        times the stress flux through it. The face's stress is the mean of the two voxels' where the neighbour holds the
        material, and the voxel's own otherwise. The free surface carries no flux, so the sum is zero for a body in
        equilibrium whose surface is free of traction."""
        inside = self._eq_inside
        occupied = inside.any(-1)
        if getattr(self, '_cutcell_areas', None) is None:
            self._refresh_cutcell_areas(inside)
        idx = ((0, 3, 5), (3, 1, 4), (5, 4, 2))                                       # stress rows in COMPONENTS order
        axes = (1, 0, 2)                                                              # volume axes of x, y, z
        out = []
        for r, (Em, nu) in enumerate(self.elastic):
            ins = inside[..., r]
            bnd = torch.zeros_like(ins)
            for ax in range(3):
                bnd |= ins & ~(torch.roll(occupied, 1, ax) & torch.roll(occupied, -1, ax))
            s = self._stress(E[..., r, :], nu)
            A = self._cutcell_areas[r].to(E.dtype)
            res = [0.0, 0.0, 0.0]
            for j, ax in enumerate(axes):
                for sgn in (1, -1):
                    area = A[..., j] if sgn > 0 else torch.roll(A[..., j], 1, ax)
                    mn = torch.roll(ins, -sgn, ax)
                    for i in range(3):
                        c = s[idx[i][j]]
                        face = torch.where(mn, 0.5 * (c + torch.roll(c, -sgn, ax)), c)
                        res[i] = res[i] + sgn * area * face
            out.append(torch.stack(res, -1) * bnd[..., None])
        return torch.stack(out, -2)

    def _divergence(self, E, mask, stencil=None):
        """div(sigma) / Young's modulus on the mask, (n, n, n, R, 3), by stencil ('central', 'corner' or 'backward'; eq_stencil by
        default); volume axes (y, x, z), E in COMPONENTS order."""
        out = []
        stencil = stencil or getattr(self, 'eq_stencil', 'central')
        if stencil == 'corner':
            def D(a, ax):                       # at the corner on the high side of each voxel (see __init__)
                f = torch.roll(a, -1, ax) - a
                o1, o2 = (d for d in range(3) if d != ax)
                return 0.25 * (f + torch.roll(f, -1, o1) + torch.roll(f, -1, o2) + torch.roll(f, (-1, -1), (o1, o2)))
        elif stencil == 'backward':             # minus the transpose of the incompatibility prior's forward differences
            D = lambda a, ax: a - torch.roll(a, 1, ax)
        else:
            D = lambda a, ax: 0.5 * (torch.roll(a, -1, ax) - torch.roll(a, 1, ax))
        for r, (Em, nu) in enumerate(self.elastic):
            lam_, mu_ = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))       # Lame constants / Young's modulus
            e = E[..., r, :]; tr = e[..., 0] + e[..., 1] + e[..., 2]
            sxx, syy, szz = (lam_ * tr + 2 * mu_ * e[..., k] for k in range(3))
            sxy, syz, sxz = (2 * mu_ * e[..., k] for k in (3, 4, 5))
            dx, dy, dz = (lambda a: D(a, 1)), (lambda a: D(a, 0)), (lambda a: D(a, 2))
            f = torch.stack([dx(sxx) + dy(sxy) + dz(sxz), dx(sxy) + dy(syy) + dz(syz), dx(sxz) + dy(syz) + dz(szz)], -1)
            out.append(f * mask[..., r, None])
        return torch.stack(out, -2)

    def prior(self, V, E, mask=None):
        tot = (self.lam_E * float((E.double() ** 2 * self._scale_E()).sum()) + self._strain_prior_value(E)
               + self._dens_prior_value(V))
        if self.elastic is not None:
            mask = self._eq_mask() if mask is None else mask
            tot += 0.5 * self.eq_w * float((self._eq_residual(self._elastic(E), mask).double() ** 2).sum())
        if getattr(self, 'D', None) is not None:
            tot += float(self._d0_prior(self.D.double()))
        return agree_float(tot, V.device)        # with the rays split, process 0's value (the line searches compare it)

    def data_loss(self, V=None, E=None):
        """The deviance of all rays (no priors) for the volumes V, E, the current ones by default (then the fit's
        remembered value when a pass has computed it at this state)."""
        if V is None and E is None and self._is_synced():
            return self.fit.data_loss()
        V = self.V if V is None else V; E = self.E if E is None else E
        return self._loss_and_rays(V, E)[0]

    def heldout_deviance(self, held_out):
        """The deviance (no priors) of the rays where held_out (rays,) bool is True, at the current volumes and global
        parameters. Use it to score a fit on rays left out of its likelihood (held-out views). The rays in the fit's
        likelihood are the same afterwards."""
        fit = self.fit
        w0 = fit.ray_weight
        fit.ray_weight = held_out.to(fit.device, w0.dtype if w0 is not None else fit._t_cdt)
        try:
            with torch.no_grad():
                return self.data_loss(self.V, self.E)
        finally:
            fit.ray_weight = w0

    def detector_gain_step(self, iters=None):
        """Fits the fit's detector gain (FitB.set_detector_gain) at the current volumes and global parameters, with
        FitB.detector_gain_step (iters alternations, its default when None). Call it between the volume steps."""
        self._sync_if_needed()
        return self.fit.detector_gain_step() if iters is None else self.fit.detector_gain_step(iters)

    def _loss_and_rays(self, V, E):
        """Returns data_loss(V, E) and the ray maps (W, eps) that it projected from V and E."""
        W, eps = self.rays(V, E)
        cache = self.fit._state(self.fit.g); tot = 0.0
        with torch.no_grad():
            for sl in self.fit.chunks():
                tot += self.fit._chunk_total(self.fit.ray_loss(sl, W[sl], eps[sl], cache, eps_all=eps).sum())
        tot = all_sum_float(float(tot), V.device)
        if not math.isfinite(tot):
            _warn_once(self, 'nonfinite_loss', 'A trial state of the volumes gave a non-finite data loss (a NaN or '
                       'infinite volume fraction or strain), so the line search rejects that trial. The fit goes on '
                       'with a shorter step. If it recurs, look for the step that produced the non-finite values.')
        return tot, W, eps

    def loss(self, V=None, E=None, mask=None):
        return self.data_loss(V, E) + self.prior(self.V if V is None else V, self.E if E is None else E, mask)

    # ---- the Gauss-Newton step
    def _part(self, name=None):
        """With time_parts on (TIME_PARTS), adds the seconds since the last call to last_volume_parts[name]; name None
        starts a new step's record. It waits for the GPU first, so it slows the fit; leave it off except to profile."""
        if not getattr(self, 'time_parts', TIME_PARTS):
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        if name is None:
            self.last_volume_parts = {}
        else:
            self.last_volume_parts[name] = self.last_volume_parts.get(name, 0.0) + t - self._part_t
        self._part_t = t

    def _timed(self, name, f):
        """With time_parts on, returns f wrapped so that each call adds its seconds to last_volume_parts[name]. The
        conjugate-gradient solves use it to time their operator and their preconditioner, so those entries overlap
        the 'cg' and 'probes' parts. Without time_parts it returns f."""
        if not getattr(self, 'time_parts', TIME_PARTS):
            return f

        def g(*args):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t = time.perf_counter()
            out = f(*args)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.last_volume_parts[name] = self.last_volume_parts.get(name, 0.0) + time.perf_counter() - t
            return out
        return g

    def _pull_gradients(self, E, swts, eq, mask):
        """Returns the strain gradients of the priors at E for the pull map, as {term: [None, gradient]}: the
        ridge, the smoothness prior, and the equilibrium prior split into its divergence part and its traction part.
        eq is the volume step's equilibrium operator on mask."""
        out = {'ridge': [None, 2 * self.lam_E * E * self._scale_E()], 'smoothness': [None, self.strain_lap(E, swts)]}
        full = eq(self._elastic(E))
        if self.elastic is None or not self.traction:
            out['equilibrium'], out['traction'] = [None, full], [None, torch.zeros_like(E)]
            return out
        self.traction = False                     # the residual without the face tractions is the divergence alone
        try:
            r, back = torch.func.vjp(lambda Y: self._eq_residual(Y, mask), self._elastic(E))
            div = self.eq_w * back(r)[0]
        finally:
            self.traction = True
        out['equilibrium'], out['traction'] = [None, div], [None, full - div]
        return out

    def _pull_steps(self, pulls, H, prec, lam_, dV_, dE_, free, fE, proj_E):
        """Solves the volume step's damped Gauss-Newton system once for each term's gradient (PULL_CG_ITERS and
        PULL_CG_TOL). The solves are linear in the gradient, so the terms' steps add up to the step of the full
        gradient, up to the solves' residuals. The entry 'total' is that step, solved from the summed gradient, as a
        check. Returns {term: dict(V=step, E=step, cg_residual=...)} on the host."""
        Hd = lambda xV, xE: (lambda h: (h[0] + lam_ * dV_ * xV, h[1] + lam_ * dE_ * xE))(H(xV, xE))
        zero = lambda g, like: g if g is not None else torch.zeros_like(like)
        pulls = dict(pulls, total=[sum(zero(pulls[k][0], dV_) for k in PULL_TERMS),
                                   sum(zero(pulls[k][1], dE_) for k in PULL_TERMS)])
        out = {}
        for k in PULL_TERMS + ('total',):
            gV_, gE_ = pulls[k]
            bV = -(gV_ if gV_ is not None else torch.zeros_like(dV_)) * free
            bE = proj_E(-(gE_ if gE_ is not None else torch.zeros_like(dE_)) * fE)
            xV, xE = self._cg_solve(Hd, prec, bV, bE, PULL_CG_ITERS, PULL_CG_TOL)
            out[k] = dict(V=xV.cpu(), E=xE.cpu(), cg_residual=self.last_cg_residual)
        return out

    def volume_step(self):
        """One Gauss-Newton step on (V, E). Returns the step's Newton decrement per volume parameter (noise units).
        With time_parts on, last_volume_parts holds the seconds of the step's parts. With log_tries on, last_tries
        holds one record per try of the damping loop. _try_record, _try_parts, _spread_state_record and _path_probe
        list its entries. The records do not change the step. Each record costs further passes over the rays."""
        self._part()
        tries = [] if getattr(self, 'log_tries', False) else None
        self.last_tries = tries
        self.refresh_spread()                                  # the rays' strain spread at the current volumes
        self.fit.refresh_open_beam()                           # a shared open beam: the bound at the current state
        self._part('spread')
        fit, R, C = self.fit, self.R, self.C
        vb = int(getattr(self, 'volume_block', 1))
        bm = (lambda X: block_mean(X, vb)) if vb > 1 else (lambda X: X)
        if vb > 1 and not getattr(self, '_volume_blocked', False):
            self.V = bm(self.V); self._volume_blocked = True       # the start on the coarse grid (the rays follow)
        self._sync_if_needed()
        cache = fit._state(fit.g)
        P = fit.P
        nc = 3 * R if self.anisotropic else 2 * R                                   # (W, U) and, anisotropic, U_tr
        G = torch.zeros(P, nc, device=fit.device, dtype=torch.float64)
        F = torch.zeros(P, nc, nc, device=fit.device, dtype=torch.float64)
        devs = []
        spreads = [] if (getattr(self, 'spread_gradient', True) and getattr(self, 'edge_spread', False)
                         and fit.eps_sd is not None) else None
        # spread_curvature: the rays' Fisher blocks with the spread as a function of the ray's sums (_spread_blocks)
        curved = spreads is not None and getattr(self, 'spread_curvature', False)
        blocks = [] if curved else None
        Fx = torch.zeros(P, nc + R, nc + R, device=fit.device, dtype=torch.float32) if curved else None
        # spread_trials: the line search's trials refresh the rays' strain spread
        follow = getattr(self, 'spread_trials', None)
        follow = bool(getattr(self, 'edge_spread', False)) and (curved if follow is None else bool(follow))
        rule = getattr(self, 'damp_rule', 'fixed')
        if rule not in ('fixed', 'gain'):
            raise ValueError(f'damp_rule is {rule!r}; it must be fixed or gain')
        gain_rule = rule == 'gain'
        if gain_rule and getattr(self, 'edge_spread', False) and not (follow and getattr(self, 'spread_gradient', True)):
            raise ValueError('damp_rule gain with edge_spread needs spread_trials and spread_gradient: the gain ratio '
                             'compares the loss whose spread follows the volumes with the gradient\'s model of it')
        if gain_rule and getattr(self, 'hard_equilibrium', False) and self.elastic is not None:
            raise ValueError('damp_rule gain does not work with hard_equilibrium: the projected step is not the one '
                             'that the model\'s prediction is made for. Use damp_rule fixed.')
        own = torch.zeros(P, R, device=fit.device, dtype=torch.float64) if (curved and tries is not None) else None
        more = {}                                  # the spread's arguments, passed only when they are used
        if spreads is not None:
            more['spread'] = spreads
        if blocks is not None:
            more['spread_fisher'] = blocks
        with torch.no_grad():
            for sl in fit.chunks():
                G[sl], F[sl] = fit.ray_system(sl, cache, deviance=devs, **more)
                if blocks:
                    part = blocks.pop()
                    if part is None:                                      # no spread: the curvature stays as it is
                        curved, Fx, own = False, None, None
                    elif Fx is not None:
                        Fx[sl] = self._spread_blocks(sl, F[sl], *part).float()
                        if own is not None:                               # log_tries: the spread's own information
                            own[sl] = torch.diagonal(part[1], dim1=1, dim2=2)
        fit.remember_data_loss(all_sum_float(float(sum(devs)), fit.device))     # the deviance at this synced state
        self._part('ray_system')
        spread_V = spread_E = None
        G_before = None
        spread_state = None                        # log_tries: the rays' spread and the loss's pull on it
        if spreads and spreads[0] is not None:
            gs = torch.cat(spreads, 0)
            if tries is not None:                  # log_tries: the gradient without the part through the spread
                G_before = G[:, :2 * R].clone()
                spread_state = self._spread_state_record(gs, own)
            with torch.no_grad():
                spread_V, spread_E = self._spread_chain(gs, G)
            del spreads, gs
            self._part('spread_gradient')
        del own
        spread_grad = None                         # log_tries: the gradient's part through the spread, in V and in E
        if G_before is not None:
            with torch.no_grad():
                dG = (G[:, :2 * R] - G_before).float()
                sW, sU = self._back(dG[:, :R], dG[:, R:], torch.zeros_like(dG[:, :R]) if self.anisotropic else None)
                spread_grad = (sW + (self.E * sU).sum(-1) + spread_V, self.V[..., None] * sU + spread_E)
            del G_before, dG, sW, sU
        G, F = G.float(), F.float()
        Ffull, F = F, F[:, :2 * R, :2 * R].contiguous()            # the preconditioners use the (W, U) part
        Fplain = Ffull if (curved and tries is not None) else None    # log_tries: the blocks without the spread
        if curved:
            Ffull = Fx                                             # the curvature's blocks carry the spread
        del Fx, blocks
        gT = G[:, 2 * R:] if self.anisotropic else None
        V, E = self.V, self.E
        mask = self._eq_mask() if self.elastic is not None else None
        eq = self._eq_operator(mask) if self.elastic is not None else (lambda X: torch.zeros_like(X))
        bGW, bGU = self._back(G[:, :R], G[:, R:2 * R], gT)
        self._wts = wts = self._dens_wts(V)
        gV = bGW + (E * bGU).sum(-1) + self.dens_lap(V, wts)
        if spread_V is not None:
            gV = gV + spread_V
        del bGW, spread_V
        pulls = None
        if self.pull_request:                                    # the gradient's parts in V (the rest hold V)
            dens_ = self.dens_lap(V, wts)
            pulls = {'data': [gV - dens_, None], 'density': [dens_, None]}
            del dens_
        # Jacobi preconditioner from the ray Fisher diagonals (for the strain parts, each view's weight squared). Each
        # back projection takes only its own channels.
        dWW = torch.diagonal(F[:, :R, :R], dim1=1, dim2=2); dUU = torch.diagonal(F[:, R:, R:], dim1=1, dim2=2)
        dWU = torch.diagonal(F[:, :R, R:], dim1=1, dim2=2)
        P_ = dWW.shape[0]
        bUU = self.proj.with_q(R * C).back((dUU[:, :, None] * self.w_ray[:, None, :] ** 2).reshape(P_, R * C).contiguous()).reshape(*V.shape[:3], R, C)
        if getattr(self, 'prior_scaling', 'fixed') == 'fisher' and self.prior_scale is None:
            self.set_prior_scale(V[..., None] ** 2 * bUU)                         # once, at the first volume step
        swts = self._strain_wts(E)                                                     # the prior's gradient weights
        gE = V[..., None] * bGU + 2 * self.lam_E * E * self._scale_E() + self.strain_lap(E, swts) + eq(self._elastic(E))
        if spread_E is not None:
            gE = gE + spread_E
        if pulls is not None:                                    # the gradient's parts in E
            pulls.update(self._pull_gradients(E, swts, eq, mask))
            pulls['data'][1] = gE - sum(pulls[k][1] for k in PULL_TERMS[2:])
        del bGU, swts, spread_E
        cwts = self._strain_wts(E, curvature=True)                                     # the curvature's weights
        free = self._free_density(V, bm(gV)) & (not getattr(self, 'hold_volume', False))  # V's active bounds held
        fE = self.support_mask().expand_as(E) & (not self.hold_strain)              # strain free inside the support
        bWW = self.proj.with_q(R).back(dWW.contiguous())
        bWU = self.proj.with_q(R * C).back((dWU[:, :, None] * self.w_ray[:, None, :]).reshape(P_, R * C).contiguous()).reshape(*V.shape[:3], R, C)
        eq_diag = 12.0 * self.eq_w if self.elastic is not None else 0.0          # rough scale of the equilibrium curvature
        dV_ = bWW + (E * E * bUU).sum(-1) + 2 * (E * bWU).sum(-1) + self.dens_diag(wts)
        dE_ = V[..., None] ** 2 * bUU + 2 * self.lam_E * self._scale_E() + self.strain_diag(cwts) + eq_diag
        del bWW, bUU, bWU                        # the back projections are not needed in the solve
        # AndersonMixing's scale needs the diagonal; without it, it is not kept (two volume-sized arrays)
        self.last_diagonal = (dV_, dE_) if getattr(self, 'keep_diagonal', False) else None

        def H_data(xV, xE):                                                        # the data's curvature alone
            return self._data_curvature(Ffull, V, E, xV, xE)

        H_data = self._timed('cg_data', H_data)

        def H_full(xV, xE):
            hV, hE = H_data(xV, xE)
            if self.hold_strain:                       # the strain's rows are held, so their priors' products are left out
                return (hV + self.dens_lap(xV, wts)) * free, torch.zeros_like(hE)
            return ((hV + self.dens_lap(xV, wts)) * free,
                    (hE + 2 * self.lam_E * xE * self._scale_E() + self.strain_lap(xE, cwts) + eq(xE)) * fE)

        H_full = self._timed('cg_operator', H_full)

        evidence_due = (getattr(self, 'prior_scaling', 'fixed') == 'evidence'
                        and getattr(self, '_volume_steps', 0) - getattr(self, '_last_evidence_step', 0) >= getattr(self, 'evidence_every', EVIDENCE_EVERY)
                        and getattr(self, '_last_rel_step', 1.0) < EVIDENCE_SETTLE)
        probes_due = evidence_due or bool(getattr(self, '_uncertainty_probes', 0))
        bE = None
        self._part('gradient')
        for _ in range(DAMP_TRIES):
            # A retry frees the last pass's preconditioner and solver arrays before it builds its own.
            prec = xV = xE = rV = rE = zV = zE = dV = dE = hV = hE = None
            lam_ = self.damp
            pV = dV_ * (1 + lam_) + 1e-12
            if self.precond == 'block':
                prec = self._block_preconditioner(F, lam_, dV_, dE_, free, fE, mask)
            elif self.precond in ('fft', 'fft_ray'):
                prec = self._fft_preconditioner(F, lam_, pV, dE_, free, fE)
            else:
                prec = lambda rV, rE, pE=dE_ * (1 + lam_): (rV / pV, rE / pE)
            if vb > 1:              # the volume part of the solve stays in the block-constant volumes
                prec = lambda rV, rE, p0=prec: (lambda z: (bm(z[0]), z[1]))(p0(bm(rV), rE))
            self._part('preconditioner')
            prec = self._timed('cg_preconditioner', prec)
            proj_E = self._mean_projector(V, fE, full=self.zero_mean_step == 'full') if self.zero_mean_step else (lambda X: X)
            H = H_full
            if self.zero_mean_step:                                                  # CG within the constraint's subspace
                # Each pass wraps H_full and this pass's preconditioner, bound when the wrapper is made.  A wrapper
                # that looked them up when called would, on a retry, call itself (a RecursionError in q363 and q368).
                prec = lambda rV, rE, p0=prec, pj=proj_E: (lambda z: (z[0], pj(z[1])))(p0(rV, rE))
                H = lambda xV, xE, pj=proj_E: (lambda h: (h[0], pj(h[1])))(H_full(xV, xE))
            if probes_due:                         # with this step's curvature, before the step moves the state
                Hd = lambda xV, xE: (lambda h: (h[0] * free, proj_E(h[1] * fE)))(H_data(xV, xE))
                counts = getattr(self, 'probe_cg_iters', EVIDENCE_CG_ITERS)
                if isinstance(counts, (list, tuple)):      # the map at several solve lengths, with the same probes
                    n_un, self.strain_sd_by_iters, self.probe_cost_by_iters = self._uncertainty_probes, {}, {}
                    for j, it_ in enumerate(counts):
                        self.probe_cg_iters, self._uncertainty_probes = int(it_), n_un
                        self._run_probes(H, prec, proj_E, fE, cwts, evidence_due and j == 0, Hd)
                        self.strain_sd_by_iters[int(it_)] = self.strain_sd
                        self.probe_cost_by_iters[int(it_)] = self.last_probe_cost
                    self.probe_cg_iters = list(counts)
                else:
                    self._run_probes(H, prec, proj_E, fE, cwts, evidence_due, Hd)
                probes_due = False
            self._part('probes')
            if pulls is not None:                  # the first pass, before the step moves the state
                self.last_pull = self._pull_steps(pulls, H, prec, lam_, dV_, dE_, free, fE, proj_E)
                pulls = None; self.pull_request = False
            # The strain's right-hand side is the same in every pass, so it is made once and the gradient is freed.
            if bE is None:
                bE = proj_E(-gE * fE); gE = None
            bV = -gV * free
            xV, xE = torch.zeros_like(V), torch.zeros_like(E)
            rV, rE = bV.clone(), bE.clone()
            zV, zE = prec(rV, rE)
            rz0 = agree_float(float((rV * zV).sum() + (rE * zE).sum()), V.device)
            warm = self._prev_step if (self.cg_warm and self._prev_step is not None and self._prev_step[0].shape == V.shape) else None
            if warm is not None:
                x0V, x0E = warm[0] * free, proj_E(warm[1] * fE)
                hV, hE = H(x0V, x0E)
                hV = hV + lam_ * dV_ * x0V; hE = hE + lam_ * dE_ * x0E
                if agree_float(float(-(bV * x0V).sum() - (bE * x0E).sum() + 0.5 * ((x0V * hV).sum() + (x0E * hE).sum())),
                               V.device) < 0:
                    xV, xE, rV, rE = x0V.clone(), x0E.clone(), bV - hV, bE - hE
                    zV, zE = prec(rV, rE)
            dV, dE = zV.clone(), zE.clone()
            if getattr(self, 'cg_device_scalars', CG_DEVICE_SCALARS):
                rz = self._cg_on_device(H, prec, lam_, dV_, dE_, xV, xE, rV, rE, zV, zE, dV, dE)
            else:
                rz = agree_float(float((rV * zV).sum() + (rE * zE).sum()), V.device)
            for _ in range(0 if getattr(self, 'cg_device_scalars', CG_DEVICE_SCALARS) else self.cg_iters):
                if not rz > 0:                   # converged exactly (or NaN): the next update would divide by zero (q1377)
                    break
                hV, hE = H(dV, dE)
                hV = hV + lam_ * dV_ * dV; hE = hE + lam_ * dE_ * dE
                a = rz / max(float((dV * hV).sum() + (dE * hE).sum()), 1e-30)
                xV += a * dV; xE += a * dE; rV -= a * hV; rE -= a * hE
                zV, zE = prec(rV, rE)
                rz_new = agree_float(float((rV * zV).sum() + (rE * zE).sum()), V.device)   # the loop's test agrees
                dV, dE = zV + (rz_new / rz) * dV, zE + (rz_new / rz) * dE; rz = rz_new
            bad_V, bad_E = int((~torch.isfinite(xV)).sum()), int((~torch.isfinite(xE)).sum())
            if bad_V or bad_E:
                _warn_once(self, 'nonfinite_step', f'The volume step\'s solution has {bad_V} non-finite volume entries '
                           f'and {bad_E} non-finite strain entries (preconditioned residual {rz:.3g}). They are set to '
                           f'zero, so those voxels do not move in this step. The rest of the step is kept.')
                xV = torch.nan_to_num(xV, nan=0.0, posinf=0.0, neginf=0.0)
                xE = torch.nan_to_num(xE, nan=0.0, posinf=0.0, neginf=0.0)
                self.nonfinite_step = dict(volume=bad_V, strain=bad_E, rz=float(rz))
            # With the rays split, every process takes process 0's solution and numbers, so that the line search
            # evaluates the same trials and takes the same branches everywhere (each process solved on its own copy of
            # the volumes, and a GPU's rounding can differ between processes).
            agree_(xV, xE)
            rz = agree_float(rz, V.device)
            # The residual's size is kept as a number, and the solver's arrays are freed before the line search.
            self._part('cg')
            cg_plain = math.sqrt(float((rV ** 2).sum() + (rE ** 2).sum()) / max(float((bV ** 2).sum() + (bE ** 2).sum()), 1e-300))
            rV = rE = zV = zE = dV = dE = hV = hE = None
            # The Newton decrement squared. bE = proj_E(-gE fE), and xE lies in proj_E's range, so bE . xE = -gE fE . xE.
            dec = agree_float(float(-(gV * free * xV).sum() + (bE * xE).sum()), V.device)
            l0 = self.loss(mask=mask)
            lean = self.lean_passes

            if getattr(self, 'hard_equilibrium', False) and self.elastic is not None:
                if self._eq_residual_rms(E, mask) > HARD_EQ_TOL:          # the current strain, once (then it stays)
                    E = self._project_equilibrium(E, mask); self.E = E
                xE = self._project_equilibrium(xE, mask)                    # the update, so every trial stays in it
            d0 = self.data_loss() if follow else None      # spread_trials: the data loss at the start, for a return to it
            # The quadratic model, without the damping, at the move of the full step's trial. The trial clamps the
            # volume fractions, so its move can differ from the step.
            model = None
            if gain_rule or tries is not None:
                mV = (V + xV).clamp(0, self.v_max) - V
                hV, hE = H(mV, xE)
                slope = agree_float(float(-(gV * free * mV).sum() + (bE * xE).sum()), V.device)
                quad = agree_float(float((mV * hV).sum() + (xE * hE).sum()), V.device)
                model = dict(slope=slope, curvature=quad, predicted=slope - 0.5 * quad)
                if Fplain is not None:                     # log_tries: the part of that curvature through the spread
                    hV, hE = self._data_curvature(Ffull, V, E, mV, xE)
                    cV, cE = self._data_curvature(Fplain, V, E, mV, xE)
                    model['spread_curvature'] = agree_float(float((mV * (hV - cV)).sum() + (xE * (hE - cE)).sum()),
                                                            V.device)
                    cV = cE = None
                mV = hV = hE = None
            rec = None
            if tries is not None:
                rec = self._try_record(lam_, dec, l0, V, E, xV, xE, fE, spread_grad, mask)
                rec.update(self._try_parts(V, xV, xE, -gV * free * xV, bE * xE))
                if spread_state is not None:
                    rec['spread'] = spread_state
                rec['probe'] = self._path_probe(V, E, xV, xE, TRY_LOG_ALPHAS[-1], mask)
                tries.append(rec)

            def held(alpha):
                # The loss at alpha times the step with the ray maps that the fit holds, as (loss, data loss).
                Vt, Et = (V + alpha * xV).clamp(0, self.v_max), E + alpha * xE
                d1 = self._loss_and_rays(Vt, Et)[0]
                return d1 + self.prior(Vt, Et, mask), d1

            def at(alpha, beta=0.0):
                Vn, En = V + alpha * xV, E + alpha * xE
                if beta:
                    Vn, En = Vn + beta * pV, En + beta * pE
                Vn = Vn.clamp(0, self.v_max)
                if follow:                        # spread_trials: the fit takes the trial's volumes, maps and spread
                    self.V, self.E = Vn, En; self.sync(); self.refresh_spread()
                    d1 = self.data_loss()
                    if not math.isfinite(d1):     # a trial with a non-finite loss is never the best one
                        d1 = math.inf
                    return d1 + self.prior(Vn, En, mask), d1, Vn, En
                if lean:                          # lean_passes: the trial's ray maps also, for the sync after the step
                    d1, Wn, en = self._loss_and_rays(Vn, En)
                    return d1 + self.prior(Vn, En, mask), d1, Vn, En, (Wn, en)
                d1 = self.data_loss(Vn, En)
                return d1 + self.prior(Vn, En, mask), d1, Vn, En

            def keep_best(tried):
                # With lean_passes, only the best trial so far (the one that min below picks) keeps its volumes and maps.
                if lean:
                    best = min(tried, key=lambda k: tried[k][0])
                    for k in list(tried):
                        if k != best and tried[k][2] is not None:
                            tried[k] = tried[k][:2] + (None,) * (len(tried[k]) - 2)
                return tried
            # line search: the objective at step lengths 1 and 1/2, the parabola through them and l0, and its minimizer.
            # The Gauss-Newton model predicts the parabola l0 - alpha dec + alpha^2 dec / 2; where the true curvature
            # along the step is larger (strain enters through the edges, not log-linearly), the full step overshoots
            # and the iterates zig-zag (2026-10-23: successive strain steps had cosine -0.94)
            tried = keep_best({1.0: at(1.0), 0.5: at(0.5)})
            l1, lh = tried[1.0][0], tried[0.5][0]
            c = 2.0 * (l1 - 2.0 * lh + l0); b = (l1 - l0) - c
            self.last_line = dict(curvature_ratio=(2.0 * c / dec) if dec > 0 else None,
                                  cg_residual=math.sqrt(max(rz, 0.0) / rz0) if rz0 > 0 else None,
                                  cg_plain_residual=cg_plain)
            if c > 0:
                a_star = min(max(-b / (2.0 * c), LINE_ALPHA_RANGE[0]), LINE_ALPHA_RANGE[1])
                if all(abs(a_star - k) > 1e-3 for k in tried):
                    tried[a_star] = at(a_star); keep_best(tried)
            tried = {(k, 0.0): v for k, v in tried.items()}
            prev = self._prev_step if (self.momentum and self._prev_step is not None and self._prev_step[0].shape == V.shape) else None
            if prev is not None and c > 0:
                # the plane of the Gauss-Newton step x and the previous step p: the loss at p, p/2 and x + p gives the
                # quadratic's slope and curvature along p and its cross term; its minimizer is tried as well
                pV, pE = prev[0] * free, proj_E(prev[1] * fE)
                if getattr(self, 'hard_equilibrium', False) and self.elastic is not None:
                    pE = self._project_equilibrium(pE, mask)
                tried[(0.0, 1.0)] = at(0.0, 1.0); keep_best(tried)
                tried[(0.0, 0.5)] = at(0.0, 0.5); keep_best(tried)
                tried[(1.0, 1.0)] = at(1.0, 1.0); keep_best(tried)
                lp, lph, lxp = tried[(0.0, 1.0)][0], tried[(0.0, 0.5)][0], tried[(1.0, 1.0)][0]
                cp = 2.0 * (lp - 2.0 * lph + l0); bp = (lp - l0) - cp                # along p: l0 + bp t + cp t^2
                cxp = lxp - l0 - (b + c) - (bp + cp)                                  # the cross term's coefficient
                hpV, hpE = H(pV, pE)                                                   # the Gauss-Newton curvature along p
                gn_pp = float((pV * hpV).sum() + (pE * hpE).sum())
                self.last_line['previous_curvature_ratio'] = 2.0 * cp / gn_pp if gn_pp > 0 else None
                A = np.array([[2.0 * c, cxp], [cxp, 2.0 * cp]])
                if cp > 0 and np.linalg.det(A) > 0:
                    ab = np.linalg.solve(A, -np.array([b, bp]))
                    ab = (min(max(float(ab[0]), LINE_ALPHA_RANGE[0]), LINE_ALPHA_RANGE[1]),
                          min(max(float(ab[1]), MOMENTUM_RANGE[0]), MOMENTUM_RANGE[1]))
                    if all(abs(ab[0] - k[0]) + abs(ab[1] - k[1]) > 1e-3 for k in tried):
                        tried[ab] = at(*ab); keep_best(tried)
            for alpha in (0.25,):                                                    # the old fallback
                if min(v[0] for v in tried.values()) >= l0:
                    tried[(alpha, 0.0)] = at(alpha); keep_best(tried)
            (alpha, beta), chosen = min(tried.items(), key=lambda kv: kv[1][0])
            self._part('line_search')
            if chosen[2] is None:
                # keep_best dropped the chosen trial's volumes. That happens only if a trial replaced a better one under
                # the same key, so the trial is made again.
                chosen = at(alpha, beta)
            l_best, d1, Vn, En = chosen[:4]
            # The gain ratio: the loss's fall at the full step over the fall that the quadratic model predicts there.
            # A model that predicts no fall gives no ratio. A full step with a non-finite loss gives the lowest ratio.
            ratio = None
            if model is not None:
                l_full = tried[(1.0, 0.0)][0]
                if math.isfinite(model['predicted']) and model['predicted'] > 0 and math.isfinite(l0):
                    ratio = (l0 - l_full) / model['predicted'] if math.isfinite(l_full) else -math.inf
                self.last_line['gain_ratio'] = ratio
            self._check_log = None
            if rec is not None:
                rec['trials'] = [dict(alpha=k[0], beta=k[1], loss=v[0], data=v[1]) for k, v in tried.items()]
                rec['spread_check'] = self._check_log = []
                rec['gain'] = dict(model, ratio=ratio, spread_trials=follow)
            if follow:                                 # spread_trials: the fit holds the last trial's state
                if not l_best < l0:                    # no trial lowered the loss, so the fit returns to the start
                    self.V, self.E = V, E; self.sync(); self.refresh_spread(); fit.remember_data_loss(d0)
                elif not (self.V is Vn and self.E is En):
                    self.V, self.E = Vn, En; self.sync(); self.refresh_spread(); fit.remember_data_loss(d1)
            elif l_best < l0 and getattr(self, 'edge_spread', False) and SPREAD_CHECK_TRIES > 0:
                l_best, d1, Vn, En, f_ = self._spread_check(V, E, Vn, En, l0, mask)
                chosen = (l_best, d1, Vn, En, None)
                self.last_line['spread_check'] = f_
                alpha, beta = alpha * (f_ or 0.0), beta * (f_ or 0.0)
            self._part('spread_check')
            if l_best < l0:
                if rec is not None:
                    rec['accepted'] = dict(alpha=alpha, beta=beta, loss=l_best, data=d1)
                self.last_line['alpha'] = alpha; self.last_line['beta'] = beta
                self.last_step_se = self._step_se(alpha * alpha * dec)
                # the previous step serves momentum and cg_warm only; without them it is not kept (volume-sized)
                self._prev_step = (Vn - V, En - E) if (self.momentum or self.cg_warm) else None
                self._last_rel_step = float((En - E).norm() / E.norm().clamp_min(1e-30))   # the strain's relative move
                if follow:
                    pass                              # spread_trials: the fit holds the chosen trial's state already
                elif not lean:
                    self.V, self.E = Vn, En; self.sync(); fit.remember_data_loss(d1)
                elif getattr(self, 'normalize', False):
                    self.V, self.E = Vn, En           # normalize_fractions below projects the maps, so none is made here
                else:
                    self.V, self.E = Vn, En; self.sync(rays=chosen[4] if len(chosen) > 4 else None); fit.remember_data_loss(d1)
                if gain_rule:
                    self.damp = max(self.damp * _gain_factor(ratio, model['predicted']), DAMP_MIN)
                else:
                    self.damp = max(self.damp / DAMP_ACCEPT, DAMP_MIN)
                if getattr(self, 'normalize', False):
                    self.normalize_fractions()
                self._volume_steps = getattr(self, '_volume_steps', 0) + 1
                if (getattr(self, 'mask_freeze', False) and getattr(self, 'mask_refresh', True)
                        and self._volume_steps % MASK_CHECK_EVERY == 0):
                    self.last_line['remask'] = self.refresh_mask()
                return math.sqrt(max(dec, 0.0) / (V.numel() + E.numel())), l0 - l_best
            if rec is not None:                    # a rejected try: the loss at shorter steps, the spread held and refreshed
                rec['accepted'] = None
                # With spread_trials the line search's trials refresh the spread, so the held losses are taken apart.
                rec['held'] = [dict(alpha=a_, loss=t_[0], data=t_[1]) for a_ in TRY_LOG_ALPHAS
                               if follow or (a_, 0.0) not in tried for t_ in ((held if follow else at)(a_),)]
                rec['refreshed'] = self._refreshed_losses(V, E, xV, xE, TRY_LOG_ALPHAS, mask)
            self.damp *= DAMP_REJECT
        self.last_step_se = 0.0
        return float('nan'), 0.0

    def _data_curvature(self, Ffull, V, E, xV, xE):
        """Returns the data's Gauss-Newton curvature at the volumes (V, E) times the vector (xV, xE), for volume_step.
        Ffull holds the rays' Fisher blocks. With the blocks of _spread_blocks, the product includes how the rays'
        strain spread changes with the volumes."""
        R = self.R
        nc = 3 * R if self.anisotropic else 2 * R
        curved = Ffull.shape[1] > nc
        # With the rays split, each process projects the vector onto its own rays, and the back-projection sums
        # the processes' parts. That sum is the curvature times the vector only when every process holds the
        # same vector, so every process takes process 0's (in place; the CG's direction stays consistent).
        agree_(xV, xE)
        z = self._fwd(xV, E * xV[..., None] + V[..., None] * xE, trace=self.anisotropic)
        if curved:                                     # the change of the rays' second-moment sums
            z = z + (self._moment_fwd(V, E, xV, xE),)
        y = torch.einsum('pab,pb->pa', Ffull, torch.cat(z, 1))
        bW, bU = self._back(y[:, :R], y[:, R:2 * R], y[:, 2 * R:nc] if self.anisotropic else None)
        if not curved:
            return bW + (E * bU).sum(-1), V[..., None] * bU
        sV, sE = self._moment_back(V, E, y[:, nc:].contiguous())
        return bW + (E * bU).sum(-1) + sV, V[..., None] * bU + sE

    def _prior_parts(self, V, E, mask=None):
        """Return the prior's terms at (V, E) by name: ridge, smoothness, density and equilibrium (with the traction).
        Without a d0 field their sum is prior(V, E)."""
        parts = dict(ridge=self.lam_E * float((E.double() ** 2 * self._scale_E()).sum()),
                     smoothness=float(self._strain_prior_value(E)), density=float(self._dens_prior_value(V)))
        if self.elastic is not None:
            mask = self._eq_mask() if mask is None else mask
            parts['equilibrium'] = 0.5 * self.eq_w * float((self._eq_residual(self._elastic(E), mask).double() ** 2).sum())
        return parts

    def _try_record(self, damp, dec, l0, V, E, xV, xE, fE, spread_grad, mask):
        """Return the record of one try of volume_step's damping loop, for log_tries.

        The record holds the damping (damp) and the Newton decrement squared (decrement). The loss's slope along the
        step is minus the decrement. spread_slope is the part of that slope that comes through the rays' strain spread.
        The line search holds the spread, so its loss has the slope -decrement - spread_slope. The record also holds
        the loss, the data loss and the prior's parts at the start. strain_rms and volume_rms are the full step's RMS
        over the free strains and over the voxels with material. volume_step adds the line search's losses (trials),
        the spread check's losses (spread_check) and the accepted move (accepted, None for a rejected try). For a
        rejected try it adds the loss at TRY_LOG_ALPHAS times the full step, with the spread held (held) and with the
        spread refreshed (refreshed).

        volume_step also adds gain. It holds the quadratic model, without the damping, at the move of the full step's
        trial: the slope's size (slope), the curvature (curvature) and the predicted fall of the loss (predicted). It
        holds the gain ratio (ratio), which is the loss's fall at the full step over the predicted fall, and whether
        the trials refreshed the spread (spread_trials). With spread_curvature it holds the part of the curvature
        that comes through the spread (spread_curvature)."""
        parts = self._prior_parts(V, E, mask)
        prior = self.prior(V, E, mask)
        inside = V > 0
        rec = dict(damp=float(damp), decrement=float(dec), loss=float(l0), data=float(l0) - prior, prior=prior, prior_parts=parts,
                   strain_rms=float(xE[fE].double().pow(2).mean().sqrt()) if bool(fE.any()) else 0.0,
                   volume_rms=float(xV[inside].double().pow(2).mean().sqrt()) if bool(inside.any()) else 0.0)
        if spread_grad is not None:
            rec['spread_slope'] = float((spread_grad[0].double() * xV).sum() + (spread_grad[1].double() * xE).sum())
        return rec

    def _refreshed_losses(self, V, E, xV, xE, alphas, mask):
        """Return the loss at (V + alpha xV, E + alpha xE) for each alpha, with the rays' strain spread refreshed at that
        state, for log_tries. Each entry holds alpha, loss and data. The volumes and the spread return to (V, E)."""
        out = []
        for a_ in alphas:
            Vt, Et = (V + a_ * xV).clamp(0, self.v_max), E + a_ * xE
            self.V, self.E = Vt, Et; self.sync(); self.refresh_spread()
            d1 = self.data_loss(Vt, Et)
            out.append(dict(alpha=a_, loss=d1 + self.prior(Vt, Et, mask), data=d1))
        self.V, self.E = V, E; self.sync(); self.refresh_spread()
        return out

    def _spread_state_record(self, gs, own=None):
        """Return the state of the rays' strain spread, for log_tries. gs (rays, R) is the data loss's gradient with
        respect to the spread (fit.eps_sd). pull is the sum over the rays of gs times the spread. It is the loss's
        derivative with respect to the logarithm of a common factor on every ray's spread, so a negative pull means
        that the loss falls when the spreads grow. wider and narrower are the negative and the positive parts of that
        sum. rms is the spread's root mean square over the rays that cross material, and rays is their number.

        own (rays, R) is each ray's Fisher information on its own spread, or None. With it, information is the sum of
        own times the spread squared. newton_gain is the sum of gs^2 / (2 own), the fall of the loss that each ray's
        own Newton step in its spread predicts. beyond is the share of the absolute pull on rays whose Newton step is
        larger than their spread. The first-order model of the spread does not hold for such a step."""
        fit = self.fit
        sd = fit.eps_sd.double()
        each = gs * sd
        live = fit.W > EPS_W_MIN
        n = all_sum_float(float(live.sum()), fit.device)
        out = dict(pull=all_sum_float(float(each.sum()), fit.device),
                   wider=all_sum_float(float(each.clamp(max=0).sum()), fit.device),
                   narrower=all_sum_float(float(each.clamp(min=0).sum()), fit.device),
                   rms=math.sqrt(all_sum_float(float((sd ** 2 * live).sum()), fit.device) / max(n, 1.0)), rays=int(n))
        if own is not None:
            known = own > 0
            total = all_sum_float(float(each.abs().sum()), fit.device)
            far = all_sum_float(float((each.abs() * (gs.abs() > own * sd)).sum()), fit.device)
            out.update(information=all_sum_float(float((own * sd ** 2).sum()), fit.device),
                       newton_gain=all_sum_float(float(torch.where(known, gs ** 2 / (2 * own).clamp_min(
                           torch.finfo(own.dtype).tiny), torch.zeros_like(gs)).sum()), fit.device),
                       beyond=far / total if total > 0 else 0.0)
        return out

    def _try_parts(self, V, xV, xE, dec_V, dec_E):
        """Return where one try's step and its Newton decrement lie, for log_tries. dec_V and dec_E hold each volume
        fraction's and each strain's share of the decrement, and decrement_volume and decrement_strain are their sums.

        The entries empty, thin and body split the voxels by their volume fraction: zero, below TRY_LOG_THIN times the
        largest, and the rest. Each holds the number of voxels, the full step's RMS in the volume fraction and in the
        strain, and the voxels' shares of the decrement. The entries clamped and clamped_short hold the voxels whose
        volume fraction the full step and the shortest logged step (TRY_LOG_ALPHAS) would take past a bound, with
        their share of the decrement. A trial holds those voxels at the bound, so it cannot earn that share."""
        top = float(V.max())
        classes = dict(empty=V <= 0, thin=(V > 0) & (V < TRY_LOG_THIN * top), body=(V > 0) & (V >= TRY_LOG_THIN * top))
        out = dict(decrement_volume=float(dec_V.double().sum()), decrement_strain=float(dec_E.double().sum()))
        for name, m in classes.items():
            n = int(m.sum())
            out[name] = dict(voxels=n, volume_rms=float(xV[m].double().pow(2).mean().sqrt()) if n else 0.0,
                             strain_rms=float(xE[m].double().pow(2).mean().sqrt()) if n else 0.0,
                             decrement_volume=float(dec_V[m].double().sum()),
                             decrement_strain=float(dec_E[m].double().sum()))
        for name, a_ in (('clamped', 1.0), ('clamped_short', TRY_LOG_ALPHAS[-1])):
            Vt = V + a_ * xV
            m = (Vt < 0) | (Vt > self.v_max)
            out[name] = dict(alpha=a_, voxels=int(m.sum()), decrement_volume=float(dec_V[m].double().sum()))
        return out

    def _path_probe(self, V, E, xV, xE, alpha, mask):
        """Return the loss at (V + alpha xV, E + alpha xE) under three states of the ray maps that follow the volumes,
        for log_tries. held keeps the rays' strain spread and the texture's ray weights of (V, E). spread refreshes
        the spread alone, and it is present only when the fit has a texture. refreshed refreshes both. The volume
        step's gradient has the path through the spread and none through the texture's ray weights. The volumes, the
        spread and the weights return to (V, E)."""
        fit = self.fit
        Vt, Et = (V + alpha * xV).clamp(0, self.v_max), E + alpha * xE
        prior = self.prior(Vt, Et, mask)
        out = dict(alpha=alpha, held=self._loss_and_rays(Vt, Et)[0] + prior)
        old_Q = fit.tex_Q
        self.V, self.E = Vt, Et; self.sync(); self.refresh_spread()
        out['refreshed'] = self.data_loss(Vt, Et) + prior
        if old_Q is not None:
            new_Q, fit.tex_Q = fit.tex_Q, old_Q
            out['spread'] = self._loss_and_rays(Vt, Et)[0] + prior
            fit.tex_Q = new_Q
        self.V, self.E = V, E; self.sync(); self.refresh_spread()
        return out

    def _spread_chain(self, gs, G):
        """The data loss's gradient through the rays' strain spread (edge_spread), for volume_step. gs (rays, R) is the
        gradient with respect to fit.eps_sd. Each ray's spread is sqrt(acc2 / W - eps^2), with acc2 the projection of
        V (sum_c w_c E_c)^2 (refresh_spread) and eps = U / W. The parts through W and U are added to G's columns
        (rays, 2R) in place, and the part through acc2 is returned as the volumes' gradients (gV, gE). Without it, the
        fit's fixed point is not a stationary point of its loss. With edge_skew, the third cumulant is held fixed."""
        fit, R = self.fit, self.R
        W, eps, sd = fit.W.double(), fit.eps[:, :R].double(), fit.eps_sd.double()
        live = (W > EPS_W_MIN) & (sd > 0)
        Wc = W.clamp_min(EPS_W_MIN)
        gv = torch.where(live, gs / (2 * sd).clamp_min(1e-30), torch.zeros_like(gs))        # d loss / d sd^2
        m2 = sd ** 2 + eps ** 2
        G[:, :R] += gv * (2 * eps ** 2 - m2) / Wc
        G[:, R:2 * R] += gv * (-2 * eps / Wc)
        gA = (gv / Wc).to(self.V.dtype)                                                    # d loss / d acc2
        del gv, m2, live, Wc, W, eps, sd
        return self._moment_back(self.V, self.E, gA)

    def _moment_groups(self):
        """Returns the products of two strain components (_spread_monomials) in the groups that one projection takes,
        as a list of lists of (index pair, multiplicity). _moment_fwd and _moment_back project one group at a time."""
        pairs = list(zip(*_spread_monomials(self.C, 2)))
        per = max(1, (VOLUME_PROJ_CHANNELS if getattr(self, 'low_memory', False) else self.proj.Q) // self.R)
        return [pairs[j0:j0 + per] for j0 in range(0, len(pairs), per)]

    def _moment_back(self, V, E, gA):
        """Returns the volumes' gradients (gV, gE) from gA (rays, R), a gradient with respect to each ray's second-moment
        sum. That sum is the projection of V (sum_c w_c E_c)^2 (refresh_spread's acc2). It is the adjoint of _moment_fwd
        at the volumes (V, E)."""
        R, P = self.R, gA.shape[0]
        gV, gE = torch.zeros_like(V), torch.zeros_like(E)
        for group in self._moment_groups():
            ww = torch.stack([_weight_product(self.w_ray, cs, k) for cs, k in group], -1)                # (rays, k)
            B = self.proj.with_q(R * len(group)).back((gA[:, :, None] * ww[:, None, :]).reshape(P, -1).contiguous())
            B = B.reshape(*V.shape[:3], R, len(group))
            del ww
            for k, ((c, d), _) in enumerate(group):
                b = B[..., k]
                gV += b * E[..., c] * E[..., d]
                gE[..., c] += V * b * E[..., d]
                gE[..., d] += V * b * E[..., c]
            del B
        return gV, gE

    def _moment_fwd(self, V, E, xV, xE):
        """Returns the first-order change (rays, R) of each ray's second-moment sum (refresh_spread's acc2) when the
        volumes (V, E) change by (xV, xE)."""
        R, n = self.R, V.shape[0]
        out = None
        for group in self._moment_groups():
            vols = torch.stack([xV * E[..., c] * E[..., d] + V * (xE[..., c] * E[..., d] + E[..., c] * xE[..., d])
                                for (c, d), _ in group], -1)                                             # (n, n, n, R, k)
            rays = self.proj.with_q(R * len(group)).fwd(vols.reshape(n, n, n, R * len(group)).contiguous())
            del vols
            ww = torch.stack([_weight_product(self.w_ray, cs, k) for cs, k in group], -1)                # (rays, k)
            part = (rays.reshape(-1, R, len(group)) * ww[:, None, :]).sum(-1)
            out = part if out is None else out + part
            del rays, ww
        return out

    def _spread_blocks(self, sl, F, Fqs, Fss):
        """Returns the Fisher blocks of the rays sl with each ray's strain spread taken as a function of the ray's sums,
        for volume_step's curvature (spread_curvature). F (Pc, nc, nc) is the Fisher information of the ray quantities
        (W, U and, with elastic anisotropy, the projected trace). Fqs (Pc, nc, R) and Fss (Pc, R, R) are the blocks
        that involve the spread (FitB.ray_system's spread_fisher). The result (Pc, nc + R, nc + R) is the Fisher
        information of the ray quantities and the second-moment sums (refresh_spread's acc2), in that order. The
        spread's first-order change is the one whose adjoint _spread_chain applies to the gradient. A ray with no
        material or no spread gets no part through its spread."""
        fit, R = self.fit, self.R
        nc = F.shape[1]
        W, eps, sd = fit.W[sl].to(F.dtype), fit.eps[sl, :R].to(F.dtype), fit.eps_sd[sl].to(F.dtype)
        live = (W > EPS_W_MIN) & (sd > 0)
        D = torch.where(live, 1 / (2 * sd * W), torch.zeros_like(sd))                      # d sd / d acc2
        # The spread's change is B (dW, dU) + D d acc2, since sd^2 = acc2 / W - eps^2 and eps = U / W.
        B = torch.zeros(F.shape[0], R, nc, dtype=F.dtype, device=F.device)
        idx = torch.arange(R, device=F.device)
        B[:, idx, idx] = D * (eps ** 2 - sd ** 2)
        B[:, idx, R + idx] = -2 * D * eps
        out = torch.zeros(F.shape[0], nc + R, nc + R, dtype=F.dtype, device=F.device)
        FB = torch.einsum('pan,pnb->pab', Fqs, B)
        out[:, :nc, :nc] = F + FB + FB.transpose(1, 2) + torch.einsum('pna,pnm,pmb->pab', B, Fss, B)
        cross = (Fqs + torch.einsum('pna,pnm->pam', B, Fss)) * D[:, None, :]
        out[:, :nc, nc:] = cross
        out[:, nc:, :nc] = cross.transpose(1, 2)
        out[:, nc:, nc:] = D[:, :, None] * Fss * D[:, None, :]
        return out

    def _spread_check(self, V, E, Vn, En, l0, mask):
        """The volume step's line search holds the rays' strain spread (edge_spread) at the step's start, so a move that
        lowers the loss there can raise it once the spread follows the new strain. This checks the move from (V, E) to (Vn, En), and then its halves, up to
        SPREAD_CHECK_TRIES moves, with the spread refreshed at each, and returns (loss, data loss, V, E, fraction) of
        the first that lowers the loss below l0. When none does, the volumes and the spread return to (V, E), and the
        loss is infinite and the fraction None."""
        dV, dE = Vn - V, En - E
        for k in range(SPREAD_CHECK_TRIES):
            f_ = 0.5 ** k
            Vt, Et = (V + f_ * dV).clamp(0, self.v_max), E + f_ * dE
            self.V, self.E = Vt, Et; self.sync(); self.refresh_spread()
            d1 = self.data_loss(Vt, Et)
            l1 = d1 + self.prior(Vt, Et, mask)
            if getattr(self, '_check_log', None) is not None:      # log_tries: every checked move
                self._check_log.append(dict(fraction=f_, loss=l1, data=d1))
            if l1 < l0:
                return l1, d1, Vt, Et, f_
        self.V, self.E = V, E; self.sync(); self.refresh_spread()
        return math.inf, None, V, E, None

    def free_lattice(self, rel=FREE_LATTICE_RANGE):
        """Let the global step fit each material's lattice parameter, within rel of its current value either way. Use
        it with zero_mean_step='full': the volume step then cannot move the mean isotropic strain, and the lattice
        parameter carries it (the sample's mean lattice)."""
        M = self.fit.M
        with torch.no_grad():
            for sl in M.slices:
                ia = sl['a']; a_ = float(self.fit.g[ia])
                M.lb[ia] = a_ * (1 - rel); M.ub[ia] = a_ * (1 + rel)

    def refresh_mask(self):
        """With mask_freeze: recompute each material's mask from the current volume fractions, and replace the frozen
        one where the two overlap (intersection over union) less than mask_iou_min (MASK_IOU_MIN by default). Returns
        [(material, overlap)] for the masks replaced. volume_step calls it every MASK_CHECK_EVERY steps."""
        frozen = getattr(self, '_mask', None)
        if not getattr(self, 'mask_freeze', False) or frozen is None:
            return []
        self.mask_freeze = False
        try:
            now = self.material_voxels()
        finally:
            self.mask_freeze = True
        out = []
        for r in range(now.shape[-1]):
            inter = float((frozen[..., r] & now[..., r]).sum()); union = float((frozen[..., r] | now[..., r]).sum())
            iou = inter / union if union > 0 else 1.0
            if iou < getattr(self, 'mask_iou_min', MASK_IOU_MIN):
                frozen[..., r] = now[..., r]; out.append((r, iou))
        return out

    @staticmethod
    def full_level(v):
        """The volume fraction of a voxel full of the material, from one material's volume (n, n, n): the median over
        the voxels above FULL_REL of its FULL_QUANTILE quantile (a frozen material mask can reach far beyond the
        material and is not used). Returns 0 for an empty material."""
        pos = v[v > 0]
        if pos.numel() == 0:
            return 0.0
        top = float(torch.quantile(pos.float()[:: max(1, pos.numel() // 1_000_000)], FULL_QUANTILE))
        return float(v[v > FULL_REL * top].median())

    def normalize_fractions(self):
        """With normalize=True or fraction=True: rescale each material so its full level (full_level) is 1 (a typical
        interior voxel holds all of the material), the inverse factor on its spectrum (FitB.rescale_material). Lowering
        every fraction while raising the spectrum leaves the data unchanged and the bound at 1 cannot stop it; this
        fixes that scale, as recentring fixes the strain's. volume_step calls it. Returns the factors."""
        if not getattr(self, 'normalize', np.isfinite(self.v_max)):
            return []
        out = []
        with torch.no_grad():
            for r in range(self.R):
                m = self.full_level(self.V[..., r])
                if m > 0:
                    self.V[..., r] = (self.V[..., r] / m).clamp(0, self.v_max)
                    self.fit.rescale_material(r, m)
                out.append(m)
        self.sync()
        return out

    def _free_density(self, V, gV):
        """The densities a step may move: not those at a bound (0, or v_max with fraction=True) whose gradient points
        outward."""
        return ~(((V <= 0) & (gV > 0)) | ((V >= self.v_max) & (gV < 0)))

    def _step_se(self, quad):
        """The root mean square of a volume step in standard errors, from its length in the Hessian's metric (quad =
        x^T H x, with all correlations): sqrt(quad / n), n the parameters of the voxels holding material (density above
        half its maximum), for a stopping rule. The empty voxels barely move and would dilute the mean."""
        n_in = int(self.material_voxels().sum()) * (1 + self.C)
        return math.sqrt(max(quad, 0.0) / max(n_in, 1))

    def _div_flat(self, Y, mask):
        """The divergence residual(s) of eq_stencil on one mask for every stencil, flattened per voxel: with 'both',
        the central and the corner stencils' residuals together."""
        if getattr(self, 'eq_stencil', 'central') == 'both':
            return torch.cat([self._divergence(Y, mask, st).reshape(*Y.shape[:3], -1) for st in ('central', 'corner')], -1)
        return self._divergence(Y, mask).reshape(*Y.shape[:3], -1)

    def _prior_symbol(self):
        """(n, n, n, R, C, C) complex: the Fourier symbol of the strain priors' Hessian (the weak ridge, the smoothness
        prior, and the equilibrium prior with its mask taken as everywhere, where its operator is periodic), from its
        responses to unit impulses at the volume's centre. The traction-free faces are left out (faces only)."""
        R, C, V = self.R, self.C, self.V
        n = V.shape[0]; c = (n // 2,) * 3
        full = torch.ones(n, n, n, R, dtype=torch.bool, device=V.device)
        div = lambda Y: self._div_flat(Y, full)
        out = torch.zeros(n, n, n, R, C, C, dtype=torch.complex128, device=V.device)
        for r in range(R):
            for k in range(C):
                X = torch.zeros(n, n, n, R, C, device=V.device, dtype=V.dtype); X[c + (r, k)] = 1.0
                s_r = 1.0 if getattr(self, 'prior_scale', None) is None else float(self.prior_scale[r])
                resp = s_r * (2 * self.lam_E * X + self._smooth_impulse(X))
                if self.elastic is not None:
                    resp = resp + self.eq_w * torch.func.vjp(div, X)[1](div(X))[0]
                resp = torch.roll(resp[..., r, :], shifts=tuple(-v for v in c), dims=(0, 1, 2)).double()
                out[..., r, :, k] = torch.fft.fftn(resp, dim=(0, 1, 2))
        return out

    def _fft_preconditioner(self, F, lam_, pV, dE_, fV, fE):
        """The 'fft' preconditioner: Jacobi (pV) on the densities; on the strain, per spatial frequency, the inverse of
        the priors' exact Fourier symbol plus the data's strain block (the ray Fisher information through each view's
        weights) averaged over the material's voxels, plus the damping. The equilibrium prior is stiff and couples the
        components of neighbouring voxels, so a diagonal preconditioner leaves its smooth modes to converge slowly.
        Returns z = P(rV, rE)."""
        if getattr(self, 'fft_compact', False) and self.precond == 'fft':
            return self._fft_preconditioner_compact(F, lam_, pV, dE_, fV, fE)
        R, C, V = self.R, self.C, self.V
        n = V.shape[0]; P_ = F.shape[0]; w = self.w_ray
        dUU = torch.diagonal(F[:, R:, R:], dim1=1, dim2=2)
        bUU = torch.stack([self.proj.back(torch.cat([torch.zeros(P_, R, device=V.device), (dUU[:, :, None] * (w[:, k:k + 1] * w)[:, None, :]).reshape(P_, R * C)], 1))
                           [..., R:].reshape(n, n, n, R, C) for k in range(C)], -2)              # (n, n, n, R, C, C)
        sym = self._prior_symbol()
        own = self.material_voxels()
        ray = self._ray_symbol(F) if self.precond == 'fft_ray' else None
        for r in range(R):
            ins = own[..., r]
            if not bool(ins.any()):
                continue
            if ray is None:
                B = (V[..., r, None, None] ** 2 * bUU[..., r, :, :])[ins].double().mean(0)
            else:
                B = (V[..., r] ** 2)[ins].double().mean() * ray[..., r, :, :]
            dmp = lam_ * dE_[..., r, :][ins].double().mean(0)
            sym[..., r, :, :] += (B + torch.diag(dmp)).to(sym.dtype)
        inv = torch.linalg.inv(sym)

        def apply(rV, rE):
            z = torch.fft.ifftn(torch.einsum('xyzrab,xyzrb->xyzra', inv, torch.fft.fftn(rE.double(), dim=(0, 1, 2))), dim=(0, 1, 2))
            return rV / pV * fV, z.real.to(rE.dtype) * fE
        return apply

    def _fft_preconditioner_compact(self, F, lam_, pV, dE_, fV, fE):
        """The 'fft' preconditioner of _fft_preconditioner, built with less memory and time (fft_compact).  It returns
        z = P(rV, rE), and its output equals the default preconditioner's up to rounding."""
        R, C, V = self.R, self.C, self.V
        own = self.material_voxels()
        B = self._data_strain_block(F, own)
        add = torch.zeros(R, C, C, device=V.device, dtype=torch.float64)
        for r in range(R):
            ins = own[..., r]
            if not bool(ins.any()):
                continue
            add[r] = B[r] + torch.diag(lam_ * dE_[..., r, :][ins].double().mean(0))
        inv = self._invert_blocks(self._prior_symbol_half(), add)          # the symbol's storage now holds the inverse
        host = getattr(self, 'low_memory', False)
        slab = FFT_HOST_SLAB
        if host:          # low_memory: the inverse waits in host memory, and each use copies slab planes at a time
            dev = inv.device
            h = pinned_empty(inv.shape, inv.dtype, device=dev if dev.type == 'cuda' else 'cpu')
            h.copy_(inv); inv = h
            del h
            single = inv.dtype in (torch.float32, torch.complex64)
            f_dtype = torch.complex64 if single else torch.complex128                # rfftn's output in apply
            slab = chunk_items(dev, host_slab_bytes(inv.shape[1] * inv.shape[2], inv.element_size(), f_dtype.itemsize,
                                                    R, C),
                               FFT_HOST_SLAB, agree=True, owner=self,
                               what='The preconditioner\'s copies from host memory')

        def mul(blk, f):
            if blk.is_complex():
                return torch.matmul(blk, f[..., None])[..., 0]
            return torch.view_as_complex(torch.matmul(blk, torch.view_as_real(f)).contiguous())

        def apply(rV, rE):
            f = torch.fft.rfftn(rE.float() if inv.dtype in (torch.float32, torch.complex64) else rE.double(),
                                dim=(0, 1, 2))                                                # (n, n, n // 2 + 1, R, C)
            if host:
                for i0 in range(0, f.shape[0], slab):
                    f[i0:i0 + slab] = mul(inv[i0:i0 + slab].to(f.device, non_blocking=True), f[i0:i0 + slab])
            else:
                f = mul(inv, f)
            z = torch.fft.irfftn(f, s=rE.shape[:3], dim=(0, 1, 2))
            return rV / pV * fV, z.to(rE.dtype) * fE
        return apply

    def _prior_symbol_half(self):
        """(n, n, n // 2 + 1, R, C, C): the strain priors' Fourier symbol (_prior_symbol) on the half of the spectrum
        that torch.fft.rfftn returns.  The symbol is real when the priors do not change under reflection through a
        voxel, and it is then stored as float64 (float32 with fft_single).  symbol_imag_rel records, for the material
        where it is largest, the
        largest imaginary part relative to that material's largest real part.  When that ratio exceeds SYMBOL_IMAG_TOL,
        the symbol is built again and stored as complex128 (complex64), which takes twice the memory.  fft_compact_storage records
        which of the two was used.  The impulse responses are computed on a cube of SYMBOL_GRID voxels per side and
        placed in the volume's grid, so the build needs little memory besides the symbol."""
        R, C, V = self.R, self.C, self.V
        n = V.shape[0]

        whole = [False]                     # once one response needs the whole volume, all later ones use it too

        def response(r, k):
            """Material r's prior response to a unit impulse in component k, with the impulse at index 0, and the
            index that each of its positions takes in the volume's grid."""
            out = None if whole[0] else self._prior_response(min(SYMBOL_GRID, n), r, k)
            if out is None:                 # this response, or an earlier one, reaches the small cube's faces
                whole[0] = True
                _warn_once(self, 'symbol_grid',
                           f'A strain prior reaches farther than the {SYMBOL_GRID}-voxel cube that the FFT '
                           f'preconditioner uses for its impulse responses, so they are computed on the whole volume.  '
                           f'The preconditioner is the same, but its build needs several more arrays the size of the '
                           f'strain ({V.numel() * C * V.element_size() / 1e9:.1f} GB each).  Raise SYMBOL_GRID '
                           f'to avoid this.')
                out = self._prior_response(n, r, k)
            m = out.shape[0]; h = m - m // 2                # positions h .. m - 1 hold the negative offsets
            place = torch.cat([torch.arange(h), torch.arange(n - (m - h), n)]).to(V.device)
            return out, (place[:, None, None], place[None, :, None], place[None, None, :])

        def build(dtype):
            out = torch.zeros(n, n, n // 2 + 1, R, C, C, dtype=dtype, device=V.device)
            imag = torch.zeros(R, dtype=torch.float64, device=V.device); real = torch.zeros_like(imag)   # per material
            big = torch.zeros(n, n, n, dtype=torch.float64, device=V.device)
            for r in range(R):
                for k in range(C):
                    resp, ix = response(r, k)
                    for l in range(C):
                        big[ix] = resp[..., l]
                        f = torch.fft.rfftn(big)
                        imag[r] = torch.maximum(imag[r], f.imag.abs().amax())
                        real[r] = torch.maximum(real[r], f.real.abs().amax())
                        out[..., r, l, k] = f if dtype.is_complex else f.real
            return out, float((imag / real.clamp_min(torch.finfo(torch.float64).tiny)).max())

        single = getattr(self, 'fft_single', False)
        out, self.symbol_imag_rel = build(torch.float32 if single else torch.float64)
        if self.symbol_imag_rel > SYMBOL_IMAG_TOL:
            out = None                                      # the real symbol is freed before the complex one is built
            out, _ = build(torch.complex64 if single else torch.complex128)
        self.fft_compact_storage = 'complex' if out.is_complex() else 'real'
        return out

    def _prior_response(self, m, r, k):
        """(m, m, m, C) float64: the strain priors' Hessian applied to a unit impulse in material r's component k at
        the centre of an m-voxel cube, material r's part, rolled so that the impulse sits at index 0.  The equilibrium
        prior's mask is taken as everywhere.  Returns None when m is less than the volume's side and the response
        reaches the cube's faces, because the response might then differ from the one on the whole volume."""
        R, C, V = self.R, self.C, self.V
        c = (m // 2,) * 3
        full = torch.ones(m, m, m, R, dtype=torch.bool, device=V.device)
        div = lambda Y: self._div_flat(Y, full)
        X = torch.zeros(m, m, m, R, C, device=V.device, dtype=V.dtype); X[c + (r, k)] = 1.0
        s_r = 1.0 if getattr(self, 'prior_scale', None) is None else float(self.prior_scale[r])
        resp = s_r * (2 * self.lam_E * X + self._smooth_impulse(X))
        if self.elastic is not None:
            resp = resp + self.eq_w * torch.func.vjp(div, X)[1](div(X))[0]
        resp = resp[..., r, :]
        if m < V.shape[0] and any(bool(resp.select(d, i).any()) for d in range(3) for i in (0, m - 1)):
            return None
        return torch.roll(resp, shifts=tuple(-v for v in c), dims=(0, 1, 2)).double()

    def _data_strain_block(self, F, own):
        """(R, C, C) float64: each material's data strain block, which the 'fft' preconditioner adds at every frequency.
        It is the mean, over the material's own voxels (own), of the squared volume fraction times the back-projection
        of dUU w_k w_l, as in _fft_preconditioner.  Here it comes from one forward projection of the squared volume
        fractions, by the adjoint identity, in place of C back-projections."""
        R, C, V = self.R, self.C, self.V
        vol = torch.zeros(*V.shape[:3], self.proj.Q, device=V.device, dtype=V.dtype)    # the other channels stay zero
        vol[..., :R] = V ** 2 * own
        a = self.proj.fwd(vol)[:, :R]                                                     # (P, R)
        del vol
        dUU = torch.diagonal(F[:, R:, R:], dim1=1, dim2=2)
        out = torch.zeros(R, C, C, device=V.device, dtype=torch.float64)
        n = chunk_items(V.device, ray_sum_bytes(R, C), RAY_SUM_CHUNK, owner=self,
                        what='The sum for the preconditioner\'s data strain block')
        for i in range(0, a.shape[0], n):
            w = self.w_ray[i:i + n].double()
            h = a[i:i + n].double() * dUU[i:i + n].double()
            for r in range(R):
                out[r] += (w * h[:, r, None]).T @ w
        all_sum(out)                                             # with the rays split over processes, sum their shares
        return out / own.sum((0, 1, 2)).double().clamp_min(1)[:, None, None]

    @staticmethod
    def _invert_blocks(sym, add):
        """Overwrites sym (..., R, C, C), float64 or complex128, with the inverse of sym + add at every frequency, and
        returns it.  add (R, C, C) float64 is the block that is added at every frequency.  The blocks are inverted
        FFT_INVERT_BATCH frequencies at a time, or fewer when the GPU has less memory free.  The inverse is by LU, as in
        _fft_preconditioner, and not by Cholesky, because a symbol built from single-precision responses is symmetric
        only to single-precision rounding."""
        flat = sym.view(-1, *sym.shape[-3:])
        R, C = sym.shape[-3], sym.shape[-1]
        n = chunk_items(sym.device, invert_bytes(sym.element_size(), R, C), FFT_INVERT_BATCH, agree=True,
                        what='The inversion of the preconditioner\'s blocks')
        for i in range(0, flat.shape[0], n):
            flat[i:i + n] = torch.linalg.inv(flat[i:i + n] + add)
        return sym

    def _ray_symbol(self, F):
        """(n, n, n, R, C, C) complex: the data's strain Hessian block at unit volume fraction as a function of spatial
        frequency, from its response to unit impulses at the volume's centre (one forward and back projection per
        material and component). Kept for RAY_SYMBOL_REFRESH volume steps: the ray Fisher information changes slowly."""
        R, C, V = self.R, self.C, self.V
        n = V.shape[0]
        if self._ray_sym is not None and self._ray_sym.shape[0] == n and self._ray_sym_age < RAY_SYMBOL_REFRESH:
            self._ray_sym_age += 1
            return self._ray_sym
        c = (n // 2,) * 3
        out = torch.zeros(n, n, n, R, C, C, dtype=torch.complex128, device=V.device)
        with torch.no_grad():
            for r in range(R):
                for k in range(C):
                    X = torch.zeros_like(self.E); X[c + (r, k)] = 1.0
                    zW, zU = self._fwd(torch.zeros_like(V), X)
                    y = torch.einsum('pab,pb->pa', F, torch.cat([zW, zU], 1))
                    resp = self._back(y[:, :R], y[:, R:])[1][..., r, :]
                    resp = torch.roll(resp, shifts=tuple(-x for x in c), dims=(0, 1, 2))
                    out[..., r, :, k] = torch.fft.fftn(resp.double(), dim=(0, 1, 2))
        out = 0.5 * (out + out.conj().transpose(-1, -2))
        self._ray_sym, self._ray_sym_age = out, 1
        return out

    def _block_preconditioner(self, F, lam_, dV_, dE_, fV, fE, mask):
        """The 'block' preconditioner: per voxel and material, the zero-lag block of the volume Hessian over (V, E_1..C)
        (the data term through the ray Fisher blocks of that material, the priors' zero-lag terms, the equilibrium
        prior's zero-lag block from an impulse response) plus the damping, inverted. Returns z = P(rV, rE)."""
        R, C, V, E = self.R, self.C, self.V, self.E
        n = V.shape[0]; P_ = F.shape[0]; w = self.w_ray
        dWW = torch.diagonal(F[:, :R, :R], dim1=1, dim2=2); dUU = torch.diagonal(F[:, R:, R:], dim1=1, dim2=2)
        dWU = torch.diagonal(F[:, :R, R:], dim1=1, dim2=2)
        b = self.proj.back(torch.cat([dWW, (dWU[:, :, None] * w[:, None, :]).reshape(P_, R * C)], 1))
        bWW, bWU = b[..., :R], b[..., R:].reshape(n, n, n, R, C)
        bUU = torch.stack([self.proj.back(torch.cat([torch.zeros_like(dWW), (dUU[:, :, None] * (w[:, k:k + 1] * w)[:, None, :]).reshape(P_, R * C)], 1))
                           [..., R:].reshape(n, n, n, R, C) for k in range(C)], -2)              # (n, n, n, R, C, C)
        B = torch.zeros(n, n, n, R, 1 + C, 1 + C, device=V.device, dtype=V.dtype)
        EbUU = torch.einsum('xyzrk,xyzrkl->xyzrl', E, bUU)
        B[..., 0, 0] = bWW + 2 * (E * bWU).sum(-1) + (EbUU * E).sum(-1) + self.dens_diag(self._wts)
        B[..., 0, 1:] = V[..., None] * (bWU + EbUU); B[..., 1:, 0] = B[..., 0, 1:]
        st = DIFFERENCE_STENCILS[getattr(self, 'smooth_order', 1)]
        B[..., 1:, 1:] = V[..., None, None] ** 2 * bUU + (2 * self.lam_E + 3 * sum(c * c for c in st) * self.smooth_E) * torch.eye(C, device=V.device)
        if self.elastic is not None:
            # the equilibrium prior's zero-lag block, from its response to unit impulses at an interior voxel
            for r in range(R):
                deep = mask[..., r].clone()
                for d in range(3):
                    deep &= torch.roll(mask[..., r], 1, d) & torch.roll(mask[..., r], -1, d)
                idx = deep.nonzero()
                if len(idx) == 0:
                    continue
                j = tuple(int(v) for v in idx[len(idx) // 2])
                blk = torch.zeros(C, C, device=V.device, dtype=V.dtype)
                for k in range(C):
                    X = torch.zeros_like(E); X[j + (r, k)] = 1.0
                    resp = self.eq_w * torch.func.vjp(lambda Y: self._eq_residual(Y, mask), X)[1](self._eq_residual(X, mask))[0]
                    blk[:, k] = resp[j + (r,)]
                B[..., r, 1:, 1:] += mask[..., r, None, None].to(V.dtype) * blk
        # damping as in the Jacobi version, then the held unknowns' rows and columns replaced by the identity
        B = B + lam_ * torch.diag_embed(torch.cat([dV_[..., None], dE_], -1))
        free = torch.cat([fV[..., None], fE], -1).to(V.dtype)                              # (n, n, n, R, 1 + C)
        B = B * free[..., :, None] * free[..., None, :] + torch.diag_embed(1 - free)
        B = B + 1e-12 * torch.eye(1 + C, device=V.device)
        Binv = torch.linalg.inv(B.double()).to(V.dtype)

        def apply(rV, rE):
            z = torch.einsum('xyzrab,xyzrb->xyzra', Binv, torch.cat([rV[..., None], rE], -1)) * free
            return z[..., 0], z[..., 1:]
        return apply

    def mount_step(self, refine_rigid=None, damp=1e-2):
        """One Gauss-Newton step on the mounts of a MultiProjector, for robustness to poorly calibrated view metadata:
        per series its three rotations (degrees), three shifts (voxels) and its centre-of-rotation offset (detector
        channels). refine_rigid lists the series whose rotations and shifts move (default: all but the first, which fixes
        the sample frame); every series' offset moves. Derivatives by central differences of the series' projections
        (MOUNT_FD), steps capped at MOUNT_MAX_STEP, then a backtracking line search on the loss. Returns the accepted
        changes per series."""
        self.fit.refresh_open_beam()                           # a shared open beam: the bound at the current state
        proj, fit, R, C = self.proj, self.fit, self.R, self.C
        refine_rigid = list(range(1, len(proj.parts))) if refine_rigid is None else list(refine_rigid)
        self._sync_if_needed()
        cache = fit._state(fit.g)
        P = fit.P
        nc = 3 * R if self.anisotropic else 2 * R
        G = torch.zeros(P, nc, device=fit.device, dtype=torch.float64)
        F = torch.zeros(P, nc, nc, device=fit.device, dtype=torch.float64)
        devs = self._lean_deviances()
        with torch.no_grad():
            for sl in fit.chunks():
                G[sl], F[sl] = fit.ray_system(sl, cache, deviance=devs)
        if devs is not None:                     # the data loss at this state, so the loss below costs no pass
            fit.remember_data_loss(all_sum_float(float(sum(devs)), fit.device))
        # the mounts move the (W, U) projections; the trace's share (anisotropy, small) is left to the line search
        G, F = G[:, :2 * R].contiguous(), F[:, :2 * R, :2 * R].contiguous()
        n = self.V.shape[0]
        vols = torch.cat([self.V, (self.V[..., None] * self.E).reshape(n, n, n, R * C)], -1)
        bounds = np.cumsum([0] + proj.counts)
        to_wu = lambda d, w: torch.cat([d[:, :R], (d[:, R:].reshape(-1, R, C) * w[:, None, :]).sum(-1)], 1)

        def state(s_):
            (perm, signs, sh, ro), p = proj.parts[s_]
            return list(ro) + list(sh) + [proj.offsets[s_]]

        def put(s_, th):
            proj.set_mount(s_, rot=th[:3], shift=th[3:6], offset=th[6])

        steps = []
        for s_ in range(len(proj.parts)):
            sl = slice(int(bounds[s_]), int(bounds[s_ + 1])); w = self.w_ray[sl]
            th0 = state(s_)
            names = (list(range(6)) if s_ in refine_rigid else []) + [6]
            cols = []
            for k in names:
                h = MOUNT_FD[0] if k < 3 else MOUNT_FD[1] if k < 6 else MOUNT_FD[2]
                tp, tm = list(th0), list(th0); tp[k] += h; tm[k] -= h
                put(s_, tp); a_ = proj.project_series(s_, vols)
                put(s_, tm); b_ = proj.project_series(s_, vols)
                cols.append(to_wu((a_ - b_) / (2 * h), w))
            put(s_, th0)
            J = torch.stack(cols, 2).double()                                         # (Ps, 2R, k)
            g = all_sum(torch.einsum('pa,pak->k', G[sl], J))
            Fm = all_sum(torch.einsum('pak,pab,pbl->kl', J, F[sl], J))
            A = Fm + damp * torch.diag(torch.diagonal(Fm)) + 1e-12 * torch.eye(len(names), device=Fm.device, dtype=Fm.dtype)
            d = -torch.linalg.solve(A, g)
            cap = torch.tensor([MOUNT_MAX_STEP[0] if k < 3 else MOUNT_MAX_STEP[1] if k < 6 else MOUNT_MAX_STEP[2] for k in names],
                               device=d.device, dtype=d.dtype)
            d = d * min(1.0, float((cap / d.abs().clamp_min(1e-30)).min()))
            steps.append((s_, names, th0, d.cpu().numpy()))
        l0 = self.loss()

        def apply(alpha):
            for s_, names, th0, d in steps:
                th = list(th0)
                for k, dk in zip(names, alpha * d):
                    th[k] += float(dk)
                put(s_, th)
            self.refresh_weights()                             # the beam directions follow the mounts' rotations
        mounts = lambda: [dict(shift=list(tr[2]), rot=list(tr[3]), offset=proj.offsets[k]) for k, (tr, _) in enumerate(proj.parts)]
        for alpha in (1.0, 0.5, 0.25):
            apply(alpha); self.sync()
            l1 = self.loss()
            if l1 < l0:
                return dict(alpha=alpha, loss_decrease=l0 - l1, mounts=mounts())
        apply(0.0); self.sync()
        return dict(alpha=0.0, loss_decrease=0.0, mounts=mounts())

    def view_offset_step(self, series=None, damp=VIEW_OFFSET_DAMP, angles=False, offsets=True):
        """One Gauss-Newton step on each view's own channel offset (detector channels) and, with angles=True, its own
        angle (radians), for a view that is shifted on the detector or taken at a slightly different angle than the
        other views of its series (poorly calibrated view metadata). Each view's rays depend only on its own offset and
        angle, so central differences of two projections per series and parameter (VIEW_OFFSET_FD, VIEW_ANGLE_FD) give
        every view's derivatives, and each view solves its own small system. Each parameter's step is held to zero mean
        in each series, because the series' mount (mount_step) carries the mean, and capped at VIEW_OFFSET_MAX_STEP and
        VIEW_ANGLE_MAX_STEP; a backtracking line search on the loss accepts it. series lists the series to refine
        (default: all). The projector must support set_view_offsets (and set_view_angles), and each view's rays must be
        on one process. The strain's beam-direction weights keep the nominal angles. offsets=False refines the angles
        alone. Returns the accepted offsets and angles per series."""
        self.fit.refresh_open_beam()                           # a shared open beam: the bound at the current state
        proj, fit, R, C = self.proj, self.fit, self.R, self.C
        series = list(range(len(proj.parts))) if series is None else list(series)
        self._sync_if_needed()
        cache = fit._state(fit.g)
        P = fit.P
        nc = 3 * R if self.anisotropic else 2 * R
        G = torch.zeros(P, nc, device=fit.device, dtype=torch.float64)
        F = torch.zeros(P, nc, nc, device=fit.device, dtype=torch.float64)
        devs = self._lean_deviances()
        with torch.no_grad():
            for sl in fit.chunks():
                G[sl], F[sl] = fit.ray_system(sl, cache, deviance=devs)
        if devs is not None:                     # the data loss at this state, so the loss below costs no pass
            fit.remember_data_loss(all_sum_float(float(sum(devs)), fit.device))
        # the mounts move the (W, U) projections; the trace's share (anisotropy, small) is left to the line search
        G, F = G[:, :2 * R].contiguous(), F[:, :2 * R, :2 * R].contiguous()
        n = self.V.shape[0]
        vols = torch.cat([self.V, (self.V[..., None] * self.E).reshape(n, n, n, R * C)], -1)
        bounds = np.cumsum([0] + proj.counts)
        to_wu = lambda d, w: torch.cat([d[:, :R], (d[:, R:].reshape(-1, R, C) * w[:, None, :]).sum(-1)], 1)
        # each parameter: its getter, setter, finite-difference step and cap
        params = [(lambda k: np.asarray(proj.view_extra[k], float), proj.set_view_offsets, VIEW_OFFSET_FD, VIEW_OFFSET_MAX_STEP)] \
            if offsets else []
        if angles:
            params.append((lambda k: np.asarray(proj.view_angle_extra[k], float), proj.set_view_angles, VIEW_ANGLE_FD,
                           VIEW_ANGLE_MAX_STEP))
        steps = []
        for s_ in series:
            sl = slice(int(bounds[s_]), int(bounds[s_ + 1])); w = self.w_ray[sl]
            cols, x0 = [], []
            for get, put, h, _ in params:
                e0 = get(s_); x0.append(e0)
                with torch.no_grad():
                    put(s_, e0 + h); a_ = proj.project_series(s_, vols)
                    put(s_, e0 - h); b_ = proj.project_series(s_, vols)
                put(s_, e0)
                cols.append(to_wu((a_ - b_) / (2 * h), w).double())
            nv = len(x0[0]); J = torch.stack(cols, 2)                                    # (Ps, 2R, k)
            assert J.shape[0] % nv == 0, "each view's rays must be on one process"
            k = J.shape[2]
            g = torch.einsum('pa,pak->pk', G[sl], J).reshape(nv, -1, k).sum(1)            # (views, k)
            Fv = torch.einsum('pak,pab,pbl->pkl', J, F[sl], J).reshape(nv, -1, k, k).sum(1)
            diag = torch.diagonal(Fv, dim1=1, dim2=2)
            A = Fv + torch.diag_embed(damp * diag + torch.finfo(Fv.dtype).tiny)
            d = -torch.linalg.solve(A, g[..., None])[..., 0]                               # (views, k)
            if active():                      # the mean over the series' views on every process
                d = d - all_sum(d.sum(0)) / all_sum_float(float(nv), d.device)
            else:
                d = d - d.mean(0)
            caps = torch.tensor([c for *_, c in params], device=d.device, dtype=d.dtype)
            d = torch.maximum(torch.minimum(d, caps), -caps)
            steps.append((s_, x0, d.cpu().numpy()))
        l0 = self.loss()

        def apply(alpha):
            for s_, x0, d in steps:
                for j, (_, put, _, _) in enumerate(params):
                    put(s_, x0[j] + alpha * d[:, j])
            self.refresh_weights()                             # the beam directions follow the view angles
        result = lambda: dict(offsets=[np.asarray(proj.view_extra[k], float).tolist() for k in range(len(proj.parts))],
                              angles=[np.asarray(proj.view_angle_extra[k], float).tolist() for k in range(len(proj.parts))]
                              if angles else None)
        for alpha in (1.0, 0.5, 0.25):
            apply(alpha); self.sync()
            l1 = self.loss()
            if l1 < l0:
                return dict(alpha=alpha, loss_decrease=l0 - l1, **result())
        apply(0.0); self.sync()
        return dict(alpha=0.0, loss_decrease=0.0, **result())

    def _mean_projector(self, V, fE, full=False):
        """The orthogonal projection of a strain-like field (n, n, n, R, C) onto the fields whose volume-fraction-weighted
        mean deviatoric strain over each material's own voxels is zero (the weights of recenter_strain), restricted to
        the free strain fE. The mean isotropic strain stays free: recenter_strain moves it into the lattice parameter,
        and holding it would hold the lattice parameter at its starting value. With a scalar strain (C = 1) nothing is
        held. full=True holds the isotropic mean as well (then fit the lattice parameter in the global step)."""
        if self.C != 6 and not full:
            return lambda X: X
        own = self.material_voxels()
        if bool((fE.all(-1) == fE.any(-1)).all()):
            fE = fE[..., :1]                 # every component free in the same voxels: one weight per voxel serves all C
        w = (own.to(V.dtype) * V)[..., None] * fE.to(V.dtype)                    # (n, n, n, R, C) or (n, n, n, R, 1)
        ww = (w * w).sum((0, 1, 2)).expand(self.R, self.C).clamp_min(1e-30)

        def apply(X):
            m = (w * X).sum((0, 1, 2)) / ww                                       # (R, C)
            if not full and self.C == 6:
                m = torch.cat([m[..., :3] - m[..., :3].mean(-1, keepdim=True), m[..., 3:]], -1)   # its deviatoric part
            return X - w * m
        return apply

    def recenter_strain(self, full=False):
        """Move each material's mean isotropic strain into its lattice parameter, so the strain is measured from the
        sample's mean lattice and carries no uniform offset. Use it after a volume step. The predicted data are unchanged
        to second order in the strain. A pinned lattice parameter (equal bounds) moves with its bounds; a free one, fitted
        by the global steps, moves within its bounds. Returns the offsets moved, one per material.
        full=True (strain tensor only) also removes the mean deviatoric strain, so every component averages to zero over
        the material: a body with no external load has zero mean stress, hence zero mean elastic strain. Unlike the
        isotropic part, the deviatoric mean changes the predicted data, so this is a constraint, not a choice of gauge."""
        M, R, C = self.fit.M, self.R, self.C
        moved = []
        self.last_recenter = dict(isotropic=[], mean=[])
        with torch.no_grad():
            own = self.material_voxels()
            for r in range(R):
                V = self.V[..., r]
                w = own[..., r].to(V.dtype) * V                                 # the material's own voxels, density weighted
                if float(w.sum()) <= 0:
                    moved.append(0.0); self.last_recenter["isotropic"].append(0.0); self.last_recenter["mean"].append([0.0] * C); continue
                iso = self.E[..., r, :3].mean(-1) if C == 6 else self.E[..., r, 0]
                d = float((w * iso).sum() / w.sum())
                self.last_recenter['isotropic'].append(d)
                self.last_recenter['mean'].append(((w[..., None] * self.E[..., r, :]).sum((0, 1, 2)) / w.sum()).tolist())
                if C == 6:
                    self.E[..., r, :3] -= d
                    if getattr(self, 'D', None) is not None:             # the elastic strain E - D I is unchanged
                        self.D[..., r] -= d * own[..., r].to(self.D.dtype)
                    if full:                                                   # the deviatoric mean, per component
                        m = (w[..., None] * self.E[..., r, :]).sum((0, 1, 2)) / w.sum()
                        self.E[..., r, :] -= m
                else:
                    self.E[..., r, 0] -= d
                ia = M.slices[r]['a']
                a_new = float(self.fit.g[ia]) * (1 + d)
                if float(M.lb[ia]) == float(M.ub[ia]):
                    M.lb[ia] = a_new; M.ub[ia] = a_new
                else:
                    a_new = min(max(a_new, float(M.lb[ia])), float(M.ub[ia]))
                self.fit.g[ia] = a_new
                moved.append(d)
        self._sync_strain()                                  # only the strain changed (all of sync without lean_passes)
        return moved

    # ---- the strain-level edge model (edge_levels)
    # For material r, view v and voxel x, s_v(x) = sum_c w_vc E_rc(x) is the strain along the beam. Each voxel's density
    # is split between the levels i0 and i0 + 1 that bracket s_v(x), with the weights 1 - fr and fr (linear
    # interpolation, extended linearly past the grid's ends). The ray's density at level l is the projection
    # Wl = A_v (V h_l(s_v)), and its attenuation is sum_rl Wl mu_r(lambda; level l). The derivative of h_l with respect
    # to the strain is -1 / step at i0 and 1 / step at i0 + 1, so the rays' densities at the levels are linear in the
    # strain between two level crossings. The attenuation's change for a strain change ds is therefore
    # sum_ri A_v (V ds [i0 = i]) D_ri, with D_ri = (mu_r(level i + 1) - mu_r(level i)) / step the slope over interval i.
    # The Gauss-Newton step works in these interval channels, whose Jacobian columns are the slopes themselves.
    def level_count(self):
        """Returns the number of strain levels of the edge_levels model, or None when the model is off."""
        L = getattr(self, 'edge_levels', None)
        if L is None or L is False:
            return None
        return EDGE_LEVELS if L is True else int(L)

    def _warn_mean_edges(self, what):
        """Warns once when edge_levels is set and the step or bound named by what uses the mean-strain edge model."""
        if self.level_count() is None:
            return
        _warn_once(self, ('mean_edges', what),
                   f'edge_levels is set, but {what} uses the mean-strain edge model (each ray\'s edge at its mean '
                   f'strain). Its results belong to that model, not to the strain-level model that the coefficient '
                   f'steps fit, and they can differ slightly where the strain varies along the rays. Set edge_levels '
                   f'to None before this call if the two must match.')

    def _level_check(self):
        """Raises an error when the edge_levels model cannot describe this fit."""
        fit = self.fit
        if self.anisotropic:
            raise NotImplementedError('edge_levels needs isotropic elastic constants (no Hybrid2.set_dec)')
        if fit.M.tex_nb > 1 or getattr(self, 'Tx', None) is not None:
            raise NotImplementedError('edge_levels needs a texture per view or none (no texture field)')
        if fit.P != self.proj.V * self._rays_per_view() or active():     # (a split: each process holds some views)
            raise NotImplementedError('edge_levels needs all rays in one process')
        if self.level_count() < 2:
            raise ValueError('edge_levels needs at least 2 levels')
        self._no_transmission_average('edge_levels')

    def _rays_per_view(self):
        return getattr(self.proj, 'rays_per_view', self.V.shape[0] ** 2)

    def _view_weights(self):
        """Returns each view's weights on the strain components (views, C)."""
        return self.w_ray[::self._rays_per_view()]

    def refresh_weights(self):
        """Sets each ray's weights on the strain components from the projector's current mounts and view angles
        (strain_weights). The mount step and the per-view step call it after they move the geometry. It does nothing
        for a projector without strain_weights or for a strain with other than 6 components."""
        if self.C != 6 or not hasattr(self.proj, 'strain_weights'):
            return
        w = torch.as_tensor(self.proj.strain_weights(), device=self.w_ray.device, dtype=self.w_ray.dtype)
        self.w_ray = w.repeat_interleave(self.w_ray.shape[0] // w.shape[0], 0)

    def set_level_grid(self, E=None):
        """Sets the strain levels of the edge_levels model from the strain E (n, n, n, R, C), the current strain by
        default. Each material gets level_count() levels evenly spaced over the range of the strain along the beam that
        any view sees in the material's voxels (density above zero), widened by EDGE_LEVEL_PAD of the range at each end.
        The levels stay fixed until the next call, so all losses of one step use one model. With the attribute
        edge_level_range set to a pair (lowest, highest) of strains, or a list of such pairs per material, the levels
        span exactly that range instead (as a phantom's levels do). E may also be a tuple of strains. The levels then
        span the strains of all of them."""
        Es = (self.E,) if E is None else (tuple(E) if isinstance(E, (tuple, list)) else (E,))
        L = self.level_count()
        wv = self._view_weights().double()
        fixed = getattr(self, 'edge_level_range', None)
        if fixed is not None and not isinstance(fixed[0], (tuple, list)):
            fixed = [fixed] * self.R
        lo, step = [], []
        with torch.no_grad():
            for r in range(self.R):
                if fixed is not None:
                    a, b = (float(x) for x in fixed[r])
                    lo.append(a)
                    step.append(max(b - a, EDGE_LEVEL_MIN_SPAN) / (L - 1))
                    continue
                S = torch.cat([E[..., r, :][self.V[..., r] > 0].double() for E in Es])
                if S.shape[0] == 0:
                    a = b = 0.0
                else:
                    a = min(float((S @ w).min()) for w in wv)
                    b = max(float((S @ w).max()) for w in wv)
                span = max(b - a, EDGE_LEVEL_MIN_SPAN)
                mid = 0.5 * (a + b)
                lo.append(mid - (0.5 + EDGE_LEVEL_PAD) * span)
                step.append((1 + 2 * EDGE_LEVEL_PAD) * span / (L - 1))
        dev = self.V.device
        self._level_grid = (torch.tensor(lo, dtype=torch.float64, device=dev),
                            torch.tensor(step, dtype=torch.float64, device=dev), L)
        self._level_spectra_kept = None

    def levels(self):
        """Returns the strain levels (L, R) of the edge_levels model, as float64."""
        lo, step, L = self._level_grid
        return lo[None, :] + step[None, :] * torch.arange(L, device=lo.device, dtype=torch.float64)[:, None]

    def _level_op(self, v, Q):
        """Returns the projection functions of view v for Q stacked volumes (_single_view_ops), kept while the
        geometry is the same."""
        key = _geometry_key(self.proj)
        kept = getattr(self, '_level_ops', None)
        if kept is None or kept[0] != key:
            kept = self._level_ops = (key, {})
        ops = kept[1].setdefault(Q, [None] * self.proj.V)
        if ops[v] is None:
            ops[v] = _single_view_ops(self.proj, v, Q)
        return ops[v]

    def _level_hat(self, v, E, per):
        """Returns, for view v, the channel of each voxel's lower level (n, n, n, R) long, its share fr of the upper
        level (n, n, n, R) and the levels' spacing (R,), in the volume's dtype. Material r's channels are r per to
        r per + per - 1 (per is L for the levels and L - 1 for the intervals between them)."""
        lo, step, L = self._level_grid
        s = (E * self._view_weights()[v].to(E.dtype)).sum(-1).double()                        # (n, n, n, R)
        t = torch.nan_to_num((s - lo) / step, nan=0.0, posinf=float(L - 2), neginf=0.0)   # a NaN strain stays in range
        i0 = t.floor().clamp(0, L - 2)
        base = torch.arange(self.R, device=t.device) * per
        return i0.long() + base, (t - i0).to(self.V.dtype), step.to(self.V.dtype)

    def _level_spectra(self, v):
        """Returns each material's spectrum at each level as view v sees it (L, R, Kf), in the model's dtype. They are
        kept while the global parameters and the levels are the same."""
        fit = self.fit; M = fit.M
        rv = None if fit.ray_view is None else int(fit.ray_view[v * self._rays_per_view()])
        g = fit.g
        kept = getattr(self, '_level_spectra_kept', None)
        if kept is None or kept[0] is not g or kept[1] != g._version:
            kept = self._level_spectra_kept = (g, g._version, {})
        if rv not in kept[2]:
            with torch.no_grad():
                lv = self.levels()
                views = None if rv is None else torch.full((lv.shape[0],), rv, dtype=torch.long, device=lv.device)
                kept[2][rv] = M.spectra(g, lv, views, fit._spectra_tex(g)).to(M.dt)
        return kept[2][rv]

    def _level_slopes(self, v):
        """Returns each material's spectrum's slope in the strain over each interval between neighbouring levels, as
        view v sees it (L - 1, R, Kf): the difference of the two levels' spectra over the levels' spacing."""
        mus = self._level_spectra(v)
        step = self._level_grid[1].to(mus.dtype)
        return (mus[1:] - mus[:-1]) / step[None, :, None]

    def _level_rays(self, v, V, E):
        """Returns the rays of view v at the levels (rays per view, R, L): the projections of each voxel's density
        split between its two levels."""
        n, R, L = V.shape[0], self.R, self._level_grid[2]
        idx, fr, _ = self._level_hat(v, E, L)
        vol = torch.zeros(n, n, n, R * L, device=V.device, dtype=V.dtype)
        vol.scatter_add_(-1, idx, V * (1 - fr))
        vol.scatter_add_(-1, idx + 1, V * fr)
        return self._level_op(v, R * L)[0](vol).reshape(-1, R, L)

    def _level_jvp(self, dE, V, E):
        """Returns the rays' interval channels (P, R (L - 1)) for a change dE of the strain at E: per material and
        interval, the projection of V times the change of the strain along the beam over the voxels whose strain lies
        in that interval. The rays' attenuation changes by the sum over the channels of the channel times that
        interval's slope (_level_slopes), and the rays' densities at the levels change by the differences of the
        channels over the spacing."""
        n, R, S = V.shape[0], self.R, self._level_grid[2] - 1
        out = []
        for v in range(self.proj.V):
            idx, _, _ = self._level_hat(v, E, S)
            vol = torch.zeros(n, n, n, R * S, device=V.device, dtype=V.dtype)
            vol.scatter_add_(-1, idx, V * (dE * self._view_weights()[v].to(dE.dtype)).sum(-1).to(V.dtype))
            out.append(self._level_op(v, R * S)[0](vol))
        return torch.cat(out, 0)

    def _level_back(self, Y, V, E):
        """Returns the adjoint of _level_jvp at E applied to Y (P, R (L - 1)): a strain-shaped volume (n, n, n, R, C)."""
        rpv, R, S = self._rays_per_view(), self.R, self._level_grid[2] - 1
        out = torch.zeros_like(E)
        for v in range(self.proj.V):
            idx, _, _ = self._level_hat(v, E, S)
            b = self._level_op(v, R * S)[1](Y[v * rpv:(v + 1) * rpv].to(V.dtype).contiguous())
            out += (V * b.gather(-1, idx))[..., None] * self._view_weights()[v].to(E.dtype)
        return out

    def _level_pass(self, V, E, system=False):
        """Returns the deviance of all rays under the edge_levels model at V and E. With system=True it also returns the
        gradient (P, R (L - 1)) and the Fisher information (P, R (L - 1), R (L - 1)), in float32, with respect to the
        rays' interval channels (_level_jvp; FitB.level_system with slopes). Else these are None."""
        fit = self.fit
        cache = fit._state(fit.g)
        rpv, R, S = self._rays_per_view(), self.R, self._level_grid[2] - 1
        G = F = None
        if system:
            G = torch.zeros(fit.P, R * S, device=fit.device, dtype=torch.float32)
            F = torch.zeros(fit.P, R * S, R * S, device=fit.device, dtype=torch.float32)
        tot = 0.0
        with torch.no_grad():
            for v in range(self.proj.V):
                Wl = self._level_rays(v, V, E)
                mus = self._level_spectra(v)
                slopes = self._level_slopes(v) if system else None
                for a in range(0, rpv, fit.chunk):
                    b = min(a + fit.chunk, rpv)
                    sl = slice(v * rpv + a, v * rpv + b)
                    if system:
                        devs = []
                        G[sl], F[sl] = fit.level_system(sl, Wl[a:b], mus, cache, deviance=devs, slopes=slopes)
                        tot += float(devs[0])
                    else:
                        m = fit.level_mean(sl, Wl[a:b], mus, cache)[0]
                        tot += float(fit.deviance_terms(sl, m, fit.T_chunk(sl)).sum(dtype=torch.float64))
        return tot, G, F

    def level_loss(self, V=None, E=None):
        """Returns the deviance of all rays (no priors) under the edge_levels model, at the volumes V and E (the current
        ones by default). The level grid is set from E when none is set yet (set_level_grid)."""
        V = self.V if V is None else V; E = self.E if E is None else E
        self._level_check()
        if getattr(self, '_level_grid', None) is None or self._level_grid[2] != self.level_count():
            self.set_level_grid(E)
        return self._level_pass(V, E)[0]

    @staticmethod
    def _eigen_fit(emap, basis, T, iters=EIGEN_INIT_CG_ITERS, tol=0.0, info=None):
        """The eigenstrain coefficients whose elastic strain is nearest to the strain T (n, n, n, 6), by `iters`
        conjugate-gradient iterations on the normal equations from zero. Zero when T is zero. The iterations stop early
        when the normal equations' residual falls below tol times its starting value. A dict passed as info receives
        the iterations run and that relative residual."""
        A = lambda c: emap.apply(basis.apply(c)).double(); At = lambda g: basis.adjoint(emap.adjoint(g).double())
        c = torch.zeros(basis.shape(), device=T.device, dtype=torch.float64)
        r = At(T); d = r.clone(); rr = float((r * r).sum()); rr0 = rr
        k = iters
        for i in range(iters):
            if not rr > tol ** 2 * rr0:
                k = i
                break
            q = At(A(d)); al = rr / float((d * q).sum()); c = c + al * d; r = r - al * q
            rn = float((r * r).sum()); d = r + rn / rr * d; rr = rn
        if info is not None:
            info.update(iters=k, normal_residual=math.sqrt(rr / rr0) if rr0 > 0 else 0.0)
        return c

    def eigen_project(self, E, spacing, iters=EIGEN_PROJECT_CG_ITERS, tol=EIGEN_PROJECT_TOL):
        """The least-squares projection of the strain E (n, n, n, 6) onto the strains that an eigenstrain on a grid
        `spacing` voxels apart produces on the current map. These strains are in equilibrium and free of traction (with
        spacing 1, they are all such strains on the voxel grid). Use it to turn a per-voxel strain into a physically
        admissible one without further data steps. One material only. The conjugate gradients run until their relative
        residual falls below tol, for at most iters iterations. Returns the projected strain (n, n, n, 6) and a dict with
        the iterations, that residual, and the relative distance |projection - E| / |E| inside the body."""
        if self.R != 1:
            raise ValueError('eigen_project: one material only')
        state = self._eigen_state(spacing)
        emap, basis = state['maps'][0], state['basis']
        if emap is None:
            raise ValueError('eigen_project: the material has no stiff voxels')
        inside = (emap.w > 0)[..., None]
        T = E.to(self.V.device).double() * inside
        info = {}
        P = emap.apply(basis.apply(self._eigen_fit(emap, basis, T, iters, tol, info))).double()
        info['distance'] = float((P - T).norm() / T.norm().clamp_min(1e-300))
        return P, info

    @staticmethod
    def _coefficient_fit(A, At, T, shape, P=None, Pt=None, iters=EIGEN_INIT_CG_ITERS):
        """The coefficients c (shape) that minimize |A c - T|^2 (+ |P c|^2 when P is given), by `iters`
        conjugate-gradient iterations on the normal equations from zero."""
        N = (lambda d: At(A(d))) if P is None else (lambda d: At(A(d)) + Pt(P(d)))
        c = torch.zeros(shape, device=T.device, dtype=torch.float64)
        r = At(T); d = r.clone(); rr = float((r * r).sum())
        for _ in range(iters):
            if not rr > 0:
                break
            q = N(d); al = rr / float((d * q).sum()); c = c + al * d; r = r - al * q
            rn = float((r * r).sum()); d = r + rn / rr * d; rr = rn
        return c

    def _coef_ridge(self):
        """The weight of the coefficient step's weak ridge on the coefficients (EIGEN_RIDGE_SD, or the attribute
        eigen_ridge_sd)."""
        sd = getattr(self, 'eigen_ridge_sd', None) or EIGEN_RIDGE_SD
        return float(self.voxel_scale ** 3 * 0.5 / sd ** 2) if hasattr(self, 'voxel_scale') else 0.5 / sd ** 2

    @torch.no_grad()
    def _data_system(self):
        """The data's Gauss-Newton system in the strain at the current state, after the refreshes the coefficient steps
        make: the rays' curvature F (P, nc, nc) and the data gradient back-projected to the strain unknowns bU."""
        fit, R = self.fit, self.R
        self.refresh_spread()
        fit.refresh_open_beam()
        self._sync_if_needed()
        cache = fit._state(fit.g)
        nc = 3 * R if self.anisotropic else 2 * R
        G = torch.zeros(fit.P, nc, device=fit.device, dtype=torch.float64)
        F = torch.zeros(fit.P, nc, nc, device=fit.device, dtype=torch.float64)
        devs = []
        for sl in fit.chunks():
            G[sl], F[sl] = fit.ray_system(sl, cache, deviance=devs)
        fit.remember_data_loss(all_sum_float(float(sum(devs)), fit.device))
        G, F = G.float(), F.float()
        gT = G[:, 2 * R:] if self.anisotropic else None
        bU = self._back(G[:, :R], G[:, R:2 * R], gT)[1]
        return F, bU

    def _data_curvature_strain(self, F, D):
        """The data's Gauss-Newton curvature (the rays' F) times a strain field D (n, n, n, R, C), back-projected to the
        strain unknowns (volume fractions held)."""
        R, V = self.R, self.V
        z = self._fwd(torch.zeros_like(V), V[..., None] * D, trace=self.anisotropic)
        y = torch.einsum('pab,pb->pa', F, torch.cat(z, 1).float())
        return self._back(y[:, :R], y[:, R:2 * R], y[:, 2 * R:] if self.anisotropic else None)[1]

    @torch.no_grad()
    def _coefficient_step(self, state, J, Jt, cg_iters, P=None, Pt=None, rho=0.0, col_J=None, col_P=None, shift=None,
                          Q=None, Qt=None, rho_q=0.0, make_precond=None, strain_penalty=None):
        """One Gauss-Newton step on coefficients state['c'] whose strain is the linear J(c) (J returns
        (n, n, n, R, 6), Jt its transpose): the data term, a damping of the step (EIGEN_RIDGE_SD), and, when P
        is given, the penalty rho |P c + shift|^2 (shift is zero when not given). cg_iters conjugate-gradient iterations, then a line search. With col_J and
        col_P (the squared column norms of J and P), the conjugate gradients are preconditioned by the curvature's
        approximate diagonal: the data's curvature is taken as one factor times col_J, the factor measured with one
        curvature product. With Q (a linear map on the coefficients, Qt its transpose), the penalty rho_q |Q c|^2 is added
        as well (a smoothness prior; its curvature is left out of the preconditioner). With make_precond (and col_J), the
        preconditioner is make_precond(factor, diagonal) in place of the diagonal: a function from a residual to its
        preconditioned residual. With strain_penalty, a pair (apply, value) of a quadratic penalty on the strain J c
        (apply: its gradient at a strain, which is its curvature times the strain; value: its value), the penalty is
        added through J (its curvature is counted with the data's in the preconditioner's factor). With the attribute coef_cg_trace True, last_eigen also holds each iteration's relative residual and the
        quadratic model's decrease, the step length and the update's factor (cg_trace). Sets self.E and self.last_eigen. Returns the Newton decrement per
        coefficient and the objective's decrease.

        The damping is the penalty |c - c_now|^2 / (2 EIGEN_RIDGE_SD^2) on the move from the current coefficients
        c_now. It adds curvature to every direction, so the step's system stays well conditioned, also along the
        coefficients whose strain is zero. Its gradient is zero at c_now, so it does not move the fit's fixed points.
        The objective and its decrease are reported without it."""
        fit, R = self.fit, self.R
        V = self.V
        ridge = self._coef_ridge()
        if state['Jc'] is None:                                   # the strain of the coefficients (the map is linear, so
            state['Jc'] = J(state['c'])                           # it is updated by the step, not recomputed)
            agree_(state['Jc'])                                   # with the rays split, process 0's (an elastic solve's rounding)
        if P is not None and state.get('Pc') is None:
            state['Pc'] = P(state['c'])
        # With edge_levels, the data term is the strain-level model at the coefficients' strain Jc, on a level grid set
        # from that strain and held for the whole step (its line search included).
        levels = self.level_count() is not None
        Ec = state['Jc']
        if levels:
            self._level_check()
            fit.refresh_open_beam()
            self._sync_if_needed()
            self.set_level_grid(Ec)
            _, G, F = self._level_pass(V, Ec, system=True)
            gE = self._level_back(G, V, Ec)
        else:
            F, bU = self._data_system()
            gE = V[..., None] * bU
        c = state['c']
        sp_add = (lambda a, X: a) if strain_penalty is None else (lambda a, X: a + strain_penalty[0](X))   # a + gradient at X
        g_c = Jt(sp_add(gE, Ec))                                  # the damping adds no gradient at c
        # With the rays split, each process applies J and its transpose (elastic solves) to its own copy, and the GPU's
        # rounding differs between processes. Every vector that enters a sum over the processes' rays, and every number
        # that a decision compares, is process 0's, so that the sums are the curvature times one vector and every
        # process takes the same branches.
        agree_(g_c)
        if P is not None:
            g_c = g_c + 2 * rho * Pt(state['Pc'] if shift is None else state['Pc'] + shift)
        Qc = Q(c) if Q is not None else None
        if Q is not None:
            g_c = g_c + 2 * rho_q * Qt(Qc)

        def H(d):                                                 # the curvature times d, the strain J d, and P d
            agree_(d)
            Jd = J(d)
            agree_(Jd)
            if levels:
                y = torch.einsum('pab,pb->pa', F, self._level_jvp(Jd, V, Ec).float())
                Hd = Jt(sp_add(self._level_back(y, V, Ec), Jd)) + 2 * ridge * d
            else:
                z = self._fwd(torch.zeros_like(V), V[..., None] * Jd, trace=self.anisotropic)
                y = torch.einsum('pab,pb->pa', F, torch.cat(z, 1).float())
                hU = self._back(y[:, :R], y[:, R:2 * R], y[:, 2 * R:] if self.anisotropic else None)[1]
                Hd = Jt(sp_add(V[..., None] * hU, Jd)) + 2 * ridge * d
            Pd = None
            if P is not None:
                Pd = P(d); Hd = Hd + 2 * rho * Pt(Pd)
            if Q is not None:
                Hd = Hd + 2 * rho_q * Qt(Q(d))
            agree_(Hd, Pd)
            return Hd, Jd, Pd

        Jc, Pc = state['Jc'], state.get('Pc')
        Minv = None
        if col_J is not None:                                     # the diagonal preconditioner
            gen = torch.Generator(device=c.device).manual_seed(0)
            v = torch.randn(c.shape, generator=gen, device=c.device, dtype=c.dtype)
            Hv, _, Pv = H(v)
            data_v = Hv - 2 * ridge * v - (0 if P is None else 2 * rho * Pt(Pv)) - (0 if Q is None else 2 * rho_q * Qt(Q(v)))
            delta = max(agree_float(float((v * data_v).sum()) / max(float((v * v * col_J).sum()), 1e-300), c.device), 0.0)
            diag = delta * col_J + 2 * ridge + (0 if col_P is None else 2 * rho * col_P)
            Minv = (lambda r_, d_=diag: r_ / d_) if make_precond is None else make_precond(delta, diag)
        x = torch.zeros_like(c); Jx = torch.zeros_like(Jc); Px = None if P is None else torch.zeros_like(Pc)
        r = -g_c; z = r if Minv is None else Minv(r); dd = z.clone()
        rz = agree_float(float((r * z).sum()), c.device); rr0 = agree_float(float((r * r).sum()), c.device); rr = rr0
        trace = [] if getattr(self, 'coef_cg_trace', False) else None
        for _ in range(cg_iters):
            if not rz > 0 or rr <= 1e-12 * rr0:
                break
            q, Jd, Pd = H(dd); a = rz / agree_float(float((dd * q).sum()), c.device)
            x = x + a * dd; Jx = Jx + a * Jd
            if P is not None:
                Px = Px + a * Pd
            r = r - a * q; z = r if Minv is None else Minv(r)
            rz_new = agree_float(float((r * z).sum()), c.device); beta = rz_new / rz
            dd = z + beta * dd; rz = rz_new; rr = agree_float(float((r * r).sum()), c.device)
            if trace is not None:
                trace.append((math.sqrt(rr / max(rr0, 1e-300)), float(-(g_c * x).sum()), a, beta))
        agree_(x, Jx, Px)
        dec = agree_float(float(-(g_c * x).sum()), c.device)
        s0 = 0.0 if shift is None else shift
        pen_p = (lambda al: 0.0) if P is None else (lambda al: rho * float(((Pc + al * Px + s0) ** 2).sum()))
        Qx = Q(x) if Q is not None else None
        pen = (lambda al: pen_p(al)) if Q is None else (lambda al: pen_p(al) + rho_q * float(((Qc + al * Qx) ** 2).sum()))
        data = (lambda E_: self._level_pass(V, E_)[0]) if levels else (lambda E_: float(self.data_loss(V, E_)))
        sp_value = (lambda E_: 0.0) if strain_penalty is None else strain_penalty[1]
        damp = lambda al: ridge * al ** 2 * agree_float(float((x * x).sum()), c.device)   # the damping of the move al x
        obj = lambda al: agree_float(data(Jc + al * Jx) + damp(al) + pen(al) + sp_value(Jc + al * Jx), c.device)
        if levels:
            # The line search's strains run from Jc to Jc + EIGEN_LINE_MAX Jx. The levels are set again to span them, so
            # that no trial strain leaves the grid, and every value of the search, l0 included, is on that one grid.
            self.set_level_grid((Jc, Jc + EIGEN_LINE_MAX * Jx))
        l0 = obj(0.0)                                             # at the current coefficients (the first step leaves the warm-up's strain)
        tried = {al: obj(al) for al in EIGEN_LINE_ALPHAS}
        l1, lh = tried[1.0], tried[0.5]
        cc_ = 2.0 * (l1 - 2.0 * lh + l0); b_ = (l1 - l0) - cc_
        if cc_ > 0:
            a_star = min(max(-b_ / (2 * cc_), 0.05), EIGEN_LINE_MAX)
            if all(abs(a_star - k) > 1e-3 for k in tried):
                tried[a_star] = obj(a_star)
        alpha, l_best = min(tried.items(), key=lambda kv: kv[1])
        self.last_eigen = dict(alpha=alpha, decrement=dec, cg_residual=math.sqrt(max(rr, 0) / max(rr0, 1e-300)))
        if trace is not None:
            self.last_eigen['cg_trace'] = trace
        if l_best < l0:
            state['c'] = c + alpha * x; state['Jc'] = Jc + alpha * Jx
            if P is not None:
                state['Pc'] = Pc + alpha * Px
            self.E = state['Jc'].contiguous()
            self.sync()
            return math.sqrt(max(dec, 0.0) / c.numel()), l0 - l_best + damp(alpha)
        if not torch.equal(self.E, state['Jc']):                 # no step taken: the strain is still the coefficients'
            self.E = state['Jc'].contiguous()                     # (2026-11-30: without this a fit whose first step
            self.sync()                                           # failed kept the per-voxel strain for good)
        return 0.0, 0.0

    def _surface_traction(self, E):
        """The traction on the sample's free surface at strain E (n, n, n, R, 6), (n, n, n, R, 3), with plane-fit
        normals (traction_model 'planefit', whatever the fit's own traction model). Linear in E."""
        held = getattr(self, 'traction_model', 'axis')
        self.traction_model = 'planefit'
        try:
            return self._traction_normal(E)
        finally:
            self.traction_model = held

    @torch.no_grad()
    def stressfn_step(self, spacing, cg_iters=EIGEN_CG_ITERS):
        """One Gauss-Newton step of the strain parametrized by a stress function on cubic B-splines `spacing` voxels
        apart over the whole grid (stressfn.StressFunctionMap): the stress is in equilibrium inside the sample by
        construction (with the attribute stressfn_match, on the eigenstrain's body: voxels filled at least
        EIGEN_MIN_FILL of the median, connected pieces of at least EIGEN_MIN_PIECE voxels, stiffness weighted by the
        fill), and a penalty
        (STRESSFN_TRACTION_SD) on the traction at the surface (plane-fit normals) makes the
        surface free of traction. The sample's shape and holes need no special treatment. Use it like
        eigenstrain_step (the same ridge and line search, no elastic solves). Returns the Newton decrement per
        coefficient and the objective's decrease. last_eigen also reports the RMS traction left on the surface. The
        attribute stressfn_precond (STRESSFN_PRECOND by default) picks the conjugate gradients' preconditioner: 'none',
        'diag' (the curvature's approximate diagonal) or 'fft' (the exact inverse, by FFT, of the curvature of a
        sample that fills the grid, with the data taken as one factor times the strain's squared norm). On a laptop
        coupon (2026-11-30), 'fft' cut the first step's error by up to 40% but did not speed up the later steps. With the default
        penalty, none of the three makes the conjugate gradients converge.

        With several materials, each material has its own stress function on its own voxels, with its own Poisson's
        ratio and its own traction penalty (and multipliers). With stressfn_match, each material uses its own
        eigenstrain body and fill weights. The coefficients are (R, m, m, m, C), one block per
        material, and one step solves all blocks together, since rays that cross several materials couple them.
        Materials are treated as separate bodies: a face between two materials gets no bonding condition. When two
        materials' voxels touch, a warning says so once, and the step treats them as separate anyway.

        With the attribute bonded True (and several materials), one stress function covers the union of the materials
        (_bonded_fills), so equilibrium and continuous traction across interfaces hold by construction. The strain is
        C(x)^-1 sigma with the stiffness mixed by the fills (Voigt), the traction penalty acts on the union's outer
        surface only, and the coefficients are one block (1, m, m, m, C). stiffness_step fits the stiffness ratios."""
        if self.elastic is None:
            raise ValueError('stressfn_step needs elastic constants')
        R = self.R
        state = self._stressfn_state(spacing)
        A, At = state['A'], state['At']
        J = lambda c: A(c).to(self.E.dtype)
        Jt = At
        scale = float(self.voxel_scale ** 3) if hasattr(self, 'voxel_scale') else 1.0
        sd = getattr(self, 'stressfn_traction_sd', None) or STRESSFN_TRACTION_SD    # attributes override the constants
        multiplier = getattr(self, 'stressfn_multiplier', None)
        multiplier = STRESSFN_MULTIPLIER if multiplier is None else bool(multiplier)
        rho = scale * 0.5 / sd ** 2
        shift = state.get('shift') if multiplier else None
        Q = Qt = None; rho_q = 0.0
        ssd = getattr(self, 'stressfn_smooth_sd', None)
        if ssd:                                                   # a fixed smoothness prior on the coefficients
            Q, Qt = self._block_differences(tuple(state['c'].shape))
            rho_q = scale * 0.5 / ssd ** 2
        kind = getattr(self, 'stressfn_precond', None) or STRESSFN_PRECOND
        if kind not in ('none', 'diag', 'fft'):
            raise ValueError(f'stressfn_precond must be none, diag or fft, not {kind!r}')
        col_J, col_P = (None, None) if kind == 'none' else (state['col_J'], state['col_P'])
        make = self._stressfn_fft_precond(state) if kind == 'fft' else None
        out = self._coefficient_step(state, J, Jt, cg_iters, state['P'], state['Pt'], rho,
                                     col_J=col_J, col_P=col_P, shift=shift, Q=Q, Qt=Qt, rho_q=rho_q, make_precond=make)
        if multiplier:                                            # the multiplier update: the shift collects the traction
            state['shift'] = state['Pc'] if shift is None else shift + state['Pc']
        n_bnd = max(int((state['Pc'].abs().sum(-1) > 0).sum()), 1)
        self.last_eigen['surface_traction_rms'] = math.sqrt(float((state['Pc'] ** 2).sum()) / (3 * n_bnd))
        if R > 1 and not state.get('bonded'):                     # the same, for each material's own surface
            rms = []
            for r in range(R):
                t = state['Pc'][..., r, :]
                rms.append(math.sqrt(float((t ** 2).sum()) / (3 * max(int((t.abs().sum(-1) > 0).sum()), 1))))
            self.last_eigen['surface_traction_rms_per_material'] = rms
        return out

    def _stressfn_state(self, spacing):
        """The stress-function state (self._stressfn): the maps, the coefficients, the traction penalty P and its
        transpose, and the column norms. It is built when the masks or the spacing change (bonded: also the stiffness),
        and it keeps the coefficients when their shape is unchanged. A new state starts from the least-squares fit of
        the current strain."""
        from .stressfn import StressFunctionMap
        if self._bonded():
            return self._bonded_stressfn_state(spacing)
        R = self.R
        own = self.material_voxels()
        weights = None
        if getattr(self, 'stressfn_match', False):              # each material's eigenstrain body and stiffness weights
            weights = self._stiffness_weights(own)
            own = torch.stack([w > 0 for w in weights], -1)
        key = (hash(own.cpu().numpy().tobytes()), int(spacing))
        state = getattr(self, '_stressfn', None)
        if state is None or state['key'] != key:
            self._eq_inside = own
            self._refresh_plane_fit_normal(own.any(-1))
            self._warn_touching([own[..., r] for r in range(R)])
            maps = [StressFunctionMap(own[..., r], spacing, float(self.elastic[r][1]), diagonal=STRESSFN_DIAGONAL,
                                      weights=None if weights is None else weights[r]) for r in range(R)]
            shape = (R,) + tuple(maps[0].shape())
            A = lambda c: _stack_blocks([smap.apply(c[r]) for r, smap in enumerate(maps)], -2)
            At = lambda g: _stack_blocks([smap.adjoint(g[..., r, :].double()) for r, smap in enumerate(maps)])
            P = lambda c: self._surface_traction(A(c))
            Pt = lambda g: self._stacked_vjp(P, g, shape)
            if state is not None and tuple(state['c'].shape) == shape:
                c = state['c']
            else:                                                 # the least-squares fit of the current strain
                c = self._coefficient_fit(A, At, self.E.double() * own[..., None], shape, P, Pt)
            col_P = []
            for r, smap in enumerate(maps):                       # material r's traction from its own block
                col_P.append(smap.column_norms(lambda e, r=r: P(self._one_block(e, r, R))))
            state = self._stressfn = dict(key=key, maps=maps, A=A, At=At, c=c, Jc=None, Pc=None, P=P, Pt=Pt,
                                          col_J=_stack_blocks([smap.column_norms(smap.apply) for smap in maps]),
                                          col_P=_stack_blocks(col_P))
        return state

    def _bonded_stressfn_state(self, spacing):
        """The bonded stress-function state: one BondedStressFunctionMap over the union of the materials (_bonded_fills),
        with one block of coefficients (1, m, m, m, C), and the traction penalty on the union's outer surface only."""
        from .stressfn import BondedStressFunctionMap
        own = self.material_voxels()
        fills = self._bonded_fills(own)
        ratios, nus = self._stiffness()
        key = ('bonded', hash(own.cpu().numpy().tobytes()), int(spacing), tuple(ratios), tuple(nus))
        state = getattr(self, '_stressfn', None)
        if state is None or state['key'] != key:
            union = fills.sum(0) > 0
            self._eq_inside = own
            self._refresh_plane_fit_normal(union)
            bmap = BondedStressFunctionMap(fills.double(), spacing, ratios, nus, diagonal=STRESSFN_DIAGONAL)
            shape = (1,) + tuple(bmap.shape())
            A = lambda c: bmap.apply(c[0])
            At = lambda g: bmap.adjoint(g.double())[None]
            fill_u = fills.sum(0).clamp(0, 1).double()
            P = lambda c: self._union_traction(bmap.stress(c[0]), union, fill_u)[..., None, :]
            Pt = lambda g: self._stacked_vjp(P, g, shape)
            if state is not None and tuple(state['c'].shape) == shape:
                c = state['c']
            else:                                                 # the least-squares fit of the current strain
                c = self._coefficient_fit(A, At, self.E.double() * (fills > 0).permute(1, 2, 3, 0)[..., None], shape, P, Pt)
            same_body = state is not None and state['key'][:3] == key[:3]   # only the stiffness changed: the traction
            col_P = state['col_P'] if same_body else bmap.column_norms(lambda e: P(e[None]))[None]   # map is the same
            state = self._stressfn = dict(key=key, maps=[bmap], A=A, At=At, c=c, Jc=None, Pc=None, P=P, Pt=Pt,
                                          col_J=bmap.column_norms(bmap.apply)[None], col_P=col_P, bonded=True, fills=fills)
        return state

    def _union_traction(self, sig, union, fill):
        """The traction (n, n, n, 3) of the stress sig (n, n, n, 6) on the outer surface of the union of the materials
        (union (n, n, n) bool, its fill (n, n, n) in [0, 1]), with plane-fit normals; faces between materials carry none."""
        bnd = torch.zeros_like(union)
        for ax in range(3):
            bnd |= union & ~(torch.roll(union, 1, ax) & torch.roll(union, -1, ax))
        if getattr(self, '_plane_fit_cache', None) is None:
            self._refresh_plane_fit_normal(union)
        nrm = self._plane_fit_cache[1].to(sig.dtype)
        return self._normal_traction([sig[..., k] for k in range(6)], nrm, fill.to(sig.dtype), bnd)

    def _warn_stiffness(self, what, message):
        """Print a stiffness-step warning once per kind (what)."""
        done = getattr(self, '_stiffness_warned', None) or set()
        if what not in done:
            self._stiffness_warned = done | {what}
            print('WARNING: ' + message, flush=True)

    @torch.no_grad()
    def stiffness_step(self, spacing, kind='eigen', poisson=False):
        """One Gauss-Newton step of the materials' stiffness in the bonded coefficient model, with the coefficients held:
        each material's Young's modulus over the first material's (the overall modulus cancels), and with poisson=True
        every material's Poisson's ratio. kind is 'eigen' (eigenstrain_step's model) or 'stressfn' (stressfn_step's). The
        fitted values replace self.elastic (Young's modulus as the ratio times the first material's), so the next
        coefficient step uses them. Ratios stay within STIFFNESS_RATIO_BOUNDS and Poisson's ratios within
        POISSON_BOUNDS. Returns a dict with the ratios, the Poisson's ratios, the step length and the objective's
        decrease, or None when the step does not apply (separate bodies or one material), which warns once. One step
        changes a ratio by at most a factor STIFFNESS_MAX_FACTOR and a Poisson's ratio by at most POISSON_MAX_STEP.

        The attribute stiffness_known (one bool per material) marks materials with tabulated constants: the values in
        self.elastic at the first stiffness step are the table. A known material's Poisson's ratio gets a Gaussian prior
        (POISSON_PRIOR_SD, or the attribute poisson_prior_sd) centred on the table, and its stiffness ratio, when the
        first material is known too, gets one on the log ratio (STIFFNESS_PRIOR_REL, or the attribute
        stiffness_prior_rel). The priors are in the Gauss-Newton system and in the objective, so each accepted step
        lowers the data loss plus the priors."""
        from .eigenstrain import lame, lame_dnu
        if not self._bonded():
            self._warn_stiffness('not_bonded', 'stiffness_step fits the stiffness of bonded materials only (the attribute '
                                 'bonded, with several materials). The stiffness stays as given, and the fit is otherwise '
                                 'unchanged. Set bonded = True with several materials to fit it.')
            return None
        self._warn_mean_edges('stiffness_step')
        R = self.R
        state = self._eigen_state(spacing) if kind == 'eigen' else self._stressfn_state(spacing)
        bmap, c, A = state['maps'][0], state['c'], state['A']
        x = self._eigen_inputs(state, c) if kind == 'eigen' else c[0]
        ratios, nus = self._stiffness()
        params = [('ratio', r) for r in range(1, R)] + ([('poisson', r) for r in range(R)] if poisson else [])
        cols = []
        for what, r in params:                                    # each parameter's direction in the Lame constants
            dlam, dmu = [0.0] * R, [0.0] * R
            if what == 'ratio':
                dlam[r], dmu[r] = lame(nus[r])
            else:
                dl, dm = lame_dnu(nus[r]); dlam[r], dmu[r] = ratios[r] * dl, ratios[r] * dm
            cols.append(bmap.dparams(x, dlam, dmu).to(self.E.dtype))
        Jc = A(c).to(self.E.dtype)
        if not torch.equal(self.E, Jc):                           # the data system at the coefficients' strain
            self.E = Jc.contiguous(); self.sync()
        F, bU = self._data_system()
        V = self.V
        g = torch.tensor([float((D * V[..., None] * bU).sum()) for D in cols], dtype=torch.float64)
        hs = [V[..., None] * self._data_curvature_strain(F, D) for D in cols]
        H = torch.tensor([[float((Dk * h).sum()) for h in hs] for Dk in cols], dtype=torch.float64)
        H = 0.5 * (H + H.T)
        known = list(getattr(self, 'stiffness_known', None) or [False] * R)
        if getattr(self, '_stiffness_table', None) is None:      # the tabulated values: those of the first step
            self._stiffness_table = (list(ratios), list(nus))
        r0s, n0s = self._stiffness_table
        w_ratio = 0.5 / (getattr(self, 'stiffness_prior_rel', None) or STIFFNESS_PRIOR_REL) ** 2
        w_nu = 0.5 / (getattr(self, 'poisson_prior_sd', None) or POISSON_PRIOR_SD) ** 2
        has_prior = lambda what, r: known[r] and (what == 'poisson' or known[0])

        def prior(rs, ns):
            return sum(w_ratio * (math.log(rs[r]) - math.log(r0s[r])) ** 2 for r in range(1, R) if has_prior('ratio', r)) \
                + sum(w_nu * (ns[r] - n0s[r]) ** 2 for r in range(R) if has_prior('poisson', r))
        for k, (what, r) in enumerate(params):                    # the priors' gradient and curvature
            if not has_prior(what, r):
                continue
            if what == 'ratio':
                g[k] += 2 * w_ratio * (math.log(ratios[r]) - math.log(r0s[r])) / ratios[r]
                H[k, k] += 2 * w_ratio / ratios[r] ** 2
            else:
                g[k] += 2 * w_nu * (nus[r] - n0s[r]); H[k, k] += 2 * w_nu
        top = float(H.diagonal().max())
        if not top > 0:
            self._warn_stiffness('flat', 'stiffness_step: the data carry no information about the stiffness at this '
                                 'state, so the stiffness stays as given. The fit is otherwise unchanged.')
            return None
        step = -torch.linalg.solve(H + STIFFNESS_DAMPING * top * torch.eye(len(params), dtype=torch.float64), g)
        theta = [ratios[r] if what == 'ratio' else nus[r] for what, r in params]
        scale = 1.0                                               # the trust region: the step shrinks as a whole
        for (what, r), t, d in zip(params, theta, step.tolist()):
            room = (STIFFNESS_MAX_FACTOR - 1 if d > 0 else 1 - 1 / STIFFNESS_MAX_FACTOR) * t if what == 'ratio' \
                else POISSON_MAX_STEP
            if abs(d) > room:
                scale = min(scale, room / abs(d))
        if scale < 1.0:
            self._warn_stiffness('trust', f'stiffness_step: a Gauss-Newton step would change a stiffness ratio by more '
                                 f'than a factor {STIFFNESS_MAX_FACTOR} or a Poisson\'s ratio by more than '
                                 f'{POISSON_MAX_STEP}, so the step is shortened (a long step means a far start, or data that constrain the stiffness '
                                 f'weakly). The fit goes on, and later steps continue toward the minimum.')
            step = step * scale

        def bounded(al):
            out_r, out_n = list(ratios), list(nus)
            for (what, r), t, d in zip(params, theta, step.tolist()):
                lo, hi = STIFFNESS_RATIO_BOUNDS if what == 'ratio' else POISSON_BOUNDS
                v = t + al * d
                if not lo <= v <= hi:
                    self._warn_stiffness('bound_' + what, f'stiffness_step: a fitted {what} reached its bound ({lo}, {hi}) '
                                         f'and is held there. The fit goes on with the bounded value. If the bound is '
                                         f'physical, the data favour a value outside it; check the material assignment.')
                    v = min(max(v, lo), hi)
                (out_r if what == 'ratio' else out_n)[r] = v
            return out_r, out_n

        def strain_at(rs, ns):
            m = type(bmap)(state['fills'].double(), *(() if kind == 'eigen' else (bmap.s,)), rs, ns,
                           **(dict(tol=EIGEN_SOLVE_TOL) if kind == 'eigen' else dict(diagonal=STRESSFN_DIAGONAL)))
            return m.apply(x).to(self.E.dtype)

        l0 = float(self.data_loss(V, Jc)) + prior(ratios, nus)
        best = None
        for al in STIFFNESS_ALPHAS:
            rs, ns = bounded(al)
            l1 = float(self.data_loss(V, strain_at(rs, ns))) + prior(rs, ns)
            if l1 < l0:
                best = (al, rs, ns, l1)
                break
        if best is None:
            self.last_stiffness = dict(ratios=ratios, poisson=nus, alpha=0.0, decrease=0.0)
            return self.last_stiffness
        al, rs, ns, l1 = best
        E0 = float(self.elastic[0][0])
        self.elastic = [(rs[r] * E0, ns[r]) for r in range(R)]
        new = self._eigen_state(spacing) if kind == 'eigen' else self._stressfn_state(spacing)
        new['Jc'] = None; new['Pc'] = None
        self.E = new['A'](new['c']).to(self.E.dtype).contiguous(); self.sync()
        self.last_stiffness = dict(ratios=rs, poisson=ns, alpha=al, decrease=l0 - l1)
        return self.last_stiffness

    @staticmethod
    def _one_block(e, r, R):
        """The coefficients (R, ...) that hold e in block r and zeros in the other blocks."""
        return torch.stack([e if k == r else torch.zeros_like(e) for k in range(R)])

    @staticmethod
    def _stacked_vjp(fn, g, shape):
        """The transpose of the linear function fn (from float64 coefficients of the given shape) applied to g."""
        x0 = torch.zeros(shape, device=g.device, dtype=torch.float64)
        _, vjp = torch.func.vjp(fn, x0)
        return vjp(g.to(torch.float64))[0]

    @staticmethod
    def _block_differences(shape):
        """The smoothness prior's difference operator on coefficients (R, m, m, m, C), applied to each material's block
        separately, and its transpose. Differences never join two blocks."""
        R, block = shape[0], tuple(shape[1:])
        k = _grid_differences(torch.zeros(block)).numel()
        Q = lambda c: torch.cat([_grid_differences(c[r]) for r in range(R)])
        Qt = lambda g: _stack_blocks([_grid_differences_adjoint(g[r * k:(r + 1) * k], block) for r in range(R)])
        return Q, Qt

    def _warn_touching(self, bodies):
        """Warn once when two materials' bodies (a list of (n, n, n) bool) share a voxel face. The eigenstrain and
        stress-function steps treat each material as a separate body, so they impose no bonding condition there."""
        if getattr(self, '_warned_touching', False):
            return
        pairs = []
        for r in range(len(bodies)):
            for s in range(r + 1, len(bodies)):
                a, b = bodies[r], bodies[s]
                touch = bool((a & b).any())
                for ax in range(3):
                    n = a.shape[ax]
                    touch = touch or bool((a.narrow(ax, 0, n - 1) & b.narrow(ax, 1, n - 1)).any()) \
                        or bool((a.narrow(ax, 1, n - 1) & b.narrow(ax, 0, n - 1)).any())
                if touch:
                    pairs.append((r, s))
        if pairs:
            self._warned_touching = True
            print(f'WARNING: the bodies of materials {pairs} touch, but the eigenstrain and stress-function steps treat each '
                  f'material as a separate body: the faces between them carry no bonding condition, so the strain there '
                  f'need not balance across the interface. The fit runs on. Use these steps for samples whose materials '
                  f'do not touch, or check the strain near the interfaces.', flush=True)

    def _stressfn_fft_precond(self, state):
        """The FFT preconditioner of stressfn_step (stressfn_precond 'fft'), as _coefficient_step's make_precond: for
        each block of coefficients, the exact inverse of factor x the normal operator of a sample that fills the grid
        plus the ridge, applied by FFT. A bonded map's symbol uses the first material's Poisson's ratio and unit
        stiffness."""
        maps = state['maps']
        if state.get('symbols') is None:                          # once per map
            state['symbols'] = [smap.normal_symbol() for smap in maps]
        ridge = self._coef_ridge()

        def make(delta, diag):
            invs = [torch.linalg.inv(delta * S + 2 * ridge * torch.eye(S.shape[-1], device=S.device, dtype=S.dtype))
                    for S in state['symbols']]
            return lambda r: _stack_blocks([smap.fft_apply(inv, r[k]) for k, (smap, inv) in enumerate(zip(maps, invs))])
        return make

    def _sizeable_pieces(self, w, material=0):
        """The stiffness weights w (n, n, n) kept only on their face-connected pieces of at least EIGEN_MIN_PIECE voxels
        (or the attribute eigen_min_piece). Each kept piece is a free body of its own. Smaller pieces are dropped,
        because islands of a few voxels in the fitted volume fractions made the elastic solves fail (2026-11-30, the
        measured Fe cube). Warns once with the number of voxels and pieces dropped."""
        from scipy import ndimage
        m = (w > 0).cpu().numpy()
        lab, n_lab = ndimage.label(m)
        if n_lab <= 1:
            return w
        min_piece = getattr(self, 'eigen_min_piece', None)
        min_piece = EIGEN_MIN_PIECE if min_piece is None else int(min_piece)
        sizes = np.bincount(lab.ravel())
        small = sizes < min_piece
        small[0] = True                                           # the voxels of no piece
        if not small[1:].any():
            return w
        keep = torch.as_tensor(~small[lab], device=w.device)
        dropped, n_dropped = int(sizes[1:][small[1:]].sum()), int(small[1:].sum())
        warned = getattr(self, '_warned_pieces', None) or set()  # the materials already warned about
        if material not in warned:
            self._warned_pieces = warned | {material}
            who = ('the union of the materials: ' if material == 'union' else f'material {material}: ') if self.R > 1 else ''
            print(f'WARNING: {who}{dropped} voxels in {n_dropped} separate pieces of fewer than {min_piece} voxels get no '
                  f'stiffness and no strain from the eigenstrain (their strain is zero), because such small islands '
                  f'make the elastic solves fail. The {n_lab - n_dropped} larger pieces are kept, each as a free body, '
                  f'and the fit is otherwise unchanged. If the small pieces are real sample parts, lower eigen_min_piece '
                  f'(EIGEN_MIN_PIECE) or check the volume fractions.', flush=True)
        return w * keep

    @staticmethod
    def _support(fill, sd):
        """The support of a solid material as stiffness weights (n, n, n) of 0 or 1: the voxels whose volume fraction
        over its median (fill), smoothed by a Gaussian of SD sd voxels, exceeds EIGEN_MIN_FILL, with the enclosed holes
        filled. Use it (the attribute eigen_support = sd) when the sample is solid and the fitted volume fractions are
        noisy: the noise then makes a porous elastic body, whose solves converge slowly."""
        from scipy import ndimage
        smooth = ndimage.gaussian_filter(fill.detach().cpu().numpy(), sd)
        solid = ndimage.binary_fill_holes(smooth > EIGEN_MIN_FILL)
        return torch.as_tensor(solid, device=fill.device, dtype=fill.dtype)

    def _stiffness_weights(self, own_all, drop_small=True):
        """Each material's stiffness weights for the eigenstrain map (and for stressfn_match), a list of (n, n, n), from
        the material's own voxels own_all (n, n, n, R): its volume fraction over its median on those voxels, clipped to
        [0, 1], zero below EIGEN_MIN_FILL, and kept only on its connected pieces of at least EIGEN_MIN_PIECE voxels
        (with drop_small=False, on all of its pieces). With the attribute eigen_support (a smoothing SD in voxels), the
        weights are the material's support instead (_support)."""
        ws = []
        for r in range(own_all.shape[-1]):
            own = own_all[..., r]
            v = self.V.detach()[..., r]
            typ = v[own].median() if bool(own.any()) else torch.ones((), device=v.device, dtype=v.dtype)
            fill = v / typ.clamp_min(torch.finfo(v.dtype).tiny)
            w = fill.clamp(0, 1) * (own & (fill > EIGEN_MIN_FILL))
            sd = getattr(self, 'eigen_support', None)
            if sd:                                                # a solid body: its support, at full stiffness
                w = self._support(fill, float(sd))
            ws.append(self._sizeable_pieces(w, r) if drop_small else w)   # tiny islands make the elastic solves fail
        return ws

    def _bonded_fills(self, own_all):
        """The materials' fills (R, n, n, n) for the bonded maps: each material's stiffness weights (_stiffness_weights,
        on all its pieces), kept only on the connected pieces of their union with at least EIGEN_MIN_PIECE voxels."""
        ws = torch.stack(self._stiffness_weights(own_all, drop_small=False))
        keep = self._sizeable_pieces(ws.sum(0), 'union') > 0
        return ws * keep

    def _bonded(self):
        """True when the coefficient steps treat the materials as one bonded body (the attribute bonded, with several
        materials)."""
        return bool(getattr(self, 'bonded', False)) and self.R > 1

    def _stiffness(self):
        """The materials' stiffness ratios (Young's modulus over the first material's) and Poisson's ratios, as lists."""
        return [float(Em) / float(self.elastic[0][0]) for Em, _ in self.elastic], [float(nu) for _, nu in self.elastic]

    def _eigen_state(self, spacing):
        """The eigenstrain maps (one per material, None for a material with no stiff voxels), their shared basis and the
        coefficients (R, m, m, m, 6) (self._eigen), built when the masks, the spacing or (with eigen_refresh) the
        stiffness weights change. A new state starts from the least-squares fit of the current strain. The state's
        functions A and At map the coefficients to the strain (n, n, n, R, 6) in float64 and back."""
        from .eigenstrain import EigenstrainMap, CoarseBasis
        if self._bonded():
            return self._bonded_eigen_state(spacing)
        V, R = self.V, self.R
        own_all = self.material_voxels()
        ws = self._stiffness_weights(own_all)
        key = (hash(own_all.cpu().numpy().tobytes()), int(spacing))
        if getattr(self, 'eigen_refresh', False):                 # the maps also follow the stiffness weights
            key = key + tuple(hash(w.cpu().numpy().tobytes()) for w in ws)
        state = getattr(self, '_eigen', None)
        if state is None or state['key'] != key:                  # new maps when the masks, the spacing or (with
            #                                                       eigen_refresh) the weights change
            self._warn_touching([w > 0 for w in ws])
            basis = CoarseBasis(V.shape[0], spacing, device=V.device)
            options = getattr(self, 'eigen_map_options', None) or {}
            mdt = getattr(torch, getattr(self, 'eigen_map_dtype', None) or EIGEN_MAP_DTYPE)
            maps = [EigenstrainMap(w.double(), float(self.elastic[r][1]), tol=EIGEN_SOLVE_TOL, **dict(dict(dtype=mdt), **options))
                    if bool((w > 0).any()) else None for r, w in enumerate(ws)]
            shape = (R,) + tuple(basis.shape())
            zero_strain = lambda: torch.zeros(V.shape[:3] + (6,), device=V.device, dtype=torch.float64)
            zero_coef = lambda: torch.zeros(basis.shape(), device=V.device, dtype=torch.float64)
            A = lambda c: _stack_blocks([zero_strain() if emap is None else emap.apply(basis.apply(c[r])).double()
                                       for r, emap in enumerate(maps)], -2)
            At = lambda g: _stack_blocks([zero_coef() if emap is None else basis.adjoint(emap.adjoint(g[..., r, :].double()).double())
                                        for r, emap in enumerate(maps)])
            if state is not None and tuple(state['c'].shape) == shape:
                c = state['c']
            else:                                                 # the least-squares fit of the current strain
                iters = getattr(self, 'eigen_init_cg_iters', None) or EIGEN_INIT_CG_ITERS
                c = _stack_blocks([zero_coef() if emap is None
                                 else self._eigen_fit(emap, basis, self.E[..., r, :].double() * (ws[r] > 0)[..., None], iters)
                                 for r, emap in enumerate(maps)])
            state = self._eigen = dict(key=key, basis=basis, maps=maps, A=A, At=At, c=c, Jc=None)
        return state

    def _bonded_eigen_state(self, spacing):
        """The bonded eigenstrain state (self._eigen): one BondedEigenstrainMap over the union of the materials
        (_bonded_fills), the shared basis, and one block of coefficients per material (R, m, m, m, 6). It is rebuilt
        when the masks, the spacing, the stiffness (self.elastic) or (with eigen_refresh) the fills change, and it keeps
        the coefficients when their shape is unchanged."""
        from .eigenstrain import BondedEigenstrainMap, CoarseBasis
        V, R = self.V, self.R
        own_all = self.material_voxels()
        fills = self._bonded_fills(own_all)
        ratios, nus = self._stiffness()
        key = ('bonded', hash(own_all.cpu().numpy().tobytes()), int(spacing), tuple(ratios), tuple(nus))
        if getattr(self, 'eigen_refresh', False):
            key = key + (hash(fills.cpu().numpy().tobytes()),)
        state = getattr(self, '_eigen', None)
        if state is None or state['key'] != key:
            basis = CoarseBasis(V.shape[0], spacing, device=V.device)
            bmap = BondedEigenstrainMap(fills.double(), ratios, nus, tol=EIGEN_SOLVE_TOL,
                                        **(getattr(self, 'eigen_map_options', None) or {}))
            shape = (R,) + tuple(basis.shape())
            A = lambda c: bmap.apply(torch.stack([basis.apply(c[r]) for r in range(R)]))
            At = lambda g: torch.stack([basis.adjoint(x) for x in bmap.adjoint(g.double())])
            if state is not None and tuple(state['c'].shape) == shape:
                c = state['c']
            else:                                                 # the least-squares fit of the current strain
                iters = getattr(self, 'eigen_init_cg_iters', None) or EIGEN_INIT_CG_ITERS
                c = self._coefficient_fit(A, At, self.E.double() * (fills > 0).permute(1, 2, 3, 0)[..., None], shape,
                                          iters=iters)
            fns = [lambda e, r=r: bmap.apply(self._one_block(basis.apply(e), r, R)) for r in range(R)]
            state = self._eigen = dict(key=key, basis=basis, maps=[bmap], A=A, At=At, c=c, Jc=None, block_fns=fns,
                                       bonded=True, fills=fills)
        return state

    def _eigen_inputs(self, state, c):
        """The per-voxel eigenstrains (R, n, n, n, 6) of the bonded coefficients c (R, m, m, m, 6)."""
        return torch.stack([state['basis'].apply(c[r]) for r in range(self.R)])

    @torch.no_grad()
    def eigenstrain_step(self, spacing, cg_iters=EIGEN_CG_ITERS):
        """One Gauss-Newton step of the strain parametrized by an eigenstrain on a grid `spacing` voxels apart
        (eigenstrain.CoarseBasis): the strain is the elastic response of the sample to that eigenstrain
        (eigenstrain.EigenstrainMap, finite elements on the voxels, the stiffness weighted by the volume fraction over
        its median, zero below EIGEN_MIN_FILL), so it is in equilibrium and free of traction on the free surfaces by construction. The volume
        fractions stay where they are (alternate with volume_step under hold_strain). The data term is minimized, with a
        damping of each step's move (EIGEN_RIDGE_SD, or the attribute eigen_ridge_sd; see _coefficient_step), by cg_iters conjugate-gradient iterations; the strain priors
        are not used. The first step starts from the
        least-squares fit of the current strain. With the attribute eigen_smooth_sd set, a smoothness prior on the
        coefficients is added: the sum of squared differences of neighbouring grid coefficients over 2 eigen_smooth_sd^2
        (fixed strength, so the data outweigh it as the counts grow). With the attribute eigen_inc_sd set, the
        incompatibility prior (TomoFit inc_sd) at that standard deviation acts on the elastic strain, with no prior
        scaling. Inside the body the elastic strain's incompatibility is minus the eigenstrain's, so it is a prior on the
        eigenstrain's dislocation density, and eigenstrains that cause no stress are not penalized. The start uses (eigen_init_cg_iters conjugate-gradient iterations, EIGEN_INIT_CG_ITERS by
        default). With the attribute eigen_precond True, the conjugate gradients are
        preconditioned by the curvature's approximate diagonal (CoarseBasis.column_norms). The map is built once, from the volume fractions of the first step,
        unless the attribute eigen_refresh is True: then it is rebuilt whenever the volume fractions change. The attribute
        eigen_map_options (a dict) passes speed options to EigenstrainMap. last_eigen reports the step's elastic solves,
        their conjugate-gradient iterations and seconds, and the step's seconds. Returns the
        Newton decrement per coefficient (deviance units) and the objective's decrease.

        With several materials, each material has its own eigenstrain map, built from its own voxels, volume fractions
        and Poisson's ratio. The coefficients are (R, m, m, m, 6), one block per material on the same grid, and one step
        solves all blocks together, since rays that cross several materials couple them. The ridge and the smoothness
        prior apply to each block alone. Materials are treated as separate bodies: a face between two materials is
        free, not bonded. When two materials' bodies touch, a warning says so once, and the step treats them as
        separate anyway.

        With the attribute bonded True (and several materials), the materials form one bonded body instead: one elastic
        solve over their union (_bonded_fills), each voxel's stiffness mixed by the fills (Voigt), and one eigenstrain
        block per material, so an eigenstrain may jump across an interface (as a thermal mismatch does). Each material's
        strain is the union's total strain less its own eigenstrain. stiffness_step fits the stiffness ratios."""
        if self.elastic is None:
            raise ValueError('eigenstrain_step needs elastic constants')
        t0 = time.perf_counter()
        held = getattr(self, '_eigen', None)
        state = self._eigen_state(spacing)
        basis, maps, A = state['basis'], state['maps'], state['A']
        zero = dict(solves=0, iters=0, seconds=0.0)               # a new map's solves all count toward this step
        before = [None if emap is None else dict(emap.stats) if held is state else zero for emap in maps]
        J = lambda c: A(c).to(self.E.dtype)
        if state['Jc'] is None:                                   # the strain of the coefficients (the map is linear, so
            state['Jc'] = J(state['c'])                           # it is updated by the step, not recomputed)
            agree_(state['Jc'])                                   # with the rays split, process 0's (an elastic solve's rounding)
        Jt = state['At']
        col_J = None
        if getattr(self, 'eigen_precond', False):                 # the curvature's approximate diagonal, once per map
            if state.get('col_J') is None:                        # (a material with no map keeps only the ridge)
                fns = state.get('block_fns') or [None if emap is None else (lambda c, emap=emap: emap.apply(basis.apply(c)))
                                                 for emap in maps]
                state['col_J'] = _stack_blocks([torch.zeros(basis.shape(), device=self.V.device, dtype=torch.float64)
                                              if fn is None else basis.column_norms(fn) for fn in fns])
            col_J = state['col_J']
        P = Pt = None; rho = 0.0
        sd = getattr(self, 'eigen_smooth_sd', None)
        if sd:                                                    # a fixed smoothness prior on each material's coefficients
            P, Pt = self._block_differences(tuple(state['c'].shape))
            rho = float(self.voxel_scale ** 3 * 0.5 / sd ** 2) if hasattr(self, 'voxel_scale') else 0.5 / sd ** 2
        isd = getattr(self, 'eigen_inc_sd', None)
        pen = None
        if isd:                                                   # the incompatibility prior on the elastic strain
            w = getattr(self, 'voxel_scale', 1.0) ** -1 / float(isd) ** 2
            pen = (lambda X: self._inc_apply(X, weight=w), lambda X: self._inc_value(X, weight=w))
        out = self._coefficient_step(state, J, Jt, cg_iters, P, Pt, rho, col_J=col_J, strain_penalty=pen)
        iters = [None if emap is None else dict(emap.last_iters) for emap in maps]
        self.last_eigen['elastic_iters'] = iters[0] if self.R == 1 else iters
        self.last_eigen.update(_elastic_profile(maps, before, t0))
        return out

    @torch.no_grad()
    def strain_curvature_modes(self, k=CURVATURE_MODES, steps=CURVATURE_LANCZOS_STEPS, equilibrium=True):
        """The k smallest eigenvalues and eigenvectors of the strain block of the fit's Gauss-Newton curvature at the
        current state, without the smoothness prior and the ridge: the data's information about the strain (volume
        fractions held) plus, with equilibrium=True, the equilibrium and traction prior. Use it to find the strain
        patterns that the data and the physics leave undetermined (eigenvalues near 0). Returns (eigenvalues (k,),
        eigenvectors (k, n, n, n, R, C), largest eigenvalue). The unknowns are the strains of each material's own voxels.
        Lanczos with full reorthogonalization on (shift - H), the shift just above H's largest eigenvalue."""
        self.refresh_spread()
        self.fit.refresh_open_beam()
        self._sync_if_needed()
        fit, R = self.fit, self.R
        cache = fit._state(fit.g)
        nc = 3 * R if self.anisotropic else 2 * R
        F = torch.zeros(fit.P, nc, nc, device=fit.device, dtype=torch.float64)
        for sl in fit.chunks():
            F[sl] = fit.ray_system(sl, cache, deviance=[])[1]
        F = F.float()
        V = self.V
        own = self.material_voxels()[..., None].expand_as(self.E).to(self.E.dtype)
        mask = self._eq_mask() if (equilibrium and self.elastic is not None) else None
        r_ = (lambda Y: self._eq_residual(Y, mask)) if mask is not None else None

        def H(x):
            z = self._fwd(torch.zeros_like(V), V[..., None] * x, trace=self.anisotropic)
            y = torch.einsum('pab,pb->pa', F, torch.cat(z, 1).float())
            bU = self._back(y[:, :R], y[:, R:2 * R], y[:, 2 * R:] if self.anisotropic else None)[1]
            h = V[..., None] * bU
            if r_ is not None:
                with torch.enable_grad():
                    h = h + self.eq_w * torch.func.vjp(r_, x)[1](r_(x))[0]
            return (h * own).to(x.dtype)

        return self._lanczos_smallest(H, lambda gen: torch.randn(self.E.shape, generator=gen, device=self.E.device, dtype=torch.float64) * own, k, steps)

    def _lanczos_smallest(self, H, draw, k, steps):
        """The k smallest eigenvalues and eigenvectors of the symmetric positive semi-definite operator H, by Lanczos with
        full reorthogonalization on (shift - H), the shift just above H's largest eigenvalue (from power steps). draw(gen)
        returns a random start vector. Returns (eigenvalues (k,), eigenvectors (k, ...), largest eigenvalue)."""
        g = torch.Generator(device=self.V.device).manual_seed(CURVATURE_SEED)
        unit = lambda x: x / x.norm().clamp_min(1e-300)
        x = unit(draw(g))
        for _ in range(CURVATURE_POWER_STEPS):                    # the largest eigenvalue, for the shift
            x = unit(H(x))
        lam_max = float((x * H(x)).sum())
        shift = CURVATURE_SHIFT_MARGIN * lam_max
        Q = [unit(draw(g))]
        alpha, beta = [], []
        for j in range(steps):                                    # Lanczos on B = shift - H
            w = shift * Q[j] - H(Q[j])
            a = float((w * Q[j]).sum()); alpha.append(a)
            w = w - a * Q[j] - (beta[-1] * Q[j - 1] if j else 0.0)
            for q in Q:                                           # full reorthogonalization (twice is enough)
                w = w - float((w * q).sum()) * q
            for q in Q:
                w = w - float((w * q).sum()) * q
            b = float(w.norm())
            if b < 1e-12 * shift or j == steps - 1:
                break
            beta.append(b); Q.append(w / b)
        m = len(alpha)
        T = torch.diag(torch.tensor(alpha, dtype=torch.float64)) + torch.diag(torch.tensor(beta[:m - 1], dtype=torch.float64), 1) \
            + torch.diag(torch.tensor(beta[:m - 1], dtype=torch.float64), -1)
        ev, U = torch.linalg.eigh(T)
        top = torch.argsort(ev, descending=True)[:k]               # B's largest = H's smallest
        vecs = torch.stack([sum(float(U[i, t]) * Q[i] for i in range(m)) for t in top.tolist()])
        lams = torch.stack([(v * H(v)).sum() / (v * v).sum() for v in vecs])   # Rayleigh quotients
        return lams.cpu(), vecs.cpu(), lam_max

    @torch.no_grad()
    def _eigen_curvature_op(self, spacing):
        """The data's Gauss-Newton curvature in the eigenstrain coefficients at the current state (volume fractions
        held, no ridge), as a function, and the coefficients' shape: (m, m, m, 6) for one material, and
        (R, m, m, m, 6) for several."""
        self._warn_mean_edges('the curvature of eigen_noise_bound and eigen_spectral_measure')
        state = self._eigen_state(spacing)
        basis, A, At = state['basis'], state['A'], state['At']
        fit, R, V = self.fit, self.R, self.V
        self.refresh_spread()
        fit.refresh_open_beam()
        self._sync_if_needed()
        cache = fit._state(fit.g)
        nc = 3 * R if self.anisotropic else 2 * R
        F = torch.zeros(fit.P, nc, nc, device=fit.device, dtype=torch.float64)
        for sl in fit.chunks():
            F[sl] = fit.ray_system(sl, cache, deviance=[])[1]
        F = F.float()
        if R == 1:                                                # one material: coefficients without the block axis
            J = lambda c: A(c[None]).to(self.E.dtype)
            Jt = lambda g: At(g)[0]
            shape = tuple(basis.shape())
        else:
            J = lambda c: A(c).to(self.E.dtype)
            Jt = At
            shape = (R,) + tuple(basis.shape())

        def H(d):
            z = self._fwd(torch.zeros_like(V), V[..., None] * J(d), trace=self.anisotropic)
            y = torch.einsum('pab,pb->pa', F, torch.cat(z, 1).float())
            hU = self._back(y[:, :R], y[:, R:2 * R], y[:, 2 * R:] if self.anisotropic else None)[1]
            return Jt(V[..., None] * hU)

        return H, shape

    @torch.no_grad()
    def eigen_spectral_measure(self, spacing, v, steps=SPECTRAL_LANCZOS_STEPS):
        """How the coefficient vector v splits over the eigenvalues of the data's curvature in the eigenstrain
        coefficients: Lanczos from v (full reorthogonalization); the Ritz values and the share of |v|^2 at each
        (Gauss quadrature). Use it to see whether an error lies in weakly or strongly determined directions. Returns
        (Ritz values (k,), shares (k,), largest Ritz value)."""
        H, _ = self._eigen_curvature_op(spacing)
        unit = lambda x: x / x.norm().clamp_min(1e-300)
        Q = [unit(v.double())]; alpha, beta = [], []
        for j in range(steps):
            w = H(Q[j]); a = float((w * Q[j]).sum()); alpha.append(a)
            w = w - a * Q[j] - (beta[-1] * Q[j - 1] if j else 0.0)
            for q in Q:
                w = w - float((w * q).sum()) * q
            for q in Q:
                w = w - float((w * q).sum()) * q
            b = float(w.norm())
            if b < 1e-12 * max(abs(a), 1e-300) or j == steps - 1:
                break
            beta.append(b); Q.append(w / b)
        m = len(alpha)
        T = torch.diag(torch.tensor(alpha, dtype=torch.float64)) + torch.diag(torch.tensor(beta[:m - 1], dtype=torch.float64), 1) \
            + torch.diag(torch.tensor(beta[:m - 1], dtype=torch.float64), -1)
        ev, U = torch.linalg.eigh(T)
        return ev, U[0] ** 2, float(ev.max())

    @torch.no_grad()
    def eigen_curvature_modes(self, spacing, k=CURVATURE_MODES, steps=CURVATURE_LANCZOS_STEPS):
        """The k smallest eigenvalues and eigenvectors of the data's Gauss-Newton curvature in the eigenstrain
        coefficients (the eigenstrain_step's curvature without its ridge; volume fractions held), at the current state.
        Use it to find the strain patterns that the data leave nearly undetermined, and the condition number that sets
        how many conjugate-gradient iterations an eigenstrain step needs. Returns (eigenvalues (k,), coefficient
        eigenvectors (k, m, m, m, 6), largest eigenvalue). The strain of a coefficient vector c is eigen_strain(c).
        With several materials, the eigenvectors are (k, R, m, m, m, 6)."""
        H, shape = self._eigen_curvature_op(spacing)
        V = self.V
        return self._lanczos_smallest(H, lambda gen: torch.randn(shape, generator=gen, device=V.device, dtype=torch.float64), k, steps)

    @torch.no_grad()
    def eigen_noise_bound(self, spacing, body, components=(0, 1, 2), probes=BOUND_PROBES, cg_iters=BOUND_CG_ITERS,
                          tol=BOUND_CG_TOL):
        """Lower bounds on the strain noise of the eigenstrain fit at the current state, from the data's Fisher
        information F in the eigenstrain coefficients (volume fractions held), as the root-mean-square over the voxels of
        `body` (n, n, n bool) for each strain component in `components`. Use it to judge how close the fit's measured
        noise is to the best possible. Returns a dict per component with
        'crb': the Cramer-Rao bound of an unbiased estimate (F plus the weak ridge only),
        'map_noise': the noise of the estimate with the ridge and the smoothness prior (eigen_smooth_sd), linearized,
        'bayes': the Bayesian bound (the posterior spread with that prior; it includes the prior's bias),
        and the largest relative residual of the conjugate-gradient solves. Each value is a Hutchinson estimate from
        `probes` random sign vectors; each probe costs two solves of up to `cg_iters` curvature products.

        With several materials, the result is a list with one such dict per material. Material r's bounds are over the
        voxels of `body` where the eigenstrain map gives material r a strain (its stiff voxels), and the solves cover
        all materials' coefficients. The entry is None for a material with no such voxels in `body`."""
        H, shape = self._eigen_curvature_op(spacing)
        state = self._eigen_state(spacing)
        sd = getattr(self, 'eigen_ridge_sd', None) or EIGEN_RIDGE_SD
        scale = float(self.voxel_scale ** 3) if hasattr(self, 'voxel_scale') else 1.0
        ssd = getattr(self, 'eigen_smooth_sd', None)
        ridge, rho = scale * 0.5 / sd ** 2, (scale * 0.5 / ssd ** 2 if ssd else 0.0)
        body = body.to(self.V.device)
        At = state['At']
        g = torch.Generator(device=self.V.device).manual_seed(CURVATURE_SEED)
        if self.R == 1:                                           # coefficients without the block axis
            Q = Qt = None
            if ssd:
                Q, Qt = _grid_differences, (lambda q: _grid_differences_adjoint(q, shape))
            return _noise_bounds(H, lambda e: At(e[..., None, :])[0], ridge, Q, Qt, rho, body,
                                 components, probes, cg_iters, tol, g)
        Q, Qt = self._block_differences(shape) if ssd else (None, None)
        if state.get('bonded'):                                   # the voxels where each material's strain is fitted
            stiff = [f > 0 for f in state['fills']]
        else:
            stiff = [torch.zeros_like(body) if emap is None else emap.w > 0 for emap in state['maps']]
        out = []
        for r in range(self.R):                                   # material r's strain is block r of the strain map

            def Jt(e, r=r):
                full = torch.zeros(e.shape[:3] + (self.R, 6), device=e.device, dtype=e.dtype)
                full[..., r, :] = e
                return At(full)

            mine = body & stiff[r]
            out.append(_noise_bounds(H, Jt, ridge, Q, Qt, rho, mine, components, probes, cg_iters, tol, g)
                       if bool(mine.any()) else None)
        return out

    def eigen_strain(self, c, spacing):
        """The strain (n, n, n, 6) of eigenstrain coefficients c on the current eigenstrain map. With several
        materials, c is (R, m, m, m, 6) and the strain is (n, n, n, R, 6)."""
        state = self._eigen_state(spacing)
        c = c.to(self.V.device).double()
        return state['A'](c[None])[..., 0, :] if self.R == 1 else state['A'](c)

    def eigen_coefficients(self, E, spacing, iters=EIGEN_INIT_CG_ITERS):
        """The eigenstrain coefficients whose strain is nearest to the strain E (n, n, n, 6) on the current map, by
        `iters` conjugate-gradient iterations. With several materials, E is (n, n, n, R, 6), each material is fitted
        on its own map, and the coefficients are (R, m, m, m, 6)."""
        state = self._eigen_state(spacing)
        basis, E = state['basis'], E.to(self.V.device).double()
        if state.get('bonded'):                                   # one bonded map: all blocks together
            mask = (state['fills'] > 0).permute(1, 2, 3, 0)[..., None]
            return self._coefficient_fit(state['A'], state['At'], E * mask, tuple(state['c'].shape), iters=iters)
        if self.R == 1:
            return self._eigen_fit(state['maps'][0], basis, E, iters)
        return _stack_blocks([torch.zeros(basis.shape(), device=self.V.device, dtype=torch.float64) if emap is None
                            else self._eigen_fit(emap, basis, E[..., r, :], iters) for r, emap in enumerate(state['maps'])])

    def support_mask(self):
        """(n, n, n, R, 1): where each material's strain is free (its 3 x 3 x 3 mean density above SUPPORT_REL of the
        maximum), or everywhere without the support prior."""
        if not self.support:
            return torch.ones_like(self.V)[..., None].bool()
        Vs = torch.nn.functional.avg_pool3d(self.V.permute(3, 0, 1, 2)[None], 3, stride=1, padding=1,
                                            count_include_pad=False)[0].permute(1, 2, 3, 0)
        return (Vs > SUPPORT_REL * Vs.amax((0, 1, 2), keepdim=True))[..., None]

    def joint_step(self, idx, cross='ray'):
        """One Gauss-Newton step on the volumes (V, E) and the global parameters idx together: the cross information
        between them comes from the rays (FitB.joint_system), back-projected into one volume pair per global parameter;
        the joint system is solved by preconditioned CG (Jacobi on the volumes, the exact inverse of the free global
        block), then a projected backtracking line search on the full loss. Returns (decrement per parameter, loss
        decrease). cross='ray' keeps the cross information per ray (memory ~ rays x 2R x n_global) and applies it on
        the projections the volume block already makes; cross='volume' back-projects it into one volume pair per global
        parameter (memory ~ n_global x voxels x R (1 + C)), the first implementation, kept for comparison."""
        if self.anisotropic:
            raise NotImplementedError('joint_step: its cross terms use (W, U) only, not the trace of elastic anisotropy')
        if getattr(self, 'D', None) is not None:
            raise NotImplementedError('joint_step: not with a d0 field')
        fit, R, C = self.fit, self.R, self.C
        M = fit.M
        self.sync()
        G, Fw, Cx, gg, Fg = fit.joint_system(idx)
        G, Fw = G.float(), Fw.float()
        V, E = self.V, self.E
        mask = self._eq_mask() if self.elastic is not None else None
        eq = (lambda X: self.eq_w * torch.func.vjp(lambda Y: self._eq_residual(Y, mask), X)[1](self._eq_residual(X, mask))[0]) \
            if self.elastic is not None else (lambda X: torch.zeros_like(X))
        bGW, bGU = self._back(G[:, :R], G[:, R:])
        self._wts = wts = self._dens_wts(V)
        gV = bGW + (E * bGU).sum(-1) + self.dens_lap(V, wts)
        swts = self._strain_wts(E); cwts = self._strain_wts(E, curvature=True)          # gradient; curvature
        gE = V[..., None] * bGU + 2 * self.lam_E * E * self._scale_E() + self.strain_lap(E, swts) + eq(E)
        fV = self._free_density(V, gV) & (not getattr(self, 'hold_volume', False)); fE = self.support_mask().expand_as(E) & (not self.hold_strain)
        # the global parameters that move: informative and not held at a bound
        gi = fit.g[idx]; lb, ub = M.lb[idx], M.ub[idx]
        d = torch.diagonal(Fg)
        fg = (d > 1e-12 * d.max()) & ~((gi <= lb) & (gg > 0)) & ~((gi >= ub) & (gg < 0))
        gg = gg * fg
        fgf = fg.float()
        if cross == 'volume':                       # the cross columns, one volume pair per global parameter
            cV, cE = [], []
            for j in range(len(idx)):
                bW, bU = self._back(Cx[:, :R, j].contiguous(), Cx[:, R:, j].contiguous())
                cV.append((bW + (E * bU).sum(-1)) * fV); cE.append(V[..., None] * bU * fE)
            cV, cE = torch.stack(cV), torch.stack(cE)
            cV, cE = cV * fgf[:, None, None, None, None], cE * fgf[:, None, None, None, None, None]
        Fg = Fg * (fg[:, None] & fg[None, :]) + torch.diag((~fg).double())
        # Jacobi preconditioner for the volumes (as volume_step)
        dWW = torch.diagonal(Fw[:, :R, :R], dim1=1, dim2=2); dUU = torch.diagonal(Fw[:, R:, R:], dim1=1, dim2=2)
        dWU = torch.diagonal(Fw[:, :R, R:], dim1=1, dim2=2); P_ = dWW.shape[0]
        bWW = self.proj.back(torch.cat([dWW, torch.zeros(P_, R * C, device=dWW.device)], 1))[..., :R]
        bUU = self.proj.back(torch.cat([torch.zeros_like(dWW), (dUU[:, :, None] * self.w_ray[:, None, :] ** 2).reshape(P_, R * C)], 1))[..., R:].reshape(*V.shape[:3], R, C)
        bWU = self.proj.back(torch.cat([torch.zeros_like(dWW), (dWU[:, :, None] * self.w_ray[:, None, :]).reshape(P_, R * C)], 1))[..., R:].reshape(*V.shape[:3], R, C)
        eq_diag = 12.0 * self.eq_w if self.elastic is not None else 0.0
        dV_ = bWW + (E * E * bUU).sum(-1) + 2 * (E * bWU).sum(-1) + self.dens_diag(wts)
        dE_ = V[..., None] ** 2 * bUU + 2 * self.lam_E * self._scale_E() + self.strain_diag(cwts) + eq_diag

        def H(xV, xE, xg):
            agree_(xV, xE, xg)                      # a sum over the processes' rays needs one vector (as volume_step)
            xgf = xg.float() * fgf
            zW, zU = self._fwd(xV * fV, E * (xV * fV)[..., None] + V[..., None] * (xE * fE))
            z = torch.cat([zW, zU], 1)
            y = torch.einsum('pab,pb->pa', Fw, z)
            if cross == 'ray':                      # the cross block applied on the same rays: no extra projections
                y = y + torch.einsum('pan,n->pa', Cx, xgf)
            bW, bU = self._back(y[:, :R], y[:, R:])
            hV = (bW + (E * bU).sum(-1) + self.dens_lap(xV, wts)) * fV
            hE = (V[..., None] * bU + 2 * self.lam_E * xE * self._scale_E() + self.strain_lap(xE, cwts) + eq(xE)) * fE
            if cross == 'ray':
                hg = (Fg @ xg) + (all_sum(torch.einsum('pan,pa->n', Cx, z)) * fgf).double()
            else:
                hV = hV + torch.einsum('j,j...->...', xgf, cV)
                hE = hE + torch.einsum('j,j...->...', xgf, cE)
                hg = (Fg @ xg) + (torch.einsum('j...,...->j', cV, xV) + torch.einsum('j...,...->j', cE, xE)).double()
            return hV, hE, hg

        def total(Vn, En, gn):
            g_keep = fit.g; fit.g = gn
            try:
                return agree_float(self.loss(Vn, En, mask=mask) + float(fit.spline_penalty(gn)), V.device)
            finally:
                fit.g = g_keep

        l0 = total(V, E, fit.g)
        for _ in range(DAMP_TRIES):
            lam_ = self.damp
            Ag = Fg + lam_ * torch.diag(torch.diagonal(Fg))
            Ag_inv = torch.linalg.inv(Ag)
            pV, pE = dV_ * (1 + lam_) + 1e-12, dE_ * (1 + lam_)
            if self.precond in ('block', 'fft', 'fft_ray'):
                pvol = self._block_preconditioner(Fw, lam_, dV_, dE_, fV, fE, mask) if self.precond == 'block' \
                    else self._fft_preconditioner(Fw, lam_, pV, dE_, fV, fE)
                prec = lambda rV, rE, rg: (*pvol(rV, rE), Ag_inv @ rg)
            else:
                prec = lambda rV, rE, rg: (rV / pV, rE / pE, Ag_inv @ rg)
            bV, bE, bg = -gV * fV, -gE * fE, -gg
            xV, xE, xg = torch.zeros_like(V), torch.zeros_like(E), torch.zeros_like(gg)
            rV, rE, rg = bV.clone(), bE.clone(), bg.clone()
            zV, zE, zg = prec(rV, rE, rg)
            dV, dE, dg = zV.clone(), zE.clone(), zg.clone()
            rz = agree_float(float((rV * zV).sum() + (rE * zE).sum() + (rg * zg).sum()), V.device); rz0 = rz
            for _ in range(JOINT_CG_ITERS):
                hV, hE, hg = H(dV, dE, dg)
                hV = hV + lam_ * dV_ * dV; hE = hE + lam_ * dE_ * dE; hg = hg + lam_ * torch.diagonal(Fg) * dg
                den = agree_float(float((dV * hV).sum() + (dE * hE).sum() + (dg * hg).sum()), V.device)
                if den <= 0:
                    break
                a = rz / den
                xV += a * dV; xE += a * dE; xg += a * dg; rV -= a * hV; rE -= a * hE; rg -= a * hg
                zV, zE, zg = prec(rV, rE, rg)
                rz_new = agree_float(float((rV * zV).sum() + (rE * zE).sum() + (rg * zg).sum()), V.device)
                b = rz_new / max(rz, 1e-30)
                dV, dE, dg = zV + b * dV, zE + b * dE, zg + b * dg; rz = rz_new
            self.last_cg = math.sqrt(max(rz, 0.0) / max(rz0, 1e-300))                 # the CG's final relative residual
            agree_(xV, xE, xg)
            dec = agree_float(float(-(gV * fV * xV).sum() - (gE * fE * xE).sum() - (gg * xg).sum()), V.device)
            for alpha in (1.0, 0.5, 0.25):
                Vn = (V + alpha * xV).clamp(0, self.v_max); En = E + alpha * xE
                gn = fit.g.clone(); gn[idx] = gn[idx] + alpha * xg
                gn = torch.maximum(torch.minimum(gn, M.ub), M.lb)
                l1 = total(Vn, En, gn)
                if l1 < l0:
                    self.V, self.E, fit.g = Vn, En, gn; self.sync()
                    self.damp = max(self.damp / DAMP_ACCEPT, DAMP_MIN)
                    return math.sqrt(max(dec, 0.0) / (V.numel() + E.numel() + len(idx))), l0 - l1
            self.damp *= DAMP_REJECT
        return float('nan'), 0.0


IC_START_A0 = 1e-5              # warmup: the Ikeda-Carpenter kernel's starting slowing-down time constant (Angstrom)
IC_START_A1 = None              # warmup: its starting slowing-down time per Angstrom of wavelength; None takes the warm-up's
                                # resolution[1]. A start of a0 = a1 = 0 sits on their bounds (2026-12-01: the kernel trap)
IC_START_LAM_R = 0.1            # warmup: its starting storage-share wavelength (Angstrom)
IC_START_TS = 0.02              # warmup: its starting storage decay length (Angstrom)
UNTYPED_LATTICES = ('fcc', 'bcc')  # warmup: the lattice types searched for a material with no given type (user 2026-11-22:
                                 # not diamond, whose edges are a subset of fcc's, so fcc data could be reported as diamond)
UNTYPED_PAIR_COST = 1.0          # warmup: the pairing cost of a material with no given type (above any typed one's lattice mismatch)
INIT_SPECTRA_RESOLUTION = (0.005, 0.0)   # warmup with init_spectra: the kernel's starting relative width (the Ti rods' 0.02 A at 4 A)


def set_scale_anchor(fit, V, targets=None):
    """Pins each material's spectrum at the fine grid's middle (index Kf // 2) with a stiff quadratic term (FitB's
    scale_anchor), which removes the scale that volume fractions and spectra otherwise trade. Its stiffness is
    ANCHOR_STIFFNESS times the largest diagonal entry of the spectrum parameters' Fisher information, from the global
    step's ray subset (fisher_rays). With a view-dependent texture, the texture coefficients are not among those
    parameters. targets (R,)
    gives the pinned values. None keeps each spectrum's current value. With targets, each material's spectrum is first
    moved onto its target and its volume fractions in V (n, n, n, R) are divided by the same factor
    (FitB.rescale_material), so the predicted data are unchanged. Returns the rescaled V. The fit's ray maps are not
    changed: the caller projects V again (TomoFit does when it is made)."""
    M = fit.M
    k = M.Kf // 2
    with torch.no_grad():
        now = M.spectra(fit.g)[:, k].clone()
        if targets is not None:
            V = V.clone()
            for r in range(M.R):
                t = float(targets[r])
                if not (t > 0 and float(now[r]) > 0):
                    raise ValueError(f'set_scale_anchor: material {r} needs a positive spectrum and target at the pin '
                                     f'(spectrum {float(now[r])}, target {t})')
                factor = t / float(now[r])
                fit.rescale_material(r, factor)
                V[..., r] = V[..., r] / factor
            now = M.spectra(fit.g)[:, k].clone()
    fit.scale_anchor = (k, now, 0.0)
    texture = {i for sl in M.slices for i in range(*sl["x"])} if M.shape_model in VIEW_TEXTURES else set()
    idx = [i for i in range(M.n_global) if float(M.ub[i]) > float(M.lb[i]) and not (M.res_sl[0] <= i < M.res_sl[1])
           and i not in texture]
    F0 = fit.subset_fisher(idx) if fit.fisher_rays else fit.global_system(idx)[1]
    fit.scale_anchor = (k, now, ANCHOR_STIFFNESS * float(torch.diagonal(F0).max()))
    return V


def warmup(T, lam, d, lattices, a0, proj, device='cuda', smooth_degree=LEGENDRE_DEGREE, n_contam=2, chunk=1024, a_range=0.01,
           d0_from_data=False, anchor_scale=False, inflation=1.0, density_smooth=False, weights=None, elastic=None,
           eq_sd=EQUILIBRIUM_SD, cg_iters=CG_ITERS, kappa_prior=None, support=False, ray_mask=None, precond='fft',
           density_prior='qggmrf', voxel_scale=1.0, kernel_values=None, traction=True,
           smooth_sd=STRAIN_SMOOTH2_SD, mask_method='median', mask_freeze=True, fraction=False, normalize=True, free_lattice=True,
           strain_prior='qggmrf', smooth_order=2, inc_sd=None,
           eq_stencil='corner', ray_dose=None,
           noise=None, detector_tiles=(1, 1), shape_model=None, per_bin_dispersion=False, texture_knots=1,
           init_spectra=None, texture_voxels=None, open_beam_obs=None, shared_open_beam=None, edge_spread=True,
           tables=None, height_sd=HEIGHT_PRIOR_SD, dec=None, t_storage=T_STORAGE_AUTO, t_dtype=None,
           t_prefetch=True, fit_options=None, ray_index=None, wave_rebin=None, texture_block=TEXTURE_BLOCK,
           absolute_attenuation=None):
    """The pipeline's start: returns a TomoFit. Each material (an entry of lattices and a0) is one of three kinds. With a
    starting spectrum (a row of init_spectra, e.g. a known material's table), it starts from that spectrum at its a0.
    With a lattice type and a0 only, warm_start searches its lattice parameter within a0 * (1 +- a_range). With
    lattice type None (and a0 None), nothing is assumed: warm_start searches its type among UNTYPED_LATTICES and its
    parameter over its full range, among all R materials, and found components that match a given material are left
    out. init_spectra may be None or hold None for the materials to search. The lattice parameters are then fixed: at a0 (a known stress-free reference), or with
    d0_from_data at warm_start's values (strain relative to the sample's mean lattice). With anchor_scale, each
    spectrum is pinned at one wavelength to its warm-up value, which removes the density-spectrum scale trade-off.
    absolute_attenuation (with anchor_scale; off by default): per material None or (wavelengths, attenuation), the
    material's tabulated attenuation per unit of ray length (number density x total cross-section x the length of one
    unit, a detector pixel at the data's binning). The pin's value is then that attenuation at the pin's wavelength
    instead of the warm-up's (set_scale_anchor), so a voxel full of the material has volume fraction 1 by physics, and
    the fitted full level is a check on the table, the pixel size and the data.
    normalize=True (the default) removes it instead by the volume fractions: each material's full level (full_level) is
    set to 1 at the start and after every volume step (normalize_fractions), without fraction's bound at 1; use it
    without anchor_scale. strain_prior: 'qggmrf' (the default), 'quadratic' or 'inc' (TomoFit), and inc_sd the incompatibility prior's standard deviation (TomoFit); smooth_order: its differences, second (2, the default) or first (1) (TomoFit). free_lattice=True (the default) lets the global step fit the lattice parameters
    (TomoFit.free_lattice), as the default zero_mean_step='full' needs.
    inflation is the variance inflation of the counts (count correlation; it scales the contamination thresholds);
    density_smooth adds the density smoothness prior. weights (views, C) select the strain model (None: a scalar
    dilation; beam_geometry tensor weights: the strain tensor) and elastic the equilibrium prior (see TomoFit).
    ray_mask (rays,) bool leaves the rays where it is False out of the reconstruction and the likelihood (FitB).
    ray_dose (rays,): each ray's dose relative to d (FitB.set_ray_dose), for series with different exposures; None for 1.
    kernel_values: the Ikeda-Carpenter resolution kernel's 8 parameters (model.Hybrid2) from a calibration (for
    example on a Ni cylinder), held fixed; None fits the kernel from the warm start's estimate. traction: traction-free faces in the
    equilibrium prior (TomoFit; on by default); smooth_sd: the strain smoothness prior's standard deviation (None: no smoothness prior);
    mask_method, mask_freeze: how the material's own voxels are found (TomoFit). eq_stencil: the equilibrium prior's
    stencil (TomoFit). fraction: densities as volume
    fractions (TomoFit): each material's warm-start density is divided by its full density (the median over its own
    voxels, by mask_method), and its spectrum's linear parameters (edge heights, smooth part, spline) and contamination
    attenuations are multiplied by it, so the predicted data are unchanged. noise='measure' measures the counts' noise on
    the rays that miss the sample (noise.measure_noise) and fits with the dose divided by the measured dispersion and
    the measured inflation in place of d and inflation; None uses d and inflation as given. detector_tiles: the
    detector's sensors as (rows, channels) tiles, each with its own open-beam level when air rays are found.
    shape_model='cubic4' gives each cubic material its lowest-order texture (9 coefficients, linear; model.harmonics4):
    each view's edges carry their own factor (it needs the strain-tensor weights, which hold the views' beam
    directions). The texture starts as a random powder. shape_model='cubic46' adds the degree-6 cubic harmonic (13 more
    coefficients; model.harmonics6), and texture_voxels then gives every voxel 22 coefficients. texture_block: the
    per-voxel texture's grid spacing in voxels (TomoFit.set_texture_voxels' block).
    per_bin_dispersion=True divides the dose
    by each bin's measured dispersion (noise.noise_statistics' dispersion_per_bin) instead of the overall one; it needs
    noise='measure'. open_beam_obs: the open beam's counts over the sample's at T = 1, when each transmission was divided
    by a measured open beam. The likelihood then includes the open beam's counting noise (model.deviance_terms), and the
    dispersion measured on the air rays (T = 1) is divided by 1 + 1 / open_beam_obs, so that it keeps only the
    detector's own share. None treats the open beam as exact. shared_open_beam: one measured open beam shared by every
    view, as a dict with 'open_beam' (detector pixels, K) its counts, 'pixel' (rays,) each ray's detector pixel and
    'exposure' (rays,) each ray's view exposure relative to the open beam; T must then be the sample counts over exposure
    x open beam. The likelihood profiles each pixel's true open beam out (FitB.set_shared_open_beam), which is exact;
    use it instead of open_beam_obs when the raw open beam is at hand. edge_spread=True (the default; user 2026-11-22:
    properly summed edges) sums each ray's edges over its strain spread along the beam (TomoFit.refresh_spread)
    instead of placing one edge at the ray's mean strain. tables (user 2026-11-22: the physical spectrum): per material
    None or a dict of tabulated cross-sections (e.g. NCrystal): 'ns' and 'jumps' (each reflection family's edge jump),
    'wl' and 'nonbragg' (the non-Bragg cross-section). Its smooth part then follows the table's non-Bragg shape plus an
    absorption term (model.Hybrid2.set_tabulated), and its edge heights stay near the table's times one scale, with
    relative standard deviation height_sd (FitB.height_prior). dec (user 2026-11-22: elastic anisotropy): per material
    None, (alpha, beta) per reflection, or a function of the reflections' h^2 + k^2 + l^2 returning them; each
    reflection's lattice strain alpha eps + beta tr(strain) from the diffraction elastic constants (Hybrid2.set_dec);
    it needs the strain-tensor weights. t_storage is FitB's option, and 'auto' is the default (model.resolve_t_storage).
    'device' keeps T as it is given, and 'host' keeps T in host memory during the fit. t_dtype is FitB's option too.
    The default, None, keeps T's dtype, and 'float16' stores T in float16 during the fit, which is not exact (see FitB).
    With either option, T may be given in host memory, pinned for fast copies (model.pinned_empty). The noise
    measurement then copies T to the model's device in parts, and the warm start's factorization copies T to that
    device as its memory plan allows. Both use T as given, before any float16 rounding. t_prefetch is FitB's option as
    well, and it is on by default. With 'host', it lets each pass's copies overlap its computation, and the numbers stay
    the same. fit_options is a dict of FitB attributes, such as dict(lean_syncs=False), or None. warmup sets them on
    each fit right after it makes the fit. Use it to turn a speed option off for the whole pipeline, as an A/B
    comparison does.
    ray_index (rays,) holds the global index of each of T's rays when the rays are split over processes
    (torch.distributed, one process per GPU). Each process then passes its own rays: whole views, with proj, weights,
    ray_mask and shared_open_beam's pixel and exposure for those views only. The warm start's factorization is then
    split over the processes as well (the streamed fit, hsnt.denoise._dehydrate_split), and the global step's ray
    subset (fisher_rays) is drawn from the global indices, so the fit does not depend on the split, up to rounding.
    It is required when the rays are split, and it may be given without a split (arange(rays)) to run the same
    streamed warm start in one process.
    wave_rebin describes data whose wavelength bins each join several adjacent measured bins (Hybrid2's rebin): lam
    and d are then the joined bins' wavelengths and doses, and the model is the dose-weighted mean over the measured
    bins of each joined bin. None: the bins are the measured ones."""
    from mbirtorch import hsnt
    from mbirtorch.hsnt.denoise import _dehydrate_split
    from .model import _compute_device
    dev_ = _compute_device(device)
    # With 'auto', T moves once to the place that the fit keeps it, so that the steps below read it there. With
    # t_dtype, the fit stores its own copy in another dtype, and FitB's 'auto' chooses that copy's place by its size.
    if t_storage == T_STORAGE_AUTO and t_dtype is None:
        place, T = resolve_t_storage(T, dev_)
    else:
        place = t_storage
    # The steps that read the whole T compute on t_dev. It is None (T's own device) by default, and the model's device
    # otherwise. After 'auto', the place 'device' means that T is on the model's device, or that the fit is on the CPU.
    t_default = place == 'device' and t_dtype is None
    t_dev = None if t_default else dev_
    t_kw = {} if t_default else dict(t_storage=t_storage, t_dtype=t_dtype, t_prefetch=t_prefetch)
    noise_info = None
    if noise == 'measure':
        from .noise import measure_noise
        rpv = getattr(proj, 'rays_per_view', proj.n * proj.n); side = int(round(math.sqrt(rpv)))
        noise_info = measure_noise(T, d, (T.shape[0] // rpv, side, side), None if ray_mask is None else ~ray_mask.bool(),
                                   detector_tiles, device=t_dev)
        phi = np.asarray(noise_info['dispersion_per_bin']) if per_bin_dispersion else noise_info['dispersion']
        if shared_open_beam is not None:              # the air rays' variance includes the open beam's: keep the detector's
            expo = np.asarray(shared_open_beam['exposure'], dtype=np.float64)       # the mean over all processes' rays
            open_beam_obs = 1.0 / (all_sum_float(float(expo.sum()), dev_) / all_sum_float(float(expo.size), dev_))
        if open_beam_obs is not None:
            phi = phi / (1 + 1 / open_beam_obs)
            noise_info['detector_dispersion'] = float(np.mean(phi)); noise_info['open_beam_obs'] = float(open_beam_obs)
        d = np.asarray(d, dtype=np.float64) / phi; inflation = noise_info['inflation']
    elif noise is not None:
        raise ValueError(f"noise must be None or 'measure', not {noise!r}")
    R = len(lattices)
    dev = str(T.device) if T.is_cuda else None   # a GPU tensor is factored on its own GPU, without a host copy
    if dev is None and t_dev is not None and t_dev.type == 'cuda':
        dev = str(t_dev)                          # With the options, T in host memory is factored on the model's GPU.
    # the counts per bin as the strain fit's likelihood counts them (the open beam over the noise dispersion), so the
    # warm start weights each bin as the fit does
    open_beam = np.broadcast_to(np.asarray(d, dtype=np.float64), (T.shape[-1],))
    if active() and ray_index is None:
        raise ValueError('warmup: the rays are split over processes, so ray_index must give their global indices')
    if ray_index is not None:
        ray_index = np.asarray(ray_index, dtype=np.int64)
        if ray_index.shape != (T.shape[0],):
            raise ValueError(f'warmup: ray_index must hold one index per ray ({T.shape[0]}), not {ray_index.shape}')
    if ray_mask is None:
        if ray_index is None:
            W0, H0 = hsnt.dehydrate(T, 'transmission', num_materials=R, device=dev, verbose=0, open_beam=open_beam)
        else:
            W0, H0 = _dehydrate_split(T, R, ray_index, device=dev, open_beam=open_beam)
        W0 = W0.reshape(-1, R)
    else:                                       # the spectra from the kept rays only; left-out rays start at zero
        keep = ray_mask.cpu().numpy().astype(bool)
        if ray_index is None:
            Wk, H0 = hsnt.dehydrate(T[ray_mask.to(T.device)], 'transmission', num_materials=R, device=dev, verbose=0,
                                    open_beam=open_beam)
        else:
            Wk, H0 = _dehydrate_split(T[ray_mask.to(T.device)], R, ray_index[keep], device=dev, open_beam=open_beam)
        W0 = np.zeros((T.shape[0], R), dtype=Wk.dtype); W0[keep] = Wk.reshape(-1, R)
    # each material: a given starting spectrum (init_spectra row), a given lattice type and parameter (searched within
    # a0 * (1 +- a_range)), or nothing (lattice type None: its type and parameter searched over every cubic type)
    given = [None] * R if init_spectra is None else [None if sp is None else np.asarray(sp, dtype=np.float64) for sp in init_spectra]
    lats = [None if lt is None else (lt, (a * (1 - a_range), a * (1 + a_range))) for lt, a in zip(lattices, a0)]
    # with the rays split over processes, the first process's spectra start every process (the same model everywhere);
    # each process keeps its own H0 to express its maps in that model's spectra
    H0_local = H0
    H0, = broadcast_objects([H0])
    found = list(lats)
    thetas = [None if a is None else torch.tensor([float(a)], dtype=torch.float64) for a in a0]
    resolution = INIT_SPECTRA_RESOLUTION
    search = [r for r in range(R) if given[r] is None]
    if search:
        typed = [lats[r] for r in search]
        out = [None]
        if rank() == 0:
            if all(t is not None for t in typed):     # only lattice parameters to find, each within its given range
                th_, fd_, _, _, res_ = warm_start(H0.astype(np.float64), lam, n_bragg=len(search), lattices=typed, device=device)
            else:                                     # some types unknown: search every cubic type for all R materials
                th_, fd_, _, _, res_ = warm_start(H0.astype(np.float64), lam, n_bragg=R, lattice_types=UNTYPED_LATTICES,
                                                  device=device)
            out = [([t.cpu() for t in th_], fd_, res_)]
        th_s, fd_s, resolution = broadcast_objects(out)[0]
        # a component that is a given material (its type, its parameter within a_range) is that material, not a new one
        given_lats = [(lattices[r], float(a0[r])) for r in range(R) if given[r] is not None]
        keep = [j for j, ((lf, _), th) in enumerate(zip(fd_s, th_s))
                if not any(lf == lt and abs(float(th[0]) / a - 1) <= a_range for lt, a in given_lats)]
        fd_s = [fd_s[j] for j in keep]; th_s = [th_s[j] for j in keep]
        if len(fd_s) < len(search):
            raise ValueError(f'the search found {len(fd_s)} crystalline materials of the {len(search)} sought: {fd_s}')
        # warm_start orders its components by its own criterion: pair each typed material with the found component of
        # its type and nearest lattice parameter, and the untyped ones with the rest
        from scipy.optimize import linear_sum_assignment
        cost = np.array([[UNTYPED_PAIR_COST if t is None else (abs(float(th[0]) / float(a0[r]) - 1) if lf == t[0] else np.inf)
                          for (lf, _), th in zip(fd_s, th_s)] for r, t in zip(search, typed)])
        rows_i, order = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
        assert all(np.isfinite(cost[i, j]) for i, j in zip(rows_i, order)), (fd_s, typed)
        for i, j in zip(rows_i, order):
            r = search[i]; thetas[r] = th_s[j]; a_f = float(th_s[j][0])
            found[r] = fd_s[j]                         # the search's range: theta's edge slots are counted over it
            if lats[r] is None:                        # the fit's bounds: a_range about the found parameter
                lats[r] = (fd_s[j][0], (a_f * (1 - a_range), a_f * (1 + a_range)))
    lattices = [f[0] for f in found]
    a0 = [float(th[0]) if a is None else a for a, th in zip(a0, thetas)]
    targets = []
    for r_, ((lt, ar), th) in enumerate(zip(found, thetas)):
        tgt = (given[r_] if given[r_] is not None else
               BraggSpectrum(lam, lattice=lt, a_range=ar, resolution=resolution)(th.cpu()).detach().numpy())
        targets.append(tgt / max(np.abs(tgt).mean(), 1e-12) * float(np.abs(H0).mean()))
    targets = np.stack(targets)
    if d0_from_data:
        a0 = [float(th[0]) for th in thetas]
    M = Hybrid2(lam, d, lats, smooth_degree=smooth_degree, n_contam=n_contam, device=device,
                shape_model=shape_model, rebin=wave_rebin,
                texture_basis=TEXTURE_COEFFS.get(shape_model, CUBIC4_COEFFS) if texture_voxels is not None
                else texture_knots ** 3)
    g = torch.zeros(M.n_global, device=device, dtype=torch.float64)
    g[M.res_sl[0]:M.res_sl[1]] = torch.tensor([0.0, resolution[0], IC_START_A0, resolution[1] if IC_START_A1 is None else IC_START_A1,
                                               IC_START_LAM_R, IC_START_TS, 0.0, 0.0],
                                              dtype=torch.float64)
    if kernel_values is not None:                       # a calibrated kernel, held fixed
        kv = torch.as_tensor(np.asarray(kernel_values, dtype=np.float64), device=device)
        g[M.res_sl[0]:M.res_sl[1]] = kv; M.lb[M.res_sl[0]:M.res_sl[1]] = kv; M.ub[M.res_sl[0]:M.res_sl[1]] = kv
    for r, dc in enumerate(dec or []):
        if callable(dc):                                # a function of the material's reflections (h^2 + k^2 + l^2)
            dc = dc(M.mats[r]['ns'].cpu().numpy())
        if dc is not None:
            M.set_dec(r, *dc)
    h_tab = {}
    for r, tb in enumerate(tables or []):
        if tb is None:
            continue
        M.set_tabulated(r, nonbragg=np.interp(M.lamf.cpu().numpy(), tb['wl'], tb['nonbragg']))
        jump = dict(zip([int(round(v)) for v in tb['ns']], [float(v) for v in tb['jumps']]))
        ns_ = M.mats[r]['ns'].cpu().numpy(); e_ = 2 * a0[r] / np.sqrt(ns_)
        h_tab[r] = np.array([jump.get(int(round(v)), 0.0) for v in ns_]) * (M.lam_ref / e_) ** 2
    mu_bar = float(np.mean(targets))
    for j in range(M.J):
        for r in range(M.R):
            g[M.kap_sl[0] + j * M.R + r] = mu_bar * (0.1 + 0.4 * j)
    for r in range(R):
        ls_init_material(M, g, r, targets[r], a0[r])
        M.lb[M.slices[r]['a']] = M.ub[M.slices[r]['a']] = a0[r]                    # d0 reference
        if shape_model in VIEW_TEXTURES:                                         # a random powder: no texture term
            g[M.slices[r]['x'][0]:M.slices[r]['x'][1]] = 0.0
    Mx = np.linalg.lstsq(targets.T, H0_local.T.astype(np.float64), rcond=None)[0].T
    Wr = torch.as_tensor(np.clip(W0 @ Mx, 0, None), device=device, dtype=torch.float32)
    # the pipeline's per-ray fits of the maps to the initial spectra (no strain yet)
    fit0 = FitB(M, T, g, Wr, torch.zeros(M.J, M.K, device=device), chunk=chunk, **t_kw)
    _apply_fit_options(fit0, fit_options)
    fit0.open_beam_obs = open_beam_obs
    for _ in range(INIT_PIXEL_STEPS):
        fit0.pixel_step()
    T_fit = fit0.T                     # The fit below reuses the T that fit0 stores, so it makes no second copy.
    half_info = fit0.t_half_info       # fit0 measured the float16 rounding when it converted T.
    Wr = fit0.W; del fit0
    # least-squares reconstruction of the ray maps (CGLS), clipped to >= 0
    n = proj.n; pr = proj.with_q(R)
    x = torch.zeros(n, n, n, R, device=device)
    rm = torch.ones(Wr.shape[0], 1, device=device) if ray_mask is None else ray_mask.to(device, Wr.dtype)[:, None]
    r_ = (Wr - pr.fwd(x)) * rm; s = pr.back(r_); p = s.clone(); gam = float((s * s).sum())
    for _ in range(INIT_CG_ITERS):
        q = pr.fwd(p) * rm; al = gam / max(all_sum_float(float((q * q).sum()), q.device), 1e-30)
        x += al * p; r_ -= al * q; s = pr.back(r_); gnew = float((s * s).sum())
        p = s + (gnew / gam) * p; gam = gnew
    V = x.clamp_min(0)
    fit = FitB(M, T_fit, g, Wr, torch.zeros(M.J, M.K, device=device), eps=torch.zeros_like(Wr), chunk=chunk, inflation=inflation,
               ray_mask=ray_mask, **t_kw)
    if ray_dose is not None:
        fit.set_ray_dose(ray_dose)
    _apply_fit_options(fit, fit_options)
    fit.ray_index = ray_index                         # the global ray indices, for the global step's ray subset
    if fit.t_half_info is None:
        fit.t_half_info = half_info
    if h_tab:
        fit.height_prior = dict(targets=h_tab, sd=height_sd)
    if shared_open_beam is not None:                  # exact: each pixel's open beam profiled out (open_beam_obs not used)
        ob = np.asarray(shared_open_beam['open_beam'], dtype=np.float64)
        ob = ob / (phi if noise == 'measure' else 1.0)                      # counts divided by their dispersion, as the dose
        fit.set_shared_open_beam(ob, shared_open_beam['pixel'], shared_open_beam['exposure'])
    else:
        fit.open_beam_obs = open_beam_obs
    if shape_model in VIEW_TEXTURES:                                               # each view's beam, each ray's view
        from .geometry import directions_from_weights
        assert weights is not None, 'a view-dependent texture needs the strain-tensor weights (they hold the beam directions)'
        rpv = getattr(proj, 'rays_per_view', proj.n * proj.n)
        M.view_dirs = directions_from_weights(weights)
        fit.ray_view = torch.arange(T.shape[0] // rpv, device=fit.device).repeat_interleave(rpv)
    if kappa_prior is not None:
        # the standard deviation as a multiple of the warm-up spectra's mean attenuation (kappa's own units)
        fit.kappa_prior = kappa_prior * float(np.abs(targets).mean())
    if absolute_attenuation is not None and (not anchor_scale or normalize or fraction):
        raise ValueError('absolute_attenuation needs anchor_scale=True and normalize=False, fraction=False (those set '
                         'the volume fractions\' level from the volumes instead)')
    if anchor_scale:
        # pin each spectrum at the fine grid's middle: to its warm-up value, or to its absolute attenuation
        k = M.Kf // 2
        targets = None
        if absolute_attenuation is not None:
            with torch.no_grad():
                targets = M.spectra(g)[:, k].clone()
            lam_k = float(M.lamf[k])
            for r, tab in enumerate(absolute_attenuation):
                if tab is not None:
                    targets[r] = float(np.interp(lam_k, np.asarray(tab[0], np.float64), np.asarray(tab[1], np.float64)))
        V = set_scale_anchor(fit, V, targets)
    if fraction or normalize:
        with torch.no_grad():
            for r in range(R):
                full = TomoFit.full_level(V[..., r]) or 1.0
                V[..., r] = V[..., r] / full
                fit.rescale_material(r, full)
            V = V.clamp(0, VOLUME_FRACTION_MAX if fraction else float('inf'))
    C = 1 if weights is None else np.asarray(weights).shape[1]
    E0 = torch.zeros(*V.shape, C, device=device, dtype=V.dtype)
    tf = TomoFit(fit, proj, V, E0, weights=weights, density_smooth=density_smooth, elastic=elastic, eq_sd=eq_sd,
                 cg_iters=cg_iters, support=support, precond=precond, density_prior=density_prior,
                 voxel_scale=voxel_scale, traction=traction, smooth_sd=smooth_sd, mask_method=mask_method,
                 mask_freeze=mask_freeze, fraction=fraction, eq_stencil=eq_stencil, normalize=normalize,
                 strain_prior=strain_prior, smooth_order=smooth_order, inc_sd=inc_sd)
    if texture_knots > 1:
        tf.set_texture_basis(texture_knots)
    if texture_voxels is not None:                       # (smooth_sd, ridge_sd) of the per-voxel texture's prior
        tf.set_texture_voxels(*texture_voxels, block=texture_block)
    if free_lattice:
        tf.free_lattice()
    tf.edge_spread = edge_spread
    return tf, dict(found=[(lt, float(th[0])) for (lt, _), th in zip(found, thetas)],
                                                           resolution=[float(v) for v in resolution], traction=traction, smooth_sd=smooth_sd,
                                                           noise=noise_info)


def _apply_fit_options(fit, options):
    """Sets each FitB attribute that options (a dict, or None) names on fit. It raises ValueError for a name that fit
    does not have, so that a misspelled option is not ignored."""
    for name, value in (options or {}).items():
        if not hasattr(fit, name):
            raise ValueError(f"fit_options names {name!r}, which FitB does not have")
        setattr(fit, name, value)


def newton_step(F, g, rcond=1e-8):
    """F^-1 g on the directions the data determine: a Jacobi-scaled eigendecomposition, keeping the eigenvalues above
    rcond times the largest. The global parameters' Fisher diagonal spans many orders of magnitude (kernel widths
    against edge heights), and some parameters carry no information at all (the absorption of a contamination
    component that is off, an edge outside the measured range), so a plain solve is dominated by those directions."""
    d = torch.diagonal(F)
    s = torch.where(d > rcond * d.max(), 1.0 / torch.sqrt(d.clamp_min(torch.finfo(F.dtype).tiny)), torch.zeros_like(d))
    lam, Q = torch.linalg.eigh(s[:, None] * F * s[None, :])
    keep = lam > rcond * lam.max()
    return s * (Q[:, keep] @ ((Q[:, keep].T @ (s * g)) / lam[keep]))


class AndersonMixing:
    """Anderson acceleration of a fit's outer iteration (the volume step and the other steps together). After each
    iteration, it combines the last ANDERSON_DEPTH iterations so that their changes cancel as far as possible, with each
    unknown's change measured in standard errors (times the square root of its Fisher information diagonal). The
    combination is kept only if it lowers the objective, and otherwise the history restarts. Use it when the iterates
    oscillate or drift slowly in one direction. It mixes the volume fractions, the strains and the global parameters of
    the global step; the contamination and the mounts keep the iteration's values.
    Use: acc = AndersonMixing(tf); in each iteration, acc.begin() before the steps and acc.end(objective) after them,
    where objective() returns the fit's objective at its current state. end returns a summary for the log."""

    def __init__(self, tf, depth=ANDERSON_DEPTH):
        self.tf, self.depth = tf, depth
        tf.keep_diagonal = True                          # the volume step keeps its diagonal for _scale
        self.dF, self.dG, self.prev, self.x0, self.w, self.idx = [], [], None, None, None, []

    def _idx(self):
        return self.idx

    def _state(self):
        tf, idx = self.tf, self._idx()
        return torch.cat([tf.V.reshape(-1).double(), tf.E.reshape(-1).double(), tf.fit.g[idx].double()])

    def _scale(self):
        tf, idx = self.tf, self._idx()
        dV_, dE_ = tf.last_diagonal
        lag = getattr(tf.fit, "_fisher", None)
        dg = torch.diagonal(lag[1]).double() if (idx and lag is not None and list(lag[0]) == idx) else torch.ones(len(idx), device=tf.V.device, dtype=torch.float64)
        return torch.cat([dV_.reshape(-1).double(), dE_.reshape(-1).double(), dg]).clamp_min(0).sqrt()

    def _set(self, x):
        tf, idx = self.tf, self._idx()
        nV, nE = tf.V.numel(), tf.E.numel()
        with torch.no_grad():
            tf.V = x[:nV].reshape(tf.V.shape).to(tf.V.dtype).clamp(0, tf.v_max)
            tf.E = x[nV:nV + nE].reshape(tf.E.shape).to(tf.E.dtype)
            if idx:
                M, g = tf.fit.M, tf.fit.g.clone()
                it = torch.as_tensor(idx, device=g.device)
                g[it] = torch.maximum(torch.minimum(x[nV + nE:].to(g.dtype), M.ub[it]), M.lb[it])
                tf.fit.g = g
        tf.sync()

    def begin(self):
        lag = getattr(self.tf.fit, "_fisher", None)
        idx = [] if lag is None else list(lag[0])                          # the global step's parameters (once it ran)
        if idx != self.idx:
            self.idx, self.dF, self.dG, self.prev, self.w = idx, [], [], None, None
        self.x0 = self._state()

    def end(self, objective):
        G = self._state()
        if self.prev is not None and self.prev[1].shape != G.shape:
            self.dF, self.dG, self.prev = [], [], None                     # the unknowns changed: restart
        if self.w is None or not self.dF:
            self.w = self._scale()
        f = self.w * (G - self.x0)
        if self.prev is not None:
            self.dF.append(f - self.prev[0]); self.dG.append(G - self.prev[1])
            self.dF, self.dG = self.dF[-self.depth:], self.dG[-self.depth:]
        self.prev = (f, G)
        if not self.dF:
            return dict(used=0)
        A = torch.stack(self.dF, 1)
        Mtx = A.T @ A
        ridge = ANDERSON_RIDGE * float(torch.trace(Mtx)) / len(self.dF)
        gamma = torch.linalg.solve(Mtx + ridge * torch.eye(len(self.dF), device=A.device, dtype=A.dtype), A.T @ f)
        x = G - torch.stack(self.dG, 1) @ gamma
        l_G = objective()
        self._set(x)
        l_x = objective()
        if l_x < l_G:
            return dict(used=len(self.dF), gamma=gamma.tolist(), gain=l_G - l_x)
        self._set(G)
        self.dF, self.dG, self.prev, self.w = [], [], None, None
        return dict(used=0, rejected=True, loss=l_x - l_G)


def block_mean(x, factor):
    """Return x (n0, n1, n2, ...) with each block of factor^3 voxels replaced by its mean, on the same grid. The
    sides must be multiples of factor. TomoFit.volume_step uses it to keep the volume fractions on a coarser grid
    (volume_block)."""
    n0, n1, n2 = x.shape[:3]
    if n0 % factor or n1 % factor or n2 % factor:
        raise ValueError(f'block_mean: the grid {tuple(x.shape[:3])} is not a multiple of {factor}')
    c = x.reshape(n0 // factor, factor, n1 // factor, factor, n2 // factor, factor, *x.shape[3:]).mean((1, 3, 5))
    return prolong(c, factor, mode='constant')


PROLONG_MODES = ('constant', 'trilinear')    # prolong: block copies, or trilinear interpolation between voxel centres
PROLONG_WEIGHT_MIN = 1e-8                    # prolong: a fine voxel whose interpolated weight is at or below this holds
                                             # no material, and it takes the unweighted interpolation


def prolong(x, factor, mode='trilinear', weight=None):
    """Return x on a grid that is factor times finer along its first three axes. Use it to continue a fit from a
    coarser grid (coarse-to-fine). x has shape (n0, n1, n2, ...), and the result has shape (factor n0, factor n1,
    factor n2, ...). Each coarse voxel covers factor^3 fine voxels, and the two grids share their outer faces. Mode
    'constant' copies each coarse voxel into its fine voxels. Mode 'trilinear' interpolates between the coarse voxel
    centres, and it holds the outermost values out to the faces. weight, when given, has as many axes as x and the
    same first three, and it broadcasts against x. The result is then interp(weight x) / interp(weight) where
    interp(weight) exceeds PROLONG_WEIGHT_MIN, and interp(x) elsewhere. Use the volume fraction as the weight for a
    strain, a texture or a d0 field, so that the empty voxels next to a face do not dilute it. The function works on
    one channel (one index of the trailing axes) at a time, so its working memory beyond the result is a few fine
    volumes of one channel."""
    if mode not in PROLONG_MODES:
        raise ValueError(f'prolong: mode must be one of {PROLONG_MODES}, not {mode!r}')
    f = int(factor)
    if f != factor or f < 1:
        raise ValueError(f'prolong: factor must be a positive integer, not {factor!r}')
    if weight is not None and (weight.dim() != x.dim() or weight.shape[:3] != x.shape[:3]
                               or any(w not in (1, s) for w, s in zip(weight.shape, x.shape))):
        raise ValueError(f'prolong: weight {tuple(weight.shape)} must have the axes of x {tuple(x.shape)}')
    if f == 1:
        return x.clone()
    n0, n1, n2 = x.shape[:3]
    out = x.new_empty((f * n0, f * n1, f * n2, *x.shape[3:]))
    if out.numel() == 0:
        return out

    def up(y):                                   # It maps one channel (n0, n1, n2) to the fine grid (f n0, f n1, f n2).
        if mode == 'constant':
            return y.repeat_interleave(f, 0).repeat_interleave(f, 1).repeat_interleave(f, 2)
        return torch.nn.functional.interpolate(y.contiguous()[None, None], scale_factor=f, mode='trilinear',
                                               align_corners=False)[0, 0]

    xs = x.reshape(n0, n1, n2, -1)
    ws = None if weight is None else torch.broadcast_to(weight, x.shape).reshape(n0, n1, n2, -1)
    outs = out.view(f * n0, f * n1, f * n2, -1)
    for c in range(xs.shape[3]):
        if ws is None:
            outs[..., c] = up(xs[..., c])
            continue
        den = up(ws[..., c])
        val = up(ws[..., c] * xs[..., c]) / den.clamp_min(PROLONG_WEIGHT_MIN)
        empty = den <= PROLONG_WEIGHT_MIN
        if bool(empty.any()):
            val[empty] = up(xs[..., c])[empty].to(val.dtype)
        outs[..., c] = val
    return out


PATH_FACTOR = 2.0               # PriorPath: each step multiplies the SD by this factor (> 1: a weaker prior)
PATH_STAGE_ITERS = 10           # PriorPath: the iterations of a stage (with rule 'paired', of each branch)
PATH_STAGE_GROWTH = 1.0         # PriorPath: each stage's iterations over the stage's before it (rounded up)
PATH_PATIENCE = 2               # PriorPath, rule 'sequential': it stops after this many stages without a new lowest deviance
PATH_STAGE_MAX_FACTOR = 3       # PriorPath with stage_tol: a stage ends by this many times its iterations at the latest
PATH_SD_RTOL = 1e-9             # PriorPath: an SD within this relative rounding of limit counts as limit
PATH_RULES = ('paired', 'sequential')   # PriorPath: the rules that compare the SDs (the first is the default)


class PriorPath:
    """Chooses a prior's strength during one fit from rays left out of its likelihood (held-out
    views): a continuation path from one strength to the next. Use it in place of a sweep of separate fits. The path
    walks over a standard deviation (SD): factor > 1 weakens the prior step by step, and factor < 1 strengthens it.
    The SD can be the strain smoothness SD (TomoFit.set_smooth_sd) or the relative SD of the volume-fraction prior
    (TomoFit.set_density_rel); the caller applies each SD that the path returns.

    The fit starts at the SD start_sd. Its first stage has first_iters iterations (default stage_iters),
    which lets the rest of the fit settle from its start. After each stage the caller scores the fit on the held-out
    rays (TomoFit.heldout_deviance). Two rules compare the SDs.
    rule 'paired' (the default): from the state after the first stage, the fit runs stage_iters iterations at the
    current SD, and then, from the same state again, stage_iters iterations at the SD times factor (the next SD). The
    next SD is accepted when its held-out deviance is the lower one, and its state is the start of the next pair. The
    path stops at the first next SD that is not accepted, and the chosen state is the current SD's branch. Both SDs
    are scored after the same number of iterations from the same state, so a held-out deviance that changes with the
    iterations for other reasons (other unknowns that keep fitting the training rays) does not decide. Each pair costs
    two stages.
    rule 'sequential': each stage continues from the stage before it with the SD times factor, and the path stops after
    patience stages in a row without a new lowest held-out deviance. The chosen state is that of the lowest stage.
    With both rules, each stage after the first has growth times the iterations of the one before it (a pair's two
    branches have the same length), and the path stops when the next SD would pass limit (above it for factor > 1,
    below it for factor < 1). With stage_tol (micro-strain), a stage goes on after its iterations until the strain's
    RMS change in one iteration is below stage_tol, for at most PATH_STAGE_MAX_FACTOR times its iterations.

    Use: path = PriorPath(start_sd); tf.set_smooth_sd(path.sd); after each iteration it (counted from 1), when
    path.stage_over(it, step_ue), call sd = path.end_stage(it, tf.heldout_deviance(held_out), state), where state is
    the list of the fit's state tensors. When path.restored is then True, end_stage has copied an earlier state into
    them, and the caller syncs the fit (TomoFit.sync). When sd is None, the path has ended: call path.restore(state),
    sync the fit and call tf.set_smooth_sd(path.chosen_sd). Otherwise call tf.set_smooth_sd(sd). path.stages holds each
    stage's SD, branch, held-out deviance and iterations."""

    def __init__(self, start_sd, factor=PATH_FACTOR, stage_iters=PATH_STAGE_ITERS, growth=PATH_STAGE_GROWTH,
                 patience=PATH_PATIENCE, limit=None, stage_tol=None, first_iters=None, rule=PATH_RULES[0],
                 keep_device='cpu'):
        assert start_sd > 0 and factor > 0 and factor != 1 and stage_iters >= 1 and growth >= 1 and patience >= 1, \
            (start_sd, factor, stage_iters, growth, patience)
        assert rule in PATH_RULES, rule
        self.sd, self.factor, self.growth, self.patience = float(start_sd), float(factor), float(growth), int(patience)
        self.limit, self.stage_tol, self.keep_device, self.rule = limit, stage_tol, keep_device, rule
        self.first_iters, self.base_len = first_iters, int(stage_iters)
        self.stage_len, self.stage_start = int(stage_iters if first_iters is None else first_iters), 0
        self.stages, self.best, self.best_state, self.since_best, self.done = [], None, None, 0, False
        self.branch, self.restored = 'first', False
        self._base = self._same = None              # rule 'paired': the pair's starting state and its current-SD branch

    def stage_over(self, it, step_ue=None):
        """Whether iteration it ends the current stage. step_ue is that iteration's RMS strain change (micro-strain),
        which only stage_tol uses."""
        ran = it - self.stage_start
        if self.done or ran < self.stage_len:
            return False
        if self.stage_tol is None or ran >= PATH_STAGE_MAX_FACTOR * self.stage_len:
            return True
        return step_ue is not None and step_ue < self.stage_tol

    def _copy(self, state):
        return [t.detach().to(self.keep_device, copy=True) for t in state]

    @torch.no_grad()
    def _put(self, state, saved):
        for t, c in zip(state, saved):
            t.copy_(c.to(t.device))

    def _over_cap(self, sd):
        if self.limit is None:
            return False
        if self.factor > 1:
            return sd > self.limit * (1 + PATH_SD_RTOL)
        return sd < self.limit * (1 - PATH_SD_RTOL)

    def _next_len(self, rec):
        """The next stage's length: stage_iters after the first stage, then growth times the stage before."""
        if rec['stage'] == 0 and self.first_iters is not None:
            return self.base_len
        return int(math.ceil(self.stage_len * self.growth))

    def end_stage(self, it, deviance, state, **extra):
        """Record the stage that iteration it ends, with its held-out deviance and any extra values for its record.
        Returns the next stage's SD, or None when the path has ended. With rule 'paired' it may copy the pair's
        starting state into state (path.restored is then True)."""
        self.restored = False
        rec = dict(stage=len(self.stages), sd=self.sd, branch=self.branch, heldout_deviance=float(deviance),
                   it=int(it), iters=int(it - self.stage_start), **extra)
        self.stages.append(rec)
        if self.rule == 'sequential':
            return self._end_sequential(it, rec, state)
        return self._end_paired(it, rec, state)

    def _end_sequential(self, it, rec, state):
        if self.best is None or rec['heldout_deviance'] < self.stages[self.best]['heldout_deviance']:
            self.best, self.since_best = rec['stage'], 0
            self.best_state = self._copy(state)
        else:
            self.since_best += 1
        nxt = self.sd * self.factor
        if self.since_best >= self.patience or self._over_cap(nxt):
            self.done = True
            return None
        self.sd, self.stage_start, self.stage_len, self.branch = nxt, int(it), self._next_len(rec), 'next'
        return self.sd

    def _end_paired(self, it, rec, state):
        if self.branch == 'same':                    # the current SD's branch: back to the pair's start, then the next SD
            self._same = (rec['stage'], self._copy(state))
            self._put(state, self._base); self.restored = True
            self.sd, self.stage_start, self.branch = self.sd * self.factor, int(it), 'next'
            return self.sd
        if self.branch == 'next' and rec['heldout_deviance'] >= self.stages[self._same[0]]['heldout_deviance']:
            self.best, self.best_state = self._same[0], self._same[1]       # not accepted: the current SD's branch
            self.done = True
            return None
        # the first stage, or an accepted next SD: its state starts the next pair
        self._base = self._copy(state)
        self.best, self.best_state = rec['stage'], self._base
        if self._over_cap(self.sd * self.factor):
            self.done = True
            return None
        self.stage_start, self.stage_len, self.branch = int(it), self._next_len(rec), 'same'
        return self.sd

    @property
    def chosen_sd(self):
        """The SD of the chosen stage (None before the first stage ends)."""
        return None if self.best is None else self.stages[self.best]['sd']

    def restore(self, state):
        """End the path, and copy the chosen stage's state into state (the same tensors, in the same order as
        end_stage got them). Returns that stage's record. The caller then syncs the fit (TomoFit.sync)."""
        self.done = True
        self._put(state, self.best_state)
        return self.stages[self.best]

    def record(self):
        """The path for a log: its settings, its stages and the chosen stage."""
        return dict(rule=self.rule, factor=self.factor, growth=self.growth, patience=self.patience, limit=self.limit,
                    stage_tol=self.stage_tol, first_iters=self.first_iters, stage_iters=self.base_len,
                    stages=self.stages, chosen_stage=self.best, chosen_sd=self.chosen_sd)
