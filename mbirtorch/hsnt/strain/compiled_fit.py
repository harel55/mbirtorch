"""Makes a tomographic strain fit take the compiled passes over the spectra (nvrtc_spectra) in place of the package's own.

    compiled_fit.install(tf)                 # before BalancedStrain.start()

The steps of the fit stay as they are. The compiled passes take a small part of the time. Two parts are exact where the package's own passes
approximate. The parameters that follow a volume step get the curvature that a whole detector pixel gives them (PixelFollowers), and the step of the
global parameters takes its Fisher information from every ray. unsupported() says what a fit has that the compiled passes do not cover. Such a fit
keeps the package's own passes, with a warning."""
import math
import types
import warnings

import torch

from . import _dist, model as strain_model, nvrtc_spectra
from .followers import GlobalFollowers
from .tomo import EPS_W_MIN

SUM_ROWS = 4096                # single-precision sums over the rays are taken over this many rays, and these are added in double precision


def unsupported(tf):
    """Returns a sentence that says what the fit tf (TomoFit) has that the compiled passes do not cover, or None."""
    why = nvrtc_spectra.unsupported(tf.fit)
    if why:
        return why
    if _dist.active():
        return 'The compiled passes run on one process.'
    if not tf.anisotropic:
        return 'The compiled passes take a fit with elastic anisotropy.'
    if tf.fit.M.shape_model is not None and len(tf.tex_r) and tf.fit.M.tex_nb == 1:
        return 'The compiled passes take a texture per voxel, not one for the whole sample.'
    return None


def passes(tf):
    """Returns the compiled passes (nvrtc_spectra.FastSpectra) of the fit tf, or None when it has none."""
    return getattr(tf, 'fast', None)


def followers(tf, kept=None):
    """Returns the parameters that follow a volume step of the fit tf at its state. kept is for followers.GlobalFollowers, which a fit without the
    compiled passes takes."""
    if passes(tf) is not None and _covered(tf, free_globals(tf.fit)):
        return PixelFollowers(tf.fit, tf.fast)
    return GlobalFollowers(tf.fit, kept)


def free_globals(fit):
    """Returns the indices of the global parameters that the fit (FitB) may move."""
    return [i for i in range(fit.M.n_global) if float(fit.M.ub[i]) > float(fit.M.lb[i])]


def _covered(tf, idx):
    """Returns True when the compiled passes give the derivatives with respect to the global parameters idx, and warns once when they do not."""
    if tf.fast.covers(idx):
        return True
    strain_model._warn_once(tf, 'compiled_globals', 'The compiled passes have no derivative for some of the global parameters that this fit moves. So the '
                            "steps of the global parameters take the package's own passes, which give the same result in many times the time.")
    return False


def install(tf):
    """Makes the fit tf (TomoFit) take the compiled passes. Returns them (nvrtc_spectra.FastSpectra), or None with a warning when the fit has something
    that they do not cover."""
    why = unsupported(tf)
    if why:
        warnings.warn(f"{why} So this fit takes the package's own passes, which give the same result in many times the time.")
        return None
    fit = tf.fit
    fast = nvrtc_spectra.FastSpectra(fit)
    whole = fit.data_loss, fit.global_system

    def data_loss(g=None, W=None, f=None, eps=None, keep=False):
        """FitB.data_loss by the compiled passes."""
        if f is not None:
            return whole[0](g, W, f, eps, keep)
        now = g is None and W is None and eps is None
        value = fit.recall_data_loss() if now and not fast.others else None    # the memory does not know when another metal has moved
        if value is None:
            value = fast.data_loss(g, W, eps)
            if now:
                fit.remember_data_loss(value)
        return value

    def global_system(idx):
        """FitB.global_system by the compiled passes."""
        if not _covered(tf, idx):
            return whole[1](idx)
        s = fast.joint_system(idx, rays=False)
        fit.remember_data_loss(s['loss'])
        grad, H = fit.penalty_system(idx)
        fit.last_fisher_data = list(idx), s['Hg'].clone()
        return s['gg'] + grad, s['Hg'] + H

    def loss_and_rays(V, E):
        """TomoFit._loss_and_rays by the compiled passes."""
        W, eps = tf.rays(V, E)
        value = fast.data_loss(None, W, eps)
        if not math.isfinite(value):
            strain_model._warn_once(tf, 'nonfinite_loss', 'A trial state of the volumes gave a data loss that is not a number, so the line search rejects '
                                    'that trial. The fit goes on with a shorter step. If it recurs, look for the step that made such volumes.')
        return value, W, eps
    fit.data_loss, fit.global_system, fit._gain_sums = data_loss, global_system, fast.gain_sums
    fit.fisher_rays, fit.fisher_every = 0, 1                    # every global step has its own information from every ray
    tf._loss_and_rays = loss_and_rays
    if len(getattr(tf, 'tex_r', ())):                           # a fit without a texture has no such list
        tf._texture_system = types.MethodType(_texture_system, tf)
    tf.fast = fast
    return fast


def _texture_system(tf):
    """TomoFit._texture_system by the compiled passes. The rays' information has one number per texture degree, so the map from the voxels'
    coefficients goes to each ray's three texture terms, and not to its mean coefficients."""
    fit, M = tf.fit, tf.fit.M
    tf._sync_if_needed()
    s = tf.fast.ray_system(texture=True)
    fit.remember_data_loss(s['loss'])
    dt = tf.V.dtype
    r = tf.tex_r[0]
    W, v = fit.W[:, r:r + 1], tf.V[..., r]
    share = torch.where(W > EPS_W_MIN, 1.0 / W.clamp_min(EPS_W_MIN), torch.zeros_like(W))
    Y = M._harmonics_views().to(dt)
    blocks = strain_model.texture_blocks(M.shape_model)
    per_view = torch.zeros(Y.shape[0], len(blocks), Y.shape[1], device=Y.device, dtype=dt)                      # (views, degrees, coefficients)
    for d, (a, b) in enumerate(blocks):
        per_view[:, d, a:b] = Y[:, a:b]
    per_view = per_view[fit.ray_view[::tf.proj.rays_per_view]]                            # one row for each of the projector's views
    F, G = s['F'].to(dt), s['G'].to(dt)

    def A(X):
        """Each ray's texture terms (rays, degrees) for the voxels' coefficients X."""
        return tf.proj.combined_fwd(X[..., 0, :], per_view, density=v, block=tf.tex_block) * share

    def At(y):
        """A's adjoint."""
        return tf.proj.combined_back(y * share, per_view, density=v, block=tf.tex_block)[..., None, :]
    return At(G), A, At, lambda z: torch.bmm(F, z[..., None])[..., 0]


class PixelFollowers(GlobalFollowers):
    """GlobalFollowers made by one compiled pass over the spectra. The rays of a detector pixel share the detector gain and the global parameters, and
    their curvature here is the pixel's own. So the arrays of the gain have one entry per row of the data, and not one per ray. Every curvature is made anew.

    The unknowns of the light that the passes add (FastSpectra.added) follow too. They stand after the global parameters."""

    def __init__(self, fit, fast):
        self.fit, self.group, self.fresh, self.kept = fit, getattr(fit, 'group', 1), True, None
        index = free_globals(fit)
        dg = getattr(fit, 'detector_gain', None)
        self.dg = dg if dg is not None and dg['started'] else None
        self.index = torch.as_tensor(index, device=fit.device)
        s = fast.joint_system(index, light=True)
        k, self.n = len(index), len(s['gg'])
        self.added = fast.added if self.n > k else None
        gradient, H = s['gg'], s['Hg']
        penalty_gradient, penalty_curvature = fit.penalty_system(index)
        gradient[:k] += penalty_gradient
        H[:k, :k] += penalty_curvature
        self.system = s['F'], s['G'], s['loss']
        self.shared, self.gain_rays = s['Cg'], s['K']                       # what each ray shares with the global parameters and with the pixel's log gain
        self.kept = dict(gain_info=s['fi'], gain_global=s['th'].double())
        self._build(gradient, H, s['by_log_gain'], 1)
        self.kept = None

    def cross(self, z):
        z = z.to(self.shared.dtype)
        out = _ray_sums(self.shared, z)
        if self.dg is None:
            return out
        return torch.cat([out, self._gain_sums((self.gain_rays * z).sum(1).view(-1, self.group).sum(1).double())])

    def cross_t(self, u):
        step, *gain = torch.split(u, self.sizes)
        out = (self.shared.view(-1, self.n) @ step.to(self.shared.dtype)).view(-1, self.shared.shape[1])
        if self.dg is not None:
            out = out + self.gain_rays * self._log_gain_change(*gain).to(out.dtype).repeat_interleave(self.group)[:, None]
        return out.double()

    def state(self, u=None):
        """Returns GlobalFollowers.state, and the added light's unknowns as a third entry (None without them)."""
        light = None if self.added is None else self.added.at
        if u is None:
            return *super().state(), light
        k, sizes = len(self.index), self.sizes
        self.sizes = [k] + sizes[1:]                                        # the parts without the light
        try:
            own = super().state(torch.cat([u[:k], u[self.n:]]))
        finally:
            self.sizes = sizes
        return *own, None if light is None else self.added.after(u[k:self.n])

    def install(self, state):
        super().install(state)
        if state[2] is not None:
            self.added.move(state[2])


def _ray_sums(C, z):
    """Returns the sum over the rays and their quantities of C (rays, k, n) times z (rays, k), as n numbers in double precision."""
    P, k, n = C.shape
    whole = P // SUM_ROWS * SUM_ROWS
    parts = []
    if whole:
        blocks = C[:whole].reshape(whole // SUM_ROWS, SUM_ROWS * k, n)
        parts.append(torch.bmm(z[:whole].reshape(whole // SUM_ROWS, 1, SUM_ROWS * k), blocks)[:, 0].double().sum(0))
    if whole < P:
        parts.append((z[whole:].reshape(1, -1) @ C[whole:].reshape(-1, n))[0].double())
    return sum(parts)
