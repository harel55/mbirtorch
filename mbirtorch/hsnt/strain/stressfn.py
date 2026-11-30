"""Residual stress from a stress function, for strain tomography with equilibrium built in.

Any symmetric stress field of the form sigma = inc Phi (the Beltrami stress function: sigma_ij = e_ikl e_jmn
d_k d_m Phi_ln, with Phi a symmetric tensor field) has zero divergence, so it is in equilibrium without body forces.
StressFunctionMap defines Phi on the whole voxel grid (the sample and the empty voxels around and inside it), as cubic
B-splines on a grid `spacing` voxels apart, and gives the elastic strain of sigma in the sample by Hooke's law. The
sample's surface must be free of traction (sigma . n = 0), and the fit imposes this with a penalty (TomoFit.stressfn_step).

Because Phi lives on the whole grid, which is a box, every stress field in the sample that is in equilibrium and free of
traction can be written this way, whatever the sample's shape: that stress, set to zero outside the sample, has zero
divergence on the box, so it is inc Phi for some Phi on the box. Holes, handles, and cavities need no special
treatment, and the sample enters only through its mask of voxels. No elastic problem is solved.

Arrays are on the tomography's volume axes (y, x, z), and strains and stresses are in COMPONENTS order xx, yy, zz, xy,
yz, xz with tensor shears. Stresses are in units of Young's modulus, so they have the size of strains.
"""
import math

import torch

AXIS_OF = (1, 0, 2)        # the volume axis along x, y, z
SUPPORT = 4                # a cubic B-spline's support, in spacings: coefficients this far apart touch no common voxel
SYM = ((0, 3, 5), (3, 1, 4), (5, 4, 2))   # the COMPONENTS index of tensor entry (i, j)
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))   # the tensor entry of each COMPONENTS index


def _bspline(t, order):
    """The cubic B-spline centred at 0 (support -2..2), or its first or second derivative, at t."""
    a = t.abs()
    s = torch.sign(t)
    inner, outer = a < 1, (a >= 1) & (a < 2)
    if order == 0:
        v = torch.where(inner, (4 - 6 * a ** 2 + 3 * a ** 3) / 6, (2 - a) ** 3 / 6)
    elif order == 1:
        v = torch.where(inner, (-12 * a + 9 * a ** 2) / 6, -(2 - a) ** 2 / 2) * s
    else:
        v = torch.where(inner, (-12 + 18 * a) / 6, (2 - a))
    return torch.where(inner | outer, v, torch.zeros_like(v))


def _levi_civita(device, dtype):
    e = torch.zeros(3, 3, 3, device=device, dtype=dtype)
    for (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        e[i, j, k], e[i, k, j] = 1.0, -1.0
    return e


class StressFunctionMap:
    """The linear map from stress-function coefficients (m, m, m, 6) to the elastic strain per voxel (n, n, n, 6) in
    the sample's voxels (zero elsewhere), with apply and adjoint. body (n, n, n) is True in the sample's voxels, and nu
    is Poisson's ratio. With weights (n, n, n), the stiffness of each voxel is weighted (the eigenstrain map's rule), so the
    strain is C^-1 sigma / w where w > 0 and zero elsewhere. Derivatives are taken in units of the spacing, which keeps the coefficients near the
    size of the strains. With diagonal=True, Phi has only its diagonal entries (Maxwell's stress functions, (m, m, m, 3)
    coefficients). This removes the fields Phi that give no stress, which makes the fit better conditioned."""

    def __init__(self, body, spacing, nu, dtype=torch.float64, diagonal=False, weights=None):
        self.n = body.shape[0]; self.s = int(spacing); self.nu = float(nu); self.diagonal = bool(diagonal)
        self.m = int(math.ceil(self.n / self.s)) + 3
        self.device, self.dtype = body.device, dtype
        self.body = body.to(dtype)[..., None]
        if weights is not None:                    # a partly filled voxel carries the stress with stiffness w (as the
            w = weights.to(dtype)[..., None]       # eigenstrain's elastic map does), so its strain is C^-1 sigma / w
            self.body = torch.where(w > 0, 1.0 / w.clamp_min(torch.finfo(dtype).tiny), torch.zeros_like(w))
        t = (torch.arange(self.n, device=body.device, dtype=dtype) + 0.5) / self.s       # voxel centres, in spacings
        j = torch.arange(self.m, device=body.device, dtype=dtype) - 1                     # control points, in spacings
        self.B = [_bspline(t[:, None] - j[None, :], k) for k in range(3)]                 # (n, m) for orders 0, 1, 2
        self.eps = _levi_civita(body.device, dtype)

    def shape(self):
        return (self.m, self.m, self.m, 3 if self.diagonal else 6)

    def _hessian(self, c):
        """d_k d_l of each component of Phi at the voxel centres: (3, 3, n, n, n, 6) on physical axes k, l."""
        H = torch.zeros(3, 3, self.n, self.n, self.n, 6, device=c.device, dtype=c.dtype)
        for k in range(3):
            for l in range(k, 3):
                order = [0, 0, 0]
                order[AXIS_OF[k]] += 1; order[AXIS_OF[l]] += 1
                v = torch.einsum('ia,abcq->ibcq', self.B[order[0]], c)
                v = torch.einsum('jb,ibcq->ijcq', self.B[order[1]], v)
                v = torch.einsum('kc,ijcq->ijkq', self.B[order[2]], v)
                H[k, l] = v
                H[l, k] = v
        return H

    def stress(self, c):
        """The stress inc Phi at every voxel, (n, n, n, 6)."""
        if self.diagonal:
            c = torch.cat([c, torch.zeros_like(c)], -1)
        H = self._hessian(c)
        Hf = H[..., list(SYM[0]) + list(SYM[1]) + list(SYM[2])].reshape(3, 3, self.n, self.n, self.n, 3, 3)
        full = torch.einsum('ikl,jmn,kmxyzln->xyzij', self.eps, self.eps, Hf)
        return torch.stack([full[..., i, j] for (i, j) in VOIGT], -1)

    def _strain(self, sig):
        """Hooke's law: the strain of stress sig (units of Young's modulus), tensor shears."""
        tr = sig[..., 0] + sig[..., 1] + sig[..., 2]
        e = (1 + self.nu) * sig
        return torch.cat([e[..., :3] - self.nu * tr[..., None], e[..., 3:]], -1)

    def apply(self, c):
        """The elastic strain in the filled voxels, (n, n, n, 6)."""
        return self._strain(self.stress(c.to(self.dtype))) * self.body

    def _vjp(self, fn, g):
        x0 = torch.zeros(self.shape(), device=self.device, dtype=self.dtype)
        _, vjp = torch.func.vjp(fn, x0)
        return vjp(g.to(self.dtype))[0]

    def column_norms(self, fn):
        """The squared norm of fn(e) for each coefficient's unit vector e, (m, m, m, 6), for a linear map fn from
        coefficients to a field (n, n, n, ...) that is local to each coefficient's support. Coefficients SUPPORT apart
        are probed together, since their supports do not overlap. A map that reaches a voxel past the support (such as
        a difference) gets approximate norms, which serve a preconditioner."""
        out = torch.zeros(self.shape(), device=self.device, dtype=self.dtype)
        t = (torch.arange(self.n, device=self.device, dtype=self.dtype) + 0.5) / self.s
        own = []                                              # for each colour a: the probed coefficient over each voxel
        for a in range(SUPPORT):
            j = a + SUPPORT * torch.round((t - (a - 1)) / SUPPORT).long()
            own.append(torch.where((j >= 0) & (j < self.m), j, torch.full_like(j, -1)))
        for a in range(SUPPORT):
            for b in range(SUPPORT):
                for c in range(SUPPORT):
                    ja, jb, jc = own[a], own[b], own[c]
                    valid = (ja[:, None, None] >= 0) & (jb[None, :, None] >= 0) & (jc[None, None, :] >= 0)
                    flat = (ja[:, None, None] * self.m + jb[None, :, None]) * self.m + jc[None, None, :]
                    for q in range(self.shape()[-1]):
                        e = torch.zeros(self.shape(), device=self.device, dtype=self.dtype)
                        e[a::SUPPORT, b::SUPPORT, c::SUPPORT, q] = 1
                        f2 = (fn(e) ** 2).reshape(self.n, self.n, self.n, -1).sum(-1)
                        col = torch.zeros(self.m ** 3, device=self.device, dtype=self.dtype)
                        col.index_add_(0, flat[valid], f2[valid])
                        out[..., q] += col.reshape(self.m, self.m, self.m)
        return out

    def adjoint(self, g):
        """The transpose of apply at g (n, n, n, 6)."""
        return self._vjp(self.apply, g)

    def normal_symbol(self):
        """The Fourier symbol of the normal operator (adjoint of apply after apply) for a sample that fills all space with
        unit stiffness weights, on this map's coefficient grid taken as periodic: (m, m, m, C, C) complex, C the number of
        coefficients per grid point. The operator grows like the fourth power of the frequency, and it is zero on the
        stress functions that give no stress. Use it to build a preconditioner that is applied by FFT."""
        C = self.shape()[-1]
        mc = 2 * SUPPORT + 3                                   # a grid on which the centre's neighbours are all whole
        box = StressFunctionMap(torch.ones(self.s * (mc - 3), self.s * (mc - 3), self.s * (mc - 3), dtype=torch.bool,
                                           device=self.device), self.s, self.nu, dtype=self.dtype, diagonal=self.diagonal)
        mid, reach = mc // 2, SUPPORT - 1                      # coefficients more than reach apart do not interact
        stencil = torch.zeros(self.m, self.m, self.m, C, C, device=self.device, dtype=self.dtype)
        idx = torch.arange(-reach, reach + 1, device=self.device)
        for q in range(C):
            e = torch.zeros(box.shape(), device=self.device, dtype=self.dtype)
            e[mid, mid, mid, q] = 1
            col = box.adjoint(box.apply(e))[mid - reach:mid + reach + 1, mid - reach:mid + reach + 1,
                                            mid - reach:mid + reach + 1]
            w = idx % self.m                                   # the offsets, wrapped onto the periodic grid
            for i, wi in enumerate(w.tolist()):
                for j, wj in enumerate(w.tolist()):
                    stencil[wi, wj, w, :, q] += col[i, j]
        return torch.fft.fftn(stencil.to(torch.complex128), dim=(0, 1, 2))

    @staticmethod
    def fft_apply(op, r):
        """op (m, m, m, C, C) applied to coefficients r (m, m, m, C) as a convolution on the periodic grid, by FFT."""
        R = torch.fft.fftn(r.to(torch.complex128), dim=(0, 1, 2))
        return torch.fft.ifftn(torch.einsum('xyzpq,xyzq->xyzp', op, R), dim=(0, 1, 2)).real.to(r.dtype)


def _compliance(sig, lamw, muw):
    """The strain C^-1 sig of the stress sig (..., 6) for the isotropic stiffness with Lame fields lamw, muw (...),
    tensor shears. lamw and muw must be positive."""
    tr = sig[..., 0] + sig[..., 1] + sig[..., 2]
    a = 1 / (2 * muw)
    b = lamw / (2 * muw * (3 * lamw + 2 * muw))
    return torch.cat([a[..., None] * sig[..., :3] - (b * tr)[..., None], a[..., None] * sig[..., 3:]], -1)


class BondedStressFunctionMap(StressFunctionMap):
    """One stress function over the union of several bonded materials, so the stress is in equilibrium everywhere,
    with continuous traction across the faces between materials. Each voxel's stiffness mixes the materials by their
    fills (Voigt: C = sum_r f_r s_r C(nu_r), with fills (R, n, n, n) in [0, 1], stiffness ratios s (R,) relative to the
    first material, and Poisson's ratios nu (R,)), and its strain is C^-1 sigma, the same for every material in it.
    apply gives (n, n, n, R, 6): each material's strain in the voxels it fills. dparams gives its derivative with
    respect to the materials' Lame constants. Stresses are in units of the first material's Young's modulus."""

    def __init__(self, fills, spacing, ratios, nus, dtype=torch.float64, diagonal=False):
        from .eigenstrain import lame
        super().__init__(fills.sum(0) > 0, spacing, nus[0], dtype=dtype, diagonal=diagonal)
        self.f = fills.to(dtype).clamp(0, 1); self.R = fills.shape[0]
        self.lam_r = [float(s) * lame(float(v))[0] for s, v in zip(ratios, nus)]
        self.mu_r = [float(s) * lame(float(v))[1] for s, v in zip(ratios, nus)]
        self.union = self.f.sum(0) > 0

    def _fields(self, lam_r, mu_r):
        """The Lame fields of the mixed stiffness, with ones outside the union (where the strain is set to zero)."""
        lamw = sum(self.f[r] * lam_r[r] for r in range(self.R))
        muw = sum(self.f[r] * mu_r[r] for r in range(self.R))
        return torch.where(self.union, lamw, torch.ones_like(lamw)), torch.where(self.union, muw, torch.ones_like(muw))

    def _per_material(self, e):
        return torch.stack([e * (self.f[r] > 0)[..., None] for r in range(self.R)], -2)

    def apply(self, c):
        """Each material's strain (n, n, n, R, 6) of the coefficients c."""
        lamw, muw = self._fields(self.lam_r, self.mu_r)
        return self._per_material(_compliance(self.stress(c.to(self.dtype)), lamw, muw))

    def adjoint(self, g):
        """The transpose of apply at g (n, n, n, R, 6)."""
        return self._vjp(self.apply, g)

    def dparams(self, c, dlam, dmu):
        """The change of apply(c) per unit change of the materials' Lame constants along dlam, dmu (R numbers each)."""
        sig = self.stress(c.to(self.dtype))
        lamw, muw = self._fields(self.lam_r, self.mu_r)
        dl = sum(self.f[r] * dlam[r] for r in range(self.R)); dm = sum(self.f[r] * dmu[r] for r in range(self.R))
        _, de = torch.func.jvp(lambda L, M: _compliance(sig, L, M), (lamw, muw), (dl, dm))
        return self._per_material(de * self.union[..., None])
