"""The parameters of a strain fit that follow a step of the volume fractions.

A change of the volume fractions changes the best values of the spectrum's parameters and of the detector's gain. A step that holds them is short,
because each of them then resists the volume's change. GlobalFollowers eliminates them from the step's Gauss-Newton system, so the step is the one
that lowers the loss most when they take their best values for it.

The rays' values in this module are arrays (rays, k): the change of each ray's path, strain sum and, for an elastically anisotropic material, trace
sum. The module needs a fit in one process."""
import torch

from .model import MODEL_FLOOR, log_detector_gain

RIDGE = 1e-9            # the ridge of the followers' curvature, as a share of its diagonal
INFORMATION = 1e-12     # a parameter whose curvature is below this share of the largest one stays
MEAN_HOLD = 1e3         # how stiffly a mean or a size is held, in units of the levels' mean curvature


class GlobalFollowers:
    """The global parameters of fit (model.FitB) and, once it has started, its detector gain, at the fit's state.

    A step of them is one vector. It holds the free global parameters, the gain's levels c per view and tile, its pattern levels a per view, its levels
    b behind the sample if it has them, and its pattern s per pixel (FitB.set_detector_gain).

    gradient is the objective's gradient with respect to them, with the penalties. A parameter without information does not move. Neither does one
    at a bound that its gradient points past. system holds each ray's curvature (rays, k, k) and gradient (rays, k), and the data loss.

    kept is the kept of an earlier GlobalFollowers, or None. With it, the curvatures are the earlier ones, which saves most of the time. The gradients are
    always those of the fit's state. A kept that belongs to other parameters or rays is not used. fresh says whether the curvatures are new."""

    ridge = RIDGE

    def __init__(self, fit, kept=None):
        self.fit = fit
        M, dt = fit.M, torch.float64
        index = [i for i in range(M.n_global) if float(M.ub[i]) > float(M.lb[i])]
        dg = getattr(fit, 'detector_gain', None)
        self.dg = dg if dg is not None and dg['started'] else None
        shape = (tuple(index), fit.P, self.dg is not None)
        self.fresh = kept is None or kept['shape'] != shape
        cache, *derivatives = fit.global_derivatives(index) if self.fresh else (fit._state(fit.g),)
        self.n = len(index)
        self.index = torch.as_tensor(index, device=fit.device)
        new = dict(F=[], cross=[], H=0.0, gain_rays=[], gain_global=[], gain_info=[])
        gradient, ray_gradient, gain_gradient, loss = torch.zeros(self.n, device=fit.device, dtype=dt), [], [], 0.0
        for sl in fit.chunks():
            Jw, m = fit.ray_jacobian(sl, cache)[:2]
            mm, T = m.clamp_min(MODEL_FLOOR), fit.T_chunk(sl)
            w, res = fit.weight(sl, mm), fit.residual(sl, T, mm)
            ray_gradient.append(torch.einsum('pk,pka->pa', res, Jw))
            loss += fit._chunk_total(fit.deviance_sum(sl, m, T))
            if self.dg is not None:                      # the model's derivative with respect to a ray's log gain is the model itself
                gain_gradient.append((res * m).sum(1).double())
            if not self.fresh:
                continue
            Jg = fit.global_jacobian(sl, cache, index, *derivatives)[0]                          # (n, rays, bins)
            gradient += torch.einsum('pk,npk->n', res, Jg).double()
            new['F'].append(torch.einsum('pk,pka,pkb->pab', w, Jw, Jw))
            new['cross'].append(torch.einsum('pk,pka,npk->pan', w, Jw, Jg).double())
            new['H'] = new['H'] + torch.einsum('pk,apk,bpk->ab', w, Jg, Jg).double()
            if self.dg is not None:
                new['gain_rays'].append(torch.einsum('pk,pka->pa', w * m, Jw).double())
                new['gain_global'].append(torch.einsum('pk,npk->pn', w * m, Jg).double())
                new['gain_info'].append((w * m * m).sum(1).double())
        penalty_gradient, penalty_curvature = fit.penalty_system(index)
        if self.fresh:
            gradient = gradient + penalty_gradient
            self.kept = dict({k: torch.cat(v) if isinstance(v, list) and v else v for k, v in new.items()}, shape=shape)
        else:
            gradient, self.kept = fit.global_grad(index).double(), kept                          # with the penalties
        self.system = (self.kept['F'], torch.cat(ray_gradient), float(loss))
        self._build(gradient, self.kept['H'] + penalty_curvature, torch.cat(gain_gradient) if self.dg is not None else None, getattr(fit, 'group', 1))

    def _build(self, gradient, H, gain_gradient, group):
        """Sets the followers' gradient and factors their curvature. gradient and H belong to the global parameters. gain_gradient holds the loss's
        derivatives with respect to the logarithm of the gain, for each row of the data's gain or for each of the group rays of every row."""
        M, own = self.fit.M, len(self.index)
        at, low, high = self.fit.g[self.index], M.lb[self.index], M.ub[self.index]
        free = torch.ones(self.n, dtype=torch.bool, device=gradient.device)
        free[:own] = ~(((at <= low) & (gradient[:own] > 0)) | ((at >= high) & (gradient[:own] < 0)))
        self.sizes = [self.n, 0, 0, 0, 0]
        self.pattern_curvature = self.pattern_cross = None
        self.gradient = gradient
        if self.dg is not None:
            self._set_rows(group)
            self.gradient = torch.cat([gradient, self._gain_sums(gain_gradient)])
            self.gradient[-self.sizes[4]:] += self._pattern_prior() * self.dg['s']
            H = self._add_gain(H)
        self._factor(H, free)

    # ---- the detector gain ----
    def _set_rows(self, group):
        """Sets each ray's places among the gain's parameters, and its log gain's derivatives with respect to them. Every row of the gain stands for
        group rays."""
        dg = self.dg
        by_ray = lambda x: x if group == 1 else x.repeat_interleave(group, 0)
        self.sizes = [self.n, dg['c'].numel(), dg['a'].numel(), 0 if dg['b'] is None else dg['b'].numel(), dg['s'].numel()]
        self.view, self.pixel = by_ray(dg['view']), by_ray(dg['pixel'])
        self.level = self.view * dg['n_tiles'] + dg['tile'][self.pixel]
        self.by_pattern, self.by_level = dg['a'][self.view], dg['s'][self.pixel]
        self.behind = None if dg['b'] is None else by_ray(dg['behind'])

    def _pattern_prior(self):
        """Returns the curvature of the pattern's prior, or 0 without one."""
        width = self.dg['width']
        return 1 / width ** 2 if width > 0 else 0.0

    def _gain_sums(self, x):
        """Returns, for each of the gain's parameters, the sum over the rays of x (rays,) times the derivative of the ray's log gain."""
        def total(size, where, values):
            return torch.zeros(size, device=x.device, dtype=x.dtype).index_add_(0, where, values)
        _, c, a, b, s = self.sizes
        parts = [total(c, self.level, x), total(a, self.view, self.by_level * x)]
        if b:
            parts.append(total(b, self.level, self.behind * x))
        return torch.cat(parts + [total(s, self.pixel, self.by_pattern * x)])

    def _log_gain_change(self, c, a, b, s):
        """Returns the change of each ray's log gain for the changes c, a, b and s of the gain's parameters."""
        out = c[self.level] + self.by_level * a[self.view] + self.by_pattern * s[self.pixel]
        return out + self.behind * b[self.level] if len(b) else out

    def _add_gain(self, H):
        """Returns the curvature of the global parameters and the gain's levels, for the global parameters' own curvature H. It also sets the
        curvature of the gain's pattern, which is diagonal, and what the pattern shares with the others."""
        n, c, a, b, s = self.sizes
        dense = n + c + a + b
        info, shared, dg = self.kept['gain_info'], self.kept['gain_global'], self.dg
        zeros = lambda *shape: torch.zeros(*shape, device=info.device, dtype=info.dtype)
        D, side, cross = zeros(dense, dense), zeros(dense, n), zeros(s, dense)
        levels = [(n + self.level, torch.ones_like(info)), (n + c + self.view, self.by_level)]
        if b:
            levels.append((n + c + a + self.level, self.behind))
        for i, x in levels:
            for j, y in levels:
                D.view(-1).index_add_(0, i * dense + j, x * y * info)
            side.index_add_(0, i, x[:, None] * shared)
            cross.view(-1).index_add_(0, self.pixel * dense + i, x * self.by_pattern * info)
        D[:n, :n] = H
        D[n:, :n], D[:n, n:] = side[n:], side[n:].T
        cross[:, :n].index_add_(0, self.pixel, self.by_pattern[:, None] * shared)

        def hold(where, along):                          # keeps the sum of along times the parameters at where
            D[where[:, None], where] += MEAN_HOLD * torch.diagonal(D)[where].mean() * torch.outer(along, along) / along.square().sum()
        diagonal = torch.diagonal(D).clone()
        where = torch.arange(n + c, n + c + a, device=D.device)
        seen = diagonal[where] > 0
        if bool((dg['a'][seen] != 0).any()):             # the pattern levels' size, which the pattern's own size makes up for
            hold(where[seen], dg['a'][seen])
        if b:                                            # the mean over each series' views of the levels behind the sample
            where = torch.arange(n + c + a, dense, device=D.device).view(-1, dg['n_tiles'])
            for series in range(int(dg['series'].max()) + 1):
                for tile in range(dg['n_tiles']):
                    of = where[(dg['series'] == series) & (diagonal[where[:, tile]] > 0), tile]
                    if len(of):
                        hold(of, torch.ones(len(of), device=D.device, dtype=D.dtype))
        self.pattern_curvature = zeros(s).index_add_(0, self.pixel, self.by_pattern ** 2 * info) + self._pattern_prior()
        self.pattern_cross = cross
        return D

    # ---- the system ----
    def _factor(self, D, free):
        """Factors the followers' own curvature. D is its dense part. free says which global parameters may move."""
        n, d = self.n, torch.diagonal(D).clone()
        live = torch.cat([part > INFORMATION * part.max() if len(part) else part.bool() for part in (d[:n], d[n:])])
        live[:n] &= free
        keep = live.to(D.dtype)
        D = D * keep[:, None] * keep + torch.diag(torch.where(live, self.ridge * d, torch.ones_like(d)))
        if self.pattern_curvature is not None:           # the pattern is eliminated first
            P = self.pattern_curvature
            self.live_pattern = P > INFORMATION * P.max()
            self.pattern_curvature = torch.where(self.live_pattern, P * (1 + self.ridge), torch.ones_like(P))
            self.pattern_cross = self.pattern_cross * keep * self.live_pattern[:, None]
            D = D - self.pattern_cross.T @ (self.pattern_cross / self.pattern_curvature[:, None]) + torch.diag(self.ridge * d * keep)
        self.live, self.root = live, torch.linalg.cholesky(D)

    def cross(self, z):
        """Returns the change of the followers' gradient for the rays' change z (rays, k)."""
        z = z.double()
        out = torch.einsum('pan,pa->n', self.kept['cross'], z)
        return out if self.dg is None else torch.cat([out, self._gain_sums((self.kept['gain_rays'] * z).sum(1))])

    def cross_t(self, u):
        """Returns the change (rays, k) of the rays' gradient for the followers' step u. It is the adjoint of cross."""
        step, *gain = torch.split(u, self.sizes)
        out = torch.einsum('pan,n->pa', self.kept['cross'], step)
        return out if self.dg is None else out + self.kept['gain_rays'] * self._log_gain_change(*gain)[:, None]

    def solve(self, b):
        """Returns the inverse of the followers' curvature times b."""
        dense = len(self.live)
        first = b[:dense] * self.live
        if self.dg is None:
            return torch.cholesky_solve(first[:, None], self.root)[:, 0]
        pattern = b[dense:] * self.live_pattern
        x = torch.cholesky_solve((first - self.pattern_cross.T @ (pattern / self.pattern_curvature))[:, None], self.root)[:, 0]
        return torch.cat([x, (pattern - self.pattern_cross @ x) / self.pattern_curvature])

    # ---- the fit's state ----
    def state(self, u=None):
        """Returns the followers' values after the step u, or the fit's own without u, for install. The pattern levels keep their size, because the
        gain holds only their product with the pattern."""
        fit, dg = self.fit, self.dg
        if u is None:
            return fit.g, None if dg is None else {k: dg[k] for k in ('c', 'a', 'b', 's', 'gain')}
        step, dc, da, db, ds = torch.split(u, self.sizes)
        g = fit.g.clone()
        g[self.index] = g[self.index] + step.to(g.dtype)
        g = torch.maximum(torch.minimum(g, fit.M.ub), fit.M.lb)
        return g, self._gain_after(dc, da, db, ds)

    def _gain_after(self, dc, da, db, ds):
        """Returns the gain's parameters and the gain after a step of them, or None without a gain."""
        dg = self.dg
        if dg is None:
            return None
        a, s = dg['a'] + da, dg['s'] + ds
        before, after = float(dg['a'].norm()), float(a.norm())
        if before > 0 and after > 0:
            a, s = a * before / after, s * after / before
        new = dict(a=a, s=s, c=dg['c'] + dc.reshape(dg['c'].shape), b=None if dg['b'] is None else dg['b'] + db.reshape(dg['b'].shape))
        return dict(new, gain=torch.exp(log_detector_gain(dg, **new)))

    def install(self, state):
        """Puts values of state into the fit."""
        self.fit.g = state[0]
        if self.dg is not None:
            self.dg.update(state[1])

    def penalty(self):
        """Returns the penalties that belong to the followers, at the fit's state: the fit's own and the pattern's prior."""
        own = float(self.fit.penalties())
        return own if self.dg is None else own + self.fit._gain_pattern_prior(self.dg['s'], self.dg['width'])
