"""Finds the instrument's pulse and the metal's own spread of strain from the sample's own data, during a tomographic strain fit.

Both blur the Bragg edges. The pulse blurs the transmission, and the spread of strain (the microstrain) blurs the attenuation. Behind little metal the
two look the same. Behind much metal they differ, and a pulse that is too wide with a microstrain that is too narrow moves the edges by an amount that
depends on the length of metal. The fit takes that for strain. So a pulse from a calibration that left the calibration sample's microstrain out gives
wrong strains.

    pulse = PulseStep(strain)
    for it in range(1, iterations + 1):
        ...                              # the steps of the volume, the strain and the texture
        if it % 2 == 0:
            pulse.step()

Every other step of the fit holds the pulse."""
import math
import warnings

import numpy as np
import torch

from . import compiled_fit
from .crystallites import LEAST_SIZE, MOST_SIZE, Crystallites
from .nvrtc_spectra import band_slopes

PULSE = {'gauss': 1, 'slowing_down': 3, 'storage_from': 4, 'tail': 5}      # the pulse's free parameters, by their places in the model's kernel (Hybrid2.band)
ZERO = 6                                   # the place of the recorded less the true wavelength that all wavelengths share
UNIT = {1: 1e-3, 3: 1e-3, 4: 3.0, 5: 4e-3, ZERO: 1e-3}     # a usual size of each. The unknown is the parameter's square in units of this size's square, because
                                           # widths add as squares. The axis' zero is an unknown itself, in this unit, because it has a sign
MOST = {1: 0.006, 3: 0.004, 4: 10.0, 5: 0.04, ZERO: 0.005}     # the parameters' upper bounds. The axis' zero also stays above the negative of its bound
CHANGE = 0.01                              # the change of an unknown that gives the pulse's derivative
SPREAD_UNIT = 1e-6                         # the unit of the microstrain's square: that of 1000 microstrain
DAMPING = 1e-3                             # the first step's damping, relative to the curvature's diagonal
LEAST_DAMPING = 1e-8
TRIES = 6                                  # the dampings that one step tries ...
MORE_DAMPING = 10                          # ... and the factor from one to the next
REACH, LEAST_REACH = 4.0, 0.1              # one step takes a square to at most REACH times its value plus LEAST_REACH, and to at least its value over REACH.
                                           # It changes the crystallites' size by at most the factor REACH
SETTLED = 1e-3                             # a step that the model expects to win less than this in the loss is not tried
DEAD = 0.05                                # a tail below this share of its usual size counts as dead
NEW_TAILS = (0.25, 0.5)                    # search() starts a new tail at these places in the range of the fit's wavelengths (0: the shortest, 1: the longest)
NEW_SIZE = 0.5                             # ... and gives the tail and the pulse's two other widths this share of their usual sizes
NEW_STEPS = 6                              # ... and with this many steps
RIDGE = 1e-10                              # added to the scaled curvature, so that it can be solved


def bounded_step(H, g, low, high, damping=0.0):
    """Returns the step d that minimizes g d + d (H + damping diag H) d / 2 with low <= d <= high, as a numpy array. The bounds must hold zero. The step is exact: an
    unknown stays on its bound only while the slope pushes it there."""
    H, g, low, high = (np.asarray(torch.as_tensor(t).detach().cpu(), dtype=float) for t in (H, g, low, high))
    size = np.sqrt(np.maximum(np.diagonal(H), 1e-300))
    A = H / size[:, None] / size[None] + (damping + RIDGE) * np.eye(len(g))
    b, lo, hi = -g / size, low * size, high * size
    d, held = np.zeros(len(g)), np.zeros(len(g), int)                      # held: -1 on the lower bound, 1 on the upper one
    held[(lo >= 0) & (b < 0)], held[(hi <= 0) & (b > 0)] = -1, 1
    for _ in range(20 * len(g) + 20):
        free = np.flatnonzero(held == 0)
        goal = d.copy()
        if len(free):
            goal[free] = np.linalg.solve(A[np.ix_(free, free)], b[free] - A[np.ix_(free, np.flatnonzero(held))] @ d[held != 0])
        move = goal - d
        with np.errstate(divide='ignore', invalid='ignore'):
            room = np.where(move > 0, (hi - d) / move, np.where(move < 0, (lo - d) / move, np.inf))
        first = int(np.argmin(room))
        if room[first] < 1:                                                # the way to the goal meets a bound
            d = d + max(room[first], 0.0) * move
            held[first] = 1 if move[first] > 0 else -1
            d[first] = hi[first] if move[first] > 0 else lo[first]
            continue
        d = goal
        push = (b - A @ d) * held                                          # negative where a held unknown would rather leave its bound
        if push.min() >= -1e-12 * max(np.abs(b).max(), 1e-300):
            break
        held[int(np.argmin(push))] = 0
    return d / size


class PulseStep:
    """The step on the pulse and the metal's own spread of strain, together with the metal's spectrum, for the fit of strain (balanced_strain.BalancedStrain).
    The volume, the strain and the texture stay. The fit needs the compiled passes (compiled_fit.install) and the edges' spread.

    The step finds the pulse's four parameters in PULSE, the microstrain and, when strain has crystallites, their size. A part that the data do not ask for
    shrinks towards zero. With axis_zero, it also finds the recorded less the true wavelength that all wavelengths share, which the time zero of the
    instrument's clock gives. With hold_pulse, the pulse stays as a calibration gave it. The attribute last holds more about the last step."""

    def __init__(self, strain, axis_zero=True, hold_pulse=False):
        fast = compiled_fit.passes(strain.tf)
        if fast is None or strain.tf.R != 1:
            raise ValueError('PulseStep needs a fit of one material with the compiled passes (compiled_fit.install)')
        self.strain, self.tf, self.fit, self.fast = strain, strain.tf, strain.tf.fit, fast
        self.places = [*PULSE.values()] + [ZERO] * bool(axis_zero)
        self.hold_pulse, self.damping, self.last = hold_pulse, DAMPING, {}

    # ---- the unknowns
    def _with_pulse(self, g, unknowns):
        """Returns the global parameters g with the pulse's unknowns, {place: value}."""
        g = g.clone()
        for q, x in unknowns.items():
            g[self.fit.M.res_sl[0] + q] = UNIT[q] * (float(x) if q == ZERO else max(float(x), 0.0) ** 0.5)
        return g

    def _pulse(self):
        """Returns the pulse's unknowns, {place: value}."""
        size = {q: float(self.fit.g[self.fit.M.res_sl[0] + q]) / UNIT[q] for q in self.places}
        return {q: x if q == ZERO else x ** 2 for q, x in size.items()}

    @staticmethod
    def _pulse_reach(q, x):
        """Returns the lowest and the highest value that one step may take the pulse's unknown at the place q to, from x."""
        if q == ZERO:
            most = MOST[q] / UNIT[q]
            return max(-most, x - 1), min(most, x + 1)
        return x / REACH, min((MOST[q] / UNIT[q]) ** 2, REACH * x + LEAST_REACH)

    def _spread(self):
        """Returns the unknowns of the metal's own spread: the microstrain's square in SPREAD_UNIT, and the logarithm of the crystallites' size."""
        size = self.strain.crystallites
        return [self.strain.microstrain ** 2 / SPREAD_UNIT] + ([] if size is None else [math.log(size.size)])

    def _set_spread(self, x):
        self.strain.microstrain = (x[0] * SPREAD_UNIT) ** 0.5
        if len(x) > 1:
            self.strain.crystallites = Crystallites(math.exp(x[1]))

    def _spread_reach(self):
        """Returns the lowest and the highest values that one step may take the unknowns of _spread to. Far from its start the model says little about them."""
        square, *size = self._spread()
        far = math.log(REACH)
        return [(square / REACH, REACH * square + LEAST_REACH)] + [(max(math.log(LEAST_SIZE), x - far), min(math.log(MOST_SIZE), x + far)) for x in size]

    # ---- the step
    def _band_slopes(self):
        """Returns the derivatives of the model's resolution matrix with respect to the pulse's unknowns. The kernel's centre moves with them, as it does in the
        model."""
        M, g, out = self.fit.M, self.fit.g, []
        for q, x in self._pulse().items():
            up, down = x + CHANGE, x - CHANGE if q == ZERO else max(x - CHANGE, 0.0)
            out.append(M.band_matrix((M.band(self._with_pulse(g, {q: up})) - M.band(self._with_pulse(g, {q: down}))) / (up - down)))
        return out

    def _system(self):
        """Returns the Gauss-Newton system of the data loss and the spectral penalties at the fit's state: the curvature, the gradient, the numbers of the metal's
        global parameters, and the data loss. The unknowns are these parameters, those of the pulse, and those of the metal's own spread."""
        fit, M = self.fit, self.fit.M
        metal = [i for i in compiled_fit.free_globals(fit) if not M.res_sl[0] <= i < M.res_sl[1]]
        if not self.fast.covers(metal):
            raise ValueError('PulseStep: the compiled passes have no derivative for some of the global parameters that this fit moves')
        H, g, loss = self.fast.pulse_system(metal, self._band_slopes())
        n, k = len(g), len(metal)
        unit = torch.ones(n, dtype=H.dtype, device=H.device)
        unit[k + len(self.places)] = SPREAD_UNIT                           # the passes give this derivative per unit of strain squared
        H, g = H * unit[:, None] * unit, g * unit
        with torch.enable_grad():
            pull, stiff = fit.penalty_system(metal)
        g[:k] += pull
        H[:k, :k] += stiff
        return H, g, metal, float(loss)

    @torch.no_grad()
    def step(self):
        """Moves the unknowns once by a damped Gauss-Newton step that lowers the objective. Returns the decrease of the objective, or zero when no step was
        taken."""
        tf, fit, M, strain = self.tf, self.fit, self.fit.M, self.strain
        tf.refresh_spread()
        tf._sync_if_needed()
        if fit.eps_sd is None:
            raise ValueError("PulseStep needs a fit with the edges' spread (TomoFit.edge_spread)")
        k, before = len(self.places), self._spread()
        own = k + len(before)                                              # the unknowns after the metal's
        H, g, metal, data0 = self._system()
        on = dict(dtype=torch.float64, device=fit.device)
        metal, pulse = torch.as_tensor(metal, device=fit.device), self._pulse()
        x = torch.cat([fit.g[metal].double(), torch.tensor([*pulse.values(), *before], **on)])
        reach = [self._pulse_reach(q, v) for q, v in pulse.items()] + self._spread_reach()
        low, high = (torch.cat([bound[metal].double(), torch.tensor([r[side] for r in reach], **on)]) for side, bound in enumerate((M.lb, M.ub)))
        spread, own_square, start = fit.eps_sd, strain.microstrain ** 2, data0 + float(fit.penalties())

        def put(d):
            """Sets the fit to the state after the step d but for its global parameters. Returns these, the data loss and the objective."""
            y = torch.minimum(torch.maximum(x + d, low), high)
            new = fit.g.clone()
            new[metal] = y[:-own].to(new.dtype)
            new = self._with_pulse(new, dict(zip(self.places, y[-own:].tolist())))
            self._set_spread(y[k - own:].tolist())
            fit.eps_sd = ((spread.double() ** 2 - own_square + strain.microstrain ** 2).clamp_min(0).sqrt() * (fit.W > 0)).to(spread.dtype)
            data = float(fit.data_loss(new))
            return new, data, data + float(fit.penalties(new))
        held = range(len(metal), len(metal) + len(PULSE)) if self.hold_pulse else ()
        free = torch.tensor([i for i in range(len(g)) if i not in held], device=fit.device)
        damping, taken, expected, value = self.damping, False, 0.0, start
        for tries in range(1, TRIES + 1):
            d = torch.zeros(len(g), **on)
            d[free] = torch.as_tensor(bounded_step(H[free][:, free], g[free], (low - x)[free], (high - x)[free], damping), **on)
            expected = float(-(g @ d) - 0.5 * d @ H @ d)
            if not math.isfinite(expected):
                warnings.warn("The pulse step's equations have no finite solution. So the pulse, the microstrain and the spectrum stay as they are in this "
                              'iteration, and the fit goes on. If it recurs, look for the step before it that made a state without a finite loss.')
                break
            if expected < SETTLED:
                break
            new, data, value = put(d)
            taken = value < start
            if taken:
                break
            damping *= MORE_DAMPING
        self.damping = max(damping / MORE_DAMPING, LEAST_DAMPING) if taken else DAMPING
        if taken:
            fit.g = new
            self._hold(new)
            tf._mark_synced()
            fit.remember_data_loss(data)
            band_slopes(fit)
        else:
            fit.eps_sd = spread
            self._set_spread(before)
            fit._data_memo = None
        self.last = dict(taken=taken, tries=tries, expected=expected, error=self._errors(H, free, own) if math.isfinite(expected) else None, **self.values())
        return start - value if taken else 0.0

    def _hold(self, g):
        """Makes the fit's other steps hold the pulse of the global parameters g."""
        M = self.fit.M
        for q in self.places:
            M.lb[M.res_sl[0] + q] = M.ub[M.res_sl[0] + q] = g[M.res_sl[0] + q]

    def _errors(self, H, free, own):
        """Returns the standard errors that the counting noise leaves in the numbers of values()."""
        noise = torch.zeros(len(H), dtype=torch.float64, device=H.device)
        noise[free] = (torch.linalg.pinv(H[free][:, free], hermitian=True).diagonal().clamp_min(0) * float(getattr(self.fit, 'dispersion', 1.0))).sqrt()
        noise = noise[-own:].tolist()

        def of_root(square, off):
            """Returns the error of a square's root."""
            return off / (2 * max(square, off) ** 0.5) if max(square, off) > 0 else 0.0
        now, k = self._pulse(), len(self.places)
        out = {name: UNIT[q] * of_root(now[q], off) for (name, q), off in zip(PULSE.items(), noise)}
        if ZERO in self.places:
            out['axis_zero'] = UNIT[ZERO] * noise[k - 1]
        out['microstrain'] = SPREAD_UNIT ** 0.5 * of_root(self._spread()[0], noise[k])
        if self.strain.crystallites is not None:
            out['crystallites'] = self.strain.crystallites.size * noise[k + 1]
        return out

    def values(self):
        """Returns the pulse's parameters (in the units of Hybrid2.band), the microstrain, and the crystallites' size in angstrom when the strain has them."""
        first = self.fit.M.res_sl[0]
        out = {name: float(self.fit.g[first + q]) for name, q in [*PULSE.items()] + [('axis_zero', ZERO)] * (ZERO in self.places)}
        out['microstrain'] = self.strain.microstrain
        return out if self.strain.crystallites is None else dict(out, crystallites=self.strain.crystallites.size)

    # ---- a new tail
    def tail_died(self):
        """Returns whether the pulse has lost its tail: the tail has no size, or it starts beyond the fit's longest wavelength. The data then have no slope that
        could bring it back, and search() looks for a new one."""
        value = self.values()
        return value['tail'] < DEAD * UNIT[PULSE['tail']] or value['storage_from'] >= float(self.fit.M.lam.max())

    def _state(self):
        return self.fit.g.clone(), self.fit.eps_sd, self._spread(), self.damping

    def _put(self, state):
        fit = self.fit
        g, fit.eps_sd, spread, self.damping = state
        self._set_spread(spread)
        fit.g = g.clone()
        self._hold(fit.g)
        fit._data_memo = None
        self.tf._mark_synced()
        band_slopes(fit)

    @torch.no_grad()
    def search(self):
        """Looks for a better pulse with a new tail, which starts at each of NEW_TAILS and takes NEW_STEPS steps from there. The fit keeps the state with the
        lowest objective, the present one included. Returns the decrease of the objective, or zero when the present pulse stays."""
        if self.hold_pulse:
            return 0.0
        fit, first = self.fit, self.fit.M.res_sl[0]

        def objective():
            return float(fit.data_loss(fit.g)) + float(fit.penalties(fit.g))
        self.tf.refresh_spread()
        self.tf._sync_if_needed()
        old, shortest, longest = self._state(), float(fit.M.lam.min()), float(fit.M.lam.max())
        start = objective()
        best, found = start, old
        for share in NEW_TAILS:
            g = old[0].clone()
            g[first + PULSE['storage_from']] = shortest + share * (longest - shortest)
            for name in ('gauss', 'slowing_down', 'tail'):                 # without a tail the other widths take its place, and from there the steps lose it again
                g[first + PULSE[name]] = NEW_SIZE * UNIT[PULSE[name]]
            self._put((g, *old[1:3], DAMPING))
            for _ in range(NEW_STEPS):
                if not self.step():
                    break
            value = objective()
            if value < best - SETTLED:
                best, found = value, self._state()
        self._put(found)
        return start - best
