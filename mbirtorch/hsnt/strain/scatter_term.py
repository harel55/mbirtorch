"""The light of the neutrons that scatter inside the sample, as a part of a tomographic strain fit's model.

The transmission's model counts every scattered neutron as lost. Just below a Bragg edge many of them still reach the detector (scatter_cells).
ScatterTerm computes their light from the fit's own volume, strain, spectrum and mounts, and AddedLight holds it for the compiled passes
(nvrtc_spectra.FastSpectra.added). The light depends only a little on the strain. So it is computed again a few times during a fit, and it
settles with the fit.

    compiled_fit.install(tf)
    strain = BalancedStrain(tf, smooth_sd=3e-4)
    ...
    light = ScatterTerm(strain, [6.0], voxel=0.044, flight=2500.0, absorption=0.121)
    for it in range(1, iterations + 1):
        if light.due(it):
            light.refresh(it)
        ...                              # the steps of the fit

The light also depends on the distance from the sample to the detector. The fit finds that distance: it is one more unknown of the volume step. The
unknown is the strength of the light, which is one over the distance squared, because the light is nearly proportional to it."""
import math
import time
import warnings

import numpy as np
import torch

from . import compiled_fit
from .balanced_strain import full_fraction
from .outline import PIXELS_AT_ONCE
from .scatter_cells import CellLight

AIR = 0.05                            # a pixel whose attenuation is below this share of the longest path's in its view sees only air
LONGEST = 0.99                        # the share of a view's pixels whose attenuation is at most the longest path's
FILL_LEAST = 0.02                     # a voxel with a smaller share of metal does not scatter
ROWS = 32                             # the light is computed on ROWS x ROWS squares that cover the detector
EVERY = 3                             # iterations from one computation of the light to the next, at least
SETTLED = 0.02                        # the light is not computed again while the strain has moved by less than this share
TEXTURE_UE = 30.0                     # a change of the mean texture's coefficients by 1 (the root of the sum of their squares) counts as a strain of
                                      # this many microstrain
DISTANCE_UE = 130.0                   # ... and a change of the distance's logarithm by 1 as this many
DISTANCE_SPAN = 1.2                   # the light's slope is taken between the distances divided and multiplied by this factor
DISTANCE_REACH = 1.25                 # one volume step changes the distance by at most this factor
CLEARANCE = 1.1                       # the detector stays at least this many times the sample's radius behind the axis, at the nearest distance of the slope
WITHOUT_LIGHT = 'mean', 'ray_loss', 'ray_jacobian'     # the passes of the package's fit (FitB) that compute the model, and do not know the light
SOLID = 0.5                           # a voxel filled more than this counts for the strain's size


def refused(name):
    """Returns a function that takes the place of the pass name of a fit whose model holds the light. It stops the run, because that pass would leave
    the light out."""
    def refuse(*args, **options):
        raise RuntimeError(f"FitB.{name} does not know the light of the scattered neutrons, which is a part of this fit's model. "
                           'nvrtc_spectra.FastSpectra has passes that know it.')
    return refuse


def sees_air(data, views):
    """Returns which pixels see only air. data holds the transmissions (pixels of all views, bins). Views without data have none."""
    mean = torch.cat([torch.nan_to_num(some.float()).mean(1) for some in data.split(PIXELS_AT_ONCE)])
    path = -mean.clamp_min(torch.finfo(torch.float32).tiny).log().reshape(views, -1)
    longest = torch.stack([torch.quantile(view, LONGEST) for view in path])
    return (path < AIR * longest[:, None]).reshape(-1)


class AddedLight:
    """Light that falls on the detector besides what the sample transmits, as nvrtc_spectra.FastSpectra.added.

    The detector sees the transmission t and the light L. The data are the neutrons over the open beam, whose level comes from the air beside the
    sample, and the air holds the light too. So the model of the data is (t + L) / (1 + A), where A is the mean of L over a view's air. The light is
    known on rows x rows squares that cover the detector, and it is interpolated between their centres.

    at holds the logarithm of the distance from the sample to the detector, one for each series, or a single one that all series share. put() gives
    the light at one state of it and the light's slope. Between two calls the light follows at along that slope. With free False the distance is not
    an unknown of the fit.

    The unknown of the fit is the light's strength, one over the distance squared. The light is nearly proportional to the strength, so the fit still
    feels the strength where the light is weak. slopes() and after() use the strength."""

    def __init__(self, air, views, side, rows, distances, free, device):
        """air (views x side x side) is True for the detector's pixels that see only air. views holds the number of views of each series."""
        self.side, self.rows, self.free = side, rows, free
        self.series = torch.repeat_interleave(torch.arange(len(views), device=device), torch.tensor(views, device=device))
        self.at = torch.tensor(distances, dtype=torch.float64, device=device).log()
        self.least = torch.full_like(self.at, -math.inf)                    # the logarithms of the smallest distances, which ScatterTerm sets
        place = ((torch.arange(side, dtype=torch.float64, device=device) + 0.5) * rows / side - 0.5).clamp(0, rows - 1)
        low = place.floor().clamp(max=max(rows - 2, 0)).long()
        # each pixel's two squares along an axis, and their weights
        self.near = torch.stack([low, (low + 1).clamp(max=rows - 1)]), torch.stack([1 - (place - low), place - low]).float()
        weight = torch.zeros(side, rows, dtype=torch.float64, device=device).scatter_add_(1, self.near[0].T, self.near[1].T.double())
        air = air.to(device).view(-1, side, side).double()
        # what each square counts in the mean over a view's air
        self.of_air = torch.einsum('vrc,ri,cj->vij', air, weight, weight).flatten(1) / air.sum((1, 2)).clamp_min(1)[:, None]
        self.of_air = self.of_air.float()

    @property
    def unknowns(self):
        """How many numbers of the light the fit finds."""
        return len(self.at) if self.free else 0

    def distances(self):
        """The distance of each series in cm, as a list. It has one entry when all series share it."""
        return self.at.exp().tolist()

    @staticmethod
    def strength(at):
        """The strength of the light in cm^-2 at the logarithms of the distances at."""
        return (-2 * at).exp()

    def put(self, light, slope):
        """Sets the light (views x rows x rows, bins) at the present distances, and its derivative with respect to the logarithm of the distance
        (None without unknowns)."""
        self.made_at, self.made, self.slope = self.at.clone(), light, None
        if slope is not None:                                               # the derivative with respect to the strength
            per = (-0.5 / self.strength(self.at)).to(slope.dtype)
            self.slope = slope * self._each_view(per).repeat_interleave(self.rows ** 2)[:, None]
        self.air = self._over_air(light)
        self.air_slope = None if slope is None else self._over_air(self.slope)
        self.move(self.at)

    def _each_view(self, x):
        """The value of every view, from one value for each series or a single one."""
        return x[self.series] if len(x) > 1 else x.expand(len(self.series))

    def _over_air(self, light):
        """The mean of the light over each view's air (views, bins)."""
        return torch.bmm(self.of_air[:, None], light.view(len(self.of_air), self.rows ** 2, -1))[:, 0]

    def move(self, at):
        """Sets the logarithms of the distances, and moves the light with them."""
        self.at = at
        self.now, air = self.made, self.air
        if self.slope is not None and not torch.equal(at, self.made_at):
            by = self._each_view((self.strength(at) - self.strength(self.made_at)).float())
            self.now = self.made + self.slope * by.repeat_interleave(self.rows ** 2)[:, None]
            air = self.air + self.air_slope * by[:, None]
        self.level = 1 / (1 + air)

    def after(self, step):
        """The logarithms of the distances after a step of the strengths. The step is cut to DISTANCE_REACH and ends at the smallest distances."""
        now, most = self.strength(self.at), DISTANCE_REACH ** 2
        new = torch.minimum(torch.maximum(now + step.to(now.dtype), now / most), now * most)
        return torch.maximum(-0.5 * new.log(), self.least)

    def _over_pixels(self, table, pixels):
        """The values of a table (views x rows x rows, bins) at the pixels (n, bins)."""
        view, place, (squares, weights) = pixels // self.side ** 2, pixels % self.side ** 2, self.near
        r, c = place // self.side, place % self.side
        out = 0
        for i in range(2):
            for j in range(2):
                out = out + table[(view * self.rows + squares[i][r]) * self.rows + squares[j][c]] * (weights[i][r] * weights[j][c])[:, None]
        return out

    def light(self, pixels):
        """The light at the pixels (n, bins). A pixel's number counts the rows of the data."""
        return self._over_pixels(self.now, pixels.long())

    def share(self, pixels):
        """What the data hold of one transmitted neutron at the pixels (n, bins): one over the level of the air."""
        return self.level[pixels.long() // self.side ** 2]

    def slopes(self, pixels, seen):
        """The derivatives of the model seen (n, bins) with respect to the strengths of the light (n, unknowns, bins)."""
        pixels = pixels.long()
        view = pixels // self.side ** 2
        by = self.share(pixels) * (self._over_pixels(self.slope, pixels) - seen * self.air_slope[view])
        if self.unknowns == 1:
            return by[:, None]
        return by[:, None] * torch.nn.functional.one_hot(self.series[view], self.unknowns)[:, :, None]


class ScatterTerm:
    """The scattered light of the fit that strain (balanced_strain.BalancedStrain) belongs to. strain may also be the JointStrain of several metals, and
    absorption is then a list with one number for each. The fit needs the compiled passes
    (compiled_fit.install). Make it before the first iteration, and call refresh() when due() says so.

    distances holds each series' distance from the rotation axis to the detector in cm, or one that all series share. With free, the fit finds them
    from there on. voxel is the voxels' width in cm, and flight the way from the neutrons' source to the detector in cm. absorption is the metal's
    absorption coefficient per cm and per angstrom of wavelength (0.121 for iron). It separates the scattering that is even in all directions from
    the rest of the smooth attenuation. rows sets the light's squares."""

    def __init__(self, strain, distances, voxel, flight, absorption, rows=ROWS, free=True):
        self.fits, self.parts = getattr(strain, 'fits', None) or [strain.tf], getattr(strain, 'parts', None) or [strain]     # one for each metal
        tf = self.fits[0]
        if any(compiled_fit.passes(one) is None for one in self.fits):
            raise ValueError("the scattered light is a part of the compiled passes' model, so it needs a fit that takes them (compiled_fit.install)")
        self.strain, self.tf = strain, tf
        self.voxel, self.flight, self.absorption = float(voxel), float(flight), [float(x) * float(voxel) for x in np.atleast_1d(absorption)]
        if len(self.absorption) != len(self.fits):
            raise ValueError(f'the scattered light needs the absorption of {len(self.fits)} metals, not of {len(self.absorption)}')
        parts = tf.proj._mp.parts
        self.views, self.side = [len(p.angles) for _, p in parts], int(tf.proj._mp.n)
        self.rows = min(rows, self.side)
        if len(distances) not in (1, len(parts)):
            raise ValueError(f'the scattered light needs one distance or {len(parts)}, not {len(distances)}')
        data = tf.fit._T
        if data.shape[0] != sum(self.views) * self.side ** 2:
            raise ValueError(f'{data.shape[0]} rows of data are not {sum(self.views)} views of {self.side} x {self.side} pixels')
        for one in self.fits:
            for name in WITHOUT_LIGHT:
                setattr(one.fit, name, refused(name))
        self.added = AddedLight(sees_air(data, sum(self.views)), self.views, self.side, self.rows, distances, free, tf.fit.device)
        self.first = self.added.at.clone()                                     # the logarithms of the distances that the fit starts from
        # the light in use, its iteration, and the state it was made from (state_now)
        self.light, self.at, self.state = None, None, None

    def metal(self, tf, full, absorption):
        """The solid metal as its fit tf has it, for scatter_cells.CellLight. full is the fit's value of a full voxel."""
        M, g = tf.fit.M, tf.fit.g.detach().double()
        part, own = M.mats[0], M.slices[0]
        first, last = own['h']
        edges = 2 * float(g[own['a']]) / part['ns'].cpu().numpy() ** 0.5
        jumps = full * g[first:last].cpu().numpy() * (edges / M.lam_ref) ** 2
        smooth = g.clone()
        smooth[first:last] = 0
        rest = full * M.spectra(smooth)[0].double().cpu().numpy()
        one = np.ones(len(edges))
        response = np.stack([part['alpha'].cpu().numpy() if 'alpha' in part else one, part['beta'].cpu().numpy() if 'beta' in part else 0 * one], 1)
        return dict(edges=edges, jumps=jumps, response=response, rest=rest, even=np.clip(rest - absorption * M.lamf.cpu().numpy(), 0, None))

    @staticmethod
    def mean_texture(tf):
        """The coefficients of the texture of the fit tf averaged over its metal, or None when the fit has no texture in each voxel."""
        if getattr(tf, 'Tx', None) is None:
            return None
        V = tf.V[..., 0].detach().double()
        metal = tf._texture_coarse(V[..., None])                               # the metal in each of the texture's blocks
        return (metal * tf.Tx[..., 0, :].detach()).sum((0, 1, 2)) / V.sum()

    @staticmethod
    def heights(tf, view, texture):
        """The factor of every edge's height in one view (edges, fine wavelengths) for the metal of the fit tf with the given mean texture, and with the
        extinction of the compiled passes."""
        M, g = tf.fit.M, tf.fit.g.detach()
        factor = M.texture_factor_rays(g, 0, torch.tensor([view], device=M.dev), texture[None])[0]
        return factor if tf.fast.extinction is None else factor * tf.fast.kept(g)[0].to(factor.dtype)

    def state_now(self):
        """The state that the light depends on: the voxels' strain (n, n, n, metals, 6), a list of the metals' mean textures, and the logarithms of the
        distances."""
        return torch.cat([part.centred() for part in self.parts], -2).detach(), [self.mean_texture(tf) for tf in self.fits], self.added.at.clone()

    def _inside(self):
        """Returns which voxels hold mostly each metal (n, n, n, metals)."""
        return torch.stack([tf.V[..., 0] > SOLID * full_fraction(tf) for tf in self.fits], -1)

    def moved(self, since):
        """How far the fit has moved from the state since, in microstrain: the strain's change (RMS inside the metal), the texture's change at
        TEXTURE_UE, and the distance's at DISTANCE_UE. A light that is weaker than at the distance that the fit started from changes the strain less, so the change of
        its distance counts for less. The result is infinite when since is None."""
        if since is None:
            return float('inf')
        inside = self._inside()
        strain, textures, at = self.state_now()
        far = float(1e6 * (strain - since[0].to(strain.device))[inside].pow(2).mean().sqrt()) + DISTANCE_UE * float(self._distance_change(at, since[2]).max())
        turned = [float((now - old).pow(2).sum().sqrt()) for now, old in zip(textures, since[1]) if now is not None]
        return far + TEXTURE_UE * max(turned, default=0.0)

    def _distance_change(self, at, old):
        """The change from the logarithms of the distances old to at, times the light's strength over its strength at the first distances, if that is below 1."""
        weaker = (self.added.strength(torch.minimum(at, old)) / self.added.strength(self.first)).clamp(max=1)
        return (at - old).abs() * weaker

    def strain_size(self):
        """Returns the strain's root mean square inside the metal, in microstrain."""
        inside = self._inside()
        return float(1e6 * self.state_now()[0][inside].pow(2).mean().sqrt())

    def settled(self):
        """Whether the light in use belongs to the fit's present state."""
        return self.light is not None and self.moved(self.state) <= SETTLED * self.strain_size()

    def due(self, it):
        """Whether the light has to be computed again before iteration it."""
        return self.at is None or (it - self.at >= EVERY and not self.settled())

    def _clear(self, light):
        """Keeps the detector behind the sample, whose size light (a CellLight) knows. A distance below the smallest one is set to it, with a warning."""
        added, radii = self.added, [light.radius(*(np.asarray(x) for x in self.tf.proj._transform(s))) for s in range(len(self.views))]
        least = [max(radii[k::len(added.at)]) if len(added.at) > 1 else max(radii) for k in range(len(added.at))]
        added.least = (added.at.new_tensor(least) * CLEARANCE * DISTANCE_SPAN).log()
        if bool((added.at < added.least).any()):
            warnings.warn(f'The distance to the detector, {min(added.distances()):.3g} cm, is too small for this sample, and the scattered light is computed for '
                          f'{float(added.least.max().exp()):.3g} cm. Check the distance, the voxel size and the shape of the volume.')
            added.at = torch.maximum(added.at, added.least)

    def _views(self, light, band, textures):
        """The light of every view on the data's bins (views x rows x rows, bins), and its derivative with respect to the logarithm of the distance.
        light is a CellLight, and textures holds each metal's mean texture, or None."""
        proj, first, distances, lights, slopes = self.tf.proj, 0, self.added.distances(), [], []
        for s, count in enumerate(self.views):
            turn, shift = (np.asarray(x) for x in proj._transform(s))
            angles, offset, distance = proj._mp.parts[s][1].angles, float(proj._mp.offsets[s]), distances[s % len(distances)]
            for v in range(first, first + count):
                factor = [None if texture is None else self.heights(tf, v, texture) for tf, texture in zip(self.fits, textures)]
                seen, slope = light.view(turn, shift, offset, float(angles[v - first]), distance, DISTANCE_SPAN, key=v, factor=factor)
                lights.append((seen @ band.T).flatten(0, 1))
                slopes.append((slope @ band.T).flatten(0, 1))
            first += count
        return torch.cat(lights), torch.cat(slopes)

    @staticmethod
    def _joined(V, strain, metals, spreads, textures):
        """Returns the sample that the pieces of one metal (pieces.split_pieces) form together, as one metal: its volume fractions, strain, metal, spread and mean
        texture. Every value is the mean over the pieces, weighted by their metal. CellLight divides each metal into cells of its own, so the light would otherwise
        depend on how the sample is divided into pieces."""
        whole, each = V.sum(-1, keepdims=True), V.sum((0, 1, 2)) / V.sum()
        share = torch.as_tensor(V / np.maximum(whole, FILL_LEAST), device=strain.device, dtype=strain.dtype)
        mean = lambda values: sum(float(w) * x for w, x in zip(each, values))
        metal = {name: mean([one[name] for one in metals]) for name in metals[0]}
        return whole, (strain * share[..., None]).sum(-2, keepdim=True), [metal], [mean(spreads)], [None if textures[0] is None else mean(textures)]

    @torch.no_grad()
    def refresh(self, it):
        """Computes the light from the fit's present state and puts it into the fit's model. Returns a dictionary with what changed, for the log."""
        start = time.time()
        tf, fit = self.tf, self.tf.fit
        M, full = fit.M, [float(full_fraction(one)) for one in self.fits]
        V = np.concatenate([one.V.detach().double().cpu().numpy() / f for one, f in zip(self.fits, full)], -1)
        strain, textures, _ = self.state_now()
        metals = [self.metal(one, f, a) for one, f, a in zip(self.fits, full, self.absorption)]
        spreads, seen = [part.one_spread() for part in self.parts], textures
        if all(getattr(one, 'is_piece', False) for one in self.fits):
            V, joined, metals, spreads, seen = self._joined(V, strain, metals, spreads, textures)
        else:
            joined = strain
        light = CellLight(np.where(V > FILL_LEAST, V, 0), joined, M.lamf.cpu().numpy(), self.voxel, self.flight, metals, spreads, self.rows, device=fit.device)
        self._clear(light)
        now = strain, textures, self.added.at.clone()
        moved, old = self.moved(self.state), self.light
        self.light, slope = self._views(light, M.band_matrix(M.band(fit.g), torch.float32), seen)      # the matrix has (the data's bins, the fine wavelengths)
        self.state, self.at = (now[0].cpu(), *now[1:]), it         # the strain is as large as the fit's own, and it is read once per iteration
        self.added.put(self.light, slope if self.added.free else None)
        for one in self.fits:
            one.fast.added = self.added
            one.fit._data_memo = None                                       # the remembered loss was without this light
        change = None if old is None else float((self.light - old).pow(2).mean().sqrt())
        by_series = self.light.split([count * self.rows ** 2 for count in self.views])
        return dict(it=it, seconds=round(time.time() - start, 1), moved_ue=moved if math.isfinite(moved) else None,
                    mean=[float(x.mean()) for x in by_series], largest=[float(x.max()) for x in by_series], change=change,
                    texture=[None if x is None else float(x.pow(2).sum().sqrt()) for x in textures], distance_cm=self.added.distances())

    def by_view(self):
        """The light in use averaged over the detector (all views, bins)."""
        return self.added.now.view(sum(self.views), self.rows ** 2, -1).mean(1).cpu().numpy()
