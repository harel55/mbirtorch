"""The light of the neutrons that scatter inside the sample, as a part of a tomographic strain fit's model.

The transmission's model counts every scattered neutron as lost. Just below a Bragg edge many of them still reach the detector (nvrtc_scatter).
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

The light also depends on the distance from the sample to the detector. The fit finds that distance: it is one more unknown of the volume step."""
import math
import time

import numpy as np
import torch

from . import compiled_fit
from .balanced_strain import full_fraction
from .nvrtc_scatter import ScatteredLight

AIR = 0.05                            # a pixel whose attenuation is below this share of the longest path's in its view sees only air
LONGEST = 0.99                        # the share of a view's pixels whose attenuation is at most the longest path's
FILL_LEAST = 0.02                     # a voxel with a smaller share of metal does not scatter
ROWS = 32                             # the light is computed on ROWS x ROWS squares that cover the detector
REFERENCE = 12                        # launches of nvrtc_scatter.BATCH neutrons per view for the accurate light. Every other time two launches are
                                      # made
EVERY = 3                             # iterations from one computation of the light to the next, at least
NEAR = 0.05                           # the first accurate light is made once the strain moves by less than this share of its own size from one light
                                      # to the next
CLOSE = 0.08                          # ... and again when the strain is further than this share away from the state that it was made for, and moves
                                      # by less than it
SETTLED = 0.02                        # the light is not computed again while the strain has moved by less than this share
TEXTURE_UE = 30.0                     # a change of the mean texture's coefficients by 1 (the root of the sum of their squares) counts as a strain of
                                      # this many microstrain
DISTANCE_UE = 130.0                   # ... and a change of the distance's logarithm by 1 as this many
DISTANCE_STEP = 0.05                  # the relative change of the distance that gives the light's slope
DISTANCE_REACH = 1.25                 # one volume step changes the distance by at most this factor
WITHOUT_LIGHT = 'mean', 'ray_loss', 'ray_jacobian'     # the passes of the package's fit (FitB) that compute the model, and do not know the light
SEED = 20261226                       # the first two launches draw the same neutrons every time, so their noise cancels in the change of the light
SEEDS_PER_LAUNCH, LAUNCHES_PER_SERIES = 1000, 100      # so many seeds lie between two launches of a view, and so many launches between two series
SURE = 2.0                            # a pattern counts as light when its eigenvalue is this many times as large as the noise makes them
                                      # (shared_patterns)
SOLID = 0.5                           # a voxel filled more than this counts for the strain's size


def shared_patterns(A, B):
    """Joins two independent estimates A and B (places, bins) of the same light, or of the same change of the light, into their mean with less noise.

    Each bin is first divided by its noise. In the product of A and B the light's own patterns over the bins then stand out, and noise makes
    eigenvalues of both signs. The patterns whose eigenvalue is above SURE times the size of the most negative one are kept, and the rest of the mean
    is dropped. When A and B hold only noise, nothing is kept."""
    noise = (0.5 * (A - B).double().pow(2).mean(0)).sqrt()
    weight = 1 / noise.clamp_min(1e-6 * float(noise.max()) + 1e-30)
    both = ((A * weight.float()).T @ (B * weight.float())).double()
    values, vectors = torch.linalg.eigh(0.5 * (both + both.T))
    keep = vectors[:, values > -SURE * values[0]]
    onto = ((weight[:, None] * keep) @ (keep / weight[:, None]).T).float()
    return 0.5 * (A + B) @ onto


def refused(name):
    """Returns a function that takes the place of the pass name of a fit whose model holds the light. It stops the run, because that pass would leave
    the light out."""
    def refuse(*args, **options):
        raise RuntimeError(f"FitB.{name} does not know the light of the scattered neutrons, which is a part of this fit's model. "
                           'nvrtc_spectra.FastSpectra has passes that know it.')
    return refuse


def sees_air(data, views):
    """Returns which pixels see only air. data holds the transmissions (pixels of all views, bins). Views without data have none."""
    path = -torch.nan_to_num(data.float()).mean(1).clamp_min(torch.finfo(torch.float32).tiny).log().reshape(views, -1)
    return (path < AIR * torch.quantile(path, LONGEST, dim=1, keepdim=True)).reshape(-1)


class AddedLight:
    """Light that falls on the detector besides what the sample transmits, as nvrtc_spectra.FastSpectra.added.

    The detector sees the transmission t and the light L. The data are the neutrons over the open beam, whose level comes from the air beside the
    sample, and the air holds the light too. So the model of the data is (t + L) / (1 + A), where A is the mean of L over a view's air. The light is
    known on rows x rows squares that cover the detector, and it is interpolated between their centres.

    at holds the logarithm of the distance from the sample to the detector, one for each series, or a single one that all series share. put() gives
    the light at one state of it and the light's slope. Between two calls the light follows at along that slope. With free False the distance is not
    an unknown of the fit."""

    def __init__(self, air, views, side, rows, distances, free, device):
        """air (views x side x side) is True for the detector's pixels that see only air. views holds the number of views of each series."""
        self.side, self.rows, self.free = side, rows, free
        self.series = torch.repeat_interleave(torch.arange(len(views), device=device), torch.tensor(views, device=device))
        self.at = torch.tensor(distances, dtype=torch.float64, device=device).log()
        place = ((torch.arange(side, dtype=torch.float64, device=device) + 0.5) * rows / side - 0.5).clamp(0, rows - 1)
        low = place.floor().clamp(max=max(rows - 2, 0)).long()
        self.near = torch.stack([low, (low + 1).clamp(max=rows - 1)]), torch.stack([1 - (place - low), place - low]).float()           # each pixel's
                                                                                                                                       # two squares
                                                                                                                                       # along an
                                                                                                                                       # axis, and
                                                                                                                                       # their
                                                                                                                                       # weights
        weight = torch.zeros(side, rows, dtype=torch.float64, device=device).scatter_add_(1, self.near[0].T, self.near[1].T.double())
        air = air.to(device).view(-1, side, side).double()
        self.of_air = torch.einsum('vrc,ri,cj->vij', air, weight, weight).flatten(1) / air.sum((1, 2)).clamp_min(1)[:, None]            # what each
                                                                                                                                        # square
                                                                                                                                        # counts in
                                                                                                                                        # the mean
                                                                                                                                        # over a
                                                                                                                                        # view's air
        self.of_air = self.of_air.float()

    @property
    def unknowns(self):
        """How many numbers of the light the fit finds."""
        return len(self.at) if self.free else 0

    def distances(self):
        """The distance of each series in cm, as a list. It has one entry when all series share it."""
        return self.at.exp().tolist()

    def put(self, light, slope):
        """Sets the light (views x rows x rows, bins) at the present distances, and its derivative with respect to the logarithm of the distance
        (None without unknowns)."""
        self.made_at, self.made, self.slope = self.at.clone(), light, slope
        self.air = self._over_air(light)
        self.air_slope = None if slope is None else self._over_air(slope)
        self.move(self.at)

    def _over_air(self, light):
        """The mean of the light over each view's air (views, bins)."""
        return torch.bmm(self.of_air[:, None], light.view(len(self.of_air), self.rows ** 2, -1))[:, 0]

    def move(self, at):
        """Sets the logarithms of the distances, and moves the light with them."""
        self.at = at
        self.now, air = self.made, self.air
        if self.slope is not None and not torch.equal(at, self.made_at):
            by = (at - self.made_at).float()
            by = by[self.series] if len(by) > 1 else by.expand(len(self.series))
            self.now = self.made + self.slope * by.repeat_interleave(self.rows ** 2)[:, None]
            air = self.air + self.air_slope * by[:, None]
        self.level = 1 / (1 + air)

    def after(self, step):
        """The logarithms of the distances after a step of them, which is cut to DISTANCE_REACH."""
        return self.at + step.to(self.at.dtype).clamp(-math.log(DISTANCE_REACH), math.log(DISTANCE_REACH))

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
        """The derivatives of the model seen (n, bins) with respect to the unknowns (n, unknowns, bins)."""
        pixels = pixels.long()
        view = pixels // self.side ** 2
        by = self.share(pixels) * (self._over_pixels(self.slope, pixels) - seen * self.air_slope[view])
        if self.unknowns == 1:
            return by[:, None]
        return by[:, None] * torch.nn.functional.one_hot(self.series[view], self.unknowns)[:, :, None]


class ScatterTerm:
    """The scattered light of the fit that strain (balanced_strain.BalancedStrain) belongs to. The fit needs the compiled passes
    (compiled_fit.install). Make it before the first iteration, and call refresh() when due() says so.

    distances holds each series' distance from the rotation axis to the detector in cm, or one that all series share. With free, the fit finds them
    from there on. voxel is the voxels' width in cm, and flight the way from the neutrons' source to the detector in cm. absorption is the metal's
    absorption coefficient per cm and per angstrom of wavelength (0.121 for iron). It separates the scattering that is even in all directions from
    the rest of the smooth attenuation. rows and launches set the accurate light's squares and neutrons. from_fit says that the fit starts from a
    finished one, so the first light is already an accurate one. seed chooses the random numbers."""

    def __init__(self, strain, distances, voxel, flight, absorption, rows=ROWS, launches=REFERENCE, from_fit=False, free=True, seed=SEED):
        tf = strain.tf
        if compiled_fit.passes(tf) is None:
            raise ValueError("the scattered light is a part of the compiled passes' model, so it needs a fit that takes them (compiled_fit.install)")
        if launches < 4:
            raise ValueError('the accurate scattered light needs at least 4 launches')
        self.strain, self.tf, self.seed, self.launches, self.from_fit = strain, tf, int(seed), int(launches), from_fit
        self.voxel, self.flight, self.absorption = float(voxel), float(flight), float(absorption) * float(voxel)
        parts = tf.proj._mp.parts
        self.views, self.side = [len(p.angles) for _, p in parts], int(tf.proj._mp.n)
        self.rows = min(rows, self.side)
        if len(distances) not in (1, len(parts)):
            raise ValueError(f'the scattered light needs one distance or {len(parts)}, not {len(distances)}')
        data = tf.fit._T
        if data.shape[0] != sum(self.views) * self.side ** 2:
            raise ValueError(f'{data.shape[0]} rows of data are not {sum(self.views)} views of {self.side} x {self.side} pixels')
        for name in WITHOUT_LIGHT:
            setattr(tf.fit, name, refused(name))
        self.added = AddedLight(sees_air(data, sum(self.views)), self.views, self.side, self.rows, distances, free, tf.fit.device)
        self.textured = getattr(tf, 'Tx', None) is not None
        self.light, self.at, self.state = None, None, None                 # the light in use, its iteration, and the state it was made from
                                                                           # (state_now)
        self.base, self.base_pair, self.base_state = None, None, None      # the accurate light, its first two launches, and the state they were made
                                                                           # from

    def metal(self, full):
        """The solid metal as the fit has it, for nvrtc_scatter.ScatteredLight. full is the fit's value of a full voxel."""
        M, g = self.tf.fit.M, self.tf.fit.g.detach().double()
        part, own = M.mats[0], M.slices[0]
        first, last = own['h']
        edges = 2 * float(g[own['a']]) / part['ns'].cpu().numpy() ** 0.5
        jumps = full * g[first:last].cpu().numpy() * (edges / M.lam_ref) ** 2
        smooth = g.clone()
        smooth[first:last] = 0
        rest = full * M.spectra(smooth)[0].double().cpu().numpy()
        one = np.ones(len(edges))
        response = np.stack([part['alpha'].cpu().numpy() if 'alpha' in part else one, part['beta'].cpu().numpy() if 'beta' in part else 0 * one], 1)
        return dict(edges=edges, jumps=jumps, response=response, rest=rest, even=np.clip(rest - self.absorption * M.lamf.cpu().numpy(), 0, None))

    def mean_texture(self):
        """The coefficients of the fit's texture averaged over the metal, or None when the fit has no texture in each voxel."""
        if not self.textured:
            return None
        V = self.tf.V[..., 0].detach().double()
        texture = self.tf.texture_fine(self.tf.Tx[..., 0, :].detach())
        return (V[..., None] * texture.double()).sum((0, 1, 2)) / V.sum()

    def heights(self, view, texture):
        """The factor of every edge's height in one view (edges, fine wavelengths) for a sample with the given mean texture, and with the extinction
        of the compiled passes."""
        M, g = self.tf.fit.M, self.tf.fit.g.detach()
        factor = M.texture_factor_rays(g, 0, torch.tensor([view], device=M.dev), texture[None])[0]
        return factor if self.tf.fast.extinction is None else factor * self.tf.fast.kept(g)[0].to(factor.dtype)

    def state_now(self):
        """The state that the light depends on: the voxels' strain (n, n, n, 6), the mean texture, and the logarithms of the distances."""
        return self.strain.centred()[..., 0, :].detach().clone(), self.mean_texture(), self.added.at.clone()

    def moved(self, since):
        """How far the fit has moved from the state since, in microstrain: the strain's change (RMS inside the metal), the texture's change at
        TEXTURE_UE, and the distance's at DISTANCE_UE. It is infinite when since is None."""
        if since is None:
            return float('inf')
        inside = self.tf.V[..., 0] > SOLID * full_fraction(self.tf)
        strain, texture, at = self.state_now()
        far = float(1e6 * (strain - since[0])[inside].pow(2).mean().sqrt()) + DISTANCE_UE * float((at - since[2]).abs().max())
        return far if texture is None else far + TEXTURE_UE * float((texture - since[1]).pow(2).sum().sqrt())

    def strain_size(self):
        """Returns the strain's root mean square inside the metal, in microstrain."""
        inside = self.tf.V[..., 0] > SOLID * full_fraction(self.tf)
        return float(1e6 * self.state_now()[0][inside].pow(2).mean().sqrt())

    def settled(self):
        """Whether the light in use is accurate and belongs to the fit's present state."""
        return self.base is not None and self.moved(self.state) <= SETTLED * self.strain_size()

    def due(self, it):
        """Whether the light has to be computed again before iteration it."""
        return self.at is None or (it - self.at >= EVERY and not self.settled())

    def _views(self, light, band, launches, texture=None, slope=False):
        """The light of every view on the data's bins (views x rows x rows, bins), from the launches with the given numbers. texture is the sample's
        mean texture, or None. With slope, it also returns the light's derivative with respect to the logarithm of the distance, from the same
        neutrons."""
        proj, first, distances = self.tf.proj, 0, self.added.distances()
        out = [torch.zeros(sum(self.views), self.rows ** 2, band.shape[0], device=light.device) for _ in range(1 + slope)]
        for s, count in enumerate(self.views):
            turn, shift = (np.asarray(x) for x in proj._transform(s))
            angles, offset, distance = proj._mp.parts[s][1].angles, float(proj._mp.offsets[s]), distances[s % len(distances)]
            planes = [distance, distance * (1 + DISTANCE_STEP)][:1 + slope]
            for v in range(count):
                factor = None if texture is None else self.heights(first + v, texture).cpu().numpy()
                seeds = [self.seed + SEEDS_PER_LAUNCH * (LAUNCHES_PER_SERIES * s + k) + v for k in launches]
                images = light.view(turn, shift, offset, float(angles[v]), planes, seeds, factor=factor)
                out[0][first + v] = (images[0] @ band.T).flatten(0, 1)
                if slope:
                    out[1][first + v] = ((images[1] - images[0]) @ band.T).flatten(0, 1) / math.log(1 + DISTANCE_STEP)
            first += count
        out = [x.flatten(0, 1) for x in out]
        return out if slope else out[0]

    @torch.no_grad()
    def refresh(self, it):
        """Computes the light from the fit's present state and puts it into the fit's model. Returns a dictionary with what changed, for the log."""
        start = time.time()
        tf, fit = self.tf, self.tf.fit
        M, full = fit.M, float(full_fraction(tf))
        V = tf.V[..., 0].detach().double().cpu().numpy() / full
        now = strain, texture, _ = self.state_now()
        light = ScatteredLight(np.where(V > FILL_LEAST, V, 0), strain, M.lamf.cpu().numpy(), self.voxel, self.flight,
                                self.metal(full), self.strain.one_spread(), self.rows, fit.device)
        band = M.band_matrix(M.band(fit.g), torch.float32)                  # (the data's bins, the fine wavelengths)
        moved, away = self.moved(self.state), self.moved(self.base_state)
        pair, slope = [self._views(light, band, [h], texture, slope=self.added.free) for h in range(2)], None
        if self.added.free:
            slope = shared_patterns(pair[0][1], pair[1][1])
            pair = [x[0] for x in pair]
        size = self.strain_size()
        accurate = away > CLOSE * size and (moved < (NEAR if self.base is None else CLOSE) * size or (self.at is None and self.from_fit))
        old = self.light
        if accurate:
            half = self.launches // 2
            whole = [(pair[h] + (half - 1) * self._views(light, band, range(2 + h, 2 * half, 2), texture)) / half for h in range(2)]
            self.base, self.base_pair, self.base_state = shared_patterns(*whole), pair, now
            self.light = self.base
        elif self.base is None:
            self.light = shared_patterns(*pair)
        else:
            self.light = self.base + shared_patterns(*(x - p for x, p in zip(pair, self.base_pair)))
        self.state, self.at = now, it
        self.added.put(self.light, slope)
        tf.fast.added = self.added
        fit._data_memo = None                                               # the remembered loss was without this light
        change = None if old is None else float((self.light - old).pow(2).mean().sqrt())
        by_series = self.light.split([count * self.rows ** 2 for count in self.views])
        return dict(it=it, seconds=round(time.time() - start, 1), launches=self.launches if accurate else 2, accurate=self.base is not None,
                    moved_ue=moved if math.isfinite(moved) else None,
                    mean=[float(x.mean()) for x in by_series], largest=[float(x.max()) for x in by_series], change=change,
                    texture=None if texture is None else float(texture.pow(2).sum().sqrt()), distance_cm=self.added.distances())

    def by_view(self):
        """The light in use averaged over the detector (all views, bins)."""
        return self.added.now.view(sum(self.views), self.rows ** 2, -1).mean(1).cpu().numpy()
