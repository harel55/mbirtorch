"""Measure the noise of the counts on the rays that miss the sample.

Rays through air see only the open beam, so their transmission is 1 up to noise, and the model has nothing to get
wrong there. measure_noise finds those rays and returns two numbers for a fit:

- the dispersion: the variance of the transmission relative to Poisson counts at the given dose. Binned detector
  pixels whose counts are correlated within the bin, or counts corrected for detector dead time, have a dispersion
  above 1. A fit should use the dose divided by the dispersion, so that its loss has the scale of Poisson counts.
- the inflation: the variance of a sum over many pixels relative to the sum of their variances, from the correlation
  of the noise between neighbouring pixels (1 for independent pixels). The contamination thresholds use it.

tomo.warmup does both with noise='measure'. normalize_views corrects each view's exposure from its air rays.
"""
import numpy as np
import torch

from ._dist import all_sum, all_sum_float

MAX_OFFSET = 3          # neighbour offsets (pixels) up to which the correlation is measured
AIR_MARGIN = 2          # air rays lie at least this many pixels from any ray that sees the sample
NOISE_SIGMAS = 3.0      # a ray sees the sample if its mean transmission is this many standard errors low
AIR_QUANTILE = 0.9      # the open-beam level is the median of the rays above this quantile of mean transmission
SIGNIFICANCE = 3.0      # a correlation enters the inflation if it is this many standard errors from zero
CHUNK = 4096            # rays per chunk
VIEW_OUTLIER = 5.0      # a view's level is flagged when it is this many robust spreads from the median level
DISPERSION_BLOCK = 64   # adjacent bin pairs averaged for the per-bin dispersion
SPAN_FACTOR = 4         # _rows copies a block of T whole when the block holds at most this many rays per ray it needs.
GAIN_DEGREE = 2         # correct_view_gains: the gain map's polynomial degree (total degree in the two detector axes)
GAIN_MIN_AIR = 0.05     # ... a view's gain is fitted only when air covers at least this share of its pixels
GAIN_AIR_PER_TERM = 20  # ... and holds at least this many air pixels per polynomial term
GAIN_PASSES = 2         # ... the air rays are found again on the corrected transmission this many times
GAIN_AIR_START = 0.9    # ... in the first pass, a ray is air when its mean transmission is above this share of its image's
                        #     bright level (AIR_QUANTILE), at AIR_MARGIN pixels from any ray below it
GAIN_AIR_TOL = 0.02     # ... in the later passes, when its corrected mean transmission is within this of 1, at AIR_MARGIN
                        #     pixels from any ray outside it


def _device(T, device):
    """_device returns the device on which a function of this module computes. It is device, or T's own device when
    device is None. A GPU without an index becomes the current GPU with its index."""
    from .model import _compute_device
    return T.device if device is None else _compute_device(device)


def _rows(T, rows, dev):
    """_rows returns the rows of T (a slice or an index tensor) as a tensor on dev. T may be kept on another device,
    such as in host memory. Then _rows copies the contiguous block of T from the first to the last of the rows, and it
    gathers the rows on dev. When that block holds more than SPAN_FACTOR rays per ray needed, _rows instead gathers
    the rows where T is kept and copies only them. Both ways give the same values."""
    if torch.is_tensor(rows):
        if T.device != dev and rows.numel():
            lo, hi = int(rows.min()), int(rows.max()) + 1
            if hi - lo <= SPAN_FACTOR * rows.numel():
                return T[lo:hi].to(dev, non_blocking=True)[rows.to(dev) - lo]
        rows = rows.to(T.device)
    return T[rows].to(dev)


def _tile_slices(shape, tiles):
    """The (rows, channels) slices of each detector tile: the image split into tiles[0] x tiles[1] equal parts."""
    rs = np.linspace(0, shape[1], tiles[0] + 1).astype(int); cs = np.linspace(0, shape[2], tiles[1] + 1).astype(int)
    return [(slice(r0, r1), slice(c0, c1)) for r0, r1 in zip(rs[:-1], rs[1:]) for c0, c1 in zip(cs[:-1], cs[1:])]


def air_rays(T, shape, excluded=None, tiles=(1, 1), device=None):
    """The rays that see only the open beam: True where a ray's mean transmission is within NOISE_SIGMAS standard
    errors of its image's open-beam level and the ray lies AIR_MARGIN pixels from any ray that falls short. T (rays,
    bins); shape (images, rows, channels), the rays' layout (one image per view); excluded (rays,) bool marks rays to
    leave out, such as those through a sample holder. The standard errors come from each ray's own differences between
    adjacent bins, so no noise level is assumed. The level is each image's own (its exposure may differ from the
    others'), and with tiles (rows, channels) each detector tile's own (a detector made of several sensors, such as a
    2 x 2 Timepix array, has a gain per sensor), from its brightest rays: at least 1 - AIR_QUANTILE of each image (or
    tile) must be air.
    device is where the sums are computed. The default, None, uses T's device. When T is kept in host memory, the
    caller can give a GPU, and each chunk of rays is then copied to it."""
    P, K = T.shape
    dev = _device(T, device)
    mt = torch.empty(P, dtype=torch.float64, device=dev); se = torch.empty_like(mt)
    for s in range(0, P, CHUNK):
        x = T[s:s + CHUNK].to(dev).double()
        mt[s:s + CHUNK] = x.mean(1)
        se[s:s + CHUNK] = torch.sqrt((x.diff(dim=1) ** 2).sum(1) / 2) / K
    return air_rays_from_means(mt.cpu().numpy(), se.cpu().numpy(), shape, excluded, tiles)


def air_rays_from_means(mt, se, shape, excluded=None, tiles=(1, 1)):
    """air_rays from each ray's mean transmission over the bins mt (rays,) and its standard error se (rays,): the root
    of half the sum of squared differences between adjacent bins, over the number of bins. Use it when these were
    computed in advance (for example by a cache builder), so that T need not be read; air_rays computes them from T."""
    from scipy import ndimage as nd
    mt, se = np.asarray(mt, np.float64).reshape(shape), np.asarray(se, np.float64).reshape(shape)
    sample = np.zeros(shape, bool)
    for rs, cs in _tile_slices(shape, tiles):                                      # each image's and tile's open beam
        m_, e_ = mt[:, rs, cs].reshape(shape[0], -1), se[:, rs, cs].reshape(shape[0], -1)
        bright = m_ > np.quantile(m_, AIR_QUANTILE, axis=1, keepdims=True) - NOISE_SIGMAS * np.median(e_, axis=1, keepdims=True)
        level = np.array([np.median(a_[b_]) for a_, b_ in zip(m_, bright)])[:, None]
        sample[:, rs, cs] = (m_ < level - NOISE_SIGMAS * e_).reshape(shape[0], rs.stop - rs.start, cs.stop - cs.start)
    sample = nd.binary_dilation(sample, structure=np.ones((1, 3, 3), bool), iterations=AIR_MARGIN)
    air = ~sample.reshape(-1)
    if excluded is not None:
        air &= ~np.asarray(excluded.cpu() if torch.is_tensor(excluded) else excluded, bool)
    return air


def noise_statistics(T, d, air, shape, device=None):
    """The dispersion, the noise correlation per neighbour offset and the inflation of the transmission T (rays,
    bins) at dose d (bins,), measured on the rays where air (rays,) is True; shape as for air_rays. The noise is taken
    from the differences between adjacent bins of each ray (independent noise; the differences also remove each ray's
    level), less the open beam's own difference; pairs of bins with a dose of zero (gaps) are left out. Only correlations more than SIGNIFICANCE standard errors from zero
    enter the inflation. With the rays split over processes, the sums are taken over all of them. Returns a dict:
    dispersion, inflation, inflation_se, correlations [(drow, dchannel, correlation, standard error, pairs)], air_rays,
    and dispersion_per_bin, the dispersion of each bin as a list (_per_bin). device is as for air_rays."""
    dev = _device(T, device); K = T.shape[1]
    d = torch.as_tensor(np.asarray(d, dtype=np.float64), device=dev)
    ids = torch.as_tensor(np.nonzero(air)[0], device=dev)
    n = all_sum_float(float(len(ids)), dev)
    sT = torch.zeros(K, dtype=torch.float64, device=dev); sD = torch.zeros(K - 1, dtype=torch.float64, device=dev)
    for s in range(0, len(ids), CHUNK):
        x = _rows(T, ids[s:s + CHUNK], dev).double()
        sT += x.sum(0); sD += (x[:, :-1] - x[:, 1:]).sum(0)
    m = all_sum(sT) / n; common = all_sum(sD) / n                      # open-beam level; its own difference
    ok = (d[:-1] > 0) & (d[1:] > 0); K1 = float(ok.sum())                # bin pairs with counts in both bins
    dd = d.clamp_min(torch.finfo(d.dtype).tiny)
    vd = ((m / dd)[:-1] + (m / dd)[1:])[ok]                              # Poisson variance of a difference per bin

    def z(rows):
        x = _rows(T, rows, dev).double()
        return (x[:, :-1] - x[:, 1:] - common)[:, ok] / torch.sqrt(vd)

    pair_sum = torch.zeros(int(K1), dtype=torch.float64, device=dev)
    for s in range(0, len(ids), CHUNK):
        pair_sum += (z(ids[s:s + CHUNK]) ** 2).sum(0)
    pair_sum = all_sum(pair_sum)
    phi = float(pair_sum.sum()) / (n * K1)
    flat = np.arange(T.shape[0]).reshape(shape); A = np.asarray(air, bool).reshape(shape)
    rho = {}
    for dr in range(0, MAX_OFFSET + 1):
        for dc in range(-MAX_OFFSET, MAX_OFFSET + 1):
            if (dr, dc) <= (0, 0):
                continue
            r0, r1 = max(0, -dr), shape[1] - max(0, dr); c0, c1 = max(0, -dc), shape[2] - max(0, dc)
            pair = A[:, r0:r1, c0:c1] & A[:, r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            ia = torch.as_tensor(flat[:, r0:r1, c0:c1][pair], device=dev)
            ib = torch.as_tensor(flat[:, r0 + dr:r1 + dr, c0 + dc:c1 + dc][pair], device=dev)
            acc = 0.0
            for s in range(0, len(ia), CHUNK):
                acc += float((z(ia[s:s + CHUNK]) * z(ib[s:s + CHUNK])).sum())
            npair = all_sum_float(float(len(ia)), dev)
            if npair == 0:
                continue
            # adjacent differences share a bin (correlation -1/2), so the products in neighbouring bins correlate by 1/4
            rho[(dr, dc)] = (all_sum_float(acc, dev) / (npair * K1 * phi), float(np.sqrt(1.5 / (npair * K1))), int(npair))
    sig = [(r, s_) for r, s_, _ in rho.values() if abs(r) > SIGNIFICANCE * s_]
    corr = [(dr, dc, r, s_, npair) for (dr, dc), (r, s_, npair) in rho.items()]
    inflation = 1.0 + 2.0 * sum(r for r, _ in sig)                     # each offset counts in both directions
    inflation_se = 2.0 * float(np.sqrt(sum(s_ ** 2 for _, s_ in sig)))
    return dict(dispersion=phi, inflation=inflation, inflation_se=inflation_se, correlations=corr, air_rays=int(n),
                dispersion_per_bin=_per_bin(pair_sum.cpu().numpy() / n, ok.cpu().numpy(), K, phi).tolist())


def _per_bin(phi_pairs, ok, K, phi):
    """The dispersion of each bin, (K,): the dispersion of the valid bin pairs averaged over blocks of DISPERSION_BLOCK
    adjacent pairs, and each bin given the mean of its two pairs' block values.  A bin with no valid pair keeps the
    overall dispersion phi."""
    pair = np.full(K - 1, np.nan); idx = np.flatnonzero(ok)
    for b in range(0, len(idx), DISPERSION_BLOCK):
        pair[idx[b:b + DISPERSION_BLOCK]] = phi_pairs[b:b + DISPERSION_BLOCK].mean()
    both = np.stack([np.r_[np.nan, pair], np.r_[pair, np.nan]])
    have = np.isfinite(both); count = have.sum(0)
    return np.where(count > 0, np.where(have, both, 0.0).sum(0) / np.maximum(count, 1), phi)


def measure_noise(T, d, shape, excluded=None, tiles=(1, 1), device=None):
    """The dispersion and the inflation of the transmission T (rays, bins) at dose d (bins,), measured on its air
    rays (air_rays; shape and excluded as there). Use it before a fit: the dose divided by the dispersion, and the
    inflation for the contamination thresholds. Returns noise_statistics' dict, with each image's number of air rays
    (air_rays_per_view; audit item 7: an image without air rays is normalized by its brightest sample rays). device is
    as for air_rays."""
    air = air_rays(T, shape, excluded, tiles, device)
    out = noise_statistics(T, d, air, shape, device)
    out['air_rays_per_view'] = np.asarray(air, bool).reshape(shape[0], -1).sum(1).tolist()
    return out


def view_levels(T, air, shape, tiles=(1, 1), device=None):
    """Each image's (and each detector tile's) mean transmission over its air rays, relative to the median over all of
    them: the exposure and the tile's gain (1 where there are no air rays). T (rays, bins); air (rays,) bool; shape
    (images, rows, channels), one image per view; tiles as for air_rays. Returns the levels (images, number of tiles)
    and the flagged (image, tile) pairs (more than VIEW_OUTLIER robust spreads from the median, the spread from the
    median absolute deviation). device is as for air_rays."""
    dev = _device(T, device)
    per = shape[1] * shape[2]; air = np.asarray(air, bool).reshape(shape)
    idx = np.arange(per).reshape(shape[1], shape[2]); sl = _tile_slices(shape, tiles)
    lv = np.ones((shape[0], len(sl)))
    for i in range(shape[0]):
        for t, (rs, cs) in enumerate(sl):
            a = idx[rs, cs][air[i, rs, cs]]
            if len(a):
                lv[i, t] = float(_rows(T, torch.as_tensor(i * per + a, device=T.device), dev).double().mean())
    return normalize_levels(lv)


def view_levels_from_means(mt, air, shape, tiles=(1, 1), raw=False):
    """view_levels from each ray's mean transmission over the bins mt (rays,), without T: an image's (or tile's) mean
    over its air rays is the mean of their means. Returns the levels and the flagged pairs, as view_levels. With raw,
    it returns only the levels (images, tiles) before they are divided by their median: with the rays split over
    processes, each process finds its own images' raw levels, and normalize_levels then treats all of them together."""
    mt = np.asarray(mt, np.float64).reshape(shape); air = np.asarray(air, bool).reshape(shape)
    sl = _tile_slices(shape, tiles)
    lv = np.ones((shape[0], len(sl)))
    for i in range(shape[0]):
        for t, (rs, cs) in enumerate(sl):
            m_ = mt[i, rs, cs][air[i, rs, cs]]
            if m_.size:
                lv[i, t] = float(m_.mean())
    return lv if raw else normalize_levels(lv)


def normalize_levels(lv):
    """Returns the levels lv (images, tiles) over their median and the (image, tile) pairs more than VIEW_OUTLIER robust
    spreads from it (view_levels)."""
    lv = lv / np.median(lv)
    spread = 1.4826 * np.median(np.abs(lv - 1.0))
    flagged = [(int(i), int(t)) for i, t in zip(*np.nonzero(np.abs(lv - 1.0) > VIEW_OUTLIER * max(spread, 1e-12)))]
    return lv, flagged


def normalize_views(T, shape, excluded=None, tiles=(1, 1), device=None):
    """Divide each view's (and each detector tile's) transmission by its level (view_levels, measured on its air rays),
    in place: views measured with different exposures, and sensors with different gains, otherwise disagree by
    factors that no model term absorbs. shape, excluded and tiles as for air_rays. Returns the levels and the flagged
    (image, tile) pairs. device is as for air_rays. When it differs from T's device, each tile's rays are divided there
    and copied back, so the result is the same as when T is on that device."""
    dev = _device(T, device)
    lv, flagged = view_levels(T, air_rays(T, shape, excluded, tiles, device), shape, tiles, device)
    per = shape[1] * shape[2]; idx = np.arange(per).reshape(shape[1], shape[2])
    with torch.no_grad():
        for i in range(shape[0]):
            for t, (rs, cs) in enumerate(_tile_slices(shape, tiles)):
                rows = torch.as_tensor(i * per + idx[rs, cs].ravel(), device=T.device)
                if dev == T.device:
                    T[rows] /= float(lv[i, t])
                else:
                    T[rows] = (_rows(T, rows, dev) / float(lv[i, t])).to(T.device)
    return lv, flagged


def _gain_basis(rows, cols, degree):
    """The monomials u^i v^j (i + j <= degree) on a rows x cols detector, with u and v the row and channel coordinates
    scaled to [-1, 1]; (rows * cols, terms)."""
    u, v = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols), indexing='ij')
    return np.stack([(u ** i * v ** j).ravel() for i in range(degree + 1) for j in range(degree + 1 - i)], 1)


def view_gains(mt, air, shape, degree=GAIN_DEGREE):
    """Each view's smooth detector gain map from its rays' mean transmissions mt (rays,) over its air rays air (rays,
    bool): exp of a 2-D polynomial of total degree degree in the detector coordinates, fitted by least squares to
    log(mt) on the air rays. shape (images, rows, channels). Returns the gains (images, rows, channels) and the indices
    of the views with too little air (GAIN_MIN_AIR, GAIN_AIR_PER_TERM), whose gain is a constant (their air rays' mean)
    or 1 without air."""
    n, R, C = shape
    X = _gain_basis(R, C, degree)
    mt = np.asarray(mt, np.float64).reshape(n, R * C); air = np.asarray(air, bool).reshape(n, R * C)
    g = np.ones((n, R * C)); few = []
    for i in range(n):
        a = air[i] & (mt[i] > 0)
        if a.sum() >= max(GAIN_MIN_AIR * R * C, GAIN_AIR_PER_TERM * X.shape[1]):
            c, *_ = np.linalg.lstsq(X[a], np.log(mt[i, a]), rcond=None)
            g[i] = np.exp(X @ c)
        else:
            few.append(i)
            if a.any():
                g[i] = float(mt[i, a].mean())
    return g.reshape(n, R, C), few


def correct_view_gains(T, shape, excluded=None, degree=GAIN_DEGREE, device=None):
    """Divide each view's transmission by a smooth detector gain map fitted to its air rays, in place. Use it when the
    detector's (or the beam's) response across the detector changes during an experiment, so that the open beam no
    longer matches each view's: the air around the sample is then not at one level, and the sample rays carry the same
    error. The map is the same at every wavelength (view_gains: a polynomial of total degree degree in the detector
    coordinates, (degree + 1)(degree + 2) / 2 terms). It includes the view's exposure. It needs only the transmission:
    the air rays should read 1. They are first the rays above GAIN_AIR_START of their image's bright level, and then,
    GAIN_PASSES times, the rays within GAIN_AIR_TOL of 1 after the correction, each at AIR_MARGIN pixels from the
    others and outside excluded (rays, bool). A view with too little air keeps a constant gain, with a warning. device
    is as for air_rays. Returns the gains (images, rows, channels) and the indices of the views with too little air."""
    from .model import _warn_once
    dev = _device(T, device)
    P = T.shape[0]
    mt = torch.empty(P, dtype=torch.float64, device=dev)
    for s in range(0, P, CHUNK):
        mt[s:s + CHUNK] = T[s:s + CHUNK].to(dev).double().mean(1)
    mt = mt.cpu().numpy()
    from scipy import ndimage as nd
    m3 = mt.reshape(shape)
    bright = np.quantile(m3.reshape(shape[0], -1), AIR_QUANTILE, axis=1)[:, None, None]
    off = m3 < GAIN_AIR_START * bright                         # the first pass: the rays well below the bright level
    excl = None if excluded is None else np.asarray(excluded.cpu() if torch.is_tensor(excluded) else excluded, bool)
    for p_ in range(GAIN_PASSES + 1):
        if p_:
            off = np.abs(m3 / g.reshape(shape) - 1) > GAIN_AIR_TOL     # then: the rays not at 1 after the correction
        air = ~nd.binary_dilation(off, structure=np.ones((1, 3, 3), bool), iterations=AIR_MARGIN).reshape(-1)
        if excl is not None:
            air &= ~excl
        gains, few = view_gains(mt, air, shape, degree)
        g = gains.reshape(-1)
    if few:
        _warn_once(None, ('view_gains', tuple(few)),
                   f'correct_view_gains: views {few} have too little air for a gain map (fewer than '
                   f'{GAIN_MIN_AIR:.0%} of their pixels, or {GAIN_AIR_PER_TERM} per term). Each keeps one level, its air '
                   f'rays\' mean, so a drift of the detector response across those views is not corrected. Use a lower '
                   f'degree, or mask fewer rows, to fit them.')
    gt = torch.as_tensor(g, dtype=T.dtype)
    with torch.no_grad():
        for s in range(0, P, CHUNK):
            T[s:s + CHUNK] /= gt[s:s + CHUNK, None].to(T.device)
    return gains, few
