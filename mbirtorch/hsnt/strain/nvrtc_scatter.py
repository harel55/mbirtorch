"""The light that neutrons scattered inside a polycrystalline sample bring onto the detector, by Monte Carlo on the GPU.

The transmission's model counts every scattered neutron as lost. Just below a Bragg edge a reflection sends a neutron almost straight back, and a second
reflection sends it forward again. So part of the scattered neutrons still reach the detector behind the sample, and just below the longest edges their
light can be as strong as the transmitted light. ScatteredLight computes the light of one volume for any view.

Neutrons are followed through all orders of scattering in the voxels of the volume. A Bragg reflection of a family of planes turns a neutron by twice its
Bragg angle, about a random azimuth. The rest of the scattering is even in all directions and keeps the energy. The strain of each voxel along the flight
moves the edges, and a spread of the strain inside the voxels widens them. A scattered neutron flies further than a direct one, so it arrives later and is
counted at a longer wavelength."""
import ctypes

import numpy as np
import torch

from .nvrtc import compiled

MARGIN = 0.012                        # an edge nearer than this share of its wavelength moves with the strain
ORDERS = 60                           # a neutron is followed for at most this many collisions
LEAST = 0.3                           # below this weight a neutron goes on with one chance in SURVIVORS, at SURVIVORS times the weight
SURVIVORS = 4
BATCH = 1 << 22                       # neutrons per launch
SEED_BITS = 40                        # a launch numbers its neutrons below 2 ** SEED_BITS, and the seed of the launch stands above these bits
BLOCK = 128                           # threads per block
EDGE_SHARE, EDGE_REACH = 0.8, 0.006   # this share of the neutrons starts just below the edges, within about this share of the edge's wavelength

SOURCE = r"""
struct Rng { unsigned long long s; };

__device__ __forceinline__ float rnd(Rng& g)                                                    // evenly spread in (0, 1)
{
    g.s ^= g.s >> 12; g.s ^= g.s << 25; g.s ^= g.s >> 27;
    return ((unsigned)((g.s * 2685821657736338717ULL) >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ double fine_rnd(Rng& g)
{
    g.s ^= g.s >> 12; g.s ^= g.s << 25; g.s ^= g.s >> 27;
    return ((g.s * 2685821657736338717ULL >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ Rng seeded(unsigned long long x)
{
    x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL; x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL; x ^= x >> 31;
    return {x ? x : 1ULL};
}

__device__ __forceinline__ float dot(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// What one neutron sees: attenuation per voxel length of full metal. The nearest edge's family (part) depends on the strain, and the rest (fixed) does not.
// The family's planes see alpha times the strain along the flight plus beta times the strain's trace.
struct Medium {
    const float* V; const float* E; float fixed, part, off, inv, alpha, beta;
};

// The strain that the nearest edge's family sees in voxel at for a flight along d. The volume's axes are (y, x, z), and E holds xx, yy, zz, xy, yz, xz.
__device__ __forceinline__ float along(const Medium& m, int at, const float* d)
{
    if (!m.E) return 0;
    const float* e = m.E + 6 * (size_t)at;
    return m.alpha * (e[0] * d[1] * d[1] + e[1] * d[0] * d[0] + e[2] * d[2] * d[2] + 2 * (e[3] * d[0] * d[1] + e[4] * d[0] * d[2] + e[5] * d[1] * d[2])) + m.beta * (e[0] + e[1] + e[2]);
}

// The attenuation of the nearest edge's family for the strain eps along the flight.
__device__ __forceinline__ float open_part(const Medium& m, float eps)
{
    if (m.part == 0) return 0;
    const float x = m.off - eps;                                                                // above zero: the wavelength is beyond the edge
    return m.inv > 0 ? 0.5f * m.part * erfcf(x * m.inv) : (x < 0 ? m.part : 0.0f);
}

// Follows the flight p + t d through the voxels. With stop >= 0 it ends where the optical depth reaches stop, else at the volume's surface.
// It returns the optical depth, and it writes the length t and the last voxel.
__device__ float walk(const Medium& m, const float* p, const float* d, float stop, float& t, int& at)
{
    int i[3], dir[3];
    float next[3], step[3];
    for (int k = 0; k < 3; ++k) {
        i[k] = min(max((int)floorf(p[k] + 0.5f), 0), SIDE - 1);
        if (fabsf(d[k]) < 1e-7f) { dir[k] = 0; next[k] = step[k] = 1e30f; }
        else { dir[k] = d[k] > 0 ? 1 : -1; step[k] = fabsf(1 / d[k]); next[k] = max((i[k] + 0.5f * dir[k] - p[k]) / d[k], 0.0f); }
    }
    float depth = 0;
    t = 0; at = -1;
    for (int count = 0; count < 4 * SIDE; ++count) {
        const int k = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : (next[1] < next[2] ? 1 : 2);
        const float length = max(next[k] - t, 0.0f);
        const int here = (i[0] * SIDE + i[1]) * SIDE + i[2];
        const float full = m.V[here];
        if (full > 0) {
            const float mu = full * (m.fixed + (m.part > 0 ? open_part(m, along(m, here, d)) : 0.0f));
            at = here;
            if (stop >= 0 && depth + mu * length >= stop) { t += (stop - depth) / mu; return stop; }
            depth += mu * length;
        }
        t = max(next[k], t);
        i[k] += dir[k];
        if (i[k] < 0 || i[k] >= SIDE) break;
        next[k] += step[k];
    }
    return depth;
}

// Turns the unit vector d by the angle with the given cosine and sine, about a random azimuth.
__device__ void turned(float* d, float cs, float sn, float azimuth)
{
    const float a[3] = {fabsf(d[0]) < 0.9f ? 1.0f : 0.0f, fabsf(d[0]) < 0.9f ? 0.0f : 1.0f, 0};
    float u[3] = {d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0]};
    const float s = 1 / sqrtf(dot(u, u));
    for (int k = 0; k < 3; ++k) u[k] *= s;
    const float v[3] = {d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]};
    const float x = sn * cosf(azimuth), y = sn * sinf(azimuth);
    for (int k = 0; k < 3; ++k) d[k] = cs * d[k] + x * u[k] + y * v[k];
    const float r = 1 / sqrtf(dot(d, d));
    for (int k = 0; k < 3; ++k) d[k] *= r;
}


// One neutron per thread. view holds the detector's centre X0, the beam D, the channels' direction U and the rows' direction J in voxels, then the channel of the rotation
// axis and the lit rectangle (first and last row, first and last channel, from the detector's centre). dists holds the distances from the rotation axis to the detector, and image has one
// picture for each of them.
extern "C" __global__ void scatter(const float* __restrict__ V, const float* __restrict__ E, const float* __restrict__ rest, const float* __restrict__ even, const double* __restrict__ cdf,
                                   const float* __restrict__ edge, const float* __restrict__ jump, const float* __restrict__ response, const float* __restrict__ view, const float* __restrict__ dists, float* __restrict__ image,
                                   const float* __restrict__ factor,
                                   float lam0, float dlam, float spread, float scale, float stretch, unsigned long long seed, int first, int last, int planes)
{
    Rng g = seeded(seed + blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x);
    const float *X0 = view, *D = view + 3, *U = view + 6, *J = view + 9;
    const float off = view[12], r0 = view[13], r1 = view[14], c0 = view[15], c1 = view[16];
    // the wavelength
    const double u = fine_rnd(g);
    int lo = 0, hi = BINS;
    while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (cdf[mid] <= u) lo = mid; else hi = mid; }
    const int b = lo;
    const float lam = lam0 + (b + rnd(g)) * dlam, per = scale / (float)(cdf[b + 1] - cdf[b]);
    float sig[FAMILIES], bragg = 0;
    int near = -1;
    float closest = REACH;
    for (int h = 0; h < FAMILIES; ++h) {
        const float x = (lam - edge[h]) / edge[h];
        sig[h] = jump[h] * (1 + x) * (1 + x);
        if (factor) sig[h] *= factor[b * FAMILIES + h];
        if (fabsf(x) < closest) { closest = fabsf(x); near = h; }
    }
    for (int h = 0; h < FAMILIES; ++h) if (h != near) { if (lam >= edge[h]) sig[h] = 0; bragg += sig[h]; }
    Medium m = {V, E, rest[b] + bragg, 0, 0, spread > 0 ? 0.70710678f / spread : 0.0f, 1, 0};
    if (near >= 0) { m.part = sig[near]; m.off = (lam - edge[near]) / edge[near]; m.alpha = response[2 * near]; m.beta = response[2 * near + 1]; }
    // the start
    const float r = r0 + (r1 - r0) * rnd(g), c = c0 + (c1 - c0) * rnd(g);
    float p[3], d[3] = {D[0], D[1], D[2]}, in = -1e30f, out = 1e30f;
    for (int k = 0; k < 3; ++k) {
        p[k] = X0[k] + U[k] * (c - off) + J[k] * r;
        if (fabsf(D[k]) < 1e-7f) { if (p[k] < -0.5f || p[k] > SIDE - 0.5f) return; continue; }
        const float a = (-0.5f - p[k]) / D[k], z = (SIDE - 0.5f - p[k]) / D[k];
        in = max(in, min(a, z)); out = min(out, max(a, z));
    }
    if (out <= in) return;
    for (int k = 0; k < 3; ++k) p[k] += in * D[k];
    float path = in, w = 1, worth = 1, t;                                                       // worth: the weight w without the part that the later flight along the beam gives back
    int at;
    float depth = walk(m, p, d, -1, t, at);
    auto count = [&](int plane, float weight, float late, float row, float channel) {               // late: how much further than the direct beam it flew
        const int i = (int)floorf((row + 0.5f * DETECTOR) * ROWS / DETECTOR), j = (int)floorf((channel + 0.5f * DETECTOR) * ROWS / DETECTOR);
        const int k = (int)floorf((lam * (1 + late * stretch) - lam0) / dlam);
        if (i >= 0 && i < ROWS && j >= 0 && j < ROWS && k >= 0 && k < BINS) atomicAdd(image + (((size_t)plane * ROWS + i) * ROWS + j) * BINS + k, weight);
    };
    if (first == 0) for (int f = 0; f < planes; ++f) count(f, expf(-depth) * per, 0, r, c);
    for (int order = 1; order <= last; ++order) {
        if (depth < 1e-7f) return;
        // The depth of the collision. The chance to leave along the beam afterwards changes along the flight by exp(-lean) per unit of depth less, or more, than the flight's own exp(-1), so depths
        // are drawn from exp(-lean depth) in place of exp(-depth), and the weight makes up for it. Every neutron then ends with a similar weight.
        const float steep = 1 - dot(d, D), lean = steep > 1e-3f ? steep : 0, u_depth = rnd(g);
        const float cut = lean > 0 ? -expm1f(-lean * depth) / lean : depth;                      // the integral of exp(-lean x) along the flight
        const float to = lean > 0 ? -log1pf(-u_depth * lean * cut) / lean : u_depth * depth;
        walk(m, p, d, to, t, at);
        if (at < 0) return;
        for (int k = 0; k < 3; ++k) p[k] += t * d[k];
        path += t;
        const float eps = along(m, at, d), s_near = open_part(m, eps), s = even[b] + bragg + s_near;
        worth *= cut * s / (m.fixed + s_near);
        w *= cut * expf((lean - 1) * to) * s / (m.fixed + s_near);
        float pick = rnd(g) * s;
        if (pick < even[b]) {
            const float cs = 2 * rnd(g) - 1;
            turned(d, cs, sqrtf(max(1 - cs * cs, 0.0f)), 6.2831853f * rnd(g));
        } else {
            pick -= even[b];
            float x;                                                                            // the sine of the Bragg angle
            if (pick < s_near) {
                float grain = 0;                                                                // the strain of a grain that can reflect: normal, above m.off - eps
                if (spread > 0) grain = -spread * normcdfinvf(max(0.5f * erfcf((m.off - eps) * m.inv) * rnd(g), 1e-37f));
                x = (1 + m.off) / (1 + eps + max(grain, m.off - eps));
            } else {
                pick -= s_near;
                int h = 0, open = -1;
                for (; h < FAMILIES; ++h) if (h != near && sig[h] > 0) { open = h; if (pick < sig[h]) break; pick -= sig[h]; }
                if (open < 0) return;
                x = lam / edge[open];
            }
            x = min(x, 1.0f);
            turned(d, 1 - 2 * x * x, 2 * x * sqrtf((1 - x) * (1 + x)), 6.2831853f * rnd(g));
        }
        depth = walk(m, p, d, -1, t, at);
        const float forward = dot(d, D);
        if (order >= first && forward > 1e-3f) {
            const float q[3] = {p[0] - X0[0], p[1] - X0[1], p[2] - X0[2]}, weight = w * expf(-depth) * per;
            for (int f = 0; f < planes; ++f) {
                const float fly = (dists[f] - dot(q, D)) / forward;
                if (fly > 0) count(f, weight, path + fly - dists[f], dot(q, J) + fly * dot(d, J), dot(q, U) + fly * dot(d, U) + off);
            }
        }
        if (worth < LEAST_WEIGHT) { if (rnd(g) * SURVIVE > 1) return; w *= SURVIVE; worth *= SURVIVE; }
    }
}
"""


class ScatteredLight:
    """The scattering in one volume, for the views of view().

    V (n, n, n) holds the volume fractions and E (n, n, n, 6) the strain in the order xx, yy, zz, xy, yz, xz, or None. wavelengths are the centres of
    evenly spaced bins in angstrom. The voxels are as wide as the detector's n x n pixels, and voxel is their width in cm. flight is the way from
    the neutrons' source to the detector in cm. spread is the strain's spread inside a voxel. The light is made on rows x rows squares that cover the detector.

    metal describes a full voxel, as a dictionary: edges, the wavelengths of its Bragg edges; jumps, their steps in the attenuation per voxel;
    response (edges, 2), how much of the strain along the flight and of the strain's trace each edge sees; and for each bin rest, the attenuation per
    voxel without the edges, and even, the part of it that scatters in all directions alike."""

    def __init__(self, V, E, wavelengths, voxel, flight, metal, spread=0.0, rows=32, device='cuda'):
        self.wavelengths = np.asarray(wavelengths, float)
        self.step = float(self.wavelengths[1] - self.wavelengths[0])
        self.keep = metal['edges'] > self.wavelengths[0] * (1 - MARGIN)
        self.keep[np.argmax(metal['edges'])] = True          # the kernel needs at least one edge
        edges, jumps, response = (np.asarray(metal[k])[self.keep] for k in ('edges', 'jumps', 'response'))
        near = np.zeros_like(self.wavelengths)
        for e, j in zip(edges, jumps):
            x = 1 - self.wavelengths / e
            near += j * np.where(x > -EDGE_REACH, np.exp(-np.clip(x, 0, None) / EDGE_REACH), 0)
        bins = len(self.wavelengths)
        chance = np.full(bins, 1.0 / bins)
        if near.sum() > 0:
            chance = (1 - EDGE_SHARE) * chance + EDGE_SHARE * near / near.sum()

        def put(x):
            return torch.as_tensor(np.ascontiguousarray(x) if not torch.is_tensor(x) else x, dtype=torch.float32, device=device).contiguous()
        self.V, self.E = put(V), None if E is None else put(E)
        self.rest, self.even, self.edge, self.jump, self.response = put(metal['rest']), put(metal['even']), put(edges), put(jumps), put(response)
        self.cdf = torch.as_tensor(np.concatenate([[0], np.cumsum(chance)]) / chance.sum(), dtype=torch.float64, device=device)
        self.n, self.rows, self.spread, self.voxel, self.flight, self.device = len(V), rows, float(spread), float(voxel), float(flight), device
        self.kernels = compiled(SOURCE, ('scatter',), SIDE=self.n, BINS=bins, FAMILIES=len(edges), ROWS=rows, DETECTOR=f'{float(self.n)}f',
                                REACH=f'{MARGIN}f', LEAST_WEIGHT=f'{LEAST}f', SURVIVE=f'{float(SURVIVORS)}f')
        filled = torch.nonzero(self.V > 0).cpu().numpy()
        self.box = filled.min(0) - 0.5, filled.max(0) + 0.5

    def view(self, turn, shift, offset, angle, distances, launches, orders=(1, ORDERS), factor=None):
        """Returns the light of one view over the open beam (distances, rows, rows, bins), without the pulse's resolution.

        turn (3, 3) maps the series' frame to the volume's axes (y, x, z), and shift (3,) is the series' shift in voxels. offset is that of the rotation axis on the detector in
        channels, and angle is the view's angle in radians. distances holds one or more distances from the rotation axis to the detector in cm. Each
        launch follows BATCH neutrons, and launches lists their seeds. orders are the first and the last number of collisions that count, and 0 is the direct
        beam. factor (edges, bins) scales the edges' heights in this view, for a texture. This is right for the flights near the beam."""
        if factor is not None:
            factor = torch.as_tensor(np.ascontiguousarray(np.asarray(factor)[self.keep].T), dtype=torch.float32, device=self.device)
        ca, sa = np.cos(angle), np.sin(angle)
        beam, across, axis = turn @ [ca, sa, 0.0], turn @ [-sa, ca, 0.0], turn @ [0.0, 0.0, 1.0]
        centre = (self.n - 1) / 2 - turn @ shift
        corners = np.array([[self.box[i][0], self.box[j][1], self.box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - centre
        r, c = corners @ axis, corners @ across + offset
        lit = r.min(), r.max(), c.min(), c.max()
        view = torch.as_tensor(np.concatenate([centre, beam, across, axis, [offset, *lit]]), dtype=torch.float32, device=self.device)
        planes = torch.as_tensor(np.asarray(distances, float) / self.voxel, dtype=torch.float32, device=self.device)
        image = torch.zeros(len(planes), self.rows, self.rows, len(self.wavelengths), device=self.device)
        scale = (lit[1] - lit[0]) * (lit[3] - lit[2]) / (self.n / self.rows) ** 2 / (len(launches) * BATCH)
        for seed in launches:
            self.kernels.launch('scatter', (BATCH // BLOCK, 1, 1), (BLOCK, 1, 1), self.V, self.E, self.rest, self.even, self.cdf, self.edge, self.jump,
                                self.response, view, planes, image, factor, float(self.wavelengths[0] - 0.5 * self.step), self.step, self.spread, float(scale),
                                self.voxel / self.flight, ctypes.c_ulonglong(int(seed) << SEED_BITS), int(orders[0]), int(orders[1]), len(planes))
        return image
