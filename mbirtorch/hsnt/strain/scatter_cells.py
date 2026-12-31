"""The light that neutrons scattered inside a polycrystalline sample bring onto the detector, as a sum over cells and directions on the GPU.

CellLight gives the light of nvrtc_scatter.ScatteredLight without random numbers and in less time. nvrtc_scatter follows single neutrons and makes no
approximations of the volume, so it is the reference for the tests of this file.

The metal is divided into cells. For each cell, directions go back through the sample and collect the neutrons that scattered there first. Further
directions go from the cell to the detector, for the second collision. Neutrons that collide more often go between coarser cells, along a fixed set of
directions. The light is computed at wavelengths that lie close together near the strong Bragg edges, and it is interpolated between them.

The strain of each voxel moves the edges along every flight of the first two collisions. The neutrons that collide more often see the edges moved and
widened by the mean and the scatter of the strain along the beam.

The light differs from that of the followed neutrons by about 3 to 5 % for samples of up to about three mean free paths. The error grows for thicker samples,
because the cells lose a part of the later collisions. It also grows when the detector is nearer to the sample than the sample is wide, and when the
wavelength bins are wider than about 0.01 angstrom, because the light is taken at the middle of each bin."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .nvrtc import compiled
from .nvrtc_scatter import MARGIN

# the first two collisions
CELLS, GRID = 12, 24                  # cells along each side of the box around the metal, and grid points along it that describe the metal and its strain
CELLS_STEP = 4                        # the grid must also hold a whole number of points for each of the coarser cells
PLACES = 3                            # the volume is read at PLACES places along each side of a grid point's cube, or at more for small voxels
FIRST, SECOND, ONCE = 32, 32, 16      # directions before the second collision, after it, and after an only collision
STEPS, KNOTS, WAY_STEPS = 12, 24, 24  # steps of a flight between two collisions, directions along each axis of the table of ways out of the sample, and
                                      # steps of a way out
GLOW = 9                              # the even scattering's light is computed at GLOW x GLOW places of the detector
# the third and later collisions
LATE_CELLS, LATE_KNOTS, LATE_WAY_STEPS, LATE_STEPS, LATE_GLOW = 8, 16, 12, 8, 12
DIRECTIONS, LAST = 192, 8             # directions of flight, and the last collision that counts
BLUR = 0.5                            # the Bragg cones are widened to this share of the distance between two directions
ANGLES = 721                          # angles from 0 to pi at which the scattering is tabulated
DETOUR = 0.2                          # the later collisions lengthen a flight by about this share of the sample's length along the beam
# the wavelengths of the calculation, as steps from an edge over the edge's wavelength
OVER = 3.5                            # an edge is over after this many standard deviations of the strain, with that inside the voxels and that between them
BELOW = (0.0006, 0.0012, 0.0018, 0.0024, 0.0034, 0.005, 0.007, 0.010, 0.014, 0.020, 0.028, 0.040, 0.055, 0.075)
BEYOND = 0.0012                       # the largest step from a strong edge to the place where it is over
BELOW_WEAK = (0.0015, 0.012, 0.03)
STRONG = 0.08                         # an edge is strong when its step is above this share of the attenuation just below it
GAP, LATE_GAP = 0.05, 0.1             # the largest step between two wavelengths in angstrom, for the first two collisions and for the later ones

PAD = 2                               # squares beyond the detector's rim, so that the light at the rim is complete
LEAST_SHARE = 0.01                    # a cell with a smaller share of metal is left out
OUTSIDE = 1e-4                        # the box around the metal leaves out this share of it at each end, so that a few voxels far away do not make it large
FAR = 3.0                             # the grains of the first collision are drawn from a normal law so wide that the strain farthest from the mean lies at most
                                      # this many standard deviations away
SLAB = 1 << 22                        # places of the volume that are read at once
DECIMALS = 4                          # the wavelengths of the calculation are rounded to so many decimals of an angstrom
LEAST_SPREAD = 1e-5                   # a smaller spread of the strain counts as this one, because the edges need a width
BLOCK = 128                           # threads per block
PAIRS = (0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)      # the strain's components in the frame of a view: along the beam, the channels and the rows
OFFSETS = 6                           # each wavelength shifts the sequences of the directions by so many numbers

SOURCE = r"""
// A wavelength: the attenuation of all families but the nearest edge's, that family's full attenuation, how far the wavelength is above its edge, its number (-1: none), and how much of the strain along
// the flight (alpha) and of the strain's trace (beta) it sees. mean and wide describe the normal law from which the strain of the first collision's grains is drawn, and spread is the strain's spread inside a voxel.
struct Node { float fixed, part, off, near, alpha, beta, mean, wide, spread; };       // one for each wavelength and metal, the metals of a wavelength together
struct Ways { float4 of[METALS]; };                                                   // a way's length in each metal and its strain integrals there

// The families of all metals are numbered in a row. Those of metal a start at BEGIN[a].
__constant__ int BEGIN[METALS + 1] = BEGINS;
constexpr int TOTAL = FAMILIES + METALS, POINTS = SIZE * SIZE * SIZE;                 // the ways to scatter: every family, and each metal's even scattering
constexpr int STRAIN = 4 + 4 * METALS, METAL = STRAIN + 6, CELL = STRAIN + 8;         // the places of a cell's strain and metal among its CELL numbers
__device__ __forceinline__ int metal_of(int f) { int a = 0; while (a < METALS - 1 && f >= BEGIN[a + 1]) ++a; return a; }

__device__ __forceinline__ float unit(unsigned int x) { return ((x >> 8) + 0.5f) * (1.0f / 16777216.0f); }
__device__ __forceinline__ float dot(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

__device__ __forceinline__ float along(const float* e, const float* d)                                  // the strain e (in the order of PAIRS) along d
{
    return e[0] * d[0] * d[0] + e[1] * d[1] * d[1] + e[2] * d[2] * d[2] + 2 * (e[3] * d[0] * d[1] + e[4] * d[0] * d[2] + e[5] * d[1] * d[2]);
}

__device__ __forceinline__ float open(const Node& m, float eps, float var) { return 0.5f * erfcf((m.off - eps) * 0.70710678f / sqrtf(m.spread * m.spread + var)); }

// The optical depth of a way q, which holds its length of metal and the integrals of the strain along it, of the strain's trace and of the squared strain.
__device__ __forceinline__ float depth(const Node& m, const float4& q)
{
    if (m.near < 0) return m.fixed * q.x;
    const float r = 1 / max(q.x, 1e-6f), a = q.y * r;
    return q.x * (m.fixed + m.part * open(m, m.alpha * a + m.beta * q.z * r, m.alpha * m.alpha * max(q.w * r - a * a, 0.0f)));
}

__device__ __forceinline__ float depth(const Node* m, const Ways& q) { float sum = 0; for (int a = 0; a < METALS; ++a) sum += depth(m[a], q.of[a]); return sum; }

// The grid's eight points around y (in steps of the grid) and their weights.
struct Corners { int at[8]; float w[8]; };
__device__ __forceinline__ Corners around(const float* y)
{
    int i[3]; float w[3]; Corners c;
    for (int k = 0; k < 3; ++k) { const float z = min(max(y[k] - 0.5f, 0.0f), SIZE - 1.001f); i[k] = (int)z; w[k] = z - i[k]; }
    for (int q = 0; q < 8; ++q) {
        c.at[q] = ((i[0] + (q >> 2)) * SIZE + i[1] + ((q >> 1) & 1)) * SIZE + i[2] + (q & 1);
        c.w[q] = (q & 4 ? w[0] : 1 - w[0]) * (q & 2 ? w[1] : 1 - w[1]) * (q & 1 ? w[2] : 1 - w[2]);
    }
    return c;
}

// The share of each metal, the beam's way to this place and each metal's strain here. Returns the share of all metals. Each metal has a grid of its own, whose points hold three
// vectors: (share, the way's first three integrals), (its fourth, 0, strain 0 and 1), (strain 2 to 5). The way is multiplied by the share of all metals, and the strain by that of its own.
__device__ __forceinline__ float look(const float4* grid, const Corners& c, float* full, Ways& way, float e[METALS][6])
{
    float s[METALS][12] = {}, total = 0;
    for (int a = 0; a < METALS; ++a) {
        for (int q = 0; q < 8; ++q) {
            const float4* v = grid + 3 * (a * POINTS + c.at[q]);
            for (int k = 0; k < 3; ++k) { s[a][4 * k] += c.w[q] * v[k].x; s[a][4 * k + 1] += c.w[q] * v[k].y; s[a][4 * k + 2] += c.w[q] * v[k].z; s[a][4 * k + 3] += c.w[q] * v[k].w; }
        }
        full[a] = s[a][0]; total += full[a];
    }
    const float r = 1 / max(total, 1e-6f);
    for (int a = 0; a < METALS; ++a) {
        const float own = 1 / max(full[a], 1e-6f);
        way.of[a] = {s[a][1] * r, s[a][2] * r, s[a][3] * r, s[a][4] * r};
        for (int k = 0; k < 6; ++k) e[a][k] = s[a][6 + k] * own;
    }
    return total;
}

// box holds the grid's first corner, its steps, and the largest tangent of a flight to the detector.
__device__ __forceinline__ float leave(const float* p, const float* d, const float* box)                // the length of a flight from p along d to the box's rim
{
    float t = 1e30f;
    for (int k = 0; k < 3; ++k) if (fabsf(d[k]) > 1e-6f) t = min(t, max(((d[k] > 0 ? box[k] + SIZE * box[3 + k] : box[k]) - p[k]) / d[k], 0.0f));
    return t;
}
__device__ __forceinline__ Corners placed(const float* p, const float* d, float a, const float* box)
{
    const float y[3] = {(p[0] + a * d[0] - box[0]) / box[3], (p[1] + a * d[1] - box[1]) / box[4], (p[2] + a * d[2] - box[2]) / box[5]};
    return around(y);
}

// The way out of a cell for the tangents t1 and t2, from the cell's table.
__device__ __forceinline__ Ways out_at(const float4* table, float t1, float t2, float reach)
{
    const float a = min(max((t1 / reach + 1) * 0.5f * (WAYS - 1), 0.0f), WAYS - 1.001f), b = min(max((t2 / reach + 1) * 0.5f * (WAYS - 1), 0.0f), WAYS - 1.001f);
    const int i = (int)a, j = (int)b; const float u = a - i, v = b - j, w[4] = {(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v};
    const float4* c = table + (i * WAYS + j) * METALS; const float4* q[4] = {c, c + METALS, c + WAYS * METALS, c + (WAYS + 1) * METALS};
    Ways out;
    for (int m = 0; m < METALS; ++m) {
        float4 s = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k) { s.x += w[k] * q[k][m].x; s.y += w[k] * q[k][m].y; s.z += w[k] * q[k][m].z; s.w += w[k] * q[k][m].w; }
        out.of[m] = s;
    }
    return out;
}

// A cell holds the metal of one kind in its part of the grid, so a part with two metals has two cells. Its CELL numbers are its centre of mass, its amount of metal, the beam's way to it in each
// metal, its strain, and the number of its metal.
extern "C" __global__ void ways_out(const float4* __restrict__ grid, const float* __restrict__ cells, const float* __restrict__ box, float4* __restrict__ out, int count, int steps)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const float* p = cells + CELL * (id / (WAYS * WAYS));
    float d[3] = {1, box[6] * (2.0f * (id / WAYS % WAYS) / (WAYS - 1) - 1), box[6] * (2.0f * (id % WAYS) / (WAYS - 1) - 1)};
    const float r = 1 / sqrtf(dot(d, d));
    for (int k = 0; k < 3; ++k) d[k] *= r;
    const float ds = leave(p, d, box) / steps;
    float4 sum[METALS] = {};
    for (int s = 0; s < steps; ++s) {
        float full[METALS], e[METALS][6]; Ways way;
        look(grid, placed(p, d, (s + 0.5f) * ds, box), full, way, e);
        for (int a = 0; a < METALS; ++a) {
            const float x = along(e[a], d), l = full[a] * ds;
            sum[a].x += l; sum[a].y += l * x; sum[a].z += l * (e[a][0] + e[a][1] + e[a][2]); sum[a].w += l * x * x;
        }
    }
    for (int a = 0; a < METALS; ++a) out[id * METALS + a] = sum[a];
}

// The even scattering's light at places x places points of the detector. source (nodes, cells) leaves a unit of metal per steradian. planes holds the three distances, the rotation axis's channel and
// the largest tangent. image has four channels: the light, the light times the flight's delay, and the light at the second and the third distance.
extern "C" __global__ void even_light(const float* __restrict__ cells, const float4* __restrict__ out, const Node* __restrict__ nodes, const float* __restrict__ source, const float* __restrict__ planes,
                                      float* __restrict__ image, float half, int count, int J, int places)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const int g = id % 3, b = id / 3 % places, a = id / 3 / places % places, n = id / 3 / places / places;
    const Node* m = nodes + n * METALS;
    const float r = half * (2.0f * a / (places - 1) - 1), c = half * (2.0f * b / (places - 1) - 1) - planes[3];
    float sum = 0, slow = 0;
    for (int j = 0; j < J; ++j) {
        const float *p = cells + CELL * j, fly = planes[g] - p[0], t1 = (c - p[1]) / fly, t2 = (r - p[2]) / fly, q = sqrtf(1 + t1 * t1 + t2 * t2);
        const float w = source[n * J + j] * p[3] * expf(-depth(m, out_at(out + j * WAYS * WAYS * METALS, t1, t2, planes[4]))) / (q * q * q * fly * fly);
        sum += w; slow += w * (p[0] + fly * q - planes[g]);
    }
    float* at = image + 4 * ((n * places + a) * places + b);
    if (g) at[g + 1] = sum; else { at[0] = sum; at[1] = slow; }
}

// The strain of a grain that can reflect: normal with this mean and width, above off. chance is the share of such grains, and q (0 to 1) chooses one.
__device__ __forceinline__ float grain(float off, float mean, float wide, float chance, float q) { return max(mean - wide * normcdfinvf(max(chance * q, 1e-37f)), off); }

// The neutrons whose last collision is a Bragg reflection. With direct, the beam itself comes to it, and otherwise neutrons that have scattered once.
// aim (cells, 4) is the direction to the detector's middle, and the cosine of the cone around it that holds the detector. part (nodes, TOTAL) holds running sums of the scattering, the even ones last.
// arrived (nodes, cells) gets the neutrons that come to each cell after one collision.
extern "C" __global__ void reflected(const float4* __restrict__ grid, const float* __restrict__ cells, const float* __restrict__ aim, const float4* __restrict__ out, const float* __restrict__ lam,
                                     const Node* __restrict__ nodes, const float* __restrict__ part, const float* __restrict__ edge, const unsigned int* __restrict__ shifts, const float* __restrict__ box,
                                     const float* __restrict__ planes, float* __restrict__ image, float* __restrict__ arrived, int count, int J, int M1, int M2, int steps, int direct)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const int m1 = id % M1, j = (id / M1) % J, n = id / M1 / J, i1 = j * M1 + m1;
    const Node* all = nodes + n * METALS;
    const float *p = cells + CELL * j, *S = part + TOTAL * n, l = lam[n];
    const unsigned int* T = shifts + 6 * n;
    float d[3] = {1, 0, 0}, total, path;
    if (direct) { Ways way; for (int a = 0; a < METALS; ++a) way.of[a] = {p[4 + 4 * a], p[5 + 4 * a], p[6 + 4 * a], p[7 + 4 * a]}; total = expf(-depth(all, way)) / M1; path = p[0]; }
    else {
        const float pick = unit(i1 * 3679390609u + T[0]) * S[TOTAL - 1], q = unit(i1 * 3152041523u + T[1]);
        int f = 0;
        while (f < TOTAL - 1 && S[f] <= pick) ++f;
        const int own = f < FAMILIES ? metal_of(f) : f - FAMILIES;                                      // the metal of the first collision
        const Node& m = all[own]; const bool edged = m.near >= 0 && f == (int)m.near;
        float x, G = 0;                                                                                 // the sine of the Bragg angle, and the grain's strain
        if (f >= FAMILIES) x = sqrtf(q);
        else if (edged) { G = grain(m.off, m.mean, m.wide, 0.5f * erfcf((m.off - m.mean) * 0.70710678f / m.wide), q); x = min((1 + m.off) / (1 + G), 1.0f); }
        else x = min(l / edge[f], 1.0f);
        const float az = 6.2831853f * (m1 + unit((unsigned)j * 2700274805u + T[2])) / M1, cs = 1 - 2 * x * x, sn = 2 * x * sqrtf((1 - x) * (1 + x));
        d[0] = cs; d[1] = sn * cosf(az); d[2] = sn * sinf(az);
        const float back[3] = {-d[0], -d[1], -d[2]}, ds = leave(p, back, box) / steps, z = (G - m.mean) / m.wide;
        float between = 0; total = path = 0;
        for (int s = 0; s < steps; ++s) {
            const float a = (s + 0.5f) * ds;
            float full[METALS], e[METALS][6], step = 0; Ways way;
            if (look(grid, placed(p, back, a, box), full, way, e) < 1e-5f) continue;
            for (int k = 0; k < METALS; ++k) {
                const Node& o = all[k];
                step += full[k] * ds * (o.near >= 0 ? o.fixed + o.part * open(o, o.alpha * along(e[k], d) + o.beta * (e[k][0] + e[k][1] + e[k][2]), 0) : o.fixed);
            }
            float w = full[own] * expf(-(depth(all, way) + between + 0.5f * step)) * ds;
            if (edged) {                                                                                // the chance of this grain here, over that in the whole sample
                const float v = (G - m.alpha * e[own][0] - m.beta * (e[own][0] + e[own][1] + e[own][2])) / m.spread;
                w *= m.wide / m.spread * expf(0.5f * (z * z - v * v));
            }
            between += step; total += w; path += w * (p[0] - a * d[0] + a);
        }
        path /= max(total, 1e-30f);
        total *= S[TOTAL - 1] / M1;
        atomicAdd(arrived + n * J + j, total);
    }
    // the cell's metal: the strain that its nearest edge's family sees in this cell, the family's open share, and how much more it scatters here than in the running sums S
    const int own = (int)p[METAL], near = (int)all[own].near, first = BEGIN[own], last = BEGIN[own + 1] - 1; const Node& m = all[own];
    const float *e = p + STRAIN, drawn = near >= 0 ? 0.5f * erfcf((m.off - m.mean) * 0.70710678f / m.wide) : 1, below = first ? S[first - 1] : 0;
    const float here = near >= 0 ? m.alpha * along(e, d) + m.beta * (e[0] + e[1] + e[2]) : 0, chance = near >= 0 ? open(m, here, 0) : 0, more = near >= 0 ? m.part * (chance - drawn) : 0;
    const float top = S[last] - below + more;
    if (!(top > 0) || !(total > 0)) return;
    // the last reflection sends the neutrons onto a ring about d. Only the ring's part near the detector is followed, and its azimuths are counted from the direction to the detector's middle
    const float *c = aim + 4 * j, to = dot(d, c);
    float side[3] = {c[0] - to * d[0], c[1] - to * d[1], c[2] - to * d[2]};
    const float norm = max(sqrtf(dot(side, side)), 1e-6f);
    for (int k = 0; k < 3; ++k) side[k] /= norm;
    const float up[3] = {d[1] * side[2] - d[2] * side[1], d[2] * side[0] - d[0] * side[2], d[0] * side[1] - d[1] * side[0]};
    const float shift = unit((unsigned)(i1 * M2) * 1981725831u + T[5]), weight = total * p[3] * top / M2;
    for (int m2 = 0; m2 < M2; ++m2) {
        const unsigned int i2 = i1 * M2 + m2;
        const float pick = unit(i2 * 2313257607u + T[3]) * top;
        int f = first;
        while (f < last && S[f] - below + (near >= 0 && f >= near ? more : 0) <= pick) ++f;
        const float x = f == near ? min((1 + m.off) / (1 + grain(m.off, here, m.spread, chance, unit(i2 * 1697708842u + T[4]))), 1.0f) : min(l / edge[f], 1.0f);
        const float cs = 1 - 2 * x * x, sn = 2 * x * sqrtf((1 - x) * (1 + x)), k = (c[3] - to * cs) / max(norm * sn, 1e-9f);
        if (k >= 1) continue;
        const float far = acosf(max(k, -1.0f)), az = far * (2 * (m2 + shift) / M2 - 1), ca = sn * cosf(az), sa = sn * sinf(az), fwd = cs * d[0] + ca * side[0] + sa * up[0];
        if (fwd < 1e-3f) continue;
        const float t1 = (cs * d[1] + ca * side[1] + sa * up[1]) / fwd, t2 = (cs * d[2] + ca * side[2] + sa * up[2]) / fwd;
        const float w = weight * (far * 0.31830989f) * expf(-depth(all, out_at(out + j * WAYS * WAYS * METALS, t1, t2, planes[4])));
        const float late = path + (planes[0] - p[0]) / fwd - planes[0];
        for (int g = 0; g < 3; ++g) {
            const float fly = planes[g] - p[0], cc = (p[1] + t1 * fly + planes[3]) * SCALE + 0.5f * SQUARES - 0.5f, rr = (p[2] + t2 * fly) * SCALE + 0.5f * SQUARES - 0.5f;
            if (!(cc > 0 && cc < SQUARES - 1 && rr > 0 && rr < SQUARES - 1)) continue;
            const int ci = (int)cc, ri = (int)rr; const float wc = cc - ci, wr = rr - ri;
            for (int q = 0; q < 4; ++q) {
                float* at = image + 4 * (((size_t)n * SQUARES + ri + (q >> 1)) * SQUARES + ci + (q & 1));
                const float u = w * (q >> 1 ? wr : 1 - wr) * (q & 1 ? wc : 1 - wc);
                atomicAdd(at + (g ? g + 1 : 0), u);
                if (!g) atomicAdd(at + 1, u * late);
            }
        }
    }
}

// The neutrons that come to each cell along each direction (nodes, directions, cells). emit (nodes, directions, metals, grid points) is what a unit of each metal sends along the direction.
// Without emit, the beam's first collisions in the metal only take its place, one for a unit of that metal. mu (nodes, metals) is the attenuation of the full metals.
extern "C" __global__ void between_cells(const float4* __restrict__ grid, const float* __restrict__ cells, const float* __restrict__ box, const float* __restrict__ directions, const float* __restrict__ mu,
                                         const float* __restrict__ emit, float* __restrict__ psi, int count, int J, int D, int steps, int only)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const int j = id % J, q = id / J % D, n = id / J / D;
    const float *p = cells + CELL * j, *d = directions + 3 * q, *m = mu + n * METALS, back[3] = {-d[0], -d[1], -d[2]}, ds = leave(p, back, box) / steps;
    const float* E = emit ? emit + ((size_t)n * D + q) * METALS * POINTS : 0;
    float between = 0, sum = 0;
    for (int s = 0; s < steps; ++s) {
        const Corners c = placed(p, back, (s + 0.5f) * ds, box);
        float total = 0, before = 0, step = 0, sent = 0;
        for (int a = 0; a < METALS; ++a) {
            float full = 0, way = 0, e = 0, has = 0;
            for (int k = 0; k < 8; ++k) {
                const float4 f = grid[3 * (a * POINTS + c.at[k])];
                full += c.w[k] * f.x; way += c.w[k] * f.y;
                if (E && f.x > 1e-3f) { e += c.w[k] * E[a * POINTS + c.at[k]]; has += c.w[k]; }
            }
            total += full; before += m[a] * way; step += m[a] * full * ds;
            if (E) sent += (has > 1e-3f ? e / has : 0) * full; else if (a == only) sent = full;
        }
        sum += sent * expf(-((E ? 0 : before / max(total, 1e-6f)) + between + 0.5f * step)) * ds;
        between += step;
    }
    psi[((size_t)n * D + q) * J + j] = sum;
}
"""


def _blocks(count):
    """The blocks and the threads of a launch over count threads."""
    return (-(-count // BLOCK), 1, 1), (BLOCK, 1, 1)


def _between(table, x):
    """The rows of table at the fractional numbers x, by linear interpolation."""
    x = x.clamp(0, len(table) - 1.001)
    i = x.floor().long()
    w = (x - i).view(-1, *[1] * (table.dim() - 1))
    return table[i] * (1 - w) + table[i + 1] * w


class _Cells:
    """The metals of one view on a grid of size points along each side of their box, joined into cells x cells x cells cells for each metal. The box is in the view's
    frame: along the beam, the channels and the rows, in voxels from the rotation axis."""

    def __init__(self, full, strain, low, high, cells, ways, way_steps, reach, kernels):
        """full (metals, size, size, size) is the share of each metal, and strain (metals, 6, size, size, size) its strain times that share, in the order of PAIRS."""
        dev, metals, size = full.device, len(full), full.shape[-1]
        self.size, self.ways, self.kernels, self.reach = size, ways, kernels, reach
        low, step = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (low, (high - low) / size))
        self.box = torch.cat([low, step, low.new_tensor([reach])]).contiguous()
        E, whole = strain / full.clamp_min(1e-6)[:, None], full.sum(0)
        way = torch.stack([full, full * E[:, 0], full * E[:, :3].sum(1), full * E[:, 0] ** 2], 1)
        way = (way.cumsum(2) - 0.5 * way) * step[0]                                              # the beam's way in each metal to each point
        self.grid = torch.cat([full[:, None], way * whole, torch.zeros_like(full)[:, None], E * full[:, None]], 1).movedim(1, -1).contiguous()
        at = torch.meshgrid(*[(torch.arange(size, device=dev) + 0.5) * step[k] + low[k] for k in range(3)], indexing='ij')
        self.on, tables = [], []                                                                 # the parts of the grid in which each metal has a cell
        for a in range(metals):
            joined = F.avg_pool3d(torch.cat([full[a][None], torch.stack([*at, *way.flatten(0, 1), *E[a]]) * full[a]])[None], size // cells)[0]
            self.on.append(torch.nonzero(joined[0] > LEAST_SHARE))
            joined = joined[(slice(None), *self.on[a].T)]
            share, mean = joined[0], (joined[1:] / joined[0]).T
            tables.append(torch.cat([mean[:, :3], (share * step.prod() * (size // cells) ** 3)[:, None], mean[:, 3:], torch.full_like(mean[:, :1], a), torch.zeros_like(mean[:, :1])], 1))
        self.each, self.table = [len(x) for x in tables], torch.cat(tables).contiguous()          # the cells of one metal after those of the other
        self.count = len(self.table)
        self.place, self.amount, self.way = self.table[:, :3], self.table[:, 3], self.table[:, 4:4 + 4 * metals].reshape(-1, metals, 4)
        self.out = torch.empty(self.count, ways, ways, metals, 4, device=dev)
        count = self.count * ways ** 2
        kernels.launch('ways_out', *_blocks(count), self.grid, self.table, self.box, self.out, count, way_steps)


class CellLight:
    """The scattering in one volume, for the views of view().

    V (n, n, n) holds the volume fractions and E (n, n, n, 6) the strain in the order xx, yy, zz, xy, yz, xz, or None. wavelengths are the centres of
    evenly spaced bins in angstrom. The voxels are as wide as the detector's n x n pixels, and voxel is their width in cm. flight is the way from
    the neutrons' source to the detector in cm. metal describes a full voxel as for nvrtc_scatter.ScatteredLight, and spread is the strain's spread inside
    a voxel. The light is made on rows x rows squares that cover the detector. cells is the number of cells along the sample, a multiple of CELLS_STEP. More of
    them make the light more accurate.

    A sample of several metals has V (n, n, n, metals), E (n, n, n, metals, 6), a list of metals and a list of spreads. The factor of view() is then a list too."""

    def __init__(self, V, E, wavelengths, voxel, flight, metal, spread, rows=32, cells=CELLS, device='cuda'):
        if cells < CELLS_STEP or cells % CELLS_STEP:
            raise ValueError(f'cells must be a multiple of {CELLS_STEP}, not {cells}')
        lam = np.asarray(wavelengths, float)

        def put(x):
            return torch.as_tensor(np.ascontiguousarray(x) if not torch.is_tensor(x) else x, dtype=torch.float32, device=device).contiguous()
        several = isinstance(metal, (list, tuple))
        V, metals, spreads = put(V), metal if several else [metal], spread if several else [spread]
        V, E = V if several else V[..., None], None if E is None else put(E) if several else put(E)[..., None, :]
        if not float(V.sum()) > 0:
            raise ValueError('the volume holds no metal')
        self.of = [a for a in range(len(metals)) if float(V[..., a].sum()) > 0]               # a metal that the volume does not hold is left out
        self.V, self.lam, self.metals, self.begin = V[..., self.of].movedim(-1, 0).contiguous(), put(lam), [], [0]
        for a in self.of:
            keep = metals[a]['edges'] > lam[0] * (1 - MARGIN)
            keep[np.argmax(metals[a]['edges'])] = True                    # the kernels need at least one edge
            edge, jump, response = (put(np.asarray(metals[a][k])[keep]) for k in ('edges', 'jumps', 'response'))
            self.metals.append(dict(keep=keep, edge=edge, jump=jump, response=response, rest=put(metals[a]['rest']), even=put(metals[a]['even']), spread=max(float(spreads[a]), LEAST_SPREAD)))
            self.begin.append(self.begin[-1] + len(edge))
        self.edge = torch.cat([m['edge'] for m in self.metals]).contiguous()
        self.step, self.voxel, self.stretch = float(lam[1] - lam[0]), float(voxel), float(voxel / flight)
        self.n, self.rows, self.side, self.cells, self.device = self.V.shape[-1], rows, rows + 2 * PAD, cells, device
        self.strained = torch.zeros(len(self.of), 6, *self.V.shape[1:], device=device) if E is None else E[..., self.of, :].movedim((-2, -1), (0, 1)) * self.V[:, None]
        self.first, self.last = self._ends()
        defines = dict(METALS=len(self.of), BEGINS='{' + ','.join(map(str, self.begin)) + '}', FAMILIES=len(self.edge), SQUARES=self.side, SCALE=f'{rows / self.n!r}f')
        names = 'ways_out', 'even_light', 'reflected', 'between_cells'
        size = GRID * cells // CELLS
        self.kernels = compiled(SOURCE, names, SIZE=size, WAYS=KNOTS, **defines), compiled(SOURCE, names, SIZE=LATE_CELLS, WAYS=LATE_KNOTS, **defines)
        # places of the volume at which the grid is filled: at least one in each voxel along the box
        self.size, self.places = size, max(PLACES, math.ceil(float((self.last - self.first).max()) * 3 ** 0.5 / size))
        self.nodes, self.late_nodes = self._wavelengths()
        i = torch.arange(DIRECTIONS, device=device) + 0.5                 # an even spiral over the sphere around the beam
        c, azimuth = 1 - 2 * i / DIRECTIONS, math.pi * (1 + 5 ** 0.5) * i
        s = torch.sqrt(1 - c * c)
        self.directions = torch.stack([c, s * torch.cos(azimuth), s * torch.sin(azimuth)], -1).contiguous()
        self.angles = torch.linspace(0, math.pi, ANGLES, device=device)

    def _ends(self):
        """The first and the last corner of the box around the metal in voxels, without the share OUTSIDE of the metal at each end of each axis."""
        ends = []
        for axis in range(3):
            passed = self.V.double().sum([0] + [1 + k for k in range(3) if k != axis]).cumsum(0)
            inside = torch.nonzero((passed > OUTSIDE * passed[-1]) & (passed - passed.diff(prepend=passed[:1] * 0) < (1 - OUTSIDE) * passed[-1]))
            ends.append((float(inside[0]) - 0.5, float(inside[-1]) + 0.5))
        return np.array(ends).T

    def radius(self, turn, shift):
        """The distance from the rotation axis to the farthest corner of the box around the metal in cm, for a series with this turn and shift."""
        ends, centre = (self.first, self.last), (self.n - 1) / 2 - turn @ np.asarray(shift, float)
        corners = np.array([[ends[i][0], ends[j][1], ends[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - centre
        return float(np.hypot(corners @ turn[:, 0], corners @ turn[:, 1]).max()) * self.voxel

    # ---- the wavelengths of the calculation
    def _wavelengths(self):
        """The wavelengths of the first two collisions, and those of the later ones."""
        lo, hi = float(self.lam[0]), float(self.lam[-1])
        edges, inside, strong, wide = self.edge.cpu().numpy().astype(float), [], [], []
        jumps = torch.cat([m['jump'] for m in self.metals])
        for V, E, m in zip(self.V, self.strained, self.metals):
            solid = V > 0.5 * V.max()
            size = float((E[:3] ** 2).sum(0)[solid].mean() + 2 * (E[3:] ** 2).sum(0)[solid].mean()) / 3       # the mean square of a normal strain
            wide.append(m['spread'] ** 2 + size)
        over = min(OVER * math.sqrt(max(wide)), MARGIN)
        for a, m in enumerate(self.metals):
            own = m['edge'].cpu().numpy().astype(float)
            here = [k for k, e in enumerate(own) if lo < e and e * (1 - BELOW[-1]) < hi]
            below = self.lam.new_tensor([own[k] * (1 - over) for k in here])
            share = m['jump'][here] / self._attenuation(m, below, m['edge'], m['spread'], 1.0)[1] if here else []
            inside += [self.begin[a] + k for k in here]
            strong += [self.begin[a] + k for k, s in zip(here, share) if s > STRONG]
        full = np.concatenate([-np.array(BELOW), np.linspace(0, over, math.ceil(over / BEYOND) + 1)[1:]])

        def spaced(near, gap):
            at = np.concatenate([[lo, hi], *[edges[k] * (1 + np.array([-over, 0, over])) for k in inside], *near])
            at = np.unique(np.round(np.clip(at, lo, hi), DECIMALS))
            steps = [np.linspace(a, b, max(1, math.ceil((b - a) / gap)) + 1)[1:] for a, b in zip(at[:-1], at[1:])]
            return self.lam.new_tensor(np.concatenate([at[:1], *steps])).contiguous()
        first = [edges[k] * (1 + (full if k in strong else -np.array(BELOW_WEAK))) for k in inside]
        most = [edges[k] * (1 + full) for k in sorted(inside, key=lambda k: -float(jumps[k]))[:1]]
        return spaced(first, GAP), spaced(most, LATE_GAP)

    def _bins(self, image, nodes):
        """Interpolates image (4, nodes, squares) to all wavelength bins."""
        i = torch.searchsorted(nodes, self.lam, right=True).clamp(1, len(nodes) - 1)
        w = ((self.lam - nodes[i - 1]) / (nodes[i] - nodes[i - 1])).clamp(0, 1)[None, :, None]
        return image[:, i - 1] * (1 - w) + image[:, i] * w

    # ---- the metal
    def _row(self, lam):
        """The number of each wavelength in the list of bins, with fractions."""
        return (lam - self.lam[0]) / self.step

    def _attenuation(self, metal, lam, edge, spread, heights):
        """The scattering of each family (nodes, families) and the whole attenuation (nodes) of the full metal per voxel length, for edges at these wavelengths
        with this spread. heights scales the families."""
        off = lam[:, None] / edge - 1
        sig = metal['jump'] * (1 + off) ** 2 * heights * 0.5 * torch.erfc(off / (math.sqrt(2) * spread))
        return sig, _between(metal['rest'], self._row(lam)) + sig.sum(1)

    def _table(self, lam, heights, mean, wide):
        """The wavelengths' numbers for the kernels (nodes, metals, 9), and the running sums of the scattering (nodes, families + metals), the even ones last. heights, mean
        and wide are lists with one entry for each metal. mean and wide (families) describe the normal law from which the strain of each family's grains is drawn."""
        nodes, scattered, row = [], [], torch.arange(len(lam), device=lam.device)
        for a, m in enumerate(self.metals):
            off = lam[:, None] / m['edge'] - 1
            gap, near = off.abs().min(1)
            has = gap < MARGIN
            whole = m['jump'] * (1 + off) ** 2 * heights[a]
            sig = whole * (off < 0)
            part, off = torch.where(has, whole[row, near], 0.0), off[row, near]
            sig[row[has], near[has]] = 0
            fixed = _between(m['rest'], self._row(lam)) + sig.sum(1)
            law = mean[a][near], wide[a][near]
            sig[row[has], near[has]] = (part * 0.5 * torch.erfc((off - law[0]) / (math.sqrt(2) * law[1])))[has]
            nodes.append(torch.stack([fixed, part, off, torch.where(has, near + self.begin[a], -1).float(), *m['response'][near].T, *law, torch.full_like(fixed, m['spread'])], 1))
            scattered.append(sig)
        even = [_between(m['even'], self._row(lam))[:, None] for m in self.metals]
        return torch.stack(nodes, 1).contiguous(), torch.cat(scattered + even, 1).cumsum(1).contiguous()

    # ---- one view
    def view(self, turn, shift, offset, angle, distance, span, key=0, factor=None):
        """Returns the light of one view over the open beam (rows, rows, bins), and its derivative with respect to the logarithm of the distance. Neither
        holds the pulse's resolution.

        turn, shift, offset, angle and factor are those of nvrtc_scatter.ScatteredLight.view. distance is that from the rotation axis to the detector in cm.
        The derivative is the difference between the distances divided and multiplied by span. key shifts the directions. Views with different keys have
        independent small errors."""
        factors = [None] * len(self.of) if factor is None else [factor[a] for a in self.of] if isinstance(factor, (list, tuple)) else [factor]
        heights = [None if f is None else torch.as_tensor(f, device=self.device).float()[torch.as_tensor(m['keep'], device=self.device)].T.contiguous() for f, m in zip(factors, self.metals)]
        beam, across, axis = turn @ [math.cos(angle), math.sin(angle), 0.0], turn @ [-math.sin(angle), math.cos(angle), 0.0], turn @ [0.0, 0.0, 1.0]
        frame, centre = np.stack([beam, across, axis]), (self.n - 1) / 2 - turn @ np.asarray(shift, float)
        ends = self.first, self.last
        corners = (np.array([[ends[i][0], ends[j][1], ends[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - centre) @ frame.T
        low, high = corners.min(0), corners.max(0)
        full, strain = self._fill(frame, centre, low, high)
        # the strain that each family sees along the beam (families, places): its mean, its scatter and its largest distance from the mean
        mean, var, wide = [], [], []
        for m, one, E in zip(self.metals, full, strain):
            held = one > LEAST_SHARE
            share = one[held] / one[held].sum().clamp_min(torch.finfo(one.dtype).tiny)
            seen = m['response'] @ (torch.stack([E[0], E[:3].sum(0)])[:, held] / one[held])
            mean.append(seen @ share)
            var.append((seen - mean[-1][:, None]) ** 2 @ share)
            far = (seen - mean[-1][:, None]).abs().amax(1) if len(share) else torch.zeros_like(mean[-1])
            wide.append(torch.sqrt(m['spread'] ** 2 + torch.maximum(var[-1], (far / FAR) ** 2)))
        distance = distance / self.voxel
        half, rim = 0.5 * self.n * (1 + 2 * PAD / self.rows), max(np.abs(low[1:]).max(), np.abs(high[1:]).max())
        free = distance / span - high[0]
        if free <= 0:
            raise ValueError(f'the detector must stay behind the sample at the distance {distance * self.voxel:.3g} cm divided by {span}, and the sample reaches {high[0] * self.voxel:.3g} cm behind the axis')
        reach = (half + abs(offset) + rim) / free
        planes = self.lam.new_tensor([distance, distance / span, distance * span, offset, reach])

        metal = _Cells(full, strain, low, high, self.cells, KNOTS, WAY_STEPS, reach, self.kernels[0])
        at = [1.0 if h is None else _between(h, self._row(self.nodes)) for h in heights]
        light = self._bins(self._early(metal, at, mean, wide, planes, key), self.nodes)
        pool = self.size // LATE_CELLS
        metal = _Cells(F.avg_pool3d(full[None], pool)[0], F.avg_pool3d(strain, pool), low, high, LATE_CELLS, LATE_KNOTS, LATE_WAY_STEPS, reach, self.kernels[1])
        at = [1.0 if h is None else _between(h, self._row(self.late_nodes)) for h in heights]
        light = light + self._bins(self._late(metal, at, mean, var, planes, DETOUR * float(high[0] - low[0])), self.late_nodes)

        light, delay, near, far = (light * (self.rows / self.n) ** 2).view(4, -1, self.side, self.side)
        light = light - torch.gradient(delay * self.lam[:, None, None] * self.stretch / self.step, dim=0)[0]      # late neutrons count at longer wavelengths
        inner = slice(PAD, -PAD)
        return light[:, inner, inner].permute(1, 2, 0), ((far - near) / (2 * math.log(span)))[:, inner, inner].permute(1, 2, 0)

    def _fill(self, frame, centre, low, high):
        """The share of each metal on the grid (metals, size, size, size), and its strain in the view's frame times that share (metals, 6, size, size, size)."""
        A, centre, middle, half = (self.lam.new_tensor(x) for x in (frame, centre, (low + high) / 2, (high - low) / 2))
        points = self.size * self.places
        line = torch.linspace(-1 + 1 / points, 1 - 1 / points, points, device=self.device)
        parts = []
        for part in line.split(self.places * max(1, SLAB // (self.places * points ** 2))):       # whole grid points, and at most SLAB places at once
            at = torch.stack(torch.meshgrid(part, line, line, indexing='ij'), -1)
            at = ((((at * half + middle) @ A + centre) * 2 + 1) / self.n - 1).flip(-1)[None]
            parts.append(torch.cat([F.avg_pool3d(F.grid_sample(x, at, mode='nearest', align_corners=False), self.places)[0] for x in (self.V[None], self.strained.flatten(0, 1)[None])]))
        parts, metals = torch.cat(parts, 1), len(self.of)
        xx, yy, zz, xy, yz, xz = parts[metals:].unflatten(0, (metals, 6)).unbind(1)
        M = torch.stack([torch.stack(r) for r in ((yy, xy, yz), (xy, xx, xz), (yz, xz, zz))])      # the volume's axes are (y, x, z)
        M = torch.einsum('ai,ijmxyz,bj->abmxyz', A, M, A)
        return parts[:metals], torch.stack([M[a, b] for a, b in PAIRS], 1)

    def _spread_out(self, image):
        """Interpolates an image on a few places of the detector and its pad (4, nodes, places, places) to the light of its squares (4, nodes, squares)."""
        return F.interpolate(image, size=(self.side, self.side), mode='bicubic', align_corners=True).flatten(2) * (self.n / self.rows) ** 2

    def _half(self):
        """Half the width of the squares with their pad, from the first square's centre to the last one's, in voxels."""
        return 0.5 * self.n * (1 + (2 * PAD - 1) / self.rows)

    def _early(self, metal, heights, mean, wide, planes, key):
        """The light of one and two collisions (4, nodes, squares)."""
        lam, count, half = self.nodes, metal.count, self._half()
        nodes, part = self._table(lam, heights, mean, wide)
        corners = self.lam.new_tensor([[a * half, b * half] for a in (-1, 1) for b in (-1, 1)]) - torch.stack([planes[3], 0 * planes[3]])
        to = torch.cat([(planes[1] - metal.place[:, None, :1]).expand(-1, 4, 1), corners[None] - metal.place[:, None, 1:]], -1)
        to = F.normalize(to, dim=-1)
        aim = F.normalize(to.sum(1), dim=-1)
        aim = torch.cat([aim, (to * aim[:, None]).sum(-1).amin(1, keepdim=True)], 1).contiguous()
        shifts = torch.randint(-2 ** 31, 2 ** 31, (2, len(lam), OFFSETS), generator=torch.Generator().manual_seed(key)).to(torch.int32).to(self.device)
        image, arrived = torch.zeros(len(lam), self.side, self.side, 4, device=self.device), torch.zeros(len(lam), count, device=self.device)
        for before, after, direct, shift in ((1, ONCE, 1, shifts[1]), (FIRST, SECOND, 0, shifts[0])):
            threads = len(lam) * count * before
            metal.kernels.launch('reflected', *_blocks(threads), metal.grid, metal.table, aim, metal.out, lam, nodes, part, self.edge, shift.contiguous(), metal.box, planes, image, arrived,
                                 threads, count, before, after, STEPS, direct)
        # what comes to each cell scatters evenly as well
        length, along, trace, square = metal.way.unbind(-1)                                         # (cells, metals)
        fixed, open_, off, near, alpha, beta = (x[:, None] for x in nodes[..., :6].unbind(-1))      # (nodes, 1, metals)
        spread, r = nodes[:, None, :, 8], 1 / length.clamp_min(1e-6)
        width = torch.sqrt(2 * (spread ** 2 + alpha ** 2 * (square * r - (along * r) ** 2).clamp_min(0)))
        part_open = torch.where(near >= 0, open_ * 0.5 * torch.erfc((off - (alpha * along + beta * trace) * r) / width), 0.0)
        even = torch.cat([_between(m['even'], self._row(lam))[:, None].expand(-1, k) for m, k in zip(self.metals, metal.each)], 1)
        source = (even * (arrived + torch.exp(-(length * (fixed + part_open)).sum(-1))) / (4 * math.pi)).contiguous()
        glow, threads = torch.empty(len(lam), GLOW, GLOW, 4, device=self.device), 3 * len(lam) * GLOW ** 2
        metal.kernels.launch('even_light', *_blocks(threads), metal.table, metal.out, nodes, source, planes, glow, half, threads, count, GLOW)
        return image.permute(3, 0, 1, 2).flatten(2) + self._spread_out(glow.permute(3, 0, 1, 2))

    def _late(self, metal, heights, mean, var, planes, detour):
        """The light of three and more collisions (4, nodes, squares). detour is about how much longer their flights are, in voxels."""
        lam, count, size, d, solid = self.late_nodes, metal.count, metal.size, self.directions, 4 * math.pi / DIRECTIONS
        mus, flows, starts = [], [], []
        for a, m in enumerate(self.metals):
            edge = m['edge'] * (1 + mean[a])
            sig, mu = self._attenuation(m, lam, edge, torch.sqrt(m['spread'] ** 2 + var[a]), heights[a])
            even = _between(m['even'], self._row(lam))[:, None]
            cone = torch.exp(-0.5 * ((self.angles - 2 * torch.asin((lam[:, None] / edge).clamp(max=1))[..., None]) / (0.5 * BLUR * math.sqrt(solid))) ** 2)
            norm = 2 * math.pi * (cone @ torch.sin(self.angles)) * (self.angles[1] - self.angles[0])
            table = ((sig / norm)[..., None] * cone).sum(1) + even / (4 * math.pi)                 # per steradian, at each angle

            def scattered(a, b, table=table):
                """The scattering from the directions a into the directions b (nodes, a, b) per steradian."""
                return table[:, (torch.acos((a @ b.T).clamp(-1, 1)) / math.pi * (ANGLES - 1)).round().long()]

            def whole(K, all_=sig.sum(1) + even[:, 0]):
                """Scales K so that all directions together take the full scattering."""
                return K * (all_[:, None, None] / (K.sum(-1, keepdim=True) * solid).clamp_min(1e-30))
            mus.append(mu)
            starts.append(whole(scattered(d.new_tensor([[1.0, 0, 0]]), d))[:, 0])
            flows.append((whole(scattered(d, d)) * solid, scattered))
        mu = torch.stack(mus, 1).contiguous()
        knots = torch.linspace(-1 + 1 / LATE_KNOTS, 1 - 1 / LATE_KNOTS, LATE_KNOTS, device=self.device) * metal.reach
        t1, t2 = (x.reshape(-1) for x in torch.meshgrid(knots, knots, indexing='ij'))
        aways = [scattered(d, F.normalize(torch.stack([torch.ones_like(t1), t1, t2], -1), dim=-1)) * solid for _, scattered in flows]
        psi, threads = torch.empty(len(lam), DIRECTIONS, count, device=self.device), len(lam) * DIRECTIONS * count

        def fly(emit, only=0):
            metal.kernels.launch('between_cells', *_blocks(threads), metal.grid, metal.table, metal.box, d, mu, emit, psi, threads, count, DIRECTIONS, LATE_STEPS, only)
        come = 0
        for a, first in enumerate(starts):
            fly(None, a)
            come = come + psi * first[..., None]
        psi.copy_(come)
        metals, seen = len(self.of), 0
        emit = torch.zeros(len(lam), DIRECTIONS, metals * size ** 3, device=self.device)
        at = [((a * size + on[:, 0]) * size + on[:, 1]) * size + on[:, 2] for a, on in enumerate(metal.on)]
        for _ in range(3, LAST + 1):
            for (turned, _), to, one in zip(flows, at, psi.split(metal.each, -1)):
                emit[:, :, to] = torch.bmm(turned.transpose(1, 2), one)
            fly(emit)
            seen = seen + torch.cat([torch.bmm(away.transpose(1, 2), one) for away, one in zip(aways, psi.split(metal.each, -1))], -1)       # (nodes, knots, cells)
        seen = seen.transpose(1, 2).reshape(len(lam), -1)
        half, cell = self._half(), torch.arange(count, device=self.device)[None]
        y = torch.linspace(-half, half, LATE_GLOW, device=self.device)
        row, channel = (x.reshape(-1, 1) for x in torch.meshgrid(y, y - planes[3], indexing='ij'))
        out = torch.empty(4, len(lam), LATE_GLOW ** 2, device=self.device)

        def corners(t1, t2, low, high):
            """The four knots around the tangents t1 and t2 in a table over knots x knots tangents for each cell, with their weights. low and high are the table's ends."""
            a, b = (((t - low) / (high - low) * (LATE_KNOTS - 1)).clamp(0, LATE_KNOTS - 1.001) for t in (t1, t2))
            i, j = a.floor().long(), b.floor().long()
            a, b, start = a - i, b - j, (cell * LATE_KNOTS + i) * LATE_KNOTS + j
            return ((1 - a) * (1 - b), start), ((1 - a) * b, start + 1), (a * (1 - b), start + LATE_KNOTS), (a * b, start + LATE_KNOTS + 1)
        lengths = metal.out[..., 0].flatten(0, 2).T                                                # (metals, cells times knots times knots)
        for channel_, plane in ((0, planes[0]), (2, planes[1]), (3, planes[2])):
            way = plane - metal.place[:, 0]
            t1, t2 = (channel - metal.place[:, 1]) / way, (row - metal.place[:, 2]) / way
            q = torch.sqrt(1 + t1 ** 2 + t2 ** 2)
            w = sum(v * seen[:, i] for v, i in corners(t1, t2, knots[0], knots[-1]))
            gone = sum(mu[:, a, None, None] * sum(v * length[i] for v, i in corners(t1, t2, -metal.reach, metal.reach)) for a, length in enumerate(lengths))
            w = w * torch.exp(-gone) * (metal.amount / (q ** 3 * way ** 2))
            out[channel_] = w.sum(-1)
            if channel_ == 0:
                out[1] = (w * (metal.place[:, 0] + detour + way * q - plane)).sum(-1)
        return self._spread_out(out.view(4, len(lam), LATE_GLOW, LATE_GLOW))
