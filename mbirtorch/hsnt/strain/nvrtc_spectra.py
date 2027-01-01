"""Compiled passes over the spectra of a tomographic strain fit: the data loss, its gradients and its Fisher information.

FastSpectra gives what FitB (model.py) gives with data_loss, ray_system, global_system and its Jacobians, to single precision, in a
small part of their time. One FastSpectra covers one material with a harmonic texture of the degrees 4, 6 and 8 (shape model 'cubic468'), elastic anisotropy, the
edges' spread and skew, averaged rays, a detector gain and ray weights. unsupported() says what a fit has that it does not cover.

The metal's own spread of strain (its microstrain) may have a second part besides the normal one, whose law has heavy tails: the broadening by the
crystallites' finite size or the strains around dislocations. set_second_spread() adds it. The package's passes
know the normal part alone.

The detector may see more light than the sample transmits, for example that of the neutrons that scatter in the sample. The attribute added
holds such light (see FastSpectra), and None stands for no light. The package's passes do not know it.

An edge may also show a strain on a ray that differs from the ray's mean strain, for example because the texture weights the grains along the ray. put_moves() gives these differences to the passes. The package's passes do not know them.

A sample of several metals has one FastSpectra for each metal. The transmission of a ray is the product of the metals' transmissions. The attribute others
lists the FastSpectra of the other metals, and every pass multiplies each ray's light by what they transmit. The pulse kernel, the data and the detector gain
must be the same for all.

The grains may take out less than the sum of their planes. set_extinction() gives the law to the passes. The law depends on how far a
wavelength lies below the edge, so its profile moves with the edge when the metal is strained. The passes take this in full next to an edge, and to first order
in the strain farther away. The package's passes do not know the law.

One pass goes over the detector pixels in chunks. A kernel sums the transmissions of a pixel's rays on the model's fine wavelength grid. A matrix
product then applies the pulse kernel, and another kernel compares the result with the data. The pulse kernel is linear, so it may follow the mean
over the pixel's rays. Every wavelength is a position on the fine grid, in units of its spacing, so that single precision loses nothing at an edge."""
import math

import torch

from . import model as strain_model, nvrtc
from .memory import HalfArray

LEAST_LEFT = 1e-10            # _strongest: a pixel's directions end where less than this share of its largest curvature is left
LEAST_MODEL = 1e-12            # the smallest modelled transmission, as in the package's own passes
FLOOR_MARGIN = 1e-3            # a ray whose texture factor may come this close to its floor takes the sum that applies the floor to every edge
BAND_GROUPS = 8                # the matrix products that apply the pulse kernel. Each takes a part of the bins and the fine grid that they see
TAILS_REACH = 3.5              # with set_second_spread(): bins farther than this many widths from an edge take the sharp step's share
CHUNK_BYTES = 6e9              # about how much memory the arrays of one chunk of pixels take, ...
FREE_SHARE = 0.25              # ... and at most this share of the free memory
THREADS = 256                  # threads per pixel of the kernels that make the spectra
SUM_THREADS = 64               # threads per pixel or ray of the kernels that sum over the bins
DEGREES = 3                    # the texture degrees that the kernels take
TEXTURE_BYTES = 5e8            # about how much memory a chunk of the rays' texture coefficients takes

SOURCE = r'''
// Positions on the fine grid are in units of its spacing. Bin i covers i - 1/2 to i + 1/2. The edges are sorted by falling wavelength.
struct Edge {
    float at, part;          // the unstrained edge's position, as a whole number and the rest, with 1/2 added
    float length;            // its wavelength over the spacing
    float alpha, beta;       // the edge's strain per unit of the ray's strain and per unit of its trace
    float k[3];              // the crystal's factor for each texture degree
};
// The state of the global parameters. below[n][i] holds the sum of the first n edges and the smooth part in fine bin i, and height[e][i] holds edge e
// alone. Their four numbers multiply one and a ray's three texture terms. below_a and height_a are their derivatives with respect to the logarithm of
// the lattice parameter at fixed edge positions. With extinction, kept[e][i] is the share of edge e's attenuation that remains, for an unstrained edge. This profile
// moves with the edge. below_strain[n][i] and below_trace[n][i] are the derivatives of below[n][i] with respect to the ray's strain and trace that this gives. The
// three are null without extinction.
struct Tables { const Edge* edges; const float4 *below, *height, *below_a, *height_a; const float* kept; const float4 *below_strain, *below_trace; };
// Each ray's path, strain, trace of the strain, spread and third cumulant of the strain, and texture terms (one and three terms). The spread holds the
// normal part of the metal's own spread. With LAWS > 1 the metal has a second part, and its law for each edge is a sum of LAWS normal laws.
// laws[e LAWS + j] holds the share of the metal and the variance of law j for edge e, which adds to the spread's square before alpha scales both. After them come their derivatives with respect to the UNKNOWNS
// numbers that describe the metal's own spread, in the same order. The first of these is the square of the normal part.
// veil[ray FINE + i] is what the sample's other metals transmit of ray number ray of the chunk in fine bin i. It is null for one metal.
// moves[ray EDGES + e] is a strain that edge e shows besides alpha times the ray's strain and beta times its trace, for the ray counted over all pixels.
struct Rays { const float *path, *strain, *trace, *spread, *cumulant; const float4* texture; const float2* laws; const float* moves; const float* veil; };

__device__ __forceinline__ float density(float z) { return 0.3989422804014327f * expf(-0.5f * z * z); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
// Returns the share of edge e's attenuation that remains in fine bin i when the edge has the given strain, over the share at no strain. by is its derivative with
// respect to the strain.
__device__ __forceinline__ float kept_ratio(const Tables& t, int e, int i, float strain, float& by)
{
    const float length = (float)i + (t.edges[e].length - t.edges[e].at), at = fminf(fmaxf((float)i - length * strain, 0.0f), FINE - 1.001f);
    const int j = (int)at;
    const float* k = t.kept + (long long)e * FINE;
    const float step = k[j + 1] - k[j];
    by = -length * step / k[i];
    return (k[j] + (at - (float)j) * step) / k[i];
}

// Returns the share of a bin that lies below an edge. The bin's lower end lies u below the edge's mean position. The position has the standard
// deviation w and the third cumulant k3. slope is the derivative with respect to the edge's strain, and grow the one with respect to w. length is the
// unstrained edge's wavelength, and rel is that wavelength over the strained one's.
template <bool SLOPE>
__device__ __forceinline__ float share_below(float u, float w, float k3, float length, float rel, float& slope, float& grow)
{
    if (!(w > SPREAD_MIN) || !(u > -REACH * w) || !(u < 1.0f + REACH * w)) {
        if (SLOPE) { slope = (u > 0.0f && u < 1.0f) ? length : 0.0f; grow = 0.0f; }
        return fminf(fmaxf(u, 0.0f), 1.0f);
    }
    const float inv = 1.0f / w, a = u * inv, b = (u - 1.0f) * inv, pa = density(a), pb = density(b);
    const float side = u > 0.5f ? 1.0f : -1.0f;                             // the tails are taken on the side where they are small
    const float ta = 0.5f * erfcf(side * a * 0.7071067811865475f), tb = 0.5f * erfcf(side * b * 0.7071067811865475f);
    const float q = k3 * inv * inv * (1.0f / 6.0f), skewed = q * (b * pb - a * pa);
    if (SLOPE) {
        const float move = side * (tb - ta) + q * inv * ((a * a - 1.0f) * pa - (b * b - 1.0f) * pb);
        grow = (pa - pb) + q * inv * (b * pb * (b * b - 3.0f) - a * pa * (a * a - 3.0f));
        slope = move * length + (grow * w + 3.0f * skewed) * rel;
    }
    return w * ((pa - side * a * ta) - (pb - side * b * tb)) + (u > 0.5f ? 1.0f : 0.0f) + skewed;
}

// The rays of one pixel in shared memory. Every thread of a block calls load() once. centre, width and skew give each ray's edges on the fine grid,
// relative to the edge's whole position, and moved each edge's strain. An edge has one width for each law of the metal's second part. The bins from first[e] to last[e] - 1 may be
// covered in part by edge e. A limited ray's texture factor may reach its floor.
struct Pixel {
    float centre[RAYS][EDGES], width[RAYS][EDGES][LAWS], skew[RAYS][EDGES], rel[RAYS][EDGES], moved[RAYS][EDGES], part[EDGES][LAWS], variance[EDGES][LAWS];
    int first[EDGES], last[EDGES], limited[RAYS];
    float4 term[RAYS];
    float way[RAYS], eps[RAYS], tau[RAYS];

    __device__ __forceinline__ void load(const Tables& t, const Rays& in, long long ray0)
    {
        const int me = threadIdx.x;
        if (me < RAYS) {
            const long long ray = ray0 + me;
            way[me] = in.path[ray]; eps[me] = in.strain[ray]; tau[me] = in.trace ? in.trace[ray] : 0.0f;
            term[me] = in.texture ? in.texture[ray] : make_float4(1.0f, 0.0f, 0.0f, 0.0f);
            limited[me] = 0;
        }
        if (me < EDGES * LAWS) { part[me / LAWS][me % LAWS] = in.laws[me].x; variance[me / LAWS][me % LAWS] = in.laws[me].y; }
        __syncthreads();
        if (me < RAYS * EDGES) {
            const int r = me / EDGES, e = me % EDGES;
            const Edge edge = t.edges[e];
            const float shift = edge.alpha * eps[r] + edge.beta * tau[r] + (in.moves ? in.moves[(ray0 + r) * EDGES + e] : 0.0f);
            const float stretch = (edge.length + edge.length * shift) * edge.alpha;
            centre[r][e] = edge.part + edge.length * shift;
            const float spread = in.spread ? in.spread[ray0 + r] : 0.0f;
            for (int j = 0; j < LAWS; ++j) width[r][e][j] = stretch * sqrtf(fmaxf(spread * spread + variance[e][j], 0.0f));
            skew[r][e] = in.cumulant ? stretch * stretch * stretch * in.cumulant[ray0 + r] : 0.0f;
            rel[r][e] = 1.0f / (1.0f + shift); moved[r][e] = shift;
            const float4 x = term[r];
            if (fabsf(edge.k[0] * x.y) + fabsf(edge.k[1] * x.z) + fabsf(edge.k[2] * x.w) > 1.0f - LEAST_FACTOR - LEAST_MARGIN) limited[r] = 1;
        }
        __syncthreads();
        if (me < EDGES) {
            float lo = 1e9f, hi = -1e9f;
            for (int r = 0; r < RAYS; ++r) {
                float widest = 0.0f;
                for (int j = 0; j < LAWS; ++j) widest = fmaxf(widest, width[r][me][j]);
                lo = fminf(lo, centre[r][me] - 1.0f - REACH * widest);
                hi = fmaxf(hi, centre[r][me] + REACH * widest);
            }
            first[me] = (int)(t.edges[me].at + floorf(fmaxf(lo, -1e8f))) - 1;
            last[me] = (int)(t.edges[me].at + ceilf(fminf(hi, 1e8f))) + 2;
        }
        __syncthreads();
    }
    // The number of the edges, from the longest, that cover bin i fully for every ray.
    __device__ __forceinline__ int covered(int i) const { int n = 0; while (n < EDGES && i < first[n]) ++n; return n; }

    // Returns share_below for edge e of ray r at u, summed over the laws. With COUNT, by[k] is its derivative with respect to unknown k of the metal's own
    // spread, and laws is that array of Rays.
    template <bool SLOPE, int COUNT>
    __device__ __forceinline__ float share(int r, int e, float u, const Edge& edge, const float2* laws, float& slope, float* by) const
    {
        const float stretch = edge.length * edge.alpha / rel[r][e];
        float s = 0.0f, one = 0.0f, grow = 0.0f;
        slope = 0.0f;
        for (int k = 0; k < COUNT; ++k) by[k] = 0.0f;
        for (int j = 0; j < LAWS; ++j) {
            const float w = width[r][e][j], below = share_below<SLOPE>(u, w, skew[r][e], edge.length, rel[r][e], one, grow);
            s += part[e][j] * below;
            if (SLOPE) slope += part[e][j] * one;
            if (COUNT) {
                const float by_variance = w > SPREAD_MIN ? part[e][j] * grow * stretch * stretch / (2.0f * w) : 0.0f;
                for (int k = 0; k < COUNT; ++k) {
                    const float2 d = laws[((k + 1) * EDGES + e) * LAWS + j];
                    by[k] += d.x * below + by_variance * d.y;
                }
            }
        }
        return s;
    }

    // Returns the derivative of share for edge e of ray r at u with respect to the square of the ray's spread, and sets third to the one with respect to its third cumulant.
    __device__ __forceinline__ float by_spread(int r, int e, float u, const Edge& edge, float& third) const
    {
        const float stretch = edge.length * edge.alpha / rel[r][e];
        float s = 0.0f, one = 0.0f, grow = 0.0f;
        third = 0.0f;
        for (int j = 0; j < LAWS; ++j) {
            const float w = width[r][e][j];
            if (!(w > SPREAD_MIN) || !(u > -REACH * w) || !(u < 1.0f + REACH * w)) continue;
            share_below<true>(u, w, skew[r][e], edge.length, rel[r][e], one, grow);
            const float inv = 1.0f / w, a = u * inv, b = (u - 1.0f) * inv;
            s += part[e][j] * grow * stretch * stretch * 0.5f * inv;
            third += part[e][j] * (b * density(b) - a * density(a)) * inv * inv * (1.0f / 6.0f) * stretch * stretch * stretch;
        }
        return s;
    }
};

// What one ray does in one fine bin: its attenuation per path mu, and the derivatives of mu that WHAT asks for.
#define BY_STRAIN 1
#define BY_TEXTURE 2
#define BY_OWN 4
#define BY_SPREAD 8
struct Bin { float mu, by_strain, by_trace, by_variance, by_third; float3 by_term; };

// own[e] holds how much edge e moves with each of three strains of its own (BY_OWN), whose derivatives come out as by_term.
template <int WHAT>
__device__ __forceinline__ Bin attenuation(const Pixel& p, const Tables& t, int r, int i, int n, float4 common, const float4* own = nullptr)
{
    Bin b;
    const float4 x = p.term[r], c = p.limited[r] ? t.below[i] : common;
    b.mu = dot4(x, c); b.by_strain = b.by_trace = b.by_variance = b.by_third = 0.0f;
    if (WHAT & BY_TEXTURE) b.by_term = make_float3(c.y, c.z, c.w);
    if (WHAT & BY_OWN) b.by_term = make_float3(0.0f, 0.0f, 0.0f);
    if (t.kept) {                                                           // the extinction's profile of the edges that cover the bin fully
        const int full = p.limited[r] ? 0 : n;
        const float4 a = t.below_strain[full * FINE + i], v = t.below_trace[full * FINE + i];
        const float by_a = dot4(x, a), by_v = dot4(x, v);
        b.mu += p.eps[r] * by_a + p.tau[r] * by_v;
        if (WHAT & BY_STRAIN) { b.by_strain += by_a; b.by_trace += by_v; }
        if (WHAT & BY_TEXTURE) { b.by_term.x += p.eps[r] * a.y + p.tau[r] * v.y; b.by_term.y += p.eps[r] * a.z + p.tau[r] * v.z; b.by_term.z += p.eps[r] * a.w + p.tau[r] * v.w; }
    }
    for (int e = p.limited[r] ? 0 : n; e < EDGES; ++e) {
        if (i >= p.last[e]) continue;
        float4 h = t.height[e * FINE + i];
        float moving = 0.0f;
        if (t.kept) { float by; const float f = kept_ratio(t, e, i, p.moved[r][e], by); moving = dot4(x, h) * by; h = make_float4(h.x * f, h.y * f, h.z * f, h.w * f); }
        const float free = dot4(x, h), least = LEAST_FACTOR * h.x, amount = fmaxf(free, least), u = (t.edges[e].at - (float)i) + p.centre[r][e];
        float slope;
        const float s = p.share<(WHAT & (BY_STRAIN | BY_OWN)) != 0, 0>(r, e, u, t.edges[e], nullptr, slope, nullptr);
        b.mu += amount * s;
        if (WHAT & BY_STRAIN) { const float by = amount * slope + s * moving; b.by_strain += by * t.edges[e].alpha; b.by_trace += by * t.edges[e].beta; }
        if (WHAT & BY_SPREAD) { float third; b.by_variance += amount * p.by_spread(r, e, u, t.edges[e], third); b.by_third += amount * third; }
        if (WHAT & BY_OWN) { const float by = amount * slope + s * moving; b.by_term.x += by * own[e].x; b.by_term.y += by * own[e].y; b.by_term.z += by * own[e].z; }
        if ((WHAT & BY_TEXTURE) && free > least) { b.by_term.x += s * h.y; b.by_term.y += s * h.z; b.by_term.z += s * h.w; }
    }
    return b;
}

// One block makes the light of one pixel. mean[pixel][i] is the mean transmission of its rays in fine bin i. slopes[3 ray + c][i] is the transmission
// times the derivative of the ray's attenuation: with BY_STRAIN with respect to its path, its strain sum and its trace sum, and with BY_TEXTURE with
// respect to its three texture terms. With BY_OWN they are with respect to the ray's path times each of the three strains that own describes. BY_SPREAD adds two to
// those of BY_STRAIN, so a ray has five: with respect to the square of its spread and to its third cumulant.
template <int WHAT>
__device__ __forceinline__ void light(const int* pixels, const Tables& t, const Rays& in, float* mean, float* slopes, const float4* own = nullptr)
{
    __shared__ Pixel p;
    const long long pixel = blockIdx.x;
    p.load(t, in, (long long)pixels[pixel] * RAYS);
    for (int i = threadIdx.x; i < FINE; i += THREADS) {
        const int n = p.covered(i);
        const float4 common = t.below[n * FINE + i];
        float sum = 0.0f;
        for (int r = 0; r < RAYS; ++r) {
            const Bin b = attenuation<WHAT>(p, t, r, i, n, common, own);
            const float y = expf(-p.way[r] * b.mu) * (in.veil ? in.veil[(pixel * RAYS + r) * (long long)FINE + i] : 1.0f);
            sum += y;
            if (WHAT) {
                float* out = slopes + ((pixel * RAYS + r) * (WHAT & BY_SPREAD ? 5 : 3)) * (long long)FINE + i;
                const float3 d = WHAT & BY_STRAIN ? make_float3(b.mu - p.eps[r] * b.by_strain - p.tau[r] * b.by_trace, b.by_strain, b.by_trace)
                                : WHAT == BY_OWN ? b.by_term : make_float3(p.way[r] * b.by_term.x, p.way[r] * b.by_term.y, p.way[r] * b.by_term.z);
                out[0] = y * d.x; out[FINE] = y * d.y; out[2 * (long long)FINE] = y * d.z;
                if (WHAT & BY_SPREAD) { out[3 * (long long)FINE] = y * p.way[r] * b.by_variance; out[4 * (long long)FINE] = y * p.way[r] * b.by_third; }
            }
        }
        mean[pixel * FINE + i] = sum * (1.0f / RAYS);
    }
}
// Multiplies veil[pixel RAYS + r][i] by what this metal transmits of ray r of the chunk's pixel in fine bin i.
__device__ __forceinline__ void dim(const int* pixels, const Tables& t, const Rays& in, float* veil)
{
    __shared__ Pixel p;
    const long long pixel = blockIdx.x;
    p.load(t, in, (long long)pixels[pixel] * RAYS);
    for (int i = threadIdx.x; i < FINE; i += THREADS) {
        const int n = p.covered(i);
        const float4 common = t.below[n * FINE + i];
        for (int r = 0; r < RAYS; ++r) veil[(pixel * RAYS + r) * (long long)FINE + i] *= expf(-p.way[r] * attenuation<0>(p, t, r, i, n, common).mu);
    }
}
#define TABLES const Edge* edges, const float4* below, const float4* height, const float4* below_a, const float4* height_a, const float* kept, const float4* below_strain, const float4* below_trace
#define RAY_MAPS const float* path, const float* strain, const float* trace, const float* spread, const float* cumulant, const float4* texture, const float2* laws, const float* moves, const float* veil
#define MAKE_INPUTS const Tables t = {edges, below, height, below_a, height_a, kept, below_strain, below_trace}; const Rays in = {path, strain, trace, spread, cumulant, texture, laws, moves, veil};
extern "C" __global__ void transmit(const int* pixels, TABLES, RAY_MAPS, float* out) { MAKE_INPUTS dim(pixels, t, in, out); }
extern "C" __global__ void light_only(const int* pixels, TABLES, RAY_MAPS, float* mean) { MAKE_INPUTS light<0>(pixels, t, in, mean, nullptr); }
extern "C" __global__ void light_by_strain(const int* pixels, TABLES, RAY_MAPS, float* mean, float* slopes)
{ MAKE_INPUTS light<BY_STRAIN>(pixels, t, in, mean, slopes); }
extern "C" __global__ void light_by_strain_and_spread(const int* pixels, TABLES, RAY_MAPS, float* mean, float* slopes)
{ MAKE_INPUTS light<BY_STRAIN | BY_SPREAD>(pixels, t, in, mean, slopes); }
extern "C" __global__ void light_by_texture(const int* pixels, TABLES, RAY_MAPS, float* mean, float* slopes)
{ MAKE_INPUTS light<BY_TEXTURE>(pixels, t, in, mean, slopes); }
extern "C" __global__ void light_by_own(const int* pixels, TABLES, RAY_MAPS, const float4* own, float* mean, float* slopes)
{ MAKE_INPUTS light<BY_OWN>(pixels, t, in, mean, slopes, own); }

// The derivatives of one pixel's mean transmission with respect to the global parameters, before the pulse kernel and without the sign:
// columns[COLUMNS pixel + c][i], for each edge's height (c < EDGES), the logarithm of the lattice parameter (EDGES), an attenuation per path that all
// rays share (EDGES + 1), and with MICRO each unknown of the metal's own spread (EDGES + 2 and on).
template <bool MICRO>
__device__ __forceinline__ void globals(const int* pixels, const Tables& t, const Rays& in, const float4* factor, float* mean, float* columns)
{
    const int COUNT = MICRO ? UNKNOWNS : 0, COLUMNS = EDGES + 2 + COUNT;
    __shared__ Pixel p;
    const long long pixel = blockIdx.x;
    p.load(t, in, (long long)pixels[pixel] * RAYS);
    for (int i = threadIdx.x; i < FINE; i += THREADS) {
        const int n = p.covered(i);
        const float4 common = t.below[n * FINE + i];
        float sum = 0.0f, out[EDGES + 2 + UNKNOWNS] = {0};
        for (int r = 0; r < RAYS; ++r) {
            const float4 x = p.term[r];
            const Bin b = attenuation<0>(p, t, r, i, n, common);
            const float y = expf(-p.way[r] * b.mu) * (in.veil ? in.veil[(pixel * RAYS + r) * (long long)FINE + i] : 1.0f), v = y * p.way[r];
            float by_a = p.limited[r] ? 0.0f : dot4(x, t.below_a[n * FINE + i]);
            sum += y;
            for (int e = 0; e < EDGES; ++e) {
                if (i >= p.last[e]) continue;
                const float4 f = factor[e * FINE + i], h = t.height[e * FINE + i];
                const float free = dot4(x, f), amount = fmaxf(free, LEAST_FACTOR * f.x);
                float s = 1.0f, slope = 0.0f;
                if (i >= p.first[e]) {
                    const float u = (t.edges[e].at - (float)i) + p.centre[r][e], height = fmaxf(dot4(x, h), LEAST_FACTOR * h.x);
                    float by[UNKNOWNS];
                    s = p.share<true, COUNT>(r, e, u, t.edges[e], in.laws, slope, by);
                    by_a += height * slope / p.rel[r][e];
                    for (int k = 0; k < COUNT; ++k) out[EDGES + 2 + k] += v * height * by[k];
                }
                if ((p.limited[r] || e >= n) && free > LEAST_FACTOR * f.x) by_a += s * dot4(x, t.height_a[e * FINE + i]);
                out[e] += v * s * amount;
            }
            out[EDGES] += v * by_a;
            out[EDGES + 1] += v;
        }
        mean[pixel * FINE + i] = sum * (1.0f / RAYS);
        for (int c = 0; c < COLUMNS; ++c) columns[(pixel * COLUMNS + c) * (long long)FINE + i] = out[c] * (1.0f / RAYS);
    }
}
extern "C" __global__ void light_by_globals(const int* pixels, TABLES, RAY_MAPS, const float4* factor, float* mean, float* columns)
{ MAKE_INPUTS globals<false>(pixels, t, in, factor, mean, columns); }
extern "C" __global__ void light_by_globals_and_micro(const int* pixels, TABLES, RAY_MAPS, const float4* factor, float* mean, float* columns)
{ MAKE_INPUTS globals<true>(pixels, t, in, factor, mean, columns); }

// Compares each pixel's model with its data. counts holds the expected counts per bin at a transmission of one, weight holds each pixel's weight in
// the likelihood, and gain holds its detector gain. sums[pixel] gets the deviance and its derivative with respect to the logarithm of the gain.
// residual (or null) gets the deviance's derivative with respect to the model.
extern "C" __global__ void compare(const int* pixels, const float* model, const float* data, const double* counts, const double* weight,
                                   const double* gain, double2* sums, float* residual)
{
    __shared__ double part[2][SUM_THREADS];
    const long long row = blockIdx.x, pixel = pixels[row];
    const double g = gain ? gain[pixel] : 1.0, scale = weight ? weight[pixel] : 1.0;
    double sum = 0.0, by_gain = 0.0;
    for (int k = threadIdx.x; k < BINS; k += SUM_THREADS) {
        const double m = g * fmax((double)model[row * BINS + k], LEAST_MODEL), t = data[row * BINS + k], c = scale * counts[k];
        sum += c * (m - t + (t > 0.0 ? t * log(t / m) : 0.0));
        by_gain += c * (m - t);
        if (residual) residual[row * BINS + k] = (float)(c * g * (1.0 - t / m));
    }
    part[0][threadIdx.x] = sum; part[1][threadIdx.x] = by_gain;
    __syncthreads();
    if (threadIdx.x < 2) {
        sum = 0.0;
        for (int j = 0; j < SUM_THREADS; ++j) sum += part[threadIdx.x][j];
        (threadIdx.x == 0 ? sums[pixel].x : sums[pixel].y) = sum;
    }
}

// Each ray's gradient (3 numbers) and Fisher information (3 x 3) of the deviance with respect to the three quantities whose slopes, after the pulse
// kernel, are given. A pixel's derivative and weight are shared equally by its rays. by_gain[ray] (or null) gets the information that the three
// quantities share with the logarithm of the gain.
extern "C" __global__ void normal(const int* pixels, const float* model, const float* data, const double* counts, const double* weight,
                                  const double* gain, const float* slopes, float* gradient, float* fisher, float* by_gain)
{
    __shared__ float part[12][SUM_THREADS];
    const long long row = blockIdx.x / RAYS, pixel = pixels[row], ray = pixel * RAYS + blockIdx.x % RAYS;
    const float g = gain ? (float)gain[pixel] : 1.0f, scale = (float)((weight ? weight[pixel] : 1.0) / RAYS);
    const float* a = slopes + (long long)blockIdx.x * 3 * BINS;
    float s[12] = {0};
    for (int k = threadIdx.x; k < BINS; k += SUM_THREADS) {
        const float m = fmaxf(model[row * BINS + k], (float)LEAST_MODEL), d = scale * (float)counts[k];
        const float r = d * (g - data[row * BINS + k] / m), w = d * g / m;
        const float x = -a[k], y = -a[BINS + k], z = -a[2 * BINS + k];
        s[0] += r * x; s[1] += r * y; s[2] += r * z;
        s[3] += w * x * x; s[4] += w * x * y; s[5] += w * x * z; s[6] += w * y * y; s[7] += w * y * z; s[8] += w * z * z;
        s[9] += d * g * x; s[10] += d * g * y; s[11] += d * g * z;
    }
    for (int j = 0; j < 12; ++j) part[j][threadIdx.x] = s[j];
    __syncthreads();
    if (threadIdx.x < 12) {
        double sum = 0.0;
        for (int j = 0; j < SUM_THREADS; ++j) sum += part[threadIdx.x][j];
        const int j = threadIdx.x;
        if (j < 3) gradient[ray * 3 + j] = (float)sum;
        else if (j < 9) {
            const int p = j < 6 ? 0 : j < 8 ? 1 : 2, q = j < 6 ? j - 3 : j < 8 ? j - 5 : 2;
            fisher[ray * 9 + p * 3 + q] = (float)sum;
            fisher[ray * 9 + q * 3 + p] = (float)sum;
        } else if (by_gain) by_gain[ray * 3 + j - 9] = (float)sum;
    }
}
'''
NAMES = ('transmit', 'light_only', 'light_by_strain', 'light_by_strain_and_spread', 'light_by_texture', 'light_by_own', 'light_by_globals', 'light_by_globals_and_micro', 'compare', 'normal')


def band_slopes(fit):
    """Returns what FitB._band_jacobian(fit.g) returns, the derivatives of the resolution matrix with respect to the pulse kernel's slots, and keeps them for the package's passes too. It
    makes them one slot after the other. The package makes them all at once, which takes eight times the memory."""
    M, (r0, r1) = fit.M, fit.M.res_sl
    g = fit.g.detach().clone()
    key, kept = (M, M.dt, tuple(g[r0:r1].tolist())), getattr(fit, '_band_jac', None)
    if kept is None or kept[0] != key:
        band = lambda values: M.band(torch.cat([g[:r0], values, g[r1:]]))      # noqa: E731
        with torch.no_grad():
            slopes = torch.stack([torch.func.jvp(band, (g[r0:r1],), (unit,))[1] for unit in torch.eye(r1 - r0, dtype=g.dtype, device=g.device)], -1)
            fit._band_jac = key, (slopes, {q: M.band_matrix(slopes[..., q]) for q in range(r1 - r0)})
    return fit._band_jac[1]


def unsupported(fit):
    """Returns a sentence that says what the fit (FitB) has that the compiled passes do not cover, or None when they cover it."""
    M = fit.M
    if not nvrtc.available() or torch.device(fit.device).type != 'cuda':
        return 'The compiled passes need a CUDA GPU.'
    if M.R != 1:
        return 'The compiled passes take one material.'
    if M.shape_model not in (None, 'cubic468'):
        return f"The compiled passes take no shape model or 'cubic468', not {M.shape_model!r}."
    if M.J:
        return 'The compiled passes take no contamination.'
    if M.dt != torch.float32:
        return 'The compiled passes work in single precision.'
    if fit.eps is None:
        return "The compiled passes need the rays' strains."
    if getattr(fit, 'open_beam_obs', None) is not None or getattr(fit, 'shared_open_beam', None) is not None:
        return 'The compiled passes take an exact open beam.'
    t0, t1 = M.slices[0]['t']
    if bool((fit.g[t0:t1] != 0).any()):
        return 'The compiled passes take edges without a slope.'
    return None


def _strongest(rows, scale, rank):
    """Returns the factors of the curvature rows rows^T of every pixel for the rank directions that matter most: L (pixels, numbers, rank), for which L L^T is
    nearly the curvature, and Q (pixels, rank, bins), whose rows are orthonormal and for which rows is nearly L Q. rows is (pixels, numbers, bins), and scale
    (pixels, numbers) is the typical size of a change of every number. It also returns the curvature for changes of that size that the factors hold, and all of it, each
    summed over the pixels. The method is a Cholesky factorization that takes the number with the most curvature left at each step."""
    F, scale = torch.bmm(rows, rows.transpose(1, 2)).double(), scale.double()
    scaled = F * scale[:, :, None] * scale[:, None]
    left = scaled.diagonal(dim1=1, dim2=2).clone()
    total, least = left.sum(), LEAST_LEFT * left.amax(1)
    factor, chosen, live = scaled.new_zeros(*rows.shape[:2], rank), [], []
    for q in range(rank):
        most, at = left.max(1)
        on = most > least
        column = scaled.gather(2, at[:, None, None].expand(-1, scaled.shape[1], 1))[..., 0]
        column = column - torch.bmm(factor[:, :, :q], factor.gather(1, at[:, None, None].expand(-1, 1, rank))[:, 0, :q, None])[..., 0]
        factor[:, :, q] = torch.where(on[:, None], column / most.clamp_min(torch.finfo(most.dtype).tiny).sqrt()[:, None], torch.zeros_like(column))
        left = (left - factor[:, :, q] ** 2).clamp_min(0)
        chosen.append(at)
        live.append(on)
    chosen, live = torch.stack(chosen, 1), torch.stack(live, 1).double()
    corner = factor.gather(1, chosen[..., None].expand(-1, -1, rank)) * live[:, :, None] * live[:, None] + torch.diag_embed(1 - live)
    picked = scale.gather(1, chosen) * live
    inverse = torch.linalg.solve_triangular(corner, torch.diag_embed(picked), upper=False)                 # the directions are these sums of the chosen rows
    L = torch.bmm(F.gather(2, chosen[:, None].expand(-1, F.shape[1], -1)), inverse.transpose(1, 2))
    Q = torch.bmm(inverse.to(rows.dtype), rows.gather(1, chosen[..., None].expand(-1, -1, rows.shape[2])))
    return L.to(rows.dtype), Q, total - left.sum(), total


class FastSpectra:
    """The compiled passes for one FitB. It reads the fit's present state at every call, so it needs no update when the fit moves.

    The attribute added may hold light that the detector sees besides the transmitted light. Its method light(pixels) returns that light (pixels, bins),
    share(pixels) the factor (pixels, bins) of the sum of both, slopes(pixels, model) the derivatives (pixels, unknowns, bins) with respect to its
    unknowns, and its attribute unknowns their number."""

    def __init__(self, fit):
        why = unsupported(fit)
        if why:
            raise NotImplementedError(why)
        self.fit = fit
        self.edges = len(fit.M.mats[0]['ns'])
        self._tables, self._spans, self._groups, self._texture = None, None, None, None
        self.second, self.second_unknowns, self.laws, self.added = None, 0, 1, None
        self.own_spread = lambda: 0.0                   # gives the normal part of the metal's own spread of strain that fit.eps_sd holds
        self.moves = None                               # what put_moves was given, in the order of the kernels' edges
        self.extinction, self.per_plane = None, None
        self.others = []                                # the FastSpectra of the sample's other metals

    def set_second_spread(self, laws):
        """Adds a second part to the metal's own spread of strain, as a sum of normal laws. laws is a function of the planes' spacings (angstrom) and of the
        reflections' form factors G. It returns an array (1 + unknowns, reflections, normal laws, 2): each normal law's share of the metal and its variance,
        and then their derivatives with respect to the numbers that describe this part.
        fit.eps_sd stays the spread without this part."""
        made = laws(*self.reflections(self.fit.g))
        self.second, self.second_unknowns, self.laws = laws, made.shape[0] - 1, made.shape[2]

    def put_moves(self, moves):
        """Gives every edge a strain of its own on every ray, besides the one that the model takes from the ray's strain and trace. moves (rays, edges) has the edges in the
        model's order, and None takes them out again. The derivatives with respect to the rays hold them fixed."""
        self.moves = None if moves is None else moves[:, self.tables(self.fit.g)['order']].to(torch.float32).contiguous()
        self.fit._data_memo = None                      # the remembered loss was without them

    def set_extinction(self, law):
        """Lets the grains take out less of every edge's attenuation, as law says. law.kept(wavelengths, edges, attenuation per plane, multiplicities) returns the share of
        each edge's attenuation that remains (edges, wavelengths) and its derivative with respect to the logarithm of the lattice parameter. The heights of the fit's present state give the
        edges' attenuation per plane, which stays fixed from there on. The law's profile moves with every ray's strain. The strains of put_moves() do not move it
        where the edge lies more than its own width away."""
        M = self.fit.M
        first, last = M.slices[0]['h']
        self.extinction, self.per_plane = law, self.fit.g[first:last].detach().clone().double()
        self._tables = None
        self.fit._data_memo = None                      # the remembered loss was without it

    def kept(self, g):
        """Returns the share of each edge's attenuation that remains with the extinction at the global parameters g (edges in the model's order, fine bins), and its
        derivative with respect to the logarithm of the lattice parameter."""
        M = self.fit.M
        m = M.mats[0]
        return self.extinction.kept(M.lamf, 2.0 * g[M.slices[0]['a']] / torch.sqrt(m['ns']), self.per_plane, m['mult'])

    @property
    def unknowns(self):
        """How many numbers describe the metal's own spread of strain: the square of its normal part, and those of the second part."""
        return 1 + self.second_unknowns

    def reflections(self, g):
        """Returns the spacings (angstrom) and the form factors G = (h^2 k^2 + k^2 l^2 + l^2 h^2) / (h^2 + k^2 + l^2)^2 of the edges' planes at the global parameters g, in the model's
        order. The form factors are None for a model without a texture."""
        m = self.fit.M.mats[0]
        form = (0.4 - m['k_deg'][0].cpu().numpy()) / 2 if 'k_deg' in m else None
        return float(g[self.fit.M.slices[0]['a']]) / torch.sqrt(m['ns']).cpu().numpy(), form

    def _laws(self, g):
        """Returns the array laws of the kernels (the struct Rays) at the global parameters g.

        Alpha says how much strain an edge sees of the fitted strain along the beam, so it scales the spread of that strain along a ray. The metal's own spread
        widens every edge by its full size. The kernels scale both, and the variances here undo that for the metal's own spread."""
        first = torch.zeros(1 + self.unknowns, self.edges, self.laws, 2, dtype=torch.float64)
        if self.second is None:
            first[0, ..., 0] = 1.0
        else:
            made = torch.as_tensor(self.second(*self.reflections(g)))[:, self.tables(g)['order'].cpu()]
            first[0], first[2:] = made[0], made[1:]
        first[1, ..., 1] = 1.0                                                                            # the normal part's square adds to every variance
        m = self.fit.M.mats[0]
        square = (m['alpha'] if 'alpha' in m else torch.ones_like(m['ns']))[self.tables(g)['order']].cpu().double()[:, None] ** 2
        first[0, ..., 1] += float(self.own_spread()) ** 2 * (1 - square)                                  # fit.eps_sd holds the normal part once already
        first[..., 1] /= square
        return first.to(self.fit.device, torch.float32).contiguous()

    def _kernels(self):
        """Returns the kernels compiled for the fit's sizes."""
        fit, M = self.fit, self.fit.M
        return nvrtc.compiled(SOURCE, NAMES, RAYS=fit.group, EDGES=self.edges, FINE=M.Kf, BINS=M.K, THREADS=THREADS, SUM_THREADS=SUM_THREADS,
                              LAWS=self.laws, UNKNOWNS=self.unknowns,
                              REACH=f'{strain_model.EDGE_SPREAD_REACH if self.second is None else TAILS_REACH}f', SPREAD_MIN=f'{strain_model.EDGE_SPREAD_MIN}f',
                              LEAST_FACTOR=f'{strain_model.CUBIC4_FLOOR}f', LEAST_MARGIN=f'{FLOOR_MARGIN}f', LEAST_MODEL=LEAST_MODEL)

    # ---- the tables of a state of the global parameters ----
    def tables(self, g):
        """Returns the tables at the global parameters g as a dict. 'kernel' holds the kernels' arrays (the struct Tables), 'factor' (n_e, fine bins, 4)
        each edge's table per unit height, 'factor_a' its derivative with respect to the logarithm of the lattice parameter, 'order' the edges'
        order in the tables, and 'smooth' (terms, fine bins) the smooth part's terms. They are kept while g stays the same."""
        M = self.fit.M
        key = [g] + self.fit._model_parts(M)
        if self._tables is not None and self._tables[0].match(key):
            return self._tables[1]
        m, sl = M.mats[0], M.slices[0]
        part = lambda name: g[sl[name][0]:sl[name][1]]
        x = M.lamf / M.lam_ref
        edge = 2.0 * g[sl['a']] / torch.sqrt(m['ns'])
        order = torch.argsort(edge, descending=True)
        edge, h = edge[order], part('h')[order]
        one = torch.ones_like(edge)
        alpha, beta = (m[k][order] if k in m else f * one for k, f in (('alpha', 1.0), ('beta', 0.0)))
        kinds = m['k_deg'].T[order] if M.shape_model is not None else torch.zeros(len(edge), DEGREES, dtype=torch.float64, device=edge.device)
        at = (edge - M.f0) / M.hf
        whole = torch.floor(at)
        edges = torch.cat([torch.stack([whole, at - whole + 0.5, edge / M.hf, alpha, beta], 1), kinds], 1)
        sine = M.lamf[None, :] / edge[:, None]
        inside = sine < 1.0
        sine = sine.clamp(0.0, 1.0)
        factor, factor_a = [(x * x).expand(len(edge), -1)], [torch.zeros_like(sine)]
        for d, degree in enumerate(strain_model.TEXTURE_DEGREES['cubic468']):
            front = x * x * kinds[:, d:d + 1]
            factor.append(front * strain_model.legendre_l(sine, degree))
            factor_a.append(-front * strain_model.legendre_l_slope(sine, degree) * sine * inside)
        above = lambda t: torch.cat([torch.zeros_like(t[:1]), torch.cumsum(t, 0)])
        factor, factor_a, moved = torch.stack(factor, -1), torch.stack(factor_a, -1), (None, None, None)
        if self.extinction is not None:
            kept, kept_a = (t[order][..., None] for t in self.kept(g))
            moving = factor * kept_a * h[:, None, None]
            moved = kept[..., 0], above(alpha[:, None, None] * moving), above(beta[:, None, None] * moving)
            factor, factor_a = factor * kept, factor_a * kept + factor * kept_a
        nonbragg = getattr(M, 'nb_shape', None)
        nonbragg = torch.ones_like(x) if nonbragg is None or nonbragg[0] is None else nonbragg[0]
        smooth = torch.cat([nonbragg[None], x[None], M.B.double().T])
        height, height_a = factor * h[:, None, None], factor_a * h[:, None, None]
        below = above(height)
        below[..., 0] += torch.cat([part('c'), part('s')]) @ smooth
        f32 = lambda t: t.to(torch.float32).contiguous()
        made = dict(kernel=tuple(None if t is None else f32(t) for t in (edges, below, height, above(height_a), height_a, *moved)), factor=factor, factor_a=factor_a, order=order,
                    smooth=smooth, heights=h)
        self._tables = strain_model._Keys(key), made
        return made

    def spans(self):
        """Returns the parts of the bins that one matrix product each takes, as a list of (first bin, end bin, first fine bin, end fine bin). The fine
        bins hold every place where the pulse kernel of those bins may differ from zero."""
        M = self.fit.M
        if self._spans is None:
            idx = torch.where(M.band_valid, M.band_idx, M.band_idx[:, M.band_idx.shape[1] // 2:M.band_idx.shape[1] // 2 + 1]).cpu()
            ends = [round(j * M.K / BAND_GROUPS) for j in range(BAND_GROUPS + 1)]
            self._spans = [(a, b, int(idx[a:b].min()), int(idx[a:b].max()) + 1) for a, b in zip(ends[:-1], ends[1:]) if b > a]
        return self._spans

    def groups(self, band):
        """Returns spans() with the part of the pulse kernel band (bins, fine bins) that each holds, as (its bins, its fine bins)."""
        if self._groups is None or self._groups[0] is not band:
            self._groups = band, [(a, b, i0, i1, band[a:b, i0:i1].contiguous()) for a, b, i0, i1 in self.spans()]
        return self._groups[1]

    def _blur(self, light, groups):
        """Returns the pulse kernel's product (rows, bins) with the array light (rows, fine bins)."""
        out = torch.empty(light.shape[0], self.fit.M.K, device=light.device, dtype=torch.float32)
        for a, b, i0, i1, S in groups:
            out[:, a:b] = light[:, i0:i1] @ S.T
        return out

    # ---- the rays' texture terms ----
    def drop_texture(self):
        """Forgets the rays' texture terms, which are kept with the fit's tex_Q, so that their memory is free. The next pass makes them again."""
        self._texture = None

    def texture_terms(self, g):
        """Returns one and the rays' texture terms of the degrees 4, 6 and 8 (rays, 4), or None without a texture."""
        fit, M = self.fit, self.fit.M
        if M.shape_model is None or fit.ray_view is None or (M.tex_nb > 1 and fit.tex_Q is None):
            return None
        x0, nb = M.slices[0]['x'][0], M.tex_nb
        weights = g[x0:x0 + M.n_tex * nb].reshape(M.n_tex, nb).clone()
        Q = fit.tex_Q[0] if nb > 1 else None
        kept = self._texture
        if (kept is not None and kept[0] is Q and (Q is None or kept[1] == Q._version) and kept[2] is fit.ray_view and kept[3] is M.view_dirs
                and torch.equal(kept[4], weights)):
            return kept[5]
        Y = M._harmonics_views()
        by_view = torch.stack([Y[:, a:b] @ weights[a:b] for a, b in strain_model.texture_blocks(M.shape_model)], 1).to(torch.float32)
        out = torch.ones(fit.P, 1 + DEGREES, device=Y.device, dtype=torch.float32)                           # by_view: (views, degrees, nb)
        if Q is None:
            out[:, 1:] = by_view[:, :, 0][fit.ray_view]
        else:
            step = max(1, int(TEXTURE_BYTES // (4 * nb * DEGREES)))
            for i in range(0, fit.P, step):
                rays = slice(i, i + step)
                out[rays, 1:] = torch.bmm(by_view[fit.ray_view[rays]], Q[rays].to(torch.float32)[..., None])[..., 0]
        self._texture = Q, None if Q is None else Q._version, fit.ray_view, M.view_dirs, weights, out
        return out

    # ---- the passes ----
    def _pixel_weight(self):
        """Returns each pixel's weight in the likelihood (pixels,) in float64, or None for one, and the pixels with a weight as an index tensor."""
        fit = self.fit
        parts = [x for x in (fit.ray_weight, fit.ray_dose) if x is not None]
        if not parts:
            return None, torch.arange(fit._T.shape[0], device=fit.device, dtype=torch.int32)
        weight = math.prod(x[::fit.group].double() for x in parts).contiguous()
        return weight, torch.nonzero(weight > 0)[:, 0].to(torch.int32)

    def _data(self, pixels):
        """Returns the measured transmissions (pixels, bins) of the pixels on the fit's device in single precision, before the detector gain."""
        T = self.fit._T
        if T.device == pixels.device:
            return T.index_select(0, pixels).to(torch.float32).contiguous()
        first, last = int(pixels[0]), int(pixels[-1]) + 1
        rows = T[first:last].to(pixels.device, non_blocking=True)
        rows = rows if last - first == len(pixels) else rows.index_select(0, pixels - first)
        return rows.to(torch.float32).contiguous()

    def _start(self, g, W, eps, columns, every=False):
        """Returns what a pass at the global parameters g, the paths W (rays, 1) and the strains eps (rays, 1 or 2) needs: the kernels, their inputs of
        every pixel, the pulse kernel's parts, the inputs of compare, and the chunks of pixels. columns is the number of arrays of the size of a
        spectrum that the pass holds per pixel. The chunks hold the pixels with a weight in the likelihood, or with every True all pixels."""
        fit, M = self.fit, self.fit.M
        f32 = lambda x: None if x is None else x.to(torch.float32).contiguous()
        rays = (f32(W[:, 0]), f32(eps[:, 0]), f32(eps[:, 1]) if eps.shape[1] > 1 else None,
                None if fit.eps_sd is None else f32(fit.eps_sd[:, 0]), None if fit.eps_k3 is None else f32(fit.eps_k3[:, 0]),
                self.texture_terms(g), self._laws(g), self.moves, None)                                     # the last one is the veil (_model)
        weight, live = self._pixel_weight()
        if every:
            live = torch.arange(fit._T.shape[0], device=fit.device, dtype=torch.int32)
        gain = None if fit.detector_gain is None else fit.detector_gain['gain'].double().contiguous()
        if self.others:
            columns = columns + fit.group                                                                   # the veil of a chunk
        free = strain_model.device_free_bytes(torch.device(fit.device))
        chunk = max(1, int(min(CHUNK_BYTES, FREE_SHARE * free) // (4 * (M.Kf + M.K) * columns)))
        return (self._kernels(), self.tables(g)['kernel'] + rays, self.groups(fit._state(g)[1]), (M.d.double().contiguous(), weight, gain),
                [live[i:i + chunk].contiguous() for i in range(0, len(live), chunk)])

    def _own_inputs(self):
        """Returns the kernels and their inputs of every pixel at the fit's state, without a veil."""
        fit = self.fit
        f32 = lambda x: None if x is None else x.to(torch.float32).contiguous()
        eps = fit.eps
        rays = (f32(fit.W[:, 0]), f32(eps[:, 0]), f32(eps[:, 1]) if eps.shape[1] > 1 else None, None if fit.eps_sd is None else f32(fit.eps_sd[:, 0]),
                None if fit.eps_k3 is None else f32(fit.eps_k3[:, 0]), self.texture_terms(fit.g), self._laws(fit.g), self.moves, None)
        return self._kernels(), self.tables(fit.g)['kernel'] + rays

    def veil(self, pixels):
        """Returns what the other metals transmit of every ray of the pixels in every fine bin (rays, fine bins)."""
        out = torch.ones(len(pixels) * self.fit.group, self.fit.M.Kf, device=pixels.device, dtype=torch.float32)
        for other in self.others:
            K, inputs = other._own_inputs()
            K.launch('transmit', (len(pixels), 1, 1), (THREADS, 1, 1), pixels, *inputs, out)
        return out

    def _model(self, K, pixels, inputs, groups, rows=0, kernel='light_only', extra=()):
        """Returns the pixels' mean light (pixels, fine bins) and their model (pixels, bins). With rows, it also returns the rows arrays of spectra per
        pixel that the kernel makes."""
        n, M, dev = len(pixels), self.fit.M, pixels.device
        light = torch.empty(n, M.Kf, device=dev, dtype=torch.float32)
        if self.others:
            inputs = inputs[:-1] + (self.veil(pixels),)
        slopes = torch.empty(rows * n, M.Kf, device=dev, dtype=torch.float32) if rows else None
        K.launch(kernel, (n, 1, 1), (THREADS, 1, 1), pixels, *inputs, *extra, light, *((slopes,) if rows else ()))
        return light, self._blur(light, groups), slopes

    def _seen(self, pixels, model, slopes=None):
        """Turns the pixels' model (pixels, bins) into what the detector sees with the light added, in place, and scales the model's derivatives slopes (one
        or more arrays of spectra per pixel) with it. Without such light nothing changes."""
        if self.added is not None:
            share = self.added.share(pixels)
            if model is not None:
                model.add_(self.added.light(pixels)).mul_(share)
            if slopes is not None:
                slopes.view(len(pixels), -1, share.shape[1]).mul_(share[:, None])

    def _sums(self):
        """Returns zeros for compare's sums (pixels, 2)."""
        return torch.zeros(self.fit._T.shape[0], 2, device=self.fit.device, dtype=torch.float64)

    @torch.no_grad()
    def pixel_loss(self, g=None, W=None, eps=None):
        """Returns each pixel's deviance (pixels,) in float64 at the given global parameters, paths and strains (the fit's own by default)."""
        fit = self.fit
        K, inputs, groups, against, chunks = self._start(fit.g if g is None else g, fit.W if W is None else W, fit.eps if eps is None else eps, 1)
        sums = self._sums()
        for pixels in chunks:
            _, model, _ = self._model(K, pixels, inputs, groups)
            self._seen(pixels, model)
            K.launch('compare', (len(pixels), 1, 1), (SUM_THREADS, 1, 1), pixels, model, self._data(pixels), *against, sums, None)
        return sums[:, 0]

    @torch.no_grad()
    def model(self, pixels):
        """Returns the model's transmission of the given detector pixels (pixels, bins) at a detector gain of one."""
        fit = self.fit
        K, inputs, groups, _, _ = self._start(fit.g, fit.W, fit.eps, 1)
        pixels = torch.as_tensor(pixels, device=fit.device, dtype=torch.int32).contiguous()
        model = self._model(K, pixels, inputs, groups)[1]
        self._seen(pixels, model)
        return model

    @torch.no_grad()
    def strain_slopes(self):
        """Goes over all detector pixels in chunks, in their order. It yields each chunk's pixels as a slice, their model's transmission (pixels, bins) at a
        detector gain of one, and the derivative of every ray's transmission with respect to its strain along the beam (pixels, rays per pixel, bins)."""
        fit, G = self.fit, self.fit.group
        K, inputs, groups, _, chunks = self._start(fit.g, fit.W, fit.eps, 1 + 3 * G, every=True)
        for pixels in chunks:
            _, model, slopes = self._model(K, pixels, inputs, groups, 3 * G, 'light_by_strain')
            sl = slice(int(pixels[0]), int(pixels[-1]) + 1)
            by_sum = self._blur(slopes[1::3], groups).view(len(pixels), G, -1)                                # with respect to the ray's path times its strain
            self._seen(pixels, model, by_sum)
            yield sl, model, -by_sum * fit.W[sl.start * G:sl.stop * G, :1].view(len(pixels), G, 1).to(torch.float32)

    def data_loss(self, g=None, W=None, eps=None):
        """Returns the deviance of all rays without penalties, as FitB.data_loss does."""
        return float(self.pixel_loss(g, W, eps).sum())

    @torch.no_grad()
    def ray_system(self, texture=False, with_gain=False, own=None):
        """Returns a dict of the rays' normal equations at the fit's state: 'F' (rays, 3, 3), the Fisher information of the deviance with respect to each
        ray's path, strain sum and trace sum, 'G' (rays, 3), its gradient, 'loss', the deviance, and 'by_log_gain' (pixels,), the deviance's
        derivative with respect to the logarithm of each pixel's gain. With texture, F and G are with respect to the rays' three texture terms.
        with_gain adds 'K' (rays, 3), the information that the three quantities share with the logarithm of the gain. FitB.ray_system gives F
        and G for a chunk of rays. own (edges in the model's order, 3) says how much each edge moves with three strains that put_moves() may hold. F and G are
        then with respect to the ray's path times each of the three."""
        fit = self.fit
        K, inputs, groups, against, chunks = self._start(fit.g, fit.W, fit.eps, 1 + 3 * fit.group)
        gradient = torch.zeros(fit.P, 3, device=fit.device, dtype=torch.float32)
        fisher = torch.zeros(fit.P, 3, 3, device=fit.device, dtype=torch.float32)
        shared = torch.zeros(fit.P, 3, device=fit.device, dtype=torch.float32) if with_gain else None
        sums = self._sums()
        kernel, extra = 'light_by_texture' if texture else 'light_by_strain', ()
        if own is not None:
            rows = own[self.tables(fit.g)['order']].to(torch.float32)
            kernel, extra = 'light_by_own', (torch.cat([rows, torch.zeros_like(rows[:, :1])], 1).contiguous(),)
        for pixels in chunks:
            _, model, slopes = self._model(K, pixels, inputs, groups, 3 * fit.group, kernel, extra)
            slopes = self._blur(slopes, groups)
            self._seen(pixels, model, slopes)
            T = self._data(pixels)
            K.launch('compare', (len(pixels), 1, 1), (SUM_THREADS, 1, 1), pixels, model, T, *against, sums, None)
            K.launch('normal', (len(pixels) * fit.group, 1, 1), (SUM_THREADS, 1, 1), pixels, model, T, *against, slopes, gradient, fisher, shared)
        out = dict(F=fisher, G=gradient, loss=float(sums[:, 0].sum()), by_log_gain=sums[:, 1])
        return out if shared is None else dict(out, K=shared)

    @torch.no_grad()
    def metals_system(self, free=None, spread=False, typical=None, rank=None):
        """Returns ray_system's F and G and the loss with respect to the paths, strain sums and trace sums of all metals: 'F' (rays, 3 metals, 3 metals) and 'G' (rays,
        3 metals). The first three belong to this metal, and those of the metals in others follow in their order. free holds the indices of each metal's global
        parameters that a step may move. With it, the result also has these parameters' information 'Hg' and gradient 'gg', without penalties, and what they share with
        the rays, 'Cg' (rays, 3 metals, parameters), one metal after the other. The unknowns of the added light follow them.
        With spread, every metal has five numbers per ray in place of three. The last two are the square of the ray's spread of strain and its third cumulant.
        F holds the curvature of each ray alone, which is more than the true curvature, because the detector sees only the mean of a pixel's rays. With rank, the
        result has the curvature of whole pixels in factors in place of F and Cg: 'L' (pixels, rays of a pixel times numbers, rank) and 'R' (pixels, rank, parameters).
        Both are memory.HalfArray. The pixels' curvature is L L^T, and what the parameters share with the pixels' numbers is L R. With rank and free, the result also has
        what the logarithm of each pixel's gain shares with the pixel's numbers, L 'K' (pixels, rank), and with the parameters, 'th' (pixels, parameters), its own
        information 'fi' (pixels,) and the loss's derivative 'by_log_gain' (pixels,). typical (rays, numbers) is the typical size of a change of every
        number. The factors hold the rank directions that matter most for changes of that size, and 'left' is the share of the curvature that they leave out."""
        fit, every, own = self.fit, [self] + list(self.others), 5 if spread else 3
        k, G, dev, kernel = own * len(every), fit.group, fit.device, 'light_by_strain_and_spread' if spread else 'light_by_strain'
        more = 0 if free is None or self.added is None else self.added.unknowns
        n = 0 if free is None else sum(len(idx) for idx in free) + more
        shared = [] if free is None else [one._shared_columns() for one in every]
        K, inputs, groups, against, chunks = self._start(fit.g, fit.W, fit.eps, 2 + 4 * k * G + sum(2 * (2 + one.edges + c['count']) for one, c in zip(every, shared)))
        made = lambda *shape: torch.zeros(*shape, device=dev, dtype=torch.float32)
        out, low = dict(G=made(fit.P, k)), rank is not None
        if low:
            rank, typical = min(rank, k * G), typical.reshape(-1, k * G)
            out['L'], kept, whole = HalfArray((fit.P // G, k * G, rank), 1, dev), 0.0, 0.0
        else:
            out['F'] = made(fit.P, k, k)
        if free is not None:
            out.update(Hg=torch.zeros(n, n, device=dev, dtype=torch.float64), gg=torch.zeros(n, device=dev, dtype=torch.float64))
            out['R' if low else 'Cg'] = HalfArray((fit.P // G, rank, n), 2, dev) if low else made(fit.P, k, n)
            if low:
                out.update(K=made(fit.P // G, rank), th=made(fit.P // G, n), fi=torch.zeros(fit.P // G, device=dev, dtype=torch.float64))
            take = [torch.tensor([c['of'][i] for i in idx], device=dev) for c, idx in zip(shared, free)]
        counts, weight, gain = against
        sums = self._sums()
        for pixel_rows in chunks:
            slopes = []
            for one in every:
                Kr, given = (K, inputs) if one is self else one._own_inputs()
                _, model, s = one._model(Kr, pixel_rows, given, groups, own * G, kernel)
                slopes.append(self._blur(s, groups).view(len(pixel_rows), G, own, -1))
            slopes = torch.cat(slopes, 2)
            self._seen(pixel_rows, model, slopes)
            residual = torch.empty_like(model)
            K.launch('compare', (len(pixel_rows), 1, 1), (SUM_THREADS, 1, 1), pixel_rows, model, self._data(pixel_rows), *against, sums, residual)
            scale = torch.ones(len(pixel_rows), dtype=torch.float64, device=dev) if weight is None else weight[pixel_rows]
            scale = scale if gain is None else scale * gain[pixel_rows]
            information = scale[:, None].to(torch.float32) * counts.to(torch.float32) / model.clamp_min(LEAST_MODEL)
            rays = (pixel_rows.long()[:, None] * G + torch.arange(G, device=dev)).view(-1)
            flat = lambda x: x.reshape(len(rays), *x.shape[2:])
            out['G'][rays] = flat(-torch.einsum('pgkb,pb->pgk', slopes, residual) / G)
            if low:
                rows = slopes.reshape(len(pixel_rows), G * k, -1) * (information.sqrt() / G)[:, None]
                L, Q, held, total = _strongest(rows, typical[pixel_rows.long()], rank)
                out['L'].put(pixel_rows.long(), L)
                kept, whole = kept + held, whole + total
            else:
                rows = flat(slopes * (information / G).sqrt()[:, None, None])
                out['F'][rays] = torch.bmm(rows, rows.transpose(1, 2))
            if free is not None:
                columns = torch.cat([one._columns(*((K, pixel_rows, inputs) if one is self else (lambda of: (of[0], pixel_rows, of[1]))(one._own_inputs())), groups, c)[1].index_select(1, at)
                                     for one, c, at in zip(every, shared, take)] + ([self.added.slopes(pixel_rows, model)] if more else []), 1)
                out['gg'] += torch.bmm(columns, residual[..., None])[..., 0].sum(0, dtype=torch.float64)
                weighed = columns * information[:, None]
                out['Hg'] += torch.einsum('pib,pjb->ij', weighed, columns).double()
                if low:
                    out['R'].put(pixel_rows.long(), -torch.bmm(Q, (columns * information.sqrt()[:, None]).transpose(1, 2)))
                    out['K'][pixel_rows.long()] = -torch.bmm(Q, (model * information.sqrt())[..., None])[..., 0]          # the model is its own derivative by the log gain
                    out['th'][pixel_rows.long()] = torch.bmm(weighed, model[..., None])[..., 0]
                    out['fi'][pixel_rows.long()] = (information * model ** 2).sum(1, dtype=torch.float64)
                else:
                    out['Cg'][rays] = flat(-torch.einsum('pgkb,pnb->pgkn', slopes, weighed) / G)
        if low:
            out['left'] = 1 - float(kept / whole) if float(whole) > 0 else 0.0
        return dict(out, loss=float(sums[:, 0].sum()), by_log_gain=sums[:, 1])

    @torch.no_grad()
    def metals_pulse_system(self, free, by_unknown):
        """Returns what pulse_system gives for all metals: the information, the gradient and the deviance. The unknowns are the global parameters free of each metal, one
        metal after the other, then the pulse's unknowns, and then the numbers of each metal's own spread of strain."""
        fit, every = self.fit, [self] + list(self.others)
        shared = [one._shared_columns(by_unknown) for one in every]
        K, inputs, groups, against, chunks = self._start(fit.g, fit.W, fit.eps, sum(2 * (3 + one.edges + c['count']) for one, c in zip(every, shared)))
        dev, first = fit.device, fit.M.res_sl[0]
        at = lambda places: torch.tensor(places, device=dev, dtype=torch.long)
        own = [at([c['of'][i] for i in idx]) for c, idx in zip(shared, free)]
        spread = [at([c['count'] + q for q in range(one.unknowns)]) for one, c in zip(every, shared)]
        n = sum(map(len, own)) + len(by_unknown) + sum(map(len, spread))
        H, gradient, sums = torch.zeros(n, n, device=dev, dtype=torch.float64), torch.zeros(n, device=dev, dtype=torch.float64), self._sums()
        for pixels in chunks:
            made = []
            for one, c in zip(every, shared):
                Kr, of = (K, inputs) if one is self else one._own_inputs()
                model, columns = one._columns(Kr, pixels, of, groups, c, micro=True)
                made.append(columns)
            parts = [x.index_select(1, i) for x, i in zip(made, own)]
            parts.append(made[0].index_select(1, at([shared[0]['of'][first + q] for q in range(len(by_unknown))])))          # the light of all metals makes these
            parts += [x.index_select(1, i) for x, i in zip(made, spread)]
            self._normal_equations(K, pixels, model, torch.cat(parts, 1), against, sums, H, gradient)
        return H, gradient, float(sums[:, 0].sum())

    @torch.no_grad()
    def gain_sums(self):
        """Returns each pixel's measured counts, and its modelled counts at a gain of one, summed over the bins (two float64 tensors of all pixels), as
        FitB._gain_sums does."""
        fit = self.fit
        K, inputs, groups, (counts, _, _), chunks = self._start(fit.g, fit.W, fit.eps, 1, every=True)
        sums, measured = self._sums(), torch.zeros(fit._T.shape[0], device=fit.device, dtype=torch.float64)
        for pixels in chunks:
            _, model, _ = self._model(K, pixels, inputs, groups)
            self._seen(pixels, model)
            T = self._data(pixels)
            K.launch('compare', (len(pixels), 1, 1), (SUM_THREADS, 1, 1), pixels, model, T, counts, None, None, sums, None)
            measured[pixels] = T.double() @ counts
        return measured, measured + sums[:, 1]

    def covers(self, idx):
        """Returns True when the passes give the derivative with respect to every global parameter in idx."""
        M, sl = self.fit.M, self.fit.M.slices[0]
        covered = {sl['a'], *range(*sl['h']), *range(*sl['c']), *range(*sl['s']), *range(*M.res_sl)}
        return covered.issuperset(idx)

    def _shared_columns(self, by_slot=None):
        """Returns what turns light_by_globals' arrays into the model's derivatives with respect to the global parameters, as a dict. 'smooth' and
        'kernel' hold, for each part of the bins (spans), the matrix that gives those bins' derivatives with respect to the smooth part's coefficients
        from the pixels' shared column, and with respect to the pulse kernel's slots from their light. 'of' maps a global parameter's index to its
        place among the edges' heights, the lattice parameter, the smooth part's coefficients and the kernel's slots. by_slot holds the derivatives of the
        pulse kernel's matrix with respect to its slots, or, when it is given, with respect to other unknowns of the pulse."""
        fit, M, sl = self.fit, self.fit.M, self.fit.M.slices[0]
        t, groups = self.tables(fit.g), self.groups(fit._state(fit.g)[1])
        by_slot = band_slopes(fit)[1] if by_slot is None else by_slot
        slots = len(by_slot)
        smooth = t['smooth'].to(torch.float32)
        stack = lambda parts: torch.cat(parts, 0).contiguous()
        made = [(stack([S * row[i0:i1] for row in smooth]), stack([by_slot[q][a:b, i0:i1].to(torch.float32) for q in range(slots)]))
                for a, b, i0, i1, S in groups]
        places = [sl['h'][0] + int(e) for e in t['order']] + [sl['a']] + list(range(*sl['c'])) + list(range(*sl['s'])) + [M.res_sl[0] + q for q in range(slots)]
        return dict(smooth=[m[0] for m in made], kernel=[m[1] for m in made], of={i: k for k, i in enumerate(places)}, count=len(places))

    def _columns(self, K, pixels, inputs, groups, shared, micro=False):
        """Returns the pixels' model (pixels, bins) and its derivatives (pixels, parameters, bins) with respect to the global parameters in the order of
        _shared_columns, both before the detector gain. With micro, the last ones are the derivatives with respect to the numbers that describe the
        metal's own spread of strain (unknowns)."""
        fit, M, n, E = self.fit, self.fit.M, len(pixels), self.edges
        more = self.unknowns if micro else 0
        factor, rows = self.tables(fit.g)['factor'].to(torch.float32).contiguous(), E + 2 + more
        light, model, columns = self._model(K, pixels, inputs, groups, rows, 'light_by_globals_and_micro' if micro else 'light_by_globals', (factor,))
        columns = columns.view(n, rows, M.Kf)
        out = torch.empty(n, shared['count'] + more, M.K, device=light.device, dtype=torch.float32)
        out[:, :E + 1] = -self._blur(columns[:, :E + 1].reshape(-1, M.Kf), groups).view(n, E + 1, M.K)
        out[:, E] /= float(fit.g[M.slices[0]['a']])
        first = E + 1 + self.tables(fit.g)['smooth'].shape[0]                                             # the first kernel slot's column
        for (a, b, i0, i1, _), smooth, kernel in zip(groups, shared['smooth'], shared['kernel']):
            out[:, E + 1:first, a:b] = -(columns[:, E + 1, i0:i1] @ smooth.T).view(n, first - E - 1, b - a)
            out[:, first:shared['count'], a:b] = (light[:, i0:i1] @ kernel.T).view(n, shared['count'] - first, b - a)
        if more:
            out[:, shared['count']:] = -self._blur(columns[:, E + 2:].reshape(n * more, M.Kf), groups).view(n, more, M.K)
        self._seen(pixels, model, out)
        return model, out

    @torch.no_grad()
    def pulse_system(self, idx, by_unknown):
        """Returns the Fisher information of the deviance (n, n), its gradient (n,), both in float64 and without penalties, and the deviance. The n
        unknowns are the global parameters idx (not the pulse kernel's), the pulse's unknowns, and the numbers that describe the metal's own spread of
        strain (unknowns). by_unknown holds the derivative of the pulse kernel's matrix (bins, fine bins) with respect to each of the pulse's unknowns."""
        fit, M = self.fit, self.fit.M
        shared = self._shared_columns(by_unknown)
        K, inputs, groups, against, chunks = self._start(fit.g, fit.W, fit.eps, 2 * (3 + self.edges + shared['count']))
        dev, n = fit.device, len(idx) + len(by_unknown) + self.unknowns
        take = [shared['of'][i] for i in idx] + [shared['of'][M.res_sl[0] + q] for q in range(len(by_unknown))] + [shared['count'] + q for q in range(self.unknowns)]
        take = torch.tensor(take, device=dev)
        H, gradient, sums = torch.zeros(n, n, device=dev, dtype=torch.float64), torch.zeros(n, device=dev, dtype=torch.float64), self._sums()
        for pixels in chunks:
            model, columns = self._columns(K, pixels, inputs, groups, shared, micro=True)
            self._normal_equations(K, pixels, model, columns.index_select(1, take), against, sums, H, gradient)
        return H, gradient, float(sums[:, 0].sum())

    def _normal_equations(self, K, pixels, model, columns, against, sums, H, gradient):
        """Adds the pixels' part of the Fisher information to H (n, n) and of the deviance's gradient to gradient (n,), from the model (pixels, bins) and its
        derivatives columns (pixels, n, bins). It returns the pixels' data, the scale of their counts, their counts per bin at a transmission of one, and
        their information with respect to the model."""
        counts, weight, gain = against
        T, residual, dev = self._data(pixels), torch.empty_like(model), model.device
        K.launch('compare', (len(pixels), 1, 1), (SUM_THREADS, 1, 1), pixels, model, T, *against, sums, residual)
        one = torch.ones(len(pixels), dtype=torch.float64, device=dev)
        scale = (one if weight is None else weight[pixels]) * (one if gain is None else gain[pixels])                # d(m gain)/dm times the weight
        dose = scale[:, None].to(torch.float32) * counts.to(torch.float32)
        information = dose / model.clamp_min(LEAST_MODEL)                                                           # with respect to the model at gain one
        gradient += torch.bmm(columns, residual[..., None])[..., 0].sum(0, dtype=torch.float64)
        rows = (columns * information.sqrt()[:, None, :]).transpose(0, 1).reshape(columns.shape[1], -1)
        H += (rows @ rows.T).double()
        return T, scale, dose, information

    @torch.no_grad()
    def joint_system(self, idx, rays=True, light=False):
        """Returns the Gauss-Newton system of the global parameters idx at the fit's state, with the rays and the detector gain, as a dict. With light, the
        unknowns of the added light follow the global parameters, and len(idx) below stands for the number of both. 'Hg'
        (len(idx), len(idx)) is the global parameters' Fisher information and 'gg' the deviance's gradient, both without penalties and in float64,
        and 'loss' is the deviance. With rays, it also holds what ray_system gives with with_gain, and the information that the global parameters
        share with each ray's path, strain sum and trace sum, 'Cg' (rays, 3, len(idx)), and with the logarithm of each pixel's gain, 'th' (pixels,
        len(idx)). 'fi' (pixels,) is the information of that logarithm itself. A parameter that several rays of a pixel share enters with the pixel's
        exact information. The rays' own information F leaves out the products of different rays, so the whole system is an upper bound."""
        fit, M, G = self.fit, self.fit.M, self.fit.group
        shared = self._shared_columns()
        K, inputs, groups, against, chunks = self._start(fit.g, fit.W, fit.eps, 2 * (2 + self.edges + shared['count']) + 3 * G * rays)
        counts, more = against[0], self.added.unknowns if light and self.added is not None else 0
        dev, n = fit.device, len(idx) + more
        take = torch.tensor([shared['of'][i] for i in idx], device=dev)
        made = lambda *shape: torch.zeros(*shape, device=dev, dtype=torch.float32)
        out = dict(Hg=torch.zeros(n, n, device=dev, dtype=torch.float64), gg=torch.zeros(n, device=dev, dtype=torch.float64))
        if rays:
            N = fit._T.shape[0]
            out.update(F=made(fit.P, 3, 3), G=made(fit.P, 3), K=made(fit.P, 3), Cg=made(fit.P, 3, n), th=made(N, n),
                       fi=torch.zeros(N, device=dev, dtype=torch.float64))
        sums = self._sums()
        for pixels in chunks:
            model, columns = self._columns(K, pixels, inputs, groups, shared)
            columns = columns.index_select(1, take)
            if more:
                columns = torch.cat([columns, self.added.slopes(pixels, model)], 1)
            T, scale, dose, information = self._normal_equations(K, pixels, model, columns, against, sums, out['Hg'], out['gg'])
            if not rays:
                continue
            out['fi'][pixels] = (model.double() @ counts) * scale
            out['th'][pixels] = torch.bmm(columns, dose[..., None])[..., 0]
            _, _, slopes = self._model(K, pixels, inputs, groups, 3 * G, 'light_by_strain')
            slopes = self._blur(slopes, groups)
            self._seen(pixels, None, slopes)
            K.launch('normal', (len(pixels) * G, 1, 1), (SUM_THREADS, 1, 1), pixels, model, T, *against, slopes, out['G'], out['F'], out['K'])
            cross = torch.bmm(slopes.view(len(pixels), 3 * G, M.K) * (information[:, None, :] * (-1.0 / G)), columns.transpose(1, 2))
            places = (pixels.long()[:, None] * G + torch.arange(G, device=dev)).reshape(-1)
            out['Cg'][places] = cross.reshape(-1, 3, n)
        return dict(out, loss=float(sums[:, 0].sum()), by_log_gain=sums[:, 1])
