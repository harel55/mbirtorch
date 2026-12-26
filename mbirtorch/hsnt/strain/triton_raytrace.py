"""The Triton kernels of raytrace.RayTraced. project finds the lengths of point rays in the voxels they cross while the rays are
projected, so that no matrix is stored (on_the_fly). pieces lists those lengths, for the stored matrices. They run on CUDA devices only.

A view's point ray starts at X0 + J EJ + U EU and runs along the unit direction D, in voxel index coordinates (voxel k
spans k - 1/2 to k + 1/2 along each axis). J and U are its detector row and channel. An output ray is the sum over its
points x points point rays, times a weight."""
import torch
import triton
import triton.language as tl

BLOCK = 64                  # rays per kernel program
PARALLEL_TOL = tl.constexpr(1e-12)        # a direction component below this counts as zero
FAR = tl.constexpr(1e30)                  # a ray parameter past every volume


@triton.jit
def _start(x, d, lo, hi, tin, tout):
    """Narrows the ray parameters tin..tout to one axis's slab, for the rays' points x and the direction d."""
    flat = tl.abs(d) < PARALLEL_TOL
    s = tl.where(flat, 1.0, d)
    a = (lo - 0.5 - x) / s
    b = (hi + 0.5 - x) / s
    out = flat & ((x < lo - 0.5) | (x > hi + 0.5))
    tin = tl.where(flat, tin, tl.maximum(tin, tl.minimum(a, b)))
    tout = tl.where(flat, tl.where(out, -FAR, tout), tl.minimum(tout, tl.maximum(a, b)))
    return tin, tout


@triton.jit
def _voxel(x, d, t, lo, hi):
    """The voxel index along one axis at the ray parameter t, inside lo..hi."""
    k = tl.floor(x + t * d + 0.5).to(tl.int32)
    return tl.minimum(tl.maximum(k, lo), hi)


@triton.jit
def _next(x, d, k):
    """The ray parameter at which a ray leaves voxel k along one axis."""
    flat = tl.abs(d) < PARALLEL_TOL
    s = tl.where(flat, 1.0, d)
    return tl.where(flat, FAR, (k.to(tl.float32) + tl.where(d > 0, 0.5, -0.5) - x) / s)


@triton.jit
def _project(VOL, RAYS, ROWS, CHANS, OFFS, VIEWS, rpv, n, lo0, lo1, lo2, hi0, hi1, hi2, M, weight,
             Q: tl.constexpr, BACK: tl.constexpr, BLOCK: tl.constexpr):
    v = tl.program_id(0)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = k < rpv
    row = tl.load(ROWS + k, mask=ok, other=0.0)
    chan = tl.load(CHANS + k, mask=ok, other=0.0)
    P = VIEWS + v * 12
    d0, d1, d2 = tl.load(P + 0), tl.load(P + 1), tl.load(P + 2)
    j0, j1, j2 = tl.load(P + 3), tl.load(P + 4), tl.load(P + 5)
    u0, u1, u2 = tl.load(P + 6), tl.load(P + 7), tl.load(P + 8)
    c0, c1, c2 = tl.load(P + 9), tl.load(P + 10), tl.load(P + 11)
    out = RAYS + (v.to(tl.int64) * rpv + k) * Q
    r0 = tl.zeros([BLOCK], tl.float32)
    r1 = tl.zeros([BLOCK], tl.float32)
    r2 = tl.zeros([BLOCK], tl.float32)
    r3 = tl.zeros([BLOCK], tl.float32)
    if BACK:
        r0 = tl.load(out, mask=ok, other=0.0)
        if Q > 1:
            r1 = tl.load(out + 1, mask=ok, other=0.0)
        if Q > 2:
            r2 = tl.load(out + 2, mask=ok, other=0.0)
        if Q > 3:
            r3 = tl.load(out + 3, mask=ok, other=0.0)
    for i in range(M * M):
        J = row + tl.load(OFFS + i // M)
        U = chan + tl.load(OFFS + i % M)
        x0 = c0 + J * j0 + U * u0
        x1 = c1 + J * j1 + U * u1
        x2 = c2 + J * j2 + U * u2
        t = tl.full([BLOCK], -FAR, tl.float32)
        end = tl.full([BLOCK], FAR, tl.float32)
        t, end = _start(x0, d0, lo0, hi0, t, end)
        t, end = _start(x1, d1, lo1, hi1, t, end)
        t, end = _start(x2, d2, lo2, hi2, t, end)
        on = ok & (end > t)
        t = tl.where(on, t, 0.0)
        k0 = _voxel(x0, d0, t, lo0, hi0)
        k1 = _voxel(x1, d1, t, lo1, hi1)
        k2 = _voxel(x2, d2, t, lo2, hi2)
        while tl.max(on.to(tl.int32), axis=0) > 0:
            t0, t1, t2 = _next(x0, d0, k0), _next(x1, d1, k1), _next(x2, d2, k2)
            tn = tl.minimum(tl.minimum(t0, t1), tl.minimum(t2, end))
            ln = tl.maximum(tn - t, 0.0) * weight
            at = VOL + ((k0.to(tl.int64) * n + k1) * n + k2) * Q
            use = on & (ln > 0)
            if BACK:
                tl.atomic_add(at, ln * r0, mask=use)
                if Q > 1:
                    tl.atomic_add(at + 1, ln * r1, mask=use)
                if Q > 2:
                    tl.atomic_add(at + 2, ln * r2, mask=use)
                if Q > 3:
                    tl.atomic_add(at + 3, ln * r3, mask=use)
            else:
                r0 += ln * tl.load(at, mask=use, other=0.0)
                if Q > 1:
                    r1 += ln * tl.load(at + 1, mask=use, other=0.0)
                if Q > 2:
                    r2 += ln * tl.load(at + 2, mask=use, other=0.0)
                if Q > 3:
                    r3 += ln * tl.load(at + 3, mask=use, other=0.0)
            a0 = t0 <= tn                                # the axes whose plane the ray crosses at tn
            a1 = t1 <= tn
            a2 = t2 <= tn
            k0 = tl.where(a0, k0 + tl.where(d0 > 0, 1, -1), k0)
            k1 = tl.where(a1, k1 + tl.where(d1 > 0, 1, -1), k1)
            k2 = tl.where(a2, k2 + tl.where(d2 > 0, 1, -1), k2)
            on = (on & (tn < end) & (k0 >= lo0) & (k0 <= hi0) & (k1 >= lo1) & (k1 <= hi1)
                  & (k2 >= lo2) & (k2 <= hi2))
            t = tl.maximum(t, tn)
    if not BACK:
        tl.store(out, r0, mask=ok)
        if Q > 1:
            tl.store(out + 1, r1, mask=ok)
        if Q > 2:
            tl.store(out + 2, r2, mask=ok)
        if Q > 3:
            tl.store(out + 3, r3, mask=ok)


def project(vol, rays, views, rows, chans, offs, n, lo, hi, weight, back):
    """Projects vol (n^3, Q) to rays (views x rays per view, Q), or with back adds the adjoint of rays to vol. Both are
    float32 tensors on one CUDA device, and Q is at most 4. views (views, 12) holds each view's D, EJ, EU and X0. rows
    and chans hold each ray's detector row and channel, and offs the point rays' offsets along each detector axis. lo
    and hi are the first and last voxel along each axis that the rays see."""
    Q = vol.shape[1]
    grid = (views.shape[0], triton.cdiv(len(rows), BLOCK))
    _project[grid](vol, rays, rows, chans, offs, views, len(rows), n, *lo, *hi, len(offs), weight,
                   Q=Q, BACK=back, BLOCK=BLOCK)


@triton.jit
def _enter(x, d, lo, hi, tin, tout):
    """_start in double precision."""
    flat = tl.abs(d) < PARALLEL_TOL
    s = tl.where(flat, 1.0, d)
    a = (lo - 0.5 - x) / s
    b = (hi + 0.5 - x) / s
    out = flat & ((x < lo - 0.5) | (x > hi + 0.5))
    tin = tl.where(flat, tin, tl.maximum(tin, tl.minimum(a, b)))
    tout = tl.where(flat, tl.where(out, -1e30, tout), tl.minimum(tout, tl.maximum(a, b)))
    return tin, tout


@triton.jit
def _leave(x, d, k):
    """_next in double precision."""
    flat = tl.abs(d) < PARALLEL_TOL
    s = tl.where(flat, 1.0, d)
    return tl.where(flat, 1e30, (k.to(tl.float64) + tl.where(d > 0, 0.5, -0.5) - x) / s)


@triton.jit
def _pieces(POINTS, DIRS, FIRST, COUNT, RAY, VOXEL, T0, T1, per_view, n, lo0, lo1, lo2, hi0, hi1, hi2,
            FILL: tl.constexpr, BLOCK: tl.constexpr):
    v = tl.program_id(0)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = k < per_view
    at = v.to(tl.int64) * per_view + k
    d0, d1, d2 = tl.load(DIRS + v * 3), tl.load(DIRS + v * 3 + 1), tl.load(DIRS + v * 3 + 2)
    x0 = tl.load(POINTS + at * 3, mask=ok, other=0.0)
    x1 = tl.load(POINTS + at * 3 + 1, mask=ok, other=0.0)
    x2 = tl.load(POINTS + at * 3 + 2, mask=ok, other=0.0)
    t = tl.full([BLOCK], -1e30, tl.float64)
    end = tl.full([BLOCK], 1e30, tl.float64)
    t, end = _enter(x0, d0, lo0, hi0, t, end)
    t, end = _enter(x1, d1, lo1, hi1, t, end)
    t, end = _enter(x2, d2, lo2, hi2, t, end)
    on = ok & (end > t)
    t = tl.where(on, t, 0.0)
    k0 = _voxel(x0, tl.where(tl.abs(d0) < PARALLEL_TOL, 0.0, d0), t, lo0, hi0)
    k1 = _voxel(x1, tl.where(tl.abs(d1) < PARALLEL_TOL, 0.0, d1), t, lo1, hi1)
    k2 = _voxel(x2, tl.where(tl.abs(d2) < PARALLEL_TOL, 0.0, d2), t, lo2, hi2)
    found = tl.zeros([BLOCK], tl.int64)
    if FILL:
        found = tl.load(FIRST + at, mask=ok, other=0)
    while tl.max(on.to(tl.int32), axis=0) > 0:
        t0, t1, t2 = _leave(x0, d0, k0), _leave(x1, d1, k1), _leave(x2, d2, k2)
        tn = tl.minimum(tl.minimum(t0, t1), tl.minimum(t2, end))
        use = on & (tn > t)
        if FILL:
            tl.store(RAY + found, at.to(tl.int32), mask=use)
            tl.store(VOXEL + found, (k0 * n + k1) * n + k2, mask=use)
            tl.store(T0 + found, t, mask=use)
            tl.store(T1 + found, tn, mask=use)
        found += use.to(tl.int64)
        a0 = t0 <= tn                                    # the axes whose plane the ray crosses at tn
        a1 = t1 <= tn
        a2 = t2 <= tn
        k0 = tl.where(a0, k0 + tl.where(d0 > 0, 1, -1), k0)
        k1 = tl.where(a1, k1 + tl.where(d1 > 0, 1, -1), k1)
        k2 = tl.where(a2, k2 + tl.where(d2 > 0, 1, -1), k2)
        on = (on & (tn < end) & (k0 >= lo0) & (k0 <= hi0) & (k1 >= lo1) & (k1 <= hi1)
              & (k2 >= lo2) & (k2 <= hi2))
        t = tl.maximum(t, tn)
    if not FILL:
        tl.store(COUNT + at, found, mask=ok)


def pieces(points, dirs, n, lo, hi):
    """Returns the pieces of point rays inside the voxels of the box lo..hi of an n^3 grid, for several views at once. points
    (views, rays, 3) holds the rays' points and dirs (views, 3) their unit directions, in voxel index coordinates and
    float64, on one CUDA device. It returns each piece's ray, counted over all the views (S,), its flat voxel index (S,), both int32, and
    the ray parameters t0 (S,) and t1 (S,) of its ends in float64. A ray's pieces follow each other. They are those of raytrace._segments. A ray that
    runs along the plane between two voxels belongs to the upper one."""
    views, per_view = points.shape[:2]
    points, dirs = points.contiguous(), dirs.contiguous()
    count = torch.zeros(views * per_view, dtype=torch.int64, device=points.device)
    grid = (views, triton.cdiv(per_view, BLOCK))
    none = count[:0]
    _pieces[grid](points, dirs, none, count, none, none, none, none, per_view, n, *lo, *hi, FILL=False, BLOCK=BLOCK)
    last = torch.cumsum(count, 0)
    total = int(last[-1])
    ray, voxel = (torch.empty(total, dtype=torch.int32, device=points.device) for _ in range(2))
    t0, t1 = (torch.empty(total, dtype=torch.float64, device=points.device) for _ in range(2))
    if total:
        _pieces[grid](points, dirs, last - count, none, ray, voxel, t0, t1, per_view, n, *lo, *hi, FILL=True, BLOCK=BLOCK)
    return ray, voxel, t0, t1
