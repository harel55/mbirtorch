"""Beam directions of the package's parallel-beam projector, for strain tomography (the longitudinal ray transform:
a ray measures n . eps . n, n its direction). Volumes are (rows y, cols x, slices z) with the rotation axis along z.

beam_directions(angles) gives n = (n_x, n_y) for each view. The sign of n does not matter, since n . eps . n is even
in n. view_weights(angles) gives the weights of the six strain components (xx, yy, zz, xy, yz, xz; tensor shears)."""
import numpy as np


def beam_directions(angles):
    """(views, 2) beam directions n = (along cols, along rows) of the package's parallel-beam projector, for view
    angles in radians. The direction is exact: n = (sin a, cos a). The test test_beam_directions_match_projector checks
    it against the projector."""
    a = np.asarray(angles, dtype=np.float64)
    return np.stack([np.sin(a), np.cos(a)], 1)


def rotation_matrix(rot):
    """The 3 x 3 rotation matrix (float64) for a rotation vector rot in degrees, about the axes (rows, cols, slices)."""
    w = np.radians(np.asarray(rot, dtype=np.float64))
    th = float(np.linalg.norm(w))
    k = w / max(th, 1e-30)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def view_weights(angles):
    """(views, 6) weights of the strain components (xx, yy, zz, xy, yz, xz; tensor shears) in n . eps . n, for a
    rotation about z (n_z = 0, so zz, yz and xz carry no weight)."""
    nd = beam_directions(angles)
    z = np.zeros(len(nd))
    return np.stack([nd[:, 0] ** 2, nd[:, 1] ** 2, z, 2 * nd[:, 0] * nd[:, 1], z, z], 1)


if __name__ == '__main__':
    th = np.linspace(0, np.pi, 8, endpoint=False)
    nd = beam_directions(th)
    for a_, d in zip(np.degrees(th), nd):
        print(f'angle {a_:6.1f} deg: n = ({d[0]:+.3f}, {d[1]:+.3f})  |n| = {np.hypot(*d):.3f}')


# The three rotation series of a sample, as axis permutations of the sample volume (layout: rows y, cols x, slices z):
# a series' volume is the sample volume permuted by PERMS[s] (its rows, cols, slices are these sample axes), so its
# rotation axis is the projector's slice axis. Each is a cyclic permutation of (x, y, z), hence a proper rotation.
PERMS = dict(z=(0, 1, 2), x=(2, 0, 1), y=(1, 2, 0))


def series_weights(series):
    """(total views, 6) strain-component weights for a list of (axis, angles): each view's beam direction, found in its
    series' frame (beam_directions: n' = (along cols, along rows)), mapped to the sample's (x, y, z) components. axis is
    a PERMS key or a measured mount (perm, signs, shift[, rot]) as in tomo.MultiProjector. The direction includes the
    mount's rotation rot."""
    out = []
    dim_to_xyz = {0: 1, 1: 0, 2: 2}                     # sample volume dims (rows y, cols x, slices z) -> x, y, z index
    for axis, angles in series:
        if isinstance(axis, str):
            perm, signs, rot = PERMS[axis], (1, 1, 1), (0.0, 0.0, 0.0)
        else:
            perm, signs = tuple(axis[0]), tuple(axis[1])
            rot = tuple(axis[3]) if len(axis) > 3 else (0.0, 0.0, 0.0)
        nd = beam_directions(angles)                    # (views, 2): components along the series' cols and rows
        d = np.stack([nd[:, 1], nd[:, 0], np.zeros(len(nd))], 1)    # in the series' (rows, cols, slices)
        # The rotated series volume at a point P is the unrotated one at R P (MultiProjector._warp), so a ray along d
        # runs along R d before the rotation.
        u = d @ rotation_matrix(rot).T
        n3 = np.zeros((len(nd), 3))
        for i in range(3):                              # series dim i is sample dim perm[i], flipped where signs < 0
            n3[:, dim_to_xyz[perm[i]]] = signs[i] * u[:, i]
        nx, ny, nz = n3.T
        out.append(np.stack([nx * nx, ny * ny, nz * nz, 2 * nx * ny, 2 * ny * nz, 2 * nx * nz], 1))
    return np.concatenate(out)


def directions_from_weights(w):
    """The beam directions (views, 3) in the sample frame (x, y, z), up to sign, from series_weights' strain-component
    weights (n_x^2, n_y^2, n_z^2, 2 n_x n_y, 2 n_y n_z, 2 n_x n_z): each view's largest component is taken positive and
    the others' signs come from their products with it."""
    w = np.asarray(w, dtype=np.float64)
    d = np.sqrt(np.clip(w[:, :3], 0.0, None))
    pair = {(0, 1): 3, (1, 2): 4, (0, 2): 5}
    for v in range(len(w)):
        k = int(np.argmax(d[v]))
        for j in range(3):
            if j != k and w[v, pair[tuple(sorted((k, j)))]] < 0:
                d[v, j] = -d[v, j]
    return d
