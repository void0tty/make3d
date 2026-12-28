"""Which voxels a mesh touches, in plain MLX array operations.

Direct3D-V3-mlx does this with a Metal kernel, which only exists on Macs. Same test, any GPU or processor:
a triangle and a cube are apart if one of 13 axes separates them.
"""
import mlx.core as mx
import numpy as np

CHUNK = 6_000_000  # triangle-cube pairs at a time


def voxelize(vertices, faces, count, dim, _threshold=None):
    corners = np.asarray(vertices, np.float32)[np.asarray(faces)[:count]]  # triangle, corner, axis
    grid = np.zeros((dim,) * 3, bool)
    # A hair of slack, so a triangle lying exactly on a cube's side counts for both cubes.
    low = np.clip(np.floor((corners.min(1) + 0.5) * (dim - 1) - 0.01).astype(np.int32), 0, dim - 1)
    high = np.clip(np.floor((corners.max(1) + 0.5) * (dim - 1) + 0.01).astype(np.int32), 0, dim - 1)
    shape = high - low + 1
    kinds, which = np.unique(shape, axis=0, return_inverse=True)
    which = which.reshape(-1)
    order = np.argsort(which, kind="stable")
    ends = np.cumsum(np.bincount(which))
    for kind, start, end in zip(kinds, np.r_[0, ends[:-1]], ends):
        members = order[start:end]
        if kind.prod() > CHUNK:  # a huge triangle: take its box in slabs
            slab = max(1, int(CHUNK // (kind[1] * kind[2])))
            parts = [(x, min(slab, kind[0] - x)) for x in range(0, kind[0], slab)]
        else:
            parts = [(0, kind[0])]
        for x0, width in parts:
            steps = np.stack(np.meshgrid(np.arange(x0, x0 + width), np.arange(kind[1]), np.arange(kind[2]),
                                         indexing="ij"), -1).reshape(-1, 3)
            size = max(1, CHUNK // len(steps))
            for a in range(0, len(members), size):
                some = members[a : a + size]
                cube = low[some][:, None] + steps[None]  # triangle, cube, axis
                hit = cube[_touch(corners[some], cube, dim)]
                grid[hit[:, 0], hit[:, 1], hit[:, 2]] = True
    return grid


def _touch(corners, cube, dim):
    half = 0.5 / (dim - 1)
    tri = mx.array(corners)
    centre = mx.array(cube.astype(np.float32)) / (dim - 1) - 0.5 + half
    edges = [tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]]
    zero = mx.zeros_like(edges[0][:, 0])
    axes = [mx.broadcast_to(mx.array(row, mx.float32), edges[0].shape) for row in np.eye(3)]
    axes.append(mx.linalg.cross(edges[0], edges[1]))
    for e in edges:
        x, y, z = e[:, 0], e[:, 1], e[:, 2]
        axes += [mx.stack((zero, -z, y), 1), mx.stack((z, zero, -x), 1), mx.stack((-y, x, zero), 1)]
    touching = mx.ones(cube.shape[:2], mx.bool_)
    for axis in axes:
        axis = axis[:, None]
        reach = half * mx.abs(axis).sum(-1)
        # Relative to the cube's centre first: that keeps the small numbers exact.
        along = [((tri[:, n][:, None] - centre) * axis).sum(-1) for n in range(3)]
        nearest = mx.minimum(along[0], mx.minimum(along[1], along[2]))
        furthest = mx.maximum(along[0], mx.maximum(along[1], along[2]))
        touching = touching & ~((nearest > reach) | (furthest < -reach))
    return np.asarray(touching)
