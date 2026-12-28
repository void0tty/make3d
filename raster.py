"""Which triangle covers each pixel, in NumPy, for computers without Metal.

The paint engine uses mlx-arsenal's rasterize_triangles, which only runs on Macs. This follows the same rules
(1/16 pixel grid, exact edges, top-left fill, nearest wins), so both give the same picture.
"""
import mlx.core as mx
import numpy as np

CHUNK = 8_000_000  # triangle-pixel pairs at a time


def rasterize_triangles(vertices, faces, width, height, depth_prior=None, occlusion_truncation=1e-6):
    points = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int64)
    w = points[:, 3]
    half = np.float32(0.5)
    x = (points[:, 0] / w * half + half) * np.float32(width - 1) + half
    y = (half + half * points[:, 1] / w) * np.float32(height - 1) + half
    z = points[:, 2] / w * np.float32(0.49999) + half
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()):
        raise ValueError("a corner of the mesh lies on the camera")
    # Corners in 1/16 pixels: triangle, corner, axis
    fixed = np.round(np.stack((x, y), 1) * 16).astype(np.int64)[faces]
    size = np.array([width, height])
    low = np.maximum((fixed.min(1) - 8 + 15) // 16, 0)  # first and last pixel centre inside the box
    high = np.minimum((fixed.max(1) - 8) // 16, size - 1)
    span = np.maximum(high - low + 1, 0)
    count = span[:, 0] * span[:, 1]
    order = np.flatnonzero(count)
    found, bary = np.zeros(width * height, np.int32), np.zeros((width * height, 3), np.float32)
    nearest = np.full(width * height, np.inf, np.float32)
    limit = None
    if depth_prior is not None:
        limit = np.asarray(depth_prior, np.float32).reshape(-1) * np.float32(0.49999) + half + occlusion_truncation

    ends = np.cumsum(count[order])
    start = 0
    while start < len(order):
        done = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, done + CHUNK, side="right")))
        some = order[start:stop]
        start = stop
        n = count[some]
        tri = np.repeat(some, n)
        step = np.arange(len(tri)) - np.repeat(np.cumsum(n) - n, n)
        px = low[tri, 0] + step % span[tri, 0]
        py = low[tri, 1] + step // span[tri, 0]

        corner = fixed[some]
        a, b, c = corner[:, 0], corner[:, 1], corner[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        turn = np.where(area < 0, -1, 1)
        inside = np.repeat(area != 0, n)
        weights = []
        for p, q in ((b, c), (c, a), (a, b)):
            # A triangle seen from behind has its edges reversed, which flips the sign of everything here.
            dx, dy = (q[:, 0] - p[:, 0]) * turn, (q[:, 1] - p[:, 1]) * turn
            edge = (np.repeat(dx, n) * (py * 16 + 8 - np.repeat(p[:, 1], n))
                    - np.repeat(dy, n) * (px * 16 + 8 - np.repeat(p[:, 0], n)))
            owns = np.repeat(((dy == 0) & (dx > 0)) | (dy > 0), n)
            inside &= (edge > 0) | (owns & (edge == 0))
            weights.append(edge)
        hit = np.flatnonzero(inside)
        tri, pixel = tri[hit], py[hit] * width + px[hit]
        scale = np.float32(1) / np.repeat(np.maximum(np.abs(area), 1), n)[hit].astype(np.float32)
        weight = np.stack([e[hit].astype(np.float32) * scale for e in weights], 1)
        depth = (weight * z[faces[tri]]).sum(1)
        keep = depth < nearest[pixel]
        if limit is not None:
            keep &= depth >= limit[pixel]
        tri, pixel, weight, depth = tri[keep], pixel[keep], weight[keep], depth[keep]
        first = np.lexsort((tri, depth, pixel))
        first = first[np.r_[True, np.diff(pixel[first]) > 0]] if len(first) else first
        tri, pixel, weight = tri[first], pixel[first], weight[first]
        nearest[pixel], found[pixel] = depth[first], tri + 1
        part = weight / w[faces[tri]]
        bary[pixel] = part / part.sum(1, keepdims=True)
    return mx.array(found.reshape(height, width)), mx.array(bary.reshape(height, width, 3))
