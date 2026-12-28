"""Finds the same places in the photo and in a picture of the model, and rasterises the model. All on this Mac."""
import io, numpy as np, cv2
from PIL import Image

def raster(uv, faces, attr, size, depth=None):
    """Pixel map of attr (per vertex) for triangles at uv (pixels). With depth, the nearest wins. Returns map, face id."""
    H, W = size; out = np.zeros((H, W, attr.shape[1]), np.float32); fid = np.full((H, W), -1, np.int32); zb = np.full((H, W), -np.inf, np.float32); T = uv[faces]
    lo = np.floor(T.min(1)).astype(int); hi = np.ceil(T.max(1)).astype(int); d = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1])
    for i in np.nonzero(np.abs(d) > 1e-9)[0]:
        x0, y0 = max(lo[i, 0], 0), max(lo[i, 1], 0); x1, y1 = min(hi[i, 0] + 1, W), min(hi[i, 1] + 1, H)
        if x0 >= x1 or y0 >= y1: continue
        a, b, c = T[i]; X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d[i]; w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d[i]; w0 = 1 - w1 - w2; m = (w0 > -1e-3) & (w1 > -1e-3) & (w2 > -1e-3)
        if not m.any(): continue
        f = faces[i]; s = (slice(y0, y1), slice(x0, x1))
        if depth is not None: z = w0 * depth[f[0]] + w1 * depth[f[1]] + w2 * depth[f[2]]; m &= z > zb[s]; zb[s][m] = z[m]
        out[s][m] = (w0[..., None] * attr[f[0]] + w1[..., None] * attr[f[1]] + w2[..., None] * attr[f[2]])[m]; fid[s][m] = i
    return out, fid, zb

def _ask(image, request):
    import Vision
    from Foundation import NSData
    b = io.BytesIO(); image.convert("RGB").save(b, "PNG"); b = b.getvalue(); h = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(b, len(b)), None); ok, e = h.performRequests_error_([request], None); return request.results() or []
def joints(image, least=.25):
    import Vision
    r = _ask(image, Vision.VNDetectHumanBodyPoseRequest.alloc().init()); W, H = image.size
    if not r: return {}
    p, _ = r[0].recognizedPointsForJointsGroupName_error_(Vision.VNHumanBodyPoseObservationJointsGroupNameAll, None); return {str(k): (v.x() * W, (1 - v.y()) * H) for k, v in p.items() if v.confidence() > least}
def face(image):
    """Face outline, brows, eyes, nose and lips as named point lists."""
    import Vision
    r = _ask(image, Vision.VNDetectFaceLandmarksRequest.alloc().init()); W, H = image.size
    if not r: return None
    f = max(r, key=lambda f: f.boundingBox().size.width); B = f.boundingBox(); L = f.landmarks(); out = {"box": (B.origin.x * W, (1 - B.origin.y - B.size.height) * H, B.size.width * W, B.size.height * H), "roll": f.roll(), "yaw": f.yaw(), "sure": f.confidence()}
    for n in ("faceContour", "leftEye", "rightEye", "leftEyebrow", "rightEyebrow", "nose", "noseCrest", "outerLips", "innerLips"):
        g = getattr(L, n)()
        if g is not None: p = g.normalizedPoints(); out[n] = np.array([((B.origin.x + p[i].x * B.size.width) * W, (1 - B.origin.y - p[i].y * B.size.height) * H) for i in range(g.pointCount())])
    return out
