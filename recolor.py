"""Puts the photo's own pixels on the side of the model the photo shows, and shifts the unseen side to the same colours.

recolor.py subject.png model.glb out.glb [debug folder]

Only for people: on cups and trains it bakes the photo's shadows in and dulls the back (tested 2026-12-28).
"""
import sys, numpy as np, cv2, trimesh
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from match import raster, joints, face
from score import score
N = 1536

def flat(image, n=N):
    b = Image.new("RGBA", image.size, (200, 200, 200, 255)); b.alpha_composite(image.convert("RGBA")); return b.convert("RGB").resize((n, n), Image.LANCZOS)
def edge(mask):
    c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float); s = np.stack([np.convolve(np.r_[c[-8:, i], c[:, i], c[:8, i]], np.ones(17) / 17, "valid") for i in (0, 1)], 1); t = np.roll(s, -6, 0) - np.roll(s, 6, 0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; return c, np.stack([t[:, 1], -t[:, 0]], 1)

fit = lambda a, b, w: RBFInterpolator(a / N, b / N, kernel="thin_plate_spline", smoothing=np.asarray(w) * 1e-5)
def dense(warp):
    G = np.stack(np.meshgrid(np.arange(0, N + 1, 16), np.arange(0, N + 1, 16)), -1).reshape(-1, 2); W = (warp(G / N) * N).reshape(N // 16 + 1, N // 16 + 1, 2).astype(np.float32); gx, gy = np.meshgrid(np.arange(N, dtype=np.float32) / 16, np.arange(N, dtype=np.float32) / 16)
    return [cv2.remap(W[..., n], gx, gy, cv2.INTER_LINEAR) for n in (0, 1)]
def unique(a, b, w): a, b, w = np.array(a, float), np.array(b, float), np.array(w, float); i = np.unique(np.round(a), axis=0, return_index=True)[1]; return a[i], b[i], w[i]
def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def even(m, img, photo, mask, faceshare, fb, joints3d, chin):
    """Takes the room's light and shadow out of skin and cloth, so each has one colour all the way round. The face keeps its light."""
    lab = lambda i: cv2.cvtColor((np.clip(i, 0, 255) / 255).astype(np.float32), cv2.COLOR_RGB2LAB); L = lab(img); old = lab(m.tex)[m.on][:, 0]; Q = lab(photo); on = m.on; P = m.T[on][:, :3] / m.size; C = L[on]; keep = np.clip(faceshare[on] * 1.3, 0, 1)
    hull = np.zeros(mask.shape, np.uint8); cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate([fb["faceContour"], fb["nose"]]).astype(np.int32)), 1); tone = np.median(Q[hull > 0], axis=0)
    def skinlike(c): return (np.hypot((c[:, 1] - tone[1]) / 11, (c[:, 2] - tone[2]) / 14) < 1.25) & (c[:, 0] > 14)
    flesh = Q[mask]; flesh = flesh[skinlike(flesh)]; lit = flesh[:, 0] > np.percentile(flesh[:, 0], 65); goal = np.r_[np.percentile(flesh[:, 0], 80), np.median(flesh[lit][:, 1:], 0) * .35 + tone[1:] * .65]
    vivid = Q[mask]; vivid = vivid[np.hypot(vivid[:, 1], vivid[:, 2]) > 38]; goals = []
    if len(vivid) > 2000:   # the strong colours of the clothes
        a = np.arctan2(vivid[:, 2], vivid[:, 1]); u = np.stack([np.cos(a), np.sin(a)], 1).astype(np.float32); _, g, _ = cv2.kmeans(u, 4, None, (3, 40, 1e-3), 4, cv2.KMEANS_PP_CENTERS); g = g[:, 0]
        for n in range(4):
            c = vivid[g == n]
            if len(c) > 600: c = c[c[:, 0] > np.percentile(c[:, 0], 55)]; goals.append(np.median(c, 0))
    r = np.random.default_rng(0); pick = r.permutation(len(P))[:120000]; tree = cKDTree(P[pick]); below = np.clip((chin / m.size - P[:, 1]) / .02 + .5, 0, 1); some = skinlike(C) & (old > 16) & (below > 0); d, j = tree.query(P, k=24, workers=-1); share = some[pick][j].mean(1)
    limb = np.zeros(len(P), bool)
    for hip, knee, foot in joints3d:   # bare legs: anything else down there is a stray blot
        for a, b in ((hip + (knee - hip) * .52, knee), (knee, foot)): a, b = a / m.size, b / m.size; t = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a) + 1e-9), 0, 1); limb |= np.linalg.norm(P - a - t[:, None] * (b - a), axis=1) < .085
    low = limb & (P[:, 1] < (max(k[1] for _, k, _ in joints3d) / m.size + .06 if joints3d else -9))
    bare = low.any() and some[low].mean() > .6; group = np.where(some & (share > .3), 0, -1)
    if bare: group[low] = 0
    hue = np.arctan2(C[:, 2], C[:, 1]); chroma = np.hypot(C[:, 1], C[:, 2])
    for n, g in enumerate(goals): away = np.abs((hue - np.arctan2(g[2], g[1]) + np.pi) % (2 * np.pi) - np.pi); group[(group < 0) & (chroma > 24) & (away < .38)] = n + 1
    group[(below <= 0) & (group != 0)] = -1; out = C.copy()
    for n, g in enumerate([goal] + goals):
        i = np.nonzero(group == n)[0]
        if len(i) < 500: continue
        q = r.permutation(i)[:40000]; t = cKDTree(P[q]); _, j = t.query(P[q], k=min(60 if n == 0 else 150, len(q)), workers=-1); soft = C[q][j].mean(1); d, j = t.query(P[i], k=6, workers=-1); w = 1 / (d + 1e-4); soft = (soft[j] * w[..., None]).sum(1) / w.sum(1, keepdims=True); fine = C[i] - soft
        if n == 0: fine = np.clip(fine, [-7, -5, -5], [7, 5, 5]) * [.6, .4, .4]; new = g + fine + np.clip((soft - g), -14, 8) * [.12, .1, .1]
        else: fine = np.clip(fine, [-14, -12, -12], [14, 12, 12]) * [.9, .5, .5]; new = g + fine + (soft - g) * [.3, .25, .25]
        full = cKDTree(P[pick]); mine = (group[pick] == n).astype(np.float32); d, j = full.query(P[i], k=16, workers=-1); soft_edge = smooth((mine[j].mean(1) - .15) / .45); k = 1 - soft_edge * (below[i] * (1 - keep[i]) if n == 0 else 1); k = k[:, None]; out[i] = new * (1 - k) + C[i] * k
    L[on] = out; return cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB) * 255

class Model:
    def __init__(s, v, f, uv, tex):
        s.v, s.f, s.uv, s.tex, s.M = v, f, uv, tex, tex.shape[0]; s.size = np.ptp(v, 0).max(); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); s.vn = np.zeros_like(v); [np.add.at(s.vn, f[:, n], fn) for n in range(3)]; s.vn /= np.linalg.norm(s.vn, axis=1, keepdims=True) + 1e-12
        s.T, tid, _ = raster(np.stack([uv[:, 0] * s.M, (1 - uv[:, 1]) * s.M], 1), f, np.c_[v, s.vn].astype(np.float32), (s.M, s.M)); s.on = tid >= 0
    def look(s, az, el, box=None):
        """Picture of the model from one side, and where every texel falls in it."""
        A, E = np.radians([az, el]); rot = np.array([[np.cos(A), 0, -np.sin(A)], [-np.sin(A) * np.sin(E), np.cos(E), -np.cos(A) * np.sin(E)], [np.sin(A) * np.cos(E), np.sin(E), np.cos(A) * np.cos(E)]]); p = s.v @ rot.T
        lo, hi = p[:, :2].min(0), p[:, :2].max(0)
        if box is not None: c = np.array(box[0]) @ rot.T; r = box[1]; lo, hi = c[:2] - r, c[:2] + r
        k = N * .88 / (hi - lo).max(); c = (lo + hi) / 2; to = lambda p: np.stack([(p[..., 0] - c[0]) * k + N / 2, N / 2 - (p[..., 1] - c[1]) * k], -1)
        a, fid, z = raster(to(p), s.f, np.c_[s.uv, s.v].astype(np.float32), (N, N), p[:, 2]); here = fid >= 0; img = cv2.remap(s.tex, a[..., 0] * s.M - .5, (1 - a[..., 1]) * s.M - .5, cv2.INTER_LINEAR); img[~here] = 200
        t = s.T[..., :3] @ rot.T; q = to(t).astype(np.float32) - .5; near = cv2.dilate(np.where(here, z, -1e6).astype(np.float32), np.ones((3, 3))); seen = s.on & (t[..., 2] > cv2.remap(near, q[..., 0], q[..., 1], cv2.INTER_NEAREST) - .01 * s.size)
        return img, here, q, seen, s.T[..., 3:6] @ rot[2], a[..., 2:5]

def recolor(subject, glb, out, debug=None, always=False):
    scene = trimesh.load(glb); g = list(scene.geometry.values())[0]; mat = g.visual.material; tex = np.asarray(mat.baseColorTexture.convert("RGB")); v, f = np.asarray(g.vertices), np.asarray(g.faces); m = Model(v, f, np.asarray(g.visual.uv), tex)
    photo = Image.open(subject); P = np.asarray(flat(photo)); mask = np.asarray(photo.resize((N, N), Image.LANCZOS))[..., 3] > 128; match, az, el = score(trimesh.Trimesh(v, f, process=False), photo)
    if match < .7: raise SystemExit(f'outline match only {match:.0%}, colours left as painted')
    # the photo's edge pixels carry background: grow clean colours outward over them
    safe = cv2.erode(mask.astype(np.uint8), np.ones((9, 9))) > 0; near = distance_transform_edt(~safe, return_distances=False, return_indices=True); clean = P[near[0], near[1]]; outside = distance_transform_edt(~mask).astype(np.float32)
    R, here, q, seen, facing, where = m.look(az, el); ja, jb, fa, fb = joints(Image.fromarray(R)), joints(Image.fromarray(P)), face(Image.fromarray(R)), face(Image.fromarray(P)); faced = bool(fa and fb)
    if not faced and not always: print('no face in the picture, painted colours kept', flush=True); return
    parts = ("faceContour", "leftEye", "rightEye", "leftEyebrow", "rightEyebrow", "nose", "outerLips")
    def pairs(fa): return [(x, y, 8. if n == "faceContour" else .5) for n in parts if n in fa and n in fb and len(fa[n]) == len(fb[n]) for x, y in zip(fa[n], fb[n])]
    pts = [(ja[n], jb[n], 30.) for n in ja.keys() & jb.keys() if not (faced and any(s in n for s in ("eye", "ear", "head", "nose")))] + (pairs(fa) if faced else [])
    print(f"view {az} {el}, outline {match:.0%}, {len(ja.keys() & jb.keys())} body points, face {'found' if faced else 'not found'}", flush=True); ea, na = edge(here); eb, nb = edge(mask)
    if len(pts) < 6:   # not a person: start from the outline's box
        la, ha, lb, hb = ea.min(0), ea.max(0), eb.min(0), eb.max(0); pts = [(la + (ha - la) * s, lb + (hb - lb) * s, 60.) for s in np.array([(0, 0), (0, 1), (1, 0), (1, 1), (.5, .5), (.5, 0), (.5, 1), (0, .5), (1, .5)])]
    a, b, w = unique(*zip(*pts)); warp = fit(a, b, w); step, ns = ea[::12], na[::12]
    def outline(reach, a, b, w):
        t = warp(step / N) * N; tn = warp((step + ns * 4) / N) * N - t; tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-9; d, j = cKDTree(np.c_[eb, nb * 40]).query(np.c_[t, tn * 40]); ok = (d < reach) & ((tn * nb[j]).sum(1) > .6); return fit(np.r_[a, step[ok]], np.r_[b, eb[j[ok]]], np.r_[w, np.full(ok.sum(), 12.)])
    for reach in (60, 45, 30, 22, 16): warp = outline(reach, a, b, w)
    # things inside the outline: follow how the picture itself moved
    for _ in range(3):
        mx, my = dense(warp); V = cv2.remap(clean, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); n = 768; prep = lambda i: cv2.GaussianBlur(cv2.resize(cv2.cvtColor(np.where(here[..., None], i, 200).astype(np.uint8), cv2.COLOR_RGB2GRAY), (n, n), interpolation=cv2.INTER_AREA), (0, 0), 2)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(1); g0, g1 = prep(R), prep(V); fw, bk = dis.calc(g0, g1, None), dis.calc(g1, g0, None); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); ret = cv2.remap(bk, xx + fw[..., 0], yy + fw[..., 1], cv2.INTER_LINEAR)
        good = (np.linalg.norm(fw + ret, axis=-1) < 1.2) & (np.linalg.norm(fw, axis=-1) < 28) & (np.hypot(cv2.Sobel(g0, cv2.CV_32F, 1, 0), cv2.Sobel(g0, cv2.CV_32F, 0, 1)) > 45) & (cv2.erode(cv2.resize(here.astype(np.uint8), (n, n)), np.ones((9, 9))) > 0)
        if faced: x, y, bw, bh = fa["box"]; good[int(max(0, y - bh * .1) / 2):int((y + bh * 1.15) / 2), int(max(0, x - bw * .1) / 2):int((x + bw * 1.1) / 2)] = False
        i = np.argwhere(good); i = i[np.random.default_rng(1).permutation(len(i))]; i = i[np.unique(i // 14, axis=0, return_index=True)[1]]
        if len(i) < 8: break
        s = i[:, ::-1] * 2. + 1; e = s + fw[i[:, 0], i[:, 1]] * 2; a2, b2, w2 = np.r_[a, s], np.r_[b, warp(e / N) * N], np.r_[w, np.full(len(s), 60.)]; warp = fit(a2, b2, w2); warp = outline(16, a2, b2, w2)
    mx, my = dense(warp); V = cv2.remap(clean, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); off = cv2.remap(outside, mx, my, cv2.INTER_LINEAR, borderValue=99)
    get = lambda i, q: cv2.remap(i, q[..., 0], q[..., 1], cv2.INTER_CUBIC if i.ndim == 3 else cv2.INTER_LINEAR)
    share = smooth((facing - .18) / .27) * np.clip(1.6 - get(off, q) / 8, 0, 1) * seen; new = get(V, q).astype(np.float32); shots = [P, np.where(here[..., None], V, 200).astype(np.uint8), R]
    s2 = np.zeros((m.M, m.M), np.float32)
    if faced:   # the face again, close up and from the front, so that a hat or hair does not hide it
        c = where[tuple(np.clip(np.concatenate([fa[n] for n in ("nose", "leftEye", "rightEye")]).astype(int)[:, ::-1].T, 0, N - 1))]; c = np.median(c, axis=0); r = fa["box"][2] / N * m.size * 1.0; best = None
        for e in (el - 28, el - 18, el - 8, el):
            for z in (az, az - 15, az + 15, az - 30, az + 30):
                shot = m.look(z, e, (c, r)); h = face(Image.fromarray(shot[0])) 
                if not h or not all(n in h for n in parts): continue
                bare = np.concatenate([h[n] for n in ("leftEye", "rightEye", "leftEyebrow", "rightEyebrow", "outerLips")]); d = shot[5][tuple(np.clip(bare.astype(int)[:, ::-1].T, 0, N - 1))]; plain = 1 - np.clip(np.linalg.norm(d - c, axis=1) / m.size - .055, 0, None).mean() * 30; mid = np.mean(h["leftEye"], 0) + np.mean(h["rightEye"], 0); fc = h["faceContour"]; turn = abs(np.mean(h["nose"], 0)[0] - (fc[0, 0] + fc[-1, 0]) / 2) / np.ptp(fc[:, 0]); ok = plain + .5 * float(h["sure"]) - turn
                if best is None or ok > best[0]: best = (ok, z, e, shot, h)
        if best:
            _, z, e, (R2, here2, q2, seen2, facing2, _), h = best; fp = pairs(h); warp2 = fit(*unique(*zip(*fp))); mx, my = dense(warp2); V2 = cv2.remap(np.asarray(flat(photo, 2 * N)), mx * 2 + .5, my * 2 + .5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); hull = cv2.convexHull(np.concatenate([h["faceContour"], h["leftEyebrow"], h["rightEyebrow"]]).astype(np.int32)); area = np.zeros((N, N), np.uint8); cv2.fillConvexPoly(area, hull, 255); wide = np.ptp(h["faceContour"][:, 0]); area = cv2.erode(area, np.ones((int(wide * .06),) * 2)); area = cv2.GaussianBlur(area, (0, 0), wide * .035).astype(np.float32) / 255
            s2 = smooth((facing2 - .1) / .25) * get(area, q2) * seen2; new = new * (1 - s2[..., None]) + get(V2, q2) * s2[..., None]; share = np.maximum(share, s2); print(f"face placed from view {z:.0f} {e:.0f}", flush=True); shots += [np.where(here2[..., None], V2, 200).astype(np.uint8), R2]
    if debug: Image.fromarray(np.hstack(shots)).resize((640 * len(shots), 640)).save(debug + "/warp.png")
    # unseen side: every painted colour moves the way the same colour moved where the photo shows it
    lab = lambda i: cv2.cvtColor((np.clip(i, 0, 255) / 255).astype(np.float32), cv2.COLOR_RGB2LAB); L0, L1 = lab(tex), lab(gaussian_filter(new, (2, 2, 0))); r = np.random.default_rng(0); s = np.argwhere(share > .8); s = s[r.permutation(len(s))[:60000]]; x, y = L0[s[:, 0], s[:, 1]], L1[s[:, 0], s[:, 1]]
    hue = lambda c: np.arctan2(c[:, 2], c[:, 1]); turn = np.abs((hue(y) - hue(x) + np.pi) % (2 * np.pi) - np.pi); keep = (np.linalg.norm(y[:, 1:] - x[:, 1:], axis=1) < 40) & (np.abs(y[:, 0] - x[:, 0]) < 40) & ((turn < .45) | (np.linalg.norm(x[:, 1:], axis=1) < 10)); x, y = x[keep], y[keep]
    _, lab_, cen = cv2.kmeans(x.astype(np.float32) * np.float32([.5, 1, 1]), 14, None, (3, 40, .1), 3, cv2.KMEANS_PP_CENTERS); lab_ = lab_[:, 0]; move = np.array([np.median((y - x)[lab_ == n], 0) for n in range(14)]); many = np.array([(lab_ == n).mean() for n in range(14)])
    c = L0[m.on] * np.float32([.5, 1, 1]); d = ((c[:, None] - cen[None]) ** 2).sum(-1); ww = np.exp(-d / 150) * many; trust = np.clip(ww.max(1) / .004, 0, 1)[:, None]; base = L0.copy(); base[m.on] += (ww @ move) / (ww.sum(1, keepdims=True) + 1e-9) * trust; base = cv2.cvtColor(base.astype(np.float32), cv2.COLOR_LAB2RGB) * 255
    done = np.clip(base * (1 - share[..., None]) + new * share[..., None], 0, 255).astype(np.uint8)
    if faced:
        spot = lambda n: where[int(np.clip(ja[n][1], 0, N - 1)), int(np.clip(ja[n][0], 0, N - 1))]; legs = [tuple(spot(f'{d}_{n}_joint') for n in ('upLeg', 'leg', 'foot')) for d in ('left', 'right') if all(f'{d}_{n}_joint' in ja for n in ('upLeg', 'leg', 'foot'))]; legs = [l for l in legs if all(np.abs(p).sum() > 0 for p in l)]; done = np.clip(even(m, done, P, mask, s2, fb, legs, where[tuple(np.clip(fa['faceContour'][np.argmax(fa['faceContour'][:, 1])].astype(int)[::-1] - [6, 0], 0, N - 1))][1]), 0, 255).astype(np.uint8)
    i = distance_transform_edt(~m.on, return_distances=False, return_indices=True); mat.baseColorTexture = Image.fromarray(done[i[0], i[1]]); scene.export(out); print(f"photo colour on {(share > .5).sum() / m.on.sum():.0%} of the surface", flush=True)

if __name__ == "__main__": recolor(*sys.argv[1:])
