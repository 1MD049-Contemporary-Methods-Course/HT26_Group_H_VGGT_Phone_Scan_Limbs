"""Girth from phone videos vs tape measure.

Per (video, model):
  1. scale: find the card (85.6 x 53.98 mm) as a dark quadrilateral in each frame,
     intersect its corner rays with a plane fitted to its depth points, keep frames
     whose 3D side ratio is near 1.586, scale = median mm per model unit.
  2. forearm: fuse all views, fit the bed plane (RANSAC), keep non-dark points
     20-400 mm above it, find the densest vertical column (the forearm) and fit its
     axis (iterative PCA on points near the axis).
  3. girth profile: convex-hull perimeter of 10 mm slabs every 5 mm along the axis.
  4. tape rings are 50 mm apart; their position along the axis is unknown, so one
     offset is fitted (1 parameter, positions only - girth values are not fitted).
"""
import json, os, sys
import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score import unproject, girths  # noqa: E402

CARD_L, CARD_W = 85.60, 53.98
TAPE_CM = [24.5, 26.0, 23.0, 18.2, 16.0]          # tape girth (cm), elbow side -> wrist, 5 cm apart (fist clenched)
# per-video capture settings. card: "dark" card on a light surface (our videos) or "light" grey card on a
# white table. min_v: brightness floor for forearm points (60 drops a black sleeve).
VIDEO_CFG = {}
DEFAULT_CFG = dict(card="dark", min_v=60)


# ------------------------------------------------------------------ card / scale
def find_card_quads(im, x_lo, x_hi):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    out = []
    for thr in (60, 90, 120):
        dark = (hsv[..., 2] < thr).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            a = cv2.contourArea(c)
            if not 250 < a < 9000:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if x <= x_lo + 2 or x + w >= x_hi - 2 or y <= 2 or y + h >= im.shape[0] - 2:
                continue
            hull = cv2.convexHull(c)
            if a / cv2.contourArea(hull) < 0.88:
                continue
            q = cv2.approxPolyDP(hull, 0.05 * cv2.arcLength(hull, True), True)
            if len(q) == 4:
                out.append(q.reshape(4, 2).astype(np.float64))
    return out


def find_light_card_quads(im, x_lo, x_hi):
    """Grey/white card on a white table: low contrast, so find quads on edges instead of a dark blob.
    Keeps the largest quad per frame (the outer card edge, not the grey print on it)."""
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV); g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    e = cv2.dilate(cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 20, 60), np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cs:
        hull = cv2.convexHull(c); a = cv2.contourArea(hull)
        if not 300 < a < 9000:
            continue
        x, y, w, h = cv2.boundingRect(hull)
        if x <= x_lo + 2 or x + w >= x_hi - 2 or y <= 2 or y + h >= im.shape[0] - 2:
            continue
        q = cv2.approxPolyDP(hull, 0.05 * cv2.arcLength(hull, True), True)
        if len(q) != 4:
            continue
        m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [q.reshape(-1, 2)], 1); m = m > 0
        if hsv[..., 1][m].mean() < 45 and hsv[..., 2][m].mean() > 140 and (best is None or a > best[0]):
            best = (a, q.reshape(4, 2).astype(np.float64))
    return [] if best is None else [best[1]]


def card_scale(images, pad_lohi, depth, K, style="dark"):
    """mm per model unit, from every card quad whose 3D shape looks like a card."""
    N, h, w = depth.shape
    sx, sy = w / images.shape[2], h / images.shape[1]
    est = []
    for i in range(N):
        finder = find_light_card_quads if style == "light" else find_card_quads
        for q in finder(images[i], *pad_lohi):
            qd = q * [sx, sy]
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [qd.round().astype(np.int32)], 1)
            m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
            v, u = np.nonzero(m & (depth[i] > 0))
            if len(v) < 20:
                continue
            z = depth[i][v, u]
            P = np.stack([(u + 0.5 - K[i, 0, 2]) / K[i, 0, 0] * z, (v + 0.5 - K[i, 1, 2]) / K[i, 1, 1] * z, z], 1)
            c = P.mean(0); n = np.linalg.svd(P - c, full_matrices=False)[2][2]
            rays = np.stack([(qd[:, 0] - K[i, 0, 2]) / K[i, 0, 0], (qd[:, 1] - K[i, 1, 2]) / K[i, 1, 1], np.ones(4)], 1)
            corners = rays * ((c @ n) / (rays @ n))[:, None]
            s = np.linalg.norm(np.roll(corners, -1, 0) - corners, axis=1)
            a, b = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
            L, W = max(a, b), min(a, b)
            if abs(L / W - CARD_L / CARD_W) < 0.2:
                est.append((CARD_L / L + CARD_W / W) / 2)
    return (float(np.median(est)) if est else np.nan), len(est)


# ------------------------------------------------------------------ forearm
def ransac_plane(P, thr, iters=500, seed=0):
    rng = np.random.default_rng(seed)
    best, bn, bd = -1, None, None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn; d = -n @ a
        k = (np.abs(P @ n + d) < thr).sum()
        if k > best:
            best, bn, bd = k, n, d
    return bn, bd


def forearm(P, cols, cam_c, min_v=60):
    """P in mm. Returns forearm points, axis origin (on the bed) and direction (up)."""
    sub = P[np.random.default_rng(0).choice(len(P), min(len(P), 60000), replace=False)]
    n, d = ransac_plane(sub, thr=8.0)
    if (cam_c.mean(0) @ n + d) < 0:                # normal points to the cameras' side
        n, d = -n, -d
    hgt = P @ n + d
    V = cv2.cvtColor(cols[None], cv2.COLOR_RGB2HSV)[0][:, 2]
    keep = (hgt > 20) & (hgt < 400) & (V > min_v)
    Q, hq = P[keep], hgt[keep]
    # densest column in the bed plane among mid-height points
    u = np.cross(n, [1, 0, 0]); u /= np.linalg.norm(u); v = np.cross(n, u)
    mid = (hq > 80) & (hq < 220)
    xy = np.stack([Q[mid] @ u, Q[mid] @ v], 1)
    H, xe, ye = np.histogram2d(xy[:, 0], xy[:, 1], bins=60)
    H = cv2.GaussianBlur(H.astype(np.float32), (5, 5), 0)
    ix, iy = np.unravel_index(H.argmax(), H.shape)
    px, py = (xe[ix] + xe[ix + 1]) / 2, (ye[iy] + ye[iy + 1]) / 2
    c = px * u + py * v - d * n                    # on the bed plane
    a = n.copy()
    for r in (90, 75, 65, 60, 60):                 # iterate: points near the axis -> refit axis
        rel = Q - c
        t = rel @ a
        rad = np.linalg.norm(rel - np.outer(t, a), axis=1)
        sel = (rad < r) & (hq > 30)
        S = Q[sel]
        cm = S.mean(0); a2 = np.linalg.svd(S - cm, full_matrices=False)[2][0]
        a = a2 if a2 @ n > 0 else -a2
        c = cm - ((cm @ n + d) / (a @ n)) * a      # move origin to where the axis meets the bed
    rel = Q - c; t = rel @ a
    rad = np.linalg.norm(rel - np.outer(t, a), axis=1)
    near = rad < 60
    return Q[near], c, a, np.nonzero(keep)[0][near]


def profile(F, c, a, step=5.0, slab=5.0):
    t = (F - c) @ a
    pos = np.arange(30, np.quantile(t, 0.99), step)
    g = girths(F, c, a, pos, slab=slab)
    return pos, g


def fused_cloud(vdir, video, model):
    """All views fused, in mm (card scale). Returns dict with P, cols (RGB), vid, cam_c, ..."""
    fr = np.load(f"{vdir}/{video}_frames.npz")
    pr = np.load(f"{vdir}/{video}_{model}.npz")
    ims = fr["images"]; x0, y0, m = fr["pad"]; oh, ow = fr["orig_hw"]
    s = ims.shape[1] / m
    pad_lohi = (x0 * s, (x0 + ow) * s)
    depth, conf, w2c, K = pr["depth"], pr["conf"], pr["w2c"], pr["K"]
    N, h, w = depth.shape
    cfg = {**DEFAULT_CFG, **VIDEO_CFG.get(video, {})}
    scale, n_card = card_scale(ims, pad_lohi, depth, K, style=cfg["card"])

    # no 2D arm mask here, so drop "flying pixels" at depth edges instead of eroding a mask
    pts, cols, vid = [], [], []
    xa, xb = int(np.ceil(x0 * w / m)) + 2, int((x0 + ow) * w / m) - 2
    for i in range(N):
        D = depth[i]
        gx = cv2.Sobel(D, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(D, cv2.CV_32F, 0, 1, ksize=3) / 8
        edge = cv2.dilate(((np.hypot(gx, gy) / np.maximum(D, 1e-6)) > 0.02).astype(np.uint8),
                          np.ones((5, 5), np.uint8)) > 0
        mk = np.zeros((h, w), bool); mk[:, xa:xb] = True
        mk &= ~edge & np.isfinite(D) & (D > 0)
        mk &= conf[i] >= np.quantile(conf[i][mk], 0.3)
        v, u = np.nonzero(mk); z = D[v, u]
        xc = np.stack([(u + .5 - K[i, 0, 2]) / K[i, 0, 0] * z, (v + .5 - K[i, 1, 2]) / K[i, 1, 1] * z, z], 1)
        pts.append((xc - w2c[i][:, 3]) @ w2c[i][:, :3])
        cols.append(cv2.resize(ims[i], (w, h), interpolation=cv2.INTER_AREA)[mk])
        vid.append(np.full(len(v), i))
    P = np.concatenate(pts) * scale
    cols, vid = np.concatenate(cols), np.concatenate(vid)
    cam_c = np.stack([-W[:3, :3].T @ W[:3, 3] for W in w2c]) * scale
    return dict(P=P, cols=cols, vid=vid, cam_c=cam_c, scale=scale, n_card=n_card, N=N)


# ---------- ring positions from the pen marks in the video (the tape is only used for scoring) ----------
def ring_t_from_marks(vdir, video, model, c, a, scale, n_samp=40):
    """Median position along the arm axis (mm, same frame as profile `pos`) of each traced pen ring."""
    from ring_marks import RING_MARKS
    fi, rings = RING_MARKS[video]
    pr = np.load(f"{vdir}/{video}_{model}.npz")
    D, Kf, W = pr["depth"][fi], pr["K"][fi], pr["w2c"][fi]
    h, w = D.shape
    out, spread = {}, {}
    for cm, pts in rings.items():
        (x0, y0), (x1, y1) = pts
        s = np.linspace(0.1, 0.9, n_samp)                      # skip the line ends (arm silhouette)
        u, v = (x0 + s * (x1 - x0)) * w / 518.0, (y0 + s * (y1 - y0)) * h / 518.0
        ui, vi = np.clip(u.astype(int), 0, w - 1), np.clip(v.astype(int), 0, h - 1)
        z = np.array([np.median(D[max(b - 1, 0):b + 2, max(q - 1, 0):q + 2]) for q, b in zip(ui, vi)])
        xc = np.stack([(u - Kf[0, 2]) / Kf[0, 0] * z, (v - Kf[1, 2]) / Kf[1, 1] * z, z], 1)
        X = (xc - W[:, 3]) @ W[:, :3] * scale
        t = (X - c) @ a
        r = np.linalg.norm(X - c - np.outer(t, a), axis=1)
        ok = np.isfinite(t) & (r < 90)                         # on the arm surface, not the background
        out[cm] = float(np.median(t[ok])) if ok.sum() >= 5 else np.nan
        spread[cm] = float(np.subtract(*np.quantile(t[ok], [0.9, 0.1]))) if ok.sum() >= 5 else np.nan
    return out, spread


def run_one(vdir, video, model):
    from ring_marks import TAPE_BY_RING
    d = fused_cloud(vdir, video, model)
    P, cols, vid, cam_c, scale, n_card, N = (d[k] for k in ("P", "cols", "vid", "cam_c", "scale", "n_card", "N"))
    F, c, a, _ = forearm(P, cols, cam_c, min_v={**DEFAULT_CFG, **VIDEO_CFG.get(video, {})}["min_v"])
    pos, g = profile(F, c, a)
    ring_t, spread = ring_t_from_marks(vdir, video, model, c, a, scale)
    keys = sorted(ring_t, reverse=True)                        # elbow (20 cm) -> wrist (0 cm), like TAPE_CM
    T = np.array([ring_t[k] for k in keys]); tape = np.array([TAPE_BY_RING[k] for k in keys])
    pred = np.interp(T, pos, g, left=np.nan, right=np.nan) / 10

    rel = P - c; tt = rel @ a
    rad = np.linalg.norm(rel - np.outer(tt, a), axis=1)
    sv = []
    for Tk in T:
        ws = []
        for i in range(N):
            sl = P[(vid == i) & (np.abs(tt - Tk) < 5) & (rad < 60)]
            if len(sl) < 50:
                continue
            ray = c + Tk * a - cam_c[i]; ray -= (ray @ a) * a; ray /= np.linalg.norm(ray)
            q = (sl - c) @ np.cross(a, ray)
            ws.append(np.quantile(q, 0.98) - np.quantile(q, 0.02))
        sv.append(np.pi * np.median(ws) / 10 if ws else np.nan)
    sv = np.array(sv)
    res = dict(video=video, model=model, ring_source="pen marks", scale_mm_per_unit=scale, card_frames=n_card,
               ring_cm_from_wrist=keys, ring_t_mm=[round(float(x), 1) for x in T],
               ring_gap_mm=[round(float(x), 1) for x in np.abs(np.diff(T))],
               ring_mark_spread_mm=[round(spread[k], 1) for k in keys],
               ring_pred_cm=[round(float(x), 2) for x in pred],
               ring_err_cm=[round(float(x), 2) for x in pred - tape],
               mae_cm=float(np.nanmean(np.abs(pred - tape))),
               mean_signed_err_cm=float(np.nanmean(pred - tape)),
               mean_rel_err_pct=float(np.nanmean((pred - tape) / tape) * 100),
               mid3_mae_cm=float(np.nanmean(np.abs(pred - tape)[1:4])),
               single_view_girth_cm=[round(float(x), 2) for x in sv],
               single_view_mae_cm=float(np.nanmean(np.abs(sv - tape))))
    np.savez_compressed(f"{vdir}/{video}_{model}_profile_marked.npz", pos=pos, g=g, c=c, a=a, ring_t=T,
                        F=F[np.random.default_rng(0).choice(len(F), min(len(F), 60000), replace=False)])
    return res


def main(vdir, specs):
    with open(f"{vdir}/girth_results_marked.jsonl", "a") as fh:
        for spec in specs:
            video, model = spec.split(":")
            r = run_one(vdir, video, model)
            print(json.dumps(r), flush=True)
            fh.write(json.dumps(r) + "\n"); fh.flush()


if __name__ == "__main__":
    # python video_score.py ~/task3_data/video_p2 IMG_2226:vggt IMG_2226:da3ray IMG_2226:omega ...
    main(os.path.expanduser(sys.argv[1]), sys.argv[2:])
