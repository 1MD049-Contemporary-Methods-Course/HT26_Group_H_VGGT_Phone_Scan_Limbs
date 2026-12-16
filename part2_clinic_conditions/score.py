"""Compare a predicted reconstruction with the PALM ground-truth scan (shared with Person 1).

Steps
  1. Unproject predicted depth inside the hand mask -> 3D points (model's own frame & scale).
  2. Align to ground truth with a similarity transform (rotation + translation + scale):
       a) from the cameras only  (predicted camera centres  <->  true camera centres)
       b) then refined with scaled ICP on the surface (shape-only comparison)
  3. Distances in millimetres:
       accuracy      predicted point -> nearest true surface point   (is what it made right?)
       completeness  true surface point -> nearest predicted point   (did it cover the limb?)
       F-score@5mm   harmonic mean of the two "within 5 mm" percentages
  4. Forearm girth: cut both shapes with planes along the forearm axis and compare
     the circumference at each cut (what a prosthetist measures with a tape).

Only numpy / scipy / trimesh are needed (runs on Kaggle, Pelle and a Mac).
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree, ConvexHull

TAU_MM = 5.0


# --------------------------------------------------------------- geometry utils
def unproject(depth, K, w2c, mask, conf=None, conf_drop=0.0, erode_px=3):
    """depth [N,h,w], K [N,3,3], w2c [N,3,4], mask [N,H,W] bool (resized to h,w here).
    The mask is eroded a little: depth at the silhouette edge is a blend of hand and
    background ("flying pixels") for every model, and we don't want to score that."""
    import cv2
    pts = []
    N, h, w = depth.shape
    ker = np.ones((2 * erode_px + 1,) * 2, np.uint8)
    for i in range(N):
        m = cv2.resize(mask[i].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m = cv2.erode(m, ker) > 0 if erode_px else m > 0
        m &= np.isfinite(depth[i]) & (depth[i] > 0)
        if conf is not None and conf_drop > 0:
            m &= conf[i] >= np.quantile(conf[i][m], conf_drop)
        v, u = np.nonzero(m)
        z = depth[i][v, u]
        xc = np.stack([(u + 0.5 - K[i, 0, 2]) / K[i, 0, 0] * z, (v + 0.5 - K[i, 1, 2]) / K[i, 1, 1] * z, z], 1)
        R, t = w2c[i][:3, :3], w2c[i][:3, 3]
        pts.append((xc - t) @ R)               # camera -> world: R^T (x - t)
    return np.concatenate(pts)


def cam_centres(w2c):
    return np.stack([-m[:3, :3].T @ m[:3, 3] for m in w2c])


def umeyama(src, dst, scale=True):
    """Find s,R,t minimising |s R src + t - dst|^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (xs ** 2).sum(1).mean() if scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def align_by_cameras(w2c_pred, w2c_gt):
    """Similarity transform pred-world -> gt-world from the cameras alone."""
    cp, cg = cam_centres(w2c_pred), cam_centres(w2c_gt)
    if len(cp) >= 3:
        return umeyama(cp, cg)
    # 2 views: orientation from camera 0, scale from the baseline length
    s = np.linalg.norm(cg[1] - cg[0]) / max(np.linalg.norm(cp[1] - cp[0]), 1e-9)
    Rp, tp = w2c_pred[0][:3, :3], w2c_pred[0][:3, 3]
    Rg, tg = w2c_gt[0][:3, :3], w2c_gt[0][:3, 3]
    return s, Rg.T @ Rp, Rg.T @ (s * tp - tg)


def icp_sim3(src, tree, dst_pts, s, R, t, iters=40, trim=0.9, n_fit=30_000, seed=0):
    """Symmetric scaled ICP with trimming.
    Matches go both ways (prediction -> truth AND truth -> prediction). One-way matching
    lets the scale collapse: a tiny cloud sitting on the surface has zero one-way error.
    `dst_pts` should be only the part of the truth the cameras actually saw.
    The transform is fitted on random subsets (n_fit points each side) for speed."""
    rng = np.random.default_rng(seed)
    if len(src) > n_fit:
        src = src[rng.choice(len(src), n_fit, replace=False)]
    if len(dst_pts) > n_fit:
        sub = rng.choice(len(dst_pts), n_fit, replace=False)
        dst_pts = dst_pts[sub]
        tree = cKDTree(dst_pts)
    for _ in range(iters):
        x = s * src @ R.T + t
        d1, j1 = tree.query(x, workers=-1)
        k1 = d1 <= np.quantile(d1, trim)
        d2, j2 = cKDTree(x).query(dst_pts, workers=-1)
        k2 = d2 <= np.quantile(d2, trim)
        a = np.concatenate([x[k1], x[j2[k2]]])
        b = np.concatenate([dst_pts[j1[k1]], dst_pts[k2]])
        ds, dR, dt = umeyama(a, b)
        s, R, t = ds * s, dR @ R, ds * dR @ t + dt
        if abs(ds - 1) < 1e-5 and np.linalg.norm(dt) < 1e-6:
            break
    return s, R, t


def camera_errors(w2c_pred, w2c_gt, s, R, t):
    """After alignment: camera position error (mm) and viewing-direction error (deg)."""
    cp = s * cam_centres(w2c_pred) @ R.T + t
    cg = cam_centres(w2c_gt)
    pos = np.linalg.norm(cp - cg, axis=1) * 1000
    ang = []
    for a, b in zip(w2c_pred, w2c_gt):
        Ra = a[:3, :3] @ R.T                       # predicted world->cam, expressed in gt world
        c = (np.trace(Ra @ b[:3, :3].T) - 1) / 2
        ang.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return pos.mean(), float(np.mean(ang))


def relative_rotation_error(w2c_pred, w2c_gt):
    """Alignment-free: mean angle (deg) between predicted and true relative rotations
    R_i R_j^T over all camera pairs (the RRE used in the VGGT paper)."""
    errs = []
    n = len(w2c_gt)
    for i in range(n):
        for j in range(i + 1, n):
            rp = w2c_pred[i][:3, :3] @ w2c_pred[j][:3, :3].T
            rg = w2c_gt[i][:3, :3] @ w2c_gt[j][:3, :3].T
            c = (np.trace(rp @ rg.T) - 1) / 2
            errs.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return float(np.mean(errs))


def remove_outliers(X, k=16, n_std=2.0):
    """Statistical outlier removal: drop points far from their k neighbours.
    A tape measure wraps around the outermost points, so a few stray points
    would inflate the girth; this uses only the prediction itself, not the truth."""
    d, _ = cKDTree(X).query(X, k + 1, workers=-1)
    m = d[:, 1:].mean(1)
    return X[m < m.mean() + n_std * m.std()]


# ---------------------------------------------------------------- girth (tape)
def forearm_axis(gt_pts):
    """Main axis of the limb (first principal component), pointing hand -> elbow is not needed."""
    c = gt_pts.mean(0)
    _, _, Vt = np.linalg.svd(gt_pts - c, full_matrices=False)
    return c, Vt[0]


def girths(pts, c, axis, positions, slab=0.002):
    """Circumference of the convex hull of the points in a thin slab at each position (m).
    Convex hull = what a tape measure wraps around."""
    proj = (pts - c) @ axis
    u = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    out = []
    for p in positions:
        sl = pts[np.abs(proj - p) < slab]
        if len(sl) < 30:
            out.append(np.nan); continue
        q = np.stack([(sl - c) @ u, (sl - c) @ v], 1)
        try:
            hull = ConvexHull(q); out.append(hull.area)   # in 2D, .area is the perimeter
        except Exception:
            out.append(np.nan)
    return np.array(out)


# ------------------------------------------------------------------- main API
class GroundTruth:
    def __init__(self, scan_dir, n_samples=300_000, seed=0, zbuf_scale=8, tol_m=0.003):
        import os, cv2
        mesh = trimesh.load(os.path.join(scan_dir, "scan.ply"), process=False)
        self.pts = np.asarray(trimesh.sample.sample_surface(mesh, n_samples, seed=seed)[0])
        self.tree = cKDTree(self.pts)
        self.c, self.axis = forearm_axis(self.pts)
        proj = (self.pts - self.c) @ self.axis
        # girth positions: every 2 cm over the middle 70% of the limb length
        lo, hi = np.quantile(proj, [0.15, 0.85])
        self.girth_pos = np.arange(lo, hi, 0.02)
        self.girth_gt = girths(self.pts, self.c, self.axis, self.girth_pos)
        # which surface points each camera sees: inside its hand mask and not hidden
        # behind other surface points (z-buffer at 1/8 resolution, ~1 mm pixels)
        cam = np.load(os.path.join(scan_dir, "cameras.npz"))
        self.vis = []
        for i in range(len(cam["K"])):
            mk = cv2.imread(os.path.join(scan_dir, "masks", f"MCU_0{i+1}.png"), 0) > 127
            H, W = mk.shape[0] // zbuf_scale, mk.shape[1] // zbuf_scale
            mk = cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            Pc = self.pts @ cam["Rt"][i][:3, :3].T + cam["Rt"][i][:3, 3]
            uv = Pc @ cam["K"][i].T
            u = (uv[:, 0] / uv[:, 2] / zbuf_scale).astype(int)
            v = (uv[:, 1] / uv[:, 2] / zbuf_scale).astype(int)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (Pc[:, 2] > 0)
            z = np.full((H, W), np.inf)
            np.minimum.at(z, (v[ok], u[ok]), Pc[ok, 2])
            vis = np.zeros(len(self.pts), bool)
            vis[ok] = (Pc[ok, 2] <= z[v[ok], u[ok]] + tol_m) & mk[v[ok], u[ok]]
            self.vis.append(vis)
        self.vis = np.array(self.vis)

    def visible(self, cam_idx):
        return self.pts[self.vis[cam_idx].any(0)]


def evaluate(pred, mask, w2c_gt, gt: GroundTruth, cam_idx, max_pts=150_000, seed=0):
    """pred: dict from models.run; mask: [N,H,W] bool for the SAME views;
    w2c_gt: [N,4,4]; cam_idx: which of the 7 cameras these views are."""
    rng = np.random.default_rng(seed)
    P = unproject(pred["depth"], pred["K"], pred["w2c"], mask)
    if len(P) > max_pts:
        P = P[rng.choice(len(P), max_pts, replace=False)]
    seen = gt.visible(cam_idx)
    seen_tree = cKDTree(seen)
    res = {"n_points": int(len(P)), "seen_frac": float(len(seen) / len(gt.pts))}
    s, R, t = align_by_cameras(pred["w2c"], w2c_gt)
    res["cam_pos_err_mm"], res["cam_rot_err_deg"] = camera_errors(pred["w2c"], w2c_gt, s, R, t)
    res["rel_rot_err_deg"] = relative_rotation_error(pred["w2c"], w2c_gt)

    def metrics(X, tag):
        d_acc, _ = gt.tree.query(X, workers=-1)                 # accuracy: against the whole scan
        d_comp, _ = cKDTree(X).query(seen, workers=-1)          # completeness: only what was photographed
        prec = (d_acc * 1000 < TAU_MM).mean(); rec = (d_comp * 1000 < TAU_MM).mean()
        res[f"{tag}_acc_mean_mm"] = float(d_acc.mean() * 1000)
        res[f"{tag}_acc_median_mm"] = float(np.median(d_acc) * 1000)
        res[f"{tag}_comp_mean_mm"] = float(d_comp.mean() * 1000)
        res[f"{tag}_fscore_5mm"] = float(2 * prec * rec / max(prec + rec, 1e-9))

    X_cam = s * P @ R.T + t
    metrics(X_cam, "cam")
    s2, R2, t2 = icp_sim3(P, seen_tree, seen, s, R, t)
    X = s2 * P @ R2.T + t2
    metrics(X, "icp")
    res["icp_scale_change"] = float(s2 / s)     # how much ICP had to rescale (>1: model too small)
    g = girths(remove_outliers(X), gt.c, gt.axis, gt.girth_pos)
    err = (g - gt.girth_gt) * 1000
    res["girth_abs_err_mm"] = float(np.nanmean(np.abs(err))) if np.isfinite(err).any() else float("nan")
    res["girth_signed_err_mm"] = float(np.nanmean(err)) if np.isfinite(err).any() else float("nan")
    res["girth_n"] = int(np.isfinite(err).sum())
    return res, X
