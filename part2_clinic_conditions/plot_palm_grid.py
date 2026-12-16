"""Slide figure: one typical PALM hand (0000_21) under 5 conditions.
Columns = conditions; rows = input photo, VGGT, DA3 (ray pose), VGGT-Omega; ground-truth scan once at the left.
Clouds from run_experiments.py --scans 0000_21 --models vggt da3ray omega --conditions dark blur bg --save_clouds
          --out ~/task3_data/results_p2_examples"""
import json, os, sys, zlib
import numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score  # noqa: E402
from degrade import load_views, apply_condition  # noqa: E402

scan, VIEW = "0000_21", 5
EX = os.path.expanduser("~/task3_data/results_p2_examples")
sd = os.path.expanduser(f"~/task3_data/palm/scans/{scan}")
gt = score.GroundTruth(sd)
ims, mks, _ = load_views(sd)
seed = zlib.crc32(scan.encode())
res = {(r["model"], r["condition"], r["level"]): r for r in map(json.loads, open(f"{EX}/results.jsonl")) if r["scan"] == scan}
CONDS = [("dark", 0, "Clean"), ("dark", 2, "Low light 10%"), ("blur", 1, "Blur 5 px"), ("bg", 1, "White bg"), ("bg", 2, "Clutter bg")]
MODELS = [("vggt", "VGGT"), ("da3ray", "DA3\n(ray pose)"), ("omega", "VGGT-\nOmega")]
CMAP = LinearSegmentedColormap.from_list("err", ["#f9c9a6", "#f47230", "#7a2600"])
u = np.cross(gt.axis, [1, 0, 0] if abs(gt.axis[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u)
rng = np.random.default_rng(0)
XL, YL = 22, 14


def side(ax, P, color=None):
    P = P[rng.choice(len(P), min(25000, len(P)), replace=False)]
    x, y = -(P - gt.c) @ gt.axis * 100, (P - gt.c) @ u * 100   # mirrored: fingers point right, as in the photo
    if color is None:
        err = np.clip(gt.tree.query(P)[0] * 1000, 0, 20)
        ax.scatter(x, y, s=0.3, c=err, cmap=CMAP, vmin=0, vmax=20, lw=0)
    else:
        ax.scatter(x, y, s=0.3, c=color, lw=0)
    ax.set_xlim(-XL, XL); ax.set_ylim(-YL, YL); ax.set_aspect("equal"); ax.axis("off")


def crop(im, aspect=XL / YL):
    h, w = im.shape[:2]
    nh = int(w / aspect)
    if nh <= h:
        y0 = int((h - nh) * 0.5); return im[y0:y0 + nh]
    nw = int(h * aspect); x0 = (w - nw) // 2; return im[:, x0:x0 + nw]


fig, axes = plt.subplots(4, 6, figsize=(15, 6.6), gridspec_kw=dict(wspace=0.03, hspace=0.12, width_ratios=[1] * 6))
for i in range(4):
    for j in range(6):
        axes[i, j].axis("off")
# ground truth, once
side(axes[0, 0], gt.pts, color="#9CA3AF")
axes[0, 0].set_title("Ground truth\n(3D scan)", fontsize=12, color="#1F2937")
for i, (m, mt) in enumerate(MODELS, start=1):
    axes[i, 0].text(0.92, 0.5, mt, transform=axes[i, 0].transAxes, ha="right", va="center",
                    fontsize=14, fontweight="bold", color="#1F2937")
for j, (cond, lv, ct) in enumerate(CONDS, start=1):
    photo = ims[VIEW] if (cond, lv) == ("dark", 0) else apply_condition(ims, mks, cond, lv, seed=seed)[0][VIEW]
    axes[0, j].imshow(crop(photo)); axes[0, j].set_title(ct, fontsize=13, fontweight="bold", color="#1F2937")
    for i, (m, _) in enumerate(MODELS, start=1):
        ax = axes[i, j]
        P = np.asarray(trimesh.load(f"{EX}/clouds/{scan}/{m}_{cond}_{lv}.ply").vertices)
        side(ax, score.remove_outliers(P))
        r = res[(m, cond, lv)]
        ok = r["rel_rot_err_deg"] < 20
        ax.text(0.02, 0.98, "✓ cameras" if ok else "✗ cameras", transform=ax.transAxes, ha="left", va="top",
                fontsize=10, fontweight="bold", color="#15803D" if ok else "#B91C1C")
        ax.text(0.98, 0.02, f"{r['girth_abs_err_mm'] / 10:.1f} cm", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, color="#374151")
sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 20))
cb = fig.colorbar(sm, ax=axes[1:, 1:], fraction=0.012, pad=0.01); cb.set_label("distance to scan (mm)", fontsize=10)
out = os.path.join(HERE, "figures", f"palm_grid_{scan}.png")
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print(out)
