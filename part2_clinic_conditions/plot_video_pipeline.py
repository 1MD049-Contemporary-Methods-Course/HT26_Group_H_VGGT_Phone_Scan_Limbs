"""Slide figure: how a phone video becomes a girth number (normal video, VGGT-Omega as the example)."""
import json, os, sys
import cv2
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_clouds as rc  # noqa: E402
import video_score as vs  # noqa: E402

V, M = "IMG_2226", "omega"
fr = np.load(f"{rc.VDIR}/{V}_frames.npz")
ims = fr["images"]; x0, _, mm = fr["pad"]; ow = fr["orig_hw"][1]; s = 518 / mm
lo, hi = x0 * s, (x0 + ow) * s
res = {(r["video"], r["model"]): r for r in map(json.loads, open(rc.RESULTS))}[(V, M)]
r = rc.prepare(V, M)
rings = r["rings"]                                  # from the pen marks in the video

fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[0.75, 1, 1, 1.15], wspace=0.35))
# 1. input frame with the card found
fi = next(i for i in range(9, len(ims)) if vs.find_card_quads(ims[i], lo, hi))   # a frame with arm + card
im = ims[fi].copy()
q = vs.find_card_quads(im, lo, hi)[0].astype(np.int32)
cv2.polylines(im, [q], True, (230, 30, 30), 3)
axes[0].imshow(im[:, int(lo):int(hi)]); axes[0].axis("off")
axes[0].set_title("1. 20 frames from the video\n(card found: 8.56 cm wide)", fontsize=12, color="#1F2937")
# 2. fused cloud with ring heights
ax = axes[1]
rc.draw_cloud(ax, r, n=40000, size=1.2)
for k, T in enumerate(rings):
    ax.plot([-150, 170], [T, T], color="#2563EB", lw=1.2, ls="--")
    ax.text(178, T, f"ring {k + 1}", color="#2563EB", fontsize=10, va="center", ha="left")
ax.set_xlim(-170, 240); ax.set_ylim(-30, 370)
ax.set_title("2. Model turns frames into 3D points\n(card sets real size; rings from pen marks)", fontsize=12, color="#1F2937")
# 3. cross-section at ring 2
ax = axes[2]
sl = (np.abs(r["L"][:, 2] - rings[1]) < 4) & r["arm"]
p = r["L"][sl][:, :2]; cen = (p.min(0) + p.max(0)) / 2; p = p - cen
h = ConvexHull(p); hv = np.r_[h.vertices, h.vertices[0]]
tt = np.linspace(0, 2 * np.pi, 200); R = 260 / (2 * np.pi)
ax.scatter(p[:, 0], p[:, 1], s=2, c="#9A6B4F", lw=0)
ax.plot(R * np.cos(tt), R * np.sin(tt), color="#111827", lw=2, label="real tape: 26.0 cm")
ax.plot(p[hv, 0], p[hv, 1], "--", color="#DC2626", lw=1.8, label=f"wrapped around points: {h.area / 10:.1f} cm")
ax.set_xlim(-70, 70); ax.set_ylim(-70, 80); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
for s_ in ax.spines.values(): s_.set_color("#D1D5DB")
ax.legend(loc="upper center", fontsize=9.5, frameon=False, ncol=1)
ax.set_title("3. Cut the arm at a ring and\nwrap a virtual tape around it", fontsize=12, color="#1F2937")
# 4. compare at all rings
ax = axes[3]
x = np.arange(1, 6)
ax.plot(x, vs.TAPE_CM, "o-", color="#111827", lw=2.2, ms=7, label="tape measure")
ax.plot(x, res["ring_pred_cm"], "^-", color="#00b894", lw=2.2, ms=8, label="from the video")
ax.set_xticks(x, ["1\nelbow", "2", "3", "4", "5\nwrist"]); ax.set_ylabel("girth (cm)")
ax.grid(axis="y", color="#E5E7EB"); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=10)
ax.set_title(f"4. Compare with the tape at all 5 rings\n(mean error {res['mae_cm']:.1f} cm)", fontsize=12, color="#1F2937")
fig.canvas.draw()
for a, b in zip(axes[:-1], axes[1:]):
    pa, pb = a.get_position(), b.get_position()
    xa = (pa.x1 + pb.x0) / 2 - (0.02 if b is axes[3] else 0)
    fig.text(xa, 0.5, "→", fontsize=26, color="#6B7280", ha="center", va="center")
out = os.path.join(HERE, "figures", "video_pipeline.png")
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print(out, "frame", fi)
