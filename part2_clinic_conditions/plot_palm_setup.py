"""Slide figure: what the models get on PALM. Top: the 7 studio photos of one hand.
Bottom: one of those photos under each simulated condition."""
import os, sys, zlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from degrade import load_views, apply_condition  # noqa: E402

scan = sys.argv[1] if len(sys.argv) > 1 else "0000_21"
view = int(sys.argv[2]) if len(sys.argv) > 2 else 5
sd = os.path.expanduser(f"~/task3_data/palm/scans/{scan}")
ims, mks, _ = load_views(sd)
seed = zlib.crc32(scan.encode())
EXAMPLES = [(None, 0, "Original"), ("dark", 2, "Low light (10%)"), ("blur", 1, "Blur (5 px)"),
            ("cheap", 2, "Low res 160 px + JPEG\n(cheap camera)"), ("bg", 1, "White background"), ("bg", 2, "Clutter background")]

fig = plt.figure(figsize=(14, 5.6))
gs = fig.add_gridspec(2, 7, height_ratios=[1, 1.35], hspace=0.85, wspace=0.05)
for i in range(7):
    ax = fig.add_subplot(gs[0, i]); ax.imshow(ims[i]); ax.axis("off")
    ax.set_title(f"camera {i + 1}", fontsize=11, color="#374151")
sub = gs[1, :].subgridspec(1, 6, wspace=0.05)
for j, (cond, lv, title) in enumerate(EXAMPLES):
    im = ims[view] if cond is None else apply_condition(ims, mks, cond, lv, seed=seed)[0][view]
    ax = fig.add_subplot(sub[0, j]); ax.imshow(im); ax.axis("off")
    ax.set_title(title, fontsize=12, color="#1F2937", fontweight="bold" if cond is None else "normal")
fig.canvas.draw()
top = fig.axes[0].get_position(); bot = fig.axes[7].get_position()
fig.text(top.x0, top.y1 + 0.075, "Input: 7 studio photos of one hand (3D scanner mesh = ground truth)", fontsize=13,
         fontweight="bold", color="#1F2937")
fig.text(bot.x0, bot.y1 + 0.13, f"One degradation at a time, applied to all photos (shown: camera {view + 1})", fontsize=13,
         fontweight="bold", color="#1F2937")
out = os.path.join(HERE, "figures", "palm_setup.png")
fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
print(out)
