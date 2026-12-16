"""Error vs severity for every condition: median over scans (line) + IQR (band).
Usage: python plot_results.py [results.jsonl] [out.png]"""
import sys, os
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "results", "palm_results.jsonl")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "figures", "degradation_curves.png")
df = pd.read_json(src, lines=True, dtype={"scan": str})

DA3_KEY = os.environ.get("DA3_KEY", "da3ray")          # group setting: DA3 with ray pose
MODELS = [("vggt", "VGGT", "#257de0", "o"), (DA3_KEY, "Depth Anything 3" + (" (ray pose)" if DA3_KEY == "da3ray" else ""), "#f47230", "s"),
          ("omega", "VGGT-Omega", "#00b894", "^")]
CONDS = [("views", "Fewer views", "number of views"), ("dark", "Low light", "light level (% of normal)"),
         ("blur", "Motion blur", "blur length (px)"), ("cheap", "Low-quality camera", "capture resolution (px)"),
         ("bg", "Background", "")]
METRICS = [("rel_rot_err_deg", "Camera rotation error (°)", None),
           ("icp_acc_mean_mm", "Surface error (mm)", None),
           ("girth_abs_err_mm", "Girth error (mm)", 10)]          # 10 mm = proposed 'good enough' line

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "font.family": "Helvetica"})
fig, axes = plt.subplots(len(METRICS), len(CONDS), figsize=(16, 9), sharey="row")
for c, (cond, title, xlab) in enumerate(CONDS):
    d = df[df.condition == cond]
    levels = d.drop_duplicates("level").sort_values("level")
    x = np.arange(len(levels))
    ticks = [f"{float(v):.0%}" if cond == "dark" else str(v) for v in levels.value]
    for r, (m, ylab, line) in enumerate(METRICS):
        ax = axes[r, c]
        for key, name, col, mk in MODELS:
            g = d[d.model == key].groupby("level")[m]
            med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
            ax.fill_between(x, q1, q3, color=col, alpha=.12, lw=0)
            ax.plot(x, med, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.5, label=name)
        if line:
            ax.axhline(line, color="#666666", lw=1, ls="--")
            if c == 0: ax.text(x[-1], line, " 10 mm target", va="bottom", ha="right", color="#666666", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=.8); ax.set_axisbelow(True)
        ax.set_xticks(x, ticks)
        if r == 0: ax.set_title(title, fontsize=12, color="#191919", loc="left")
        if r == len(METRICS) - 1: ax.set_xlabel(xlab, color="#666666")
        if c == 0: ax.set_ylabel(ylab)
        ax.set_ylim(0, {0: 130, 1: 21, 2: 200}[r])
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.005, f"PALM, {df.scan.nunique()} hands x 7 cameras. Line = median over hands, band = 25-75%. "
         "Leftmost point of each panel = clean input.", color="#666666", fontsize=9)
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200, facecolor="white")
print("saved", out)

# summary table (medians) next to the figure
tab = df.groupby(["condition", "level", "value", "model"], sort=False)[[m for m, _, _ in METRICS] + ["time_s", "mem_gb"]].median().round(1)
tab.to_csv(os.path.join(here, "results", "summary_medians.csv"))
