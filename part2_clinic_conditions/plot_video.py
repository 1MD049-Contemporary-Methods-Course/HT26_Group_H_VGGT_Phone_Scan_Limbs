"""Phone-video girth vs tape: one panel per video, girth at the 5 rings per model."""
import json, os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.expanduser("~/task3_data/video_p2/girth_results_marked.jsonl")
TAPE = [24.5, 26.0, 23.0, 18.2, 16.0]
VIDEOS = [("IMG_2226", "Normal"), ("IMG_2227", "Dim light"), ("IMG_2229", "Shaky camera")]
DA3_KEY = os.environ.get("DA3_KEY", "da3ray")          # group setting: DA3 with ray pose
STYLE = {"vggt": ("VGGT", "#257de0", "o"), DA3_KEY: ("DA3 (ray pose)" if DA3_KEY == "da3ray" else "DA3", "#f47230", "s"), "omega": ("VGGT-Omega", "#00b894", "^")}

rows = [json.loads(l) for l in open(SRC)]
df = pd.DataFrame(rows)
df[["video", "model", "mae_cm", "mean_signed_err_cm", "ring_pred_cm", "card_frames"]].to_csv(
    os.path.join(HERE, "results", "video_girth.csv"), index=False)
os.system(f"cp '{SRC}' '{os.path.join(HERE, 'results', 'video_girth_results.jsonl')}'")

x = np.arange(1, 6)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, (vid, title) in zip(axes, VIDEOS):
    ax.fill_between(x, np.array(TAPE) - 1, np.array(TAPE) + 1, color="#000", alpha=0.07, lw=0)
    ax.plot(x, TAPE, color="#222", lw=2.5, marker="o", ms=7, label="Tape measure (±1 cm band)")
    for m, (lab, col, mk) in STYLE.items():
        r = df[(df.video == vid) & (df.model == m)].iloc[0]
        ax.plot(x, r.ring_pred_cm, color=col, lw=2, marker=mk, ms=8,
                label=lab, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{r.mae_cm:.1f}", (5.12, r.ring_pred_cm[-1]), color="#333", fontsize=9, va="center")
    ax.set_title(title, fontsize=12)
    ax.set_xticks(x, ["1\nelbow", "2", "3", "4", "5\nwrist"])
    ax.set_xlim(0.7, 5.6)
    ax.grid(axis="y", color="#e5e5e5"); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Forearm girth (cm)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.text(0.5, -0.04, "Rings 5 cm apart. Number at line end = mean absolute error (cm). Scale from the card; ring positions from the pen marks; one video per condition.",
         ha="center", fontsize=9, color="#555")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "video_girth.png"), dpi=160, bbox_inches="tight", facecolor="white")
print(df.pivot(index="model", columns="video", values="mae_cm").round(1))
