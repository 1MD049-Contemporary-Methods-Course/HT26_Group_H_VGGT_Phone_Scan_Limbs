"""Slide GIFs: input video playing next to the three models' clouds turning.

  figures/gif_conditions.gif   rows = normal / dim / shaky, cols = video + 3 models
  figures/gif_normal_row.gif   only the normal row (for the shared slide with teammates)
"""
import json, os, shutil, sys, time
import cv2
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_clouds as rc  # noqa: E402

VIDEO_FILES = {"IMG_2226": "~/Downloads/IMG_2226.MOV", "IMG_2227": "~/Downloads/IMG_2227.MOV",
               "IMG_2229": "~/Downloads/IMG_2229.MOV"}
NF = 30                      # GIF frames: video subsampled to 30, clouds turn 12 deg per frame


def video_frames(path, n=NF, h=480):
    cap = cv2.VideoCapture(os.path.expanduser(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(np.linspace(0, total - 1, n).round().astype(int).tolist())
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            f = cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h), interpolation=cv2.INTER_AREA)
            out.append(f[..., ::-1])
        i += 1
    return out


def render(rows, data, res, vids, path, cell_h=2.3):
    ncol = 4
    frames = []
    for k in range(NF):
        fig, axes = plt.subplots(len(rows), ncol, figsize=(ncol * cell_h * 0.78, len(rows) * cell_h + 0.4),
                                 gridspec_kw=dict(wspace=0.04, hspace=0.12), squeeze=False)
        for i, (v, vt) in enumerate(rows):
            ax = axes[i, 0]
            ax.imshow(vids[v][k]); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            ax.set_ylabel(vt, fontsize=13, fontweight="bold")
            if i == 0: ax.set_title("Input video", fontsize=13)
            for j, (m, mt) in enumerate(rc.MODELS):
                ax = axes[i, j + 1]
                rc.draw_cloud(ax, data[(v, m)], yaw_deg=12 * k, n=25000, size=1.4)
                ax.set_xlim(-130, 130); ax.set_ylim(-30, 370)
                ax.text(0.5, 0.01, f"error {res[(v, m)]['mae_cm']:.1f} cm", transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=11,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
                if i == 0: ax.set_title(mt, fontsize=13)
        fig.subplots_adjust(left=0.06, right=0.995, top=0.94 if len(rows) > 1 else 0.88, bottom=0.01)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    local = os.path.join(rc.VDIR, os.path.basename(path))
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(local, save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=True)
    for _ in range(5):                          # OneDrive folder times out on direct big writes
        try:
            shutil.copyfile(local, path); break
        except OSError:
            time.sleep(5)
    print(path, frames[0].size, os.path.getsize(local) // 1024, "KB", flush=True)


def main():
    data = {(v, m): rc.prepare(v, m) for v, _ in rc.VIDEOS for m, _ in rc.MODELS}
    res = {(r["video"], r["model"]): r for r in map(json.loads, open(rc.RESULTS))}
    vids = {v: video_frames(p) for v, p in VIDEO_FILES.items()}
    render(rc.VIDEOS, data, res, vids, os.path.join(rc.FIG, "gif_conditions.gif"))
    render(rc.VIDEOS[:1], data, res, vids, os.path.join(rc.FIG, "gif_normal_row.gif"))


if __name__ == "__main__":
    main()
