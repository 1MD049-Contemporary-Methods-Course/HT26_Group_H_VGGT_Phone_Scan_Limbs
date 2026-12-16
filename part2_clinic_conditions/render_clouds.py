"""Point-cloud pictures for the phone videos.

  figures/video_clouds.png       rows = videos, cols = input frame + 3 models (photo colours,
                                 forearm in full colour, the rest faded)
  figures/video_sections.png     cross-section at ring 2 (the widest, 26 cm): points coloured by
                                 which frame they came from + a 26 cm tape circle
  figures/video_rotate_<video>.gif   the three models side by side, turning around the forearm
  ~/task3_data/video_p2/ply/<video>_<model>.ply   cropped coloured clouds (open in MeshLab etc.)
"""
import os, sys
import numpy as np
import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import video_score as vs  # noqa: E402

VDIR = os.path.expanduser("~/task3_data/video_p2")
VIDEOS = [("IMG_2226", "Normal"), ("IMG_2227", "Dim light"), ("IMG_2229", "Shaky camera")]
DA3_KEY = os.environ.get("DA3_KEY", "da3ray")          # group setting: DA3 with ray pose; "da3" = default head
MODELS = [("vggt", "VGGT"), (DA3_KEY, "DA3 (ray pose)" if DA3_KEY == "da3ray" else "DA3"), ("omega", "VGGT-Omega")]
FIG = os.path.join(HERE, "figures")
RESULTS = f"{VDIR}/girth_results_marked.jsonl"          # written by video_score.py (rings from the pen marks)


def write_ply(path, X, C):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(X)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(X), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = X, C
        f.write(rec.tobytes())


def local_frame(c, a, cam_c):
    """e2 = horizontal direction towards the mean camera, e1 = sideways, a = up the forearm."""
    v = cam_c.mean(0) - c
    e2 = v - (v @ a) * a; e2 /= np.linalg.norm(e2)
    return np.cross(a, e2), e2


def prepare(video, model):
    d = vs.fused_cloud(VDIR, video, model)
    P, cols, cam_c, vid = d["P"], d["cols"], d["cam_c"], d["vid"]
    F, c, a, idx = vs.forearm(P, cols, cam_c, min_v={**vs.DEFAULT_CFG, **vs.VIDEO_CFG.get(video, {})}["min_v"])
    e1, e2 = local_frame(c, a, cam_c)
    rel = P - c
    L = np.stack([rel @ e1, rel @ e2, rel @ a], 1)          # local coords (mm): side, toward camera, up
    is_arm = np.zeros(len(P), bool); is_arm[idx] = True
    crop = (L[:, 2] > -40) & (L[:, 2] < 380) & (np.hypot(L[:, 0], L[:, 1]) < 170)
    rings = np.load(f"{VDIR}/{video}_{model}_profile_marked.npz")["ring_t"]   # elbow (20 cm) -> wrist (0 cm)
    os.makedirs(f"{VDIR}/ply", exist_ok=True)
    write_ply(f"{VDIR}/ply/{video}_{model}.ply", L[crop].astype(np.float32), cols[crop])
    return dict(L=L[crop], cols=cols[crop], arm=is_arm[crop], vid=vid[crop], rings=np.asarray(rings))


def draw_cloud(ax, r, yaw_deg=0.0, n=70000, size=1.2):
    L, C, arm = r["L"], r["cols"].astype(float) / 255, r["arm"]
    sel = np.random.default_rng(0).choice(len(L), min(n, len(L)), replace=False)
    L, C, arm = L[sel], C[sel], arm[sel]
    C = np.where(arm[:, None], C, 0.35 * C + 0.65)          # fade everything that is not forearm
    th = np.deg2rad(yaw_deg)
    x = L[:, 0] * np.cos(th) - L[:, 1] * np.sin(th)
    z = L[:, 0] * np.sin(th) + L[:, 1] * np.cos(th)          # towards the viewer
    o = np.argsort(z)                                       # far first, near drawn on top
    ax.scatter(x[o], L[o, 2], c=C[o], s=size, lw=0)
    ax.set_xlim(-170, 170); ax.set_ylim(-40, 380); ax.set_aspect("equal"); ax.axis("off")


def main():
    data = {(v, m): prepare(v, m) for v, _ in VIDEOS for m, _ in MODELS}
    import json
    res = {(r["video"], r["model"]): r for r in map(json.loads, open(RESULTS))}

    # ---- 1. clouds grid
    fig, axes = plt.subplots(3, 4, figsize=(13, 13.5), gridspec_kw=dict(width_ratios=[0.62, 1, 1, 1]))
    for i, (v, vt) in enumerate(VIDEOS):
        fr = np.load(f"{VDIR}/{v}_frames.npz")
        x0, _, mm = fr["pad"]; ow = fr["orig_hw"][1]; s = 518 / mm
        axes[i, 0].imshow(fr["images"][0][:, int(x0 * s):int((x0 + ow) * s)]); axes[i, 0].axis("off")
        axes[i, 0].set_title(f"{vt}\n(1 of 20 input frames)", fontsize=11)
        for j, (m, mt) in enumerate(MODELS):
            ax = axes[i, j + 1]
            draw_cloud(ax, data[(v, m)])
            r = res[(v, m)]
            ax.set_title(f"{mt}\ngirth error {r['mae_cm']:.1f} cm", fontsize=11)
    fig.suptitle("Reconstructed point clouds from phone video (photo colours; forearm highlighted)", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(f"{FIG}/video_clouds.png", dpi=130, facecolor="white"); plt.close(fig)

    # ---- 2. cross-sections at ring 2 (26 cm on the tape)
    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    R = 260 / (2 * np.pi)
    for i, (v, vt) in enumerate(VIDEOS):
        for j, (m, mt) in enumerate(MODELS):
            ax = axes[i, j]; r = data[(v, m)]
            T = r["rings"][1]                                   # ring 15 cm from the wrist (tape 26 cm)
            sl = (np.abs(r["L"][:, 2] - T) < 4) & r["arm"]
            q, vid = r["L"][sl][:, :2], r["vid"][sl]
            cen = (q.min(0) + q.max(0)) / 2 if len(q) else np.zeros(2)   # bbox centre: partial arcs bias the median
            ax.scatter(q[:, 0] - cen[0], q[:, 1] - cen[1], c=vid, cmap="tab20", vmin=0, vmax=19, s=2, lw=0)
            tt = np.linspace(0, 2 * np.pi, 200)
            ax.plot(R * np.cos(tt), R * np.sin(tt), color="#222", lw=2, label="tape: 26.0 cm")
            if len(q) > 10:
                h = ConvexHull(q - cen); hv = np.r_[h.vertices, h.vertices[0]]
                ax.plot((q - cen)[hv, 0], (q - cen)[hv, 1], "--", color="#d62728", lw=1.5,
                        label=f"model: {h.area / 10:.1f} cm")
            ax.set_xlim(-75, 75); ax.set_ylim(-75, 75); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.legend(loc="lower right", fontsize=8, frameon=False)
            if i == 0: ax.set_title(mt, fontsize=12)
            if j == 0: ax.set_ylabel(vt, fontsize=12)
    fig.suptitle("Cross-section at ring 2 (colour = which of the 20 frames the point came from)\n"
                 "Black circle = tape girth; dashed red = what the model gives", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{FIG}/video_sections.png", dpi=130, facecolor="white"); plt.close(fig)

    # ---- 3. turning GIFs, one per video, three models side by side
    for v, vt in VIDEOS:
        frames = []
        for yaw in range(0, 360, 12):
            fig, axes = plt.subplots(1, 3, figsize=(9, 4.4))
            for ax, (m, mt) in zip(axes, MODELS):
                draw_cloud(ax, data[(v, m)], yaw_deg=yaw, n=35000, size=1.6)
                ax.set_title(mt, fontsize=12)
            fig.suptitle(f"{vt} video", fontsize=12)
            fig.tight_layout(); fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
            plt.close(fig)
        # write locally first: saving straight into the OneDrive folder times out on big files
        local = f"{VDIR}/video_rotate_{v}.gif"
        frames[0].save(local, save_all=True, append_images=frames[1:], duration=120, loop=0)
        import shutil, time
        for _ in range(5):
            try:
                shutil.copyfile(local, f"{FIG}/video_rotate_{v}.gif"); break
            except OSError:
                time.sleep(5)
        print("gif", v, flush=True)


if __name__ == "__main__":
    main()
