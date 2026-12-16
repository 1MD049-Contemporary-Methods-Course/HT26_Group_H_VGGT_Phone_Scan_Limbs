"""Run the models on phone videos: 20 evenly spaced frames -> depth + cameras.

Portrait frames are padded (white) to a square and resized to 518, so the whole
arm, fist and card stay in view. Saves frames + raw outputs per (video, model).

usage: python video_run.py OUT_DIR video1 [video2 ...] [--models vggt,da3ray,omega] [--n 20]
"""
import argparse, json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "stubs"))      # pycolmap stand-in for DA3 on macOS
sys.path.insert(0, HERE)
import models  # noqa: E402

S = 518


def load_frames(path, n):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(np.linspace(0, total - 1, n).round().astype(int).tolist())
    out, i = [], 0
    while True:                       # sequential read: seeking in .MOV is unreliable
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out.append(f[..., ::-1])  # BGR -> RGB
        i += 1
    return np.stack(out), sorted(want)


def pad_square(im, size=S):
    h, w = im.shape[:2]
    m = max(h, w)
    canvas = np.full((m, m, 3), 255, np.uint8)
    y0, x0 = (m - h) // 2, (m - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = im
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA), (x0, y0, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--models", default="vggt,da3ray,omega")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = {}
    for v in a.videos:
        name = os.path.splitext(os.path.basename(v))[0]
        raw, idx = load_frames(v, a.n)
        sq = np.stack([pad_square(f)[0] for f in raw])
        x0, y0, m = pad_square(raw[0])[1]
        np.savez_compressed(f"{a.out}/{name}_frames.npz", images=sq, idx=np.array(idx),
                            pad=np.array([x0, y0, m]), orig_hw=np.array(raw.shape[1:3]))
        data[name] = sq
        print(name, "frames", sq.shape, flush=True)

    for mname in a.models.split(","):           # model outer loop: load each model once
        for name, sq in data.items():
            p = models.run(mname, sq)
            np.savez_compressed(f"{a.out}/{name}_{mname}.npz",
                                **{k: p[k] for k in ("depth", "conf", "w2c", "K")})
            info = dict(video=name, model=mname, n=len(sq), time_s=p["time_s"],
                        mem_gb=p["mem_gb"], device=p["device"])
            with open(f"{a.out}/runs.jsonl", "a") as fh:
                fh.write(json.dumps(info) + "\n")
            print(info, flush=True)


if __name__ == "__main__":
    main()
