"""Download selected PALM scans (Voxel51/PALM mirror on Hugging Face).

Each scan ("group") = 7 calibrated RGB views + 7 hand masks + 1 scanned mesh.
Output layout:  <out>/<subject>_<frame>/
    images/MCU_01.jpg ... MCU_07.jpg
    masks/MCU_01.png  ... MCU_07.png
    cameras.npz   (K[7,3,3], dist[7,10], Rt[7,4,4] world->cam, metres)
    scan.ply      (ground-truth 3dMD scan, metres)

Usage:
    python palm_fetch.py --root ~/task3_data/palm --n 20          # 20 scans, 1 per subject
    python palm_fetch.py --root ~/task3_data/palm --groups 0041_38
"""
import argparse, base64, collections, io, json, os, re, urllib.request, zlib
import numpy as np

BASE = "https://huggingface.co/datasets/Voxel51/PALM/resolve/main/"
CAMS = [f"MCU_0{i}" for i in range(1, 8)]


def dec(b):
    return np.load(io.BytesIO(zlib.decompress(base64.b64decode(b["$binary"]["base64"]))))


def get(rel, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    urllib.request.urlretrieve(BASE + rel, dst + ".part")
    os.replace(dst + ".part", dst)


def load_groups(root):
    s = json.load(open(os.path.join(root, "samples.json")))["samples"]
    g = collections.defaultdict(dict)
    for x in s:
        g[x["group"]["_id"]["$oid"]][x["group"]["name"]] = x
    return [v for v in g.values() if all(c in v for c in CAMS) and "mesh" in v]


def fetch_group(root, out, grp):
    m = grp["mesh"]
    name = f"{m['subject_id']}_{m['frame_id']}"
    d = os.path.join(out, name)
    K, dist, Rt = [], [], []
    for c in CAMS:
        x = grp[c]
        get(x["filepath"], os.path.join(d, "images", c + ".jpg"))
        get(x["mask"]["mask_path"], os.path.join(d, "masks", c + ".png"))
        K.append(dec(x["camera_K"])); dist.append(dec(x["camera_dist"])); Rt.append(dec(x["camera_Rt"]))
    np.savez(os.path.join(d, "cameras.npz"), K=np.stack(K), dist=np.stack(dist), Rt=np.stack(Rt))
    # .fo3d is a small JSON scene that points at the real .ply
    fo3d = os.path.join(d, "scene.fo3d")
    get(m["filepath"], fo3d)
    ply_rel = re.search(r'"[^"]*?([^"/]+\.ply)"', open(fo3d).read()).group(1)
    get(os.path.join(os.path.dirname(m["filepath"]), ply_rel), os.path.join(d, "scan.ply"))
    json.dump({"subject": m["subject_id"], "frame": m["frame_id"],
               "quality_score": m.get("quality_score")}, open(os.path.join(d, "info.json"), "w"))
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/task3_data/palm"))
    ap.add_argument("--n", type=int, default=1, help="number of scans, one per subject")
    ap.add_argument("--groups", nargs="*", help="explicit subject_frame names, e.g. 0041_38")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(a.root, "scans")
    groups = load_groups(a.root)
    if a.groups:
        pick = [g for g in groups if f"{g['mesh']['subject_id']}_{g['mesh']['frame_id']}" in a.groups]
    else:
        rng = np.random.default_rng(a.seed)
        by_subj = collections.defaultdict(list)
        for g in groups:
            by_subj[g["mesh"]["subject_id"]].append(g)
        subj = sorted(by_subj)
        rng.shuffle(subj)
        pick = [by_subj[s][rng.integers(len(by_subj[s]))] for s in subj[: a.n]]
    for g in pick:
        print("fetched", fetch_group(a.root, out, g), flush=True)
