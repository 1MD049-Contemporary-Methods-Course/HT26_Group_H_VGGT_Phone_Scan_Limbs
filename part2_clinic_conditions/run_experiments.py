"""Run models x conditions x levels on PALM scans and append one JSON line per run.

    python run_experiments.py --models vggt da3ray omega --scans 0041_38 --conditions views dark
    python run_experiments.py                              # all downloaded scans, all conditions

Results: ~/task3_data/results_p2/results.jsonl   (re-running skips finished runs)
Aligned point clouds for figures: results/clouds/<scan>/<model>_<cond>_<level>.ply
"""
import argparse, glob, json, os, sys, traceback, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "stubs"))      # pycolmap stand-in for DA3 on macOS
sys.path.insert(0, HERE)
from degrade import CONDITIONS, load_views, apply_condition  # noqa: E402
import models, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/task3_data/palm/scans"))
    ap.add_argument("--scans", nargs="*")
    ap.add_argument("--models", nargs="+", default=["vggt", "da3ray", "omega"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--out", default=os.path.expanduser("~/task3_data/results_p2"),
                    help="keep OUTSIDE OneDrive: OneDrive locks files that are being appended to")
    ap.add_argument("--save_clouds", action="store_true", help="save aligned clouds (for figures)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line); done.add((r["scan"], r["model"], r["condition"], r["level"]))
    scans = a.scans or sorted(os.path.basename(d) for d in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(d))

    for scan in scans:
        sd = os.path.join(a.root, scan)
        ims, mks, _ = load_views(sd)
        Rt = np.load(os.path.join(sd, "cameras.npz"))["Rt"]
        gt = score.GroundTruth(sd)
        for model in a.models:
            baseline = None
            for cond in a.conditions:
                for lv, val in enumerate(CONDITIONS[cond]):
                    key = (scan, model, cond, lv)
                    if key in done:
                        continue
                    rec = dict(scan=scan, model=model, condition=cond, level=lv, value=val)
                    # level 0 of every condition is the same clean input
                    # (7 views, full light, no blur, full res, original background): run it once
                    if lv == 0 and baseline is not None:
                        rec.update({k: v for k, v in baseline.items() if k not in rec}, shared_baseline=True)
                        with open(log, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        continue
                    imgs, idx = apply_condition(ims, mks, cond, lv, seed=zlib.crc32(scan.encode()))
                    try:
                        pred = models.run(model, imgs)
                        res, X = score.evaluate(pred, mks[idx], Rt[idx], gt, idx)
                        rec.update(res, time_s=pred["time_s"], mem_gb=pred["mem_gb"], device=pred["device"])
                        if a.save_clouds:
                            import trimesh
                            cd = os.path.join(a.out, "clouds", scan); os.makedirs(cd, exist_ok=True)
                            trimesh.PointCloud(X[::3]).export(os.path.join(cd, f"{model}_{cond}_{lv}.ply"))
                    except Exception as e:
                        rec["error"] = f"{type(e).__name__}: {e}"
                        traceback.print_exc()
                    if lv == 0 and "error" not in rec:
                        baseline = {k: v for k, v in rec.items() if k not in ("condition", "level", "value")}
                    with open(log, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)


if __name__ == "__main__":
    main()
