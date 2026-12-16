"""Uniform wrappers: images [N,S,S,3] uint8 -> dict(depth[N,h,w], conf[N,h,w], w2c[N,3,4], K[N,3,3]).

All three models are fed the same 518x518 square crops. Output cameras are in each
model's own (arbitrary-scale) world frame; score.py aligns them to the ground truth.

Device: CUDA if present (Kaggle/Pelle T4), else Apple MPS, else CPU.
"""
import time
import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
_CACHE = {}


def _sync():
    if DEV == "cuda":
        torch.cuda.synchronize()
    elif DEV == "mps":
        torch.mps.synchronize()


def _peak_mem_gb():
    if DEV == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if DEV == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return float("nan")


def _reset_mem():
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif DEV == "mps":
        torch.mps.empty_cache()


# ------------------------------------------------------------------ VGGT (1B)
def _vggt():
    if "vggt" not in _CACHE:
        from vggt.models.vggt import VGGT
        _CACHE["vggt"] = VGGT.from_pretrained("facebook/VGGT-1B").to(DEV).eval()
    return _CACHE["vggt"]


def run_vggt(images):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    model = _vggt()
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255).to(DEV)  # [N,3,518,518]
    dtype = torch.float16 if DEV == "cuda" else torch.float32   # T4 has no bf16
    with torch.inference_mode(), torch.autocast(DEV, dtype=dtype, enabled=DEV == "cuda"):
        p = model(x[None])
    w2c, K = pose_encoding_to_extri_intri(p["pose_enc"], x.shape[-2:])
    return dict(depth=p["depth"][0, ..., 0].float().cpu().numpy(),
                conf=p["depth_conf"][0].float().cpu().numpy(),
                w2c=w2c[0].float().cpu().numpy(), K=K[0].float().cpu().numpy())


# ------------------------------------------------------------- VGGT-Omega (1B)
OMEGA_CKPT = None  # path to vggt_omega_1b_512.pt; None = fetch from HF (gated: needs `hf auth login`)


def _omega():
    if "omega" not in _CACHE:
        from vggt_omega.models import VGGTOmega
        ckpt = OMEGA_CKPT
        if ckpt is None:
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download("facebook/VGGT-Omega", "vggt_omega_1b_512.pt")
        m = VGGTOmega()
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        _CACHE["omega"] = m.to(DEV).eval()
    return _CACHE["omega"]


def run_omega(images):
    import cv2
    from vggt_omega.utils.pose_enc import encoding_to_camera
    model = _omega()
    ims = np.stack([cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA) for im in images])
    x = torch.from_numpy(ims).permute(0, 3, 1, 2).float().div(255).to(DEV)
    with torch.inference_mode():
        p = model(x)
    w2c, K = encoding_to_camera(p["pose_enc"], p["images"].shape[-2:])
    return dict(depth=p["depth"][0, ..., 0].float().cpu().numpy() if p["depth"].dim() == 5 else p["depth"][0].float().cpu().numpy(),
                conf=p["depth_conf"][0].float().cpu().numpy(),
                w2c=w2c[0].float().cpu().numpy(), K=K[0].float().cpu().numpy())


# ---------------------------------------------------------- Depth Anything 3
DA3_NAME = "depth-anything/DA3-GIANT-1.1"


def _da3():
    if "da3" not in _CACHE:
        from depth_anything_3.api import DepthAnything3
        _CACHE["da3"] = DepthAnything3.from_pretrained(DA3_NAME).to(DEV).eval()
    return _CACHE["da3"]


def run_da3(images, use_ray_pose=False):
    model = _da3()
    # ref_view_strategy="first": keep the input order (camera i out = image i in)
    pr = model.inference(list(images), ref_view_strategy="first", process_res=504, use_ray_pose=use_ray_pose)
    w2c = pr.extrinsics[:, :3, :4] if pr.extrinsics.shape[-2] == 4 else pr.extrinsics
    return dict(depth=pr.depth.astype(np.float32), conf=pr.conf.astype(np.float32),
                w2c=w2c.astype(np.float32), K=pr.intrinsics.astype(np.float32))


def run_da3ray(images):
    """DA3 with cameras from its ray head instead of the camera decoder (the group's setting,
    found by Person 1: the default camera decoder put the frames of an arm video out of line)."""
    return run_da3(images, use_ray_pose=True)


RUNNERS = {"vggt": run_vggt, "da3": run_da3, "da3ray": run_da3ray, "omega": run_omega}


def run(model_name, images):
    """Run a model and also return wall time (s) and peak memory (GB)."""
    # keep only one model in memory: two 1B models do not fit in 16 GB (Mac) or a T4
    key = {"vggt": "vggt", "da3": "da3", "da3ray": "da3", "omega": "omega"}[model_name]   # da3ray = same weights
    for other in [k for k in ("vggt", "da3", "omega") if k != key and k in _CACHE]:
        del _CACHE[other]
        _CACHE.get("_warm", set()).discard(other)
        import gc; gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        elif DEV == "mps":
            torch.mps.empty_cache()
    _reset_mem()
    if model_name not in _CACHE.get("_warm", set()):
        RUNNERS[model_name](images[:2])                  # first call loads weights + warms up
        _CACHE.setdefault("_warm", set()).add(model_name)
    _sync(); t = time.perf_counter()
    out = RUNNERS[model_name](images)
    _sync()
    out["time_s"] = time.perf_counter() - t
    out["mem_gb"] = _peak_mem_gb()
    out["device"] = DEV
    # give the activation cache back before scoring: on a 16 GB Mac a held cache
    # pushes the numpy scoring into swap (130-190 s per evaluate instead of a few s)
    import gc; gc.collect()
    if DEV == "mps":
        torch.mps.empty_cache()
    elif DEV == "cuda":
        torch.cuda.empty_cache()
    return out
