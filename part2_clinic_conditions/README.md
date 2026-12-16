# Part 2 – Real clinic conditions (Jianwei (Alaric) Yang)

Does phone-based limb measurement still work under poor capture conditions?
We compare **VGGT-Omega**, **Depth Anything 3** (DA3-GIANT-1.1 with ray pose, as in Part 1) and
**VGGT** (extra baseline) in two experiments:

1. **PALM** (controlled): 10 hands, 7 calibrated studio photos each, 3D scan as ground truth.
   We degrade the photos one factor at a time and measure girth error and whether the cameras are placed correctly.
2. **Own phone videos** (real): a 15 s video circling the forearm, filmed normal, in dim light and with a shaky hand.
   A bank card gives the scale; tape girth at 5 pen rings, 5 cm apart, is the ground truth.

## Results

**PALM** – median girth error over 10 hands (cm), cameras placed correctly in brackets (out of 10):

| | Clean | 3 photos | Low light 10% | Blur 5 px | Low res 160 px + JPEG | White bg | Clutter bg |
|---|---|---|---|---|---|---|---|
| VGGT | 3.8 (6) | 4.4 (5) | 10.7 (1) | 13.2 (0) | 7.2 (1) | 3.4 (10) | 7.8 (3) |
| DA3 (ray pose) | 13.5 (8) | 6.4 (2) | 13.3 (8) | 11.7 (9) | 16.4 (8) | 15.3 (7) | 14.0 (0) |
| VGGT-Omega | 8.5 (0) | 8.8 (0) | 11.4 (0) | 10.8 (0) | 16.6 (0) | 7.3 (9) | 11.3 (0) |

All levels are in `results/palm_results.jsonl` and `figures/degradation_curves.png`.

**Phone video** – mean girth error against the tape (cm), all 5 rings (middle 3 rings in brackets):

| | Normal | Dim light | Shaky |
|---|---|---|---|
| VGGT | 10.1 (9.2) | 7.2 (5.5) | 7.5 (6.0) |
| DA3 (ray pose) | 6.4 (4.9) | 4.9 (2.7) | 3.1 (1.5) |
| VGGT-Omega | 4.0 (3.6) | 4.1 (3.8) | 4.8 (4.6) |

**Take-home:** no model reached clinical accuracy (about 1 cm). On PALM most failures came from wrongly placed
cameras; on video the cameras were fine, but the 20 views do not line up exactly, so the fused surface forms
shifted copies and every model overestimates girth (`figures/video_sections.png`). The error comes from
lining up the views, not from light or shake.

## How it is measured

- **Cameras placed correctly (PALM):** for every pair of cameras, the angle between the predicted and the true
  relative rotation, averaged over all pairs (as in the VGGT paper); under 20° counts as correct.
- **Girth (PALM):** the prediction is aligned to the scan (similarity transform from the cameras, then scaled
  ICP); both are cut every 2 cm across palm, wrist and lower forearm and the convex-hull perimeters are compared.
- **Girth (video):** the bank card (85.60 × 53.98 mm) is found automatically in several frames and sets the scale.
  The forearm is separated from the bed by a RANSAC plane. The 5 pen rings were traced in one frame per video
  (`ring_marks.py`) and placed in 3D with each model's own depth and camera, so ring positions never use the tape.
  The arm is cut at each ring (5 mm slab) and the convex-hull perimeter is compared with the tape.

## Files

| File | What it does |
|---|---|
| `palm_fetch.py` | Download PALM scans from Hugging Face (Voxel51/PALM) |
| `degrade.py` | Hand-centred 518×518 crops and the simulated conditions (fewer photos, low light + noise, motion blur, low res + JPEG, white / cluttered background) |
| `models.py` | One interface for VGGT-1B, DA3-GIANT-1.1 (`da3ray` = ray pose) and VGGT-Omega-1B-512 |
| `score.py` | Align a prediction to the PALM scan and score it (cameras, surface, girth); shared with Part 1 |
| `run_experiments.py` | PALM: scans × models × conditions → one JSON line per run |
| `video_run.py` | Video: 20 evenly spaced frames → depth + cameras per model |
| `ring_marks.py` | Pen-ring traces (pixel coordinates) and tape readings for our 3 videos |
| `video_score.py` | Video: card scale, forearm segmentation, girth at the pen rings |
| `plot_*.py`, `render_clouds.py`, `make_gifs.py` | Figures in `figures/` |
| `stubs/pycolmap.py` | Empty stand-in so DA3 imports on macOS |

`results/`: `palm_results.jsonl` (all PALM runs), `summary_medians.csv`, `video_girth_results.jsonl`,
`tape_measurements.txt`.

## Reproduce

```
conda create -n task3 python=3.11 && conda activate task3
pip install -r requirements.txt
git clone https://github.com/facebookresearch/vggt && pip install --no-deps -e vggt
git clone https://github.com/facebookresearch/vggt-omega && pip install --no-deps -e vggt-omega
git clone https://github.com/ByteDance-Seed/Depth-Anything-3 && pip install --no-deps -e Depth-Anything-3

# the 10 hands used (one per subject)
S="0000_21 0006_30 0036_3 0041_38 0055_29 0066_45 0069_10 0075_44 0084_44 0094_39"
python palm_fetch.py --groups $S                # -> ~/task3_data/palm/scans
python run_experiments.py --scans $S            # -> ~/task3_data/results_p2/results.jsonl
python plot_results.py ~/task3_data/results_p2/results.jsonl

python video_run.py ~/task3_data/video_p2 IMG_2226.MOV IMG_2227.MOV IMG_2229.MOV
python video_score.py ~/task3_data/video_p2 IMG_2226:vggt IMG_2226:da3ray IMG_2226:omega ...
python plot_video.py && python render_clouds.py && python make_gifs.py
```

VGGT-Omega weights are gated on Hugging Face (`facebook/VGGT-Omega`); log in with `huggingface-cli login`.
Runtime on an Apple M4 (16 GB): PALM ~30 s per run; video (20 frames) VGGT ~4 min, DA3 ~3 min, Omega ~40 s.
The raw videos are not in the repository (they show a person); ask the group for access.

## Limitations

- One video per condition, one arm: the video results show trends, not statistics.
- PALM degradations are simulated; the PALM scans cover the hand, wrist and lower forearm only.
- The 20° camera threshold is our choice; most runs were clearly below 15° or above 60°.

## Data and models

PALM: Fan et al., *PALM: A Dataset and Baseline for Learning Multi-Subject Hand Prior*, arXiv:2511.05403
(CC BY-NC 4.0). VGGT (CVPR 2025), VGGT-Ω (arXiv:2605.15195), Depth Anything 3 (arXiv:2511.10647).
