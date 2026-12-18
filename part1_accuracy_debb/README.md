# Part 1: How accurate is it?

Chidinma Deborah Ezeoke · Group H · 1MD049 Task 3

**My question:** if I film a forearm with a phone, how close is the 3D girth to a tape measure?

**Short answer:** on my video, DA3 (ray pose, with the 5 close-up frames removed) got within 4% of the tape at all three rings. VGGT-Omega was 3 to 16% too big. But the answer changed a lot with the number of frames, and I only have one arm and one video. So it looks promising, but it is not proven.

## Setup

- One phone video of a family member's forearm. I drew pen rings at 5, 10 and 15 cm from the wrist and put a bank card in view for scale.
- Tape girth at the rings: 16.5, 19.4 and 23.0 cm.
- Two models: **Depth Anything 3** (DA3-GIANT-1.1, ray pose) and **VGGT-Omega** (1B, 512 px). Same frames and same measuring code for both.
- I did not train or tune anything on the tape numbers.
- Everything ran on a Kaggle T4 GPU.

## How I measure the girth

1. Cut evenly spaced frames from the video with ffmpeg.
2. The model gives a depth map and a camera position for every frame.
3. Turn the depth maps into one 3D point cloud. I keep the 60% most confident pixels and drop pixels at depth edges.
4. The bank card (8.56 x 5.40 cm) gives the scale. I click its 4 corners on frame 1.
5. I click each pen ring on frame 1 and cut the 3D arm with a flat plane at that ring.
6. **Outer loop** = the perimeter of the convex hull around the slice. This is the girth I report.
7. I also compute a **middle loop** (median radius in 72 directions). It comes out 13 to 20% too small, so I only use it as a check.

I also tried to fix the cameras: LoFTR matching, bundle adjustment with pose priors (1 deg, 1 cm, 2% depth), shape-only ICP for frames with no matches, and giving the fixed cameras back to DA3. This is in notebooks 02 and 04.

## Results

Outer loop vs tape. 0% is perfect, plus means the model is too big.

| Run | Frames | Ring 5 | Ring 10 | Ring 15 |
|---|---|---|---|---|
| DA3, default cameras | 20 | +89% | +82% | +74% |
| DA3, ray pose | 20 | +4% | +11% | +17% |
| DA3, ray pose | 40 | +4% | +5% | +7% |
| DA3, ray pose | 60 | +16% | +15% | +20% |
| **DA3, ray pose, close-ups removed** | **35** | **-4%** | **0%** | **+1%** |
| VGGT-Omega | 40 | +2% | +8% | +13% |
| VGGT-Omega, close-ups removed | 35 | +3% | +10% | +16% |

Same numbers in cm: [`results/outer_loop_vs_tape.csv`](results/outer_loop_vs_tape.csv)

![frames test](figures/frames_test_chart.png)

![both models](figures/vggt_fair_test.png)

Cross-sections at each ring. Rows are the rings, columns are the models. Each colour is one frame, black is the tape circle and dashed red is the model loop. The DA3 35 frames column lines up almost exactly with the tape.

![rings grid](figures/rings_grid.png)

Same idea for the 40 frame runs, VGGT-Omega on top and DA3 below. The DA3 frames stack up much tighter.

![cross sections](figures/da3_vs_vggt_cross_sections.png)

## What I found

- **Ray pose fixes most of DA3's error.** With the default cameras the frames do not line up, and the arm came out 74 to 89% too big. Ray pose brought it down to a few percent.
- **The number of frames changes the answer.** Same video, same model. 20, 40 and 60 frames gave different girths. Frame count alone moved the arm size by about 15%.
- **Close-up frames hurt DA3.** 5 close-up frames had zero matches with their neighbours. Removing them gave the best result. I picked them from the matching step only, never from the tape numbers.
- **Removing close-ups did not help VGGT-Omega.** Its error is spread over many frames, not just those 5.
- **Bundle adjustment and ICP did not clearly help.** The main numbers use each model's own cameras. On VGGT-Omega, BA lowered the landmark error (median 2.86 to 0.87 px) but the girth barely moved. Giving DA3 the fixed cameras made the frames agree less, not more (notebook 02).
- **The middle loop reads too small for both models.** So I trust the convex hull (outer loop) here.

## Limits

- One arm, one video, one tape. This is one test case, not proof that it works in general.
- A tape itself can vary by about 3%.
- I clicked the card corners and the rings by hand on frame 1.
- I chose the 35 frame setting after seeing the 20, 40 and 60 frame results. So it is the best of a few tries on this one video. Read -4 / 0 / +1% as the best case.
- This part only uses my own video. The other parts (`part2_` and `part3_`) used other videos and data.

## Files

| File | What it is |
|---|---|
| `notebooks/01_da3_default_cameras_20frames.ipynb` | First run: DA3 with default cameras, 20 frames |
| `notebooks/02_da3_ray_pose_matching_BA_ICP.ipynb` | DA3 ray pose, LoFTR matching, bundle adjustment, ICP, fixed cameras given back to DA3 |
| `notebooks/03_da3_ray_frame_count_test.ipynb` | 20 vs 40 vs 60 frames, and 35 frames without close-ups |
| `notebooks/04_vggt_omega_vs_da3.ipynb` | VGGT-Omega vs DA3 with the same measuring code, BA + ICP on VGGT-Omega, close-up removal test |
| `results/outer_loop_vs_tape.csv` | The results table above, in cm |
| `figures/` | Charts and cross-sections |
| `slides/Group_H_Task3_slides.pdf` | The full group deck from 16 Dec (my part is slides 3 to 9) |

## Running the notebooks

The notebooks keep their outputs, so you can read them without running anything.

To run them again you need Kaggle:
- The video is not in this repo. It is a video of a family member, so I did not upload it.
- The notebooks read the video from `/kaggle/input`.
- VGGT-Omega needs a Hugging Face token saved as a Kaggle secret called `HF_TOKEN`.
- The card corners and ring positions are hard coded for my video. For another video you have to click new ones.
