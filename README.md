# Phone-scan prosthetic limbs: can a phone video measure a limb?

Group H · 1MD049 Contemporary Methods, Task 3 (dense geometric prediction)
Chidinma Deborah Ezeoke · Md Fahim · Jianwei (Alaric) Yang

We test whether feed-forward 3D reconstruction models can measure limb girth from an ordinary phone
video, as a cheap alternative to tape and 3D scanners when fitting prostheses. We compare
**VGGT-Omega** and **Depth Anything 3**, with tape-measured girth (and, on PALM, 3D scans) as ground truth.

| Part | Question | Folder |
|---|---|---|
| 1 | How accurate is it? | [`part1_accuracy_debb/`](part1_accuracy_debb/) |
| 2 | Does it hold up in real clinic conditions (light, motion, capture setup)? | [`part2_clinic_conditions/`](part2_clinic_conditions/) |
| 3 | Can a clinic trust it? Repeatability, clinical readiness and cost (speed, GPU) | [`part3_clinical_trust_fahim/`](part3_clinical_trust_fahim/) |

Each part has its own folder with code, results and a README.

## Part 3 in short: can a clinic trust it?

A clinic fits a socket, then re-scans the limb weeks later to see whether it changed. That only works if two scans
of an unchanged limb agree. The same forearm was filmed 3 times, each video run 6 times with different frames,
on 4 models (VGGT-Omega and DA3, plus VGGT and Pi3X): 72 runs on one T4 GPU.

- **Clinical verdict: not ready yet.** Even the best model needs two scans to differ by about 5 cm (MDC95) before a
  change counts as real, which is too coarse to follow a limb between visits.
- **Why:** re-running the same video is stable, but filming again moves the girth by 1.3–4.2 cm. A close-up video gave
  a dented cross-section, 3.6 cm too small.
- **VGGT-Omega vs DA3:** DA3 is steadier; VGGT-Omega is faster and about 40 % lighter on GPU memory.
- **Cost is not the barrier:** every model runs in under 15 s on one 16 GB GPU.
- **What would make it clinic-ready:** a fixed filming routine (same distance, whole limb and card in view, no
  close-ups), an automatic quality check on every scan, and testing on more people.

<p align="center"><img src="part3_clinical_trust_fahim/figures/slide2_arm_vggt.gif" width="460" alt="Rotating 3D reconstruction of the forearm with the measured rings"></p>
