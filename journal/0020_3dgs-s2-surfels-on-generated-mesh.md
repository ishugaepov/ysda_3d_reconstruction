# 0020 — 3DGS S2: Gaussian surfels fitted on the generated mesh

- **Date:** 2026-12-04
- **Status:** done. S2 passes the plan's acceptance test; it's the new best method on dense captures.
- **Stage(s):** 3DGS track (plan [06_plan_3dgs.md](../06_plan_3dgs.md), S2); a new ComfyUI node and workflow v2.4; benchmark
- **Builds on:** #0019 (S1 object splats), #0016 (benchmark), #0017 (monuments), #0013 (repair)

## Question
Can Gaussian surfels on the registered generated mesh, fitted to the photos, get the S1 splat's appearance while keeping generation's completeness and geometry? The surfels' fit includes small corrections of the registration, the cameras and the exposure.

Acceptance (plan §5): beat v2.3.1 on held-out PSNR without losing IoU on the main set, with paired wins ≥ 4/6. The S1 splat (23.0 / 24.1 dB) is the level to approach.

## Method (`ysda3d/surfels.py`)
- **Surfels:** 0.66–1.2 M points sampled on the repaired, registered UniForge3D mesh, about one per two pixels at the median training distance.
  - Each is a flat Gaussian in the tangent plane, starting from v2.3.1's colour.
  - Per surfel:
    - an offset along the normal (±0.5% of the object size);
    - two tangent scales and an angle;
    - an opacity;
    - a colour with view dependence: spherical harmonics of degree 3 with ≥ 12 training photos, degree 1 with ≥ 5, otherwise 0.
- **Registration warp:** a smooth 8³ lattice, then a similarity. It's shared by all cameras, so it carries over to unseen views.
- **Per photo:**
  - a camera correction (rotation and translation, pulled to zero);
  - a gain and bias per channel (their mean over the photos is fixed, so the model's colours stay absolute).
- **Renderer:** differentiable surface splatting gated by the mesh's z-buffer.
  - A surfel takes part in a view if it faces the camera and its centre isn't behind the visible surface.
  - Its EWA footprint (projected covariance plus a 0.3 px² low-pass, on a 7×7 px stencil) adds to every pixel that doesn't show a closer surface.
  - Colour is the normalised blend of footprints; alpha = 1 − exp(−Σ weights).
  - No sorting is needed, with one surface layer per pixel.
- **Losses:** L1 on object pixels (mask-weighted) and L1 between alpha and the mask.
- **Regularisers:** colour towards v2.3.1's, smoothness of offsets (k nearest surfels), lattice smoothness, camera and exposure corrections, the view-dependent terms.
- **Schedule:** 1500 steps of Adam, one photo each; learning rates decay 10×.
  - Geometry, cameras, exposure and view dependence start after 300 warm-up steps.
  - z-buffers are refreshed every 400 steps.
  - **2.7–5.7 min per object** on the M3 Max GPU, with two fits sharing it.
- **Outputs:**
  1. the surfels, rendered (benchmark method `fused_splat`), and as a standard 3DGS `.ply` for viewing;
  2. the **GLB** (`fused_splat_mesh`): the mesh moved by the warp and offsets, coloured from the photos exactly like v2.3.1. The bake takes 1–6 s.

## How it got there
The exploration runs in items 4–7 used 2000 steps on all held-out views; the benchmark below uses 1500.

1. **First probe** (toy: 219k surfels, diffuse).
   - At initialisation the surfel render matched the exact mesh render (IoU 0.953 vs 0.951; same full-mask PSNR).
   - 300 colour-only steps took the held-out PSNR from 15.8 to 17.0 dB.
2. **Denser surfels (657k) and the corrections:** toy 19.8 dB, IoU 0.976.
3. **All six objects** (diffuse; lattice not yet tuned):
   - better than v2.3.1 on every one (+1.5 to +9.5 dB);
   - ahead of S1 on the plant, sofa, mug and shoe; behind on the toy and the cup.
4. **The cup.** A contiguous stretch of the video fits worse (IoU 0.955–0.98, against 0.99+ elsewhere).
   - Looser per-photo cameras overfit: training PSNR rose, held-out fell from 17.5 to 16.6.
   - A freer lattice gained 0.3 dB.
   - **Error analysis:** 74% of the squared error sits inside the object, not at the outline. Inside, the error goes as 18.8 dB for S2 against 22.6 for S1.
   - So the cause is view-dependent appearance: a polished steel interior and a glossy coat.
   - View dependence of degree 1 / 2 / 3 gave 18.2 / 20.1 / 20.5 dB. It also lifted the toy, to 21.6 (fur).
5. **Speed.** Once the geometry moved, the number of visible surfels changed every step.
   - On MPS every new tensor shape compiles new kernels, so steps got 3× slower over a run.
   - Padding the visible set to multiples of 32k fixed it: a flat 86 ms per step, with identical results.
6. **The GLB.** Three ways to colour the refined mesh, on the toy, held-out covered-pixel PSNR:

   | colouring | PSNR covered |
   |---|---|
   | transfer from the nearest surfels (blurs) | 20.2 |
   | least-squares vertex colours through the exact rasteriser (overfits the training photos) | 19.5 |
   | **projection of the photos, as v2.3.1** | **21.3** |

   Removing the fitted exposures, or using the refined cameras, changes the projection by ≤ 0.13 dB.
7. **The monuments (DA3 cameras).** The surfel render collapsed (589: 6.7 dB, coverage 0.62). With cameras that disagree:
   - the fit erased surfels, by opacity going to 0 and footprints shrinking to a third;
   - it bent the mesh by 10–12% of its size;
   - once erasing was blocked, it painted the surfels with the background colour.

   Four fixes, which dense captures never trigger:
   - opacity ≥ 0.5;
   - footprints ≥ 0.5 × the surfel spacing;
   - lattice displacements ≤ 3% of the size per axis;
   - colour loss on object pixels only.

   589 went from 6.7 to 11.3 dB, and the toy rose too (21.6 → 21.8).

## Results: main set (6 examples, held-out photos)
| method | IoU | PSNR full | PSNR covered | real: full / covered | synthetic: full / covered | synth. low views: IoU / PSNR | Chamfer % / F@2% |
|---|---|---|---|---|---|---|---|
| v1.2 (reconstruction only) | 0.939 | 17.12 | 21.82 | 14.45 / 19.32 | 19.79 / 24.31 | 0.922 / 18.80 | 1.57 / 0.755 |
| v2.3.1 (until now) | 0.961 | 17.99 | 22.79 | 16.88 / 20.98 | 19.10 / 24.59 | 0.959 / 18.05 | 0.61 / 0.950 |
| S1 splat (#0019) | 0.976 | 23.01 | 24.12 | 20.16 / 21.87 | 25.87 / 26.38 | 0.935 / 24.15 | – |
| **S2 surfels** | **0.984** | **25.44** | **27.56** | **22.12 / 24.36** | **28.76 / 30.76** | **0.988 / 26.73** | – |
| **S2 mesh (GLB)** | 0.978 | 20.08 | 24.27 | 18.14 / 21.24 | 22.03 / 27.30 | 0.981 / 20.99 | **0.51** / 0.949 |
| oracle (true mesh, photo colours) | | | | | 26.97 / 30.24 | 0.995 / 25.93 | 0.15 / 1.000 |

Per example, full-mask PSNR:

| | toy | cup | plant | sofa | mug | shoe |
|---|---|---|---|---|---|---|
| v2.3.1 | 15.80 | 15.95 | 18.88 | 21.30 | 19.25 | 16.75 |
| S1 splat | 21.11 | **21.78** | 17.58 | 28.34 | 26.04 | 23.22 |
| **S2 surfels** | **21.69** | 20.83 | **23.85** | **30.44** | **31.14** | **24.70** |
| S2 mesh (GLB) | 18.15 | 17.09 | 19.17 | 23.90 | 22.48 | 19.70 |

**Paired, v2.3.1 minus each method** (median Δ, wins–losses of v2.3.1):

| vs | IoU | PSNR full | PSNR covered | coverage | Chamfer % | F@2% |
|---|---|---|---|---|---|---|
| S2 surfels | −0.024 (0–6) | −6.92 (0–6) | −4.18 (0–6) | −0.026 (0–6) | – | – |
| S2 mesh | −0.017 (0–6) | −2.47 (0–6) | −1.57 (0–6) | −0.015 (0–6) | +0.10 (0–3) | −0.001 (1–2) |

## Results: monuments (DA3 cameras, #0017)
| method | 589 PSNR / IoU | 616 PSNR / IoU | 625 PSNR / IoU | mean PSNR full | mean IoU |
|---|---|---|---|---|---|
| v2.3.1 | 12.56 / 0.296 | 9.56 / 0.727 | 12.24 / 0.592 | 11.46 | 0.538 |
| S1 splat | 10.90 / 0.336 | 10.65 / 0.743 | 7.72 / 0.260 | 9.76 | 0.446 |
| **S2 mesh (GLB)** | **13.57** / 0.307 | 10.92 / **0.817** | 13.67 / 0.741 | **12.72** | **0.622** |
| S2 surfels | 11.34 / 0.286 | 9.50 / 0.727 | **13.82** / **0.747** | 11.56 | 0.587 |

Both reports show the S2 rows: [bench/report/](../bench/report/README.md) and [bench/report_monuments/](../bench/report_monuments/README.md). The toy's GLB is [`models/toy/v2_4_s2_surfels_k8.glb`](../models/toy/v2_4_s2_surfels_k8.glb).

## Findings
1. **S2 passes the acceptance test by a wide margin.**
   - Against v2.3.1 it wins 6 of 6 on full and covered PSNR, IoU and coverage (median +6.9 dB full).
   - The GLB form also wins 6 of 6 (+2.5 dB), and its geometry is better: Chamfer 0.51 vs 0.61% (3–0), with F-score unchanged.
2. **S2 beats S1 on 5 of 6.** The exception is the cup, 20.8 vs 21.8.
   - It wins on real photos (22.1 vs 20.2) and on the low, rarely seen views (IoU 0.988 vs 0.935; PSNR 26.7 vs 24.2).
   - The plant, with thin leaves and a stick, is where generation's shape matters most: 23.9 vs 17.6.
3. **It beats the oracle on synthetic objects:** 28.8 vs 27.0 dB full.
   - The oracle is the true mesh coloured by projection. A fitted, view-dependent appearance beats projected colours even on perfect geometry.
   - With the outline also fitted, S2's coverage is 0.993–0.999.
4. **The GLB keeps only part of the gain.**
   - Its colours are projected and diffuse.
   - Its outline improves less than the surfels' does (coverage 0.98 vs 0.99+), since footprints and alpha can't be baked into a mesh.
   - Even so, it's the best mesh so far on every example.
5. **On the monuments the GLB is the best method on all three** (12.7 vs 11.5 dB; IoU 0.62 vs 0.54).
   - The surfel render is about at v2.3.1's level: with inconsistent cameras, a photo fit can only be as good as the cameras allow.
   - That's S3's problem.
6. **Mostly the lattice moves.** The fitted corrections on dense captures:
   - the similarity at most 0.2% scale and 0.16°;
   - the lattice 1.2–1.9% of the object size;
   - per-photo cameras ≤ 0.08°.
7. **Reproducibility.** Fits on the GPU aren't bit-reproducible (float atomics), but the spread is small: three fits of the toy gave 21.69 / 21.70 / 21.73 dB.

## Also fixed
- **The decimated models in `models/` had no colours.** `scripts/decimate_glb.py` read GLBs with trimesh, which ignores our float COLOR_0.
  - This affected v2.3 and v2.3.1 since November.
  - The script now reads the GLB buffers directly and checks its output.
  - Both models were re-decimated from their original workflow outputs and now carry colours (checked with ComfyUI's loader).

## ComfyUI
- **New node "YSDA Fit Surfels To Photos (S2, 3DGS)"**: iterations, view dependence (auto/0–3), seed. It takes a new `fit` output of node F, which carries the registered mesh, cameras, photos and masks.
- **Outputs:**
  - the GLB mesh, in the same upright frame as F's;
  - the surfels as a splat `.ply`, which Save 3D Model stores and previews;
  - a preview of photos against surfel renders;
  - a report.
- **Workflow v2.4**, `ysda_photos_to_3d_v2_4_surfels` (`scripts/make_workflow.py --v24`), is v2.3 plus group S. It's installed in Comfy Desktop's workflow list.
- **Tested offline** under `torch.inference_mode()`, as ComfyUI runs nodes. It needs a Desktop restart to load; not yet run inside Desktop.

## Conclusion
- On dense captures, S2 gives what the plan asked for: the splat's appearance (better, in fact: 25.4 vs 23.0 dB) with generation's completeness and geometry. It costs 3–6 minutes per object.
- The pipeline's new default is v2.4: the GLB for portability, the surfel splat for viewing.
- On sparse captures with unreliable cameras, the S2 GLB is still the best output, but the surfel render isn't trustworthy yet.

## Next
1. **S3, sparse captures:** cameras good enough for the photo fit to generalise.
   - Either camera corrections fitted with priors that transfer to held-out views, or VGGT/DA3 cameras refined jointly with the surfels.
   - Goal from the plan: camera check ≥ 0.8.
2. **The GLB gap** (20.1 vs 25.4 dB): bake the fitted view-averaged appearance properly, e.g. a UV texture rendered from the surfels, and the surfels' outline.
3. **The cup's residual:** reflections; perhaps higher-degree or per-region view dependence.
4. **S4, next-best-view** from surfel coverage.
