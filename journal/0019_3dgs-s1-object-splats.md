# 0019 — 3DGS S0/S1: object splats trained with Brush, on the benchmark

- **Date:** 2026-12-04
- **Status:** done. Decision: go to S2.
- **Stage(s):** 3DGS track (plan [06_plan_3dgs.md](../06_plan_3dgs.md), steps S0 and S1); evaluation; benchmark infrastructure
- **Builds on:** #0016 (benchmark), #0017 (monuments), #0018 (3DGS study)

## Question
How good is "3DGS alone"? Here that means two things:
- an object splat trained on the masked training photos with our cameras;
- a mesh extracted from that splat.

Both are compared against v1.2 (reconstruction only) and v2.3.1 (the current pipeline). The plan's decision point (§5): if splats alone beat the fused pipeline on dense captures, use S1 there and S2 everywhere else; if not, go straight to S2.

Expected (plan §3.1): excellent on dense captures, holes where nothing was seen, failure on the monuments.

## Setup
- **Trainer:** Brush v0.3.0 (Apache-2.0), the `aarch64-apple-darwin` release binary, in `~/src/brush-v0.3.0/`, SHA-256 checked. The download needed no sandbox change.
  - It's a command-line tool (`brush_app <dataset> --total-steps … --export-path …`) and writes standard 3DGS PLY files.
  - It has **no camera optimisation**, so a splat is only as good as our cameras.
- **Training data** (`ysda3d/splat.py: export_colmap`), from the training photos only:
  - RGBA PNGs: the photo with our mask as alpha, so Brush also fits the transparency (`--match-alpha-weight`, default 0.1);
  - undistorted to PINHOLE (our cameras are SIMPLE_RADIAL), and cropped to the region DA3 marks valid;
  - a COLMAP text model with our cameras (COLMAP's, or DA3's where COLMAP fails);
  - 100k initial points sampled on the v1.2 surface, with its colours.
- **Training:** 10k steps (growth stops at 7k), `--max-resolution 1024`, seed 42; otherwise defaults (SH degree 3). This takes 2.5–4.5 min per object on the M3 Max.
- **Two new benchmark methods:**
  - `splat_dense`: the splat itself. It's scored by rendering it at the held-out cameras with our PyTorch EWA renderer (`splat.render`), using the same metrics as the meshes.
    - The renderer does EWA projection with a 0.3 px² low-pass, then depth-sorted front-to-back compositing.
    - It takes 0.7 s per view on the CPU.
  - `splat_dense_mesh`: a mesh from the splat.
    - 8 points are drawn inside each Gaussian with opacity ≥ 0.1.
    - Our narrow-band remesh (#0013, resolution 512) closes them into a surface in the upright frame, which also caps the unseen underside.
    - Colours are projected from the training photos as in v2.3, with the splat's colours where no photo sees the surface.
- **Viewing:** the report writes each splat, in the display frame with diffuse colours, to `~/ComfyUI-Shared/input/3d/ysda_bench/<example>/splat_dense.ply`, next to the GLBs. ComfyUI's Get Splat parses all nine.

## S0: the toy
- A first 1000-step run already gave held-out PSNR (full mask) of 20.2 / 20.3 / 22.0 and IoU 0.97 / 0.92 / 0.94. v2.3.1 gets 15.8 on these views. 10k steps gave 21.1, only +0.3 dB.
- **Pitfall:** Brush rejects a COLMAP `images.txt` with one line per image ("Parse error"). The format needs a second line per image (the 2D points), even if it's empty.

## Mesh from the splat
- **ComfyUI's Splat to Mesh doesn't work on these splats** (tested on the toy):
  - on MPS, resolution 384 gave 816k vertices but 512 gave 16;
  - with `min_component` > 0 it crashes on MPS (`scatter_reduce` "amin" isn't supported for int64);
  - on the CPU it gave 40 vertices at 384, 16 at 512, and an empty mesh with `min_component` 500.
  - Hence our own route above: points sampled inside the Gaussians, then the remesh.
- **About a third of the Gaussians fall outside at least one training mask:** 67% are inside all of them, 92% if one miss is allowed. Brush's alpha matching is a soft loss.
- **Colours:** the splat's own diffuse colours on the mesh gave 15.8 dB on covered pixels (toy). Projecting the photos gave 20.1 dB, so the method uses photo colours.

## Results: main set (6 examples, held-out photos)
| method | IoU | PSNR full | PSNR covered | coverage | real: full / covered | synthetic: full / covered | synthetic: Chamfer % / F@2% |
|---|---|---|---|---|---|---|---|
| v1.2 (reconstruction only) | 0.939 | 17.12 | 21.82 | 0.949 | 14.45 / 19.32 | 19.79 / 24.31 | 1.57 / 0.755 |
| v2.3.1 (current) | 0.961 | 17.99 | 22.79 | 0.969 | 16.88 / 20.98 | 19.10 / 24.59 | **0.61 / 0.950** |
| splat mesh (S1) | 0.966 | 20.41 | 22.58 | 0.981 | 16.59 / 19.84 | 24.23 / 25.33 | 1.56 / 0.727 |
| **splat (S1)** | **0.976** | **23.01** | **24.12** | **0.992** | **20.16 / 21.87** | **25.87 / 26.38** | – |
| oracle (true mesh, photo colours) | | | | | | 26.97 / 30.24 | 0.15 / 1.000 |

Per example (full-mask PSNR / covered-pixel PSNR / coverage):

| | toy | cup | plant | sofa | mug | shoe |
|---|---|---|---|---|---|---|
| v2.3.1 | 15.80 / 21.10 / 0.956 | 15.95 / 18.74 / 0.961 | **18.88 / 23.11 / 0.980** | 21.30 / 28.42 / 0.974 | 19.25 / 24.94 / 0.981 | 16.75 / 20.42 / 0.961 |
| splat | **21.11 / 21.30 / 0.997** | **21.78 / 22.20 / 0.996** | 17.58 / 22.10 / 0.962 | **28.34 / 29.29 / 0.998** | **26.04 / 26.15 / 0.999** | **23.22 / 23.70 / 0.997** |
| splat mesh (full only) | 18.95 | 17.62 | 13.18 | 26.30 | 25.28 | 21.12 |

**Paired, v2.3.1 minus each method** (median Δ, wins–losses of v2.3.1):

| vs | IoU | PSNR full | PSNR covered | coverage | Chamfer % | F@2% |
|---|---|---|---|---|---|---|
| splat | −0.022 (2–4) | −6.15 (1–5) | −1.04 (1–5) | −0.030 (1–5) | – | – |
| splat mesh | −0.016 (2–4) | −3.76 (1–5) | +0.38 (4–2) | −0.025 (1–5) | −0.99 (3–0) | +0.21 (3–0) |

**Low held-out views** (synthetic; sides the training photos saw only obliquely):

| | IoU | PSNR |
|---|---|---|
| splat | 0.935 | 24.15 |
| v2.3.1 | 0.959 | 18.05 |

## Results: monuments (DA3 cameras, see #0017)
| method | 589 PSNR / IoU | 616 PSNR / IoU | 625 PSNR / IoU | mean PSNR full | mean IoU |
|---|---|---|---|---|---|
| v1.2 | 8.17 / 0.369 | 13.44 / 0.759 | 7.94 / 0.155 | 9.85 | 0.427 |
| v2.3.1 | 12.56 / 0.296 | 9.56 / 0.727 | 12.24 / 0.592 | 11.46 | 0.538 |
| splat mesh | 11.91 / 0.326 | 12.56 / 0.727 | 8.08 / 0.201 | 10.85 | 0.418 |
| splat | 10.90 / 0.336 | 10.65 / 0.743 | 7.72 / 0.260 | 9.76 | 0.446 |

Both reports now include the splat rows and pictures: [bench/report/](../bench/report/README.md) and [bench/report_monuments/](../bench/report_monuments/README.md).

## Findings
1. **Appearance: the splat is the best method so far on held-out photos.**
   - Full-mask PSNR is 23.0 vs 18.0 for v2.3.1, better on 5 of 6 examples.
   - On the synthetic objects it reaches 25.9, close to the oracle's 27.0.
2. **Most of that lead is the outline.**
   - In held-out photos the splat covers 99.6–99.9% of the object's pixels; v2.3.1 covers 95.6–98.1%. Every missed pixel counts as an error in full-mask PSNR (#0016).
   - On covered pixels only, the lead shrinks to a median 1.0 dB (5 of 6). On the toy it's +5.3 dB full but only +0.2 dB covered.
   - The splat is fitted to the training masks (its alpha) and to every training pixel. v2.3.1 projects colours onto a mesh that was only registered as a whole (a similarity transform), so both its outline and its colours sit slightly off.
   - The splat mesh supports this reading. With the same projected photo colours as v2.3.1, it beats v2.3.1 on synthetic objects by 5 dB full (24.2 vs 19.1), although its shape is worse (Chamfer 1.56 vs 0.61%).
   - Its surface agrees with the photos where they see it. For projected colours, that matters more than global accuracy. On covered pixels it doesn't beat v2.3.1 (4–2 for v2.3.1).
3. **Where nothing was seen, the splat has no answer.**
   - In the low held-out views, the splat's IoU drops to 0.935 (v2.3.1: 0.959), and the undersides show dark streaks (the mug's report row).
   - Its PSNR there is still higher (24.2 vs 18.1), because those views mostly show well-photographed surface.
4. **The plant: thin parts and less consistent cameras.**
   - It's the one example where the splat loses: 17.6 vs 18.9 full, 22.1 vs 23.1 covered.
   - The stick and the top leaves come out smeared; the generated mesh has them crisp.
   - The plant has the least consistent cameras of the main set (camera check 0.85; the others are 0.96–0.97), and a splat has no shape prior to fall back on.
5. **Geometry: splats don't fix it; generation does.**
   - The mesh from the splat has a Chamfer distance of 1.56% and F@2% of 0.73. That's no better than reconstruction only (1.57%, 0.76).
   - v2.3.1 has 0.61% and 0.95.
6. **Sparse captures: splats fail, as expected.**
   - On the monuments the splat scores near the bottom (mean PSNR full 9.8, against 11.5 for v2.3.1), and it looks smeared: 616's pedestal is a streaked blob.
   - 4–9 photos with DA3's cameras don't give it enough consistent evidence.
   - Its one good number (616, 10.7 vs 9.6) is the effect #0017 described: with these cameras, blurry models score well.
7. **Cost:** 2.5–4.5 min of Brush per object, 10–20 s to mesh, and 0.7 s per view to score.
8. **Brush barely grows the splat.** It ends at about 100k Gaussians, the initial count, because growth and pruning roughly cancel. 10× more steps gained only 0.3 dB on the toy. If S1 ever matters on its own, stronger growth settings are a cheap thing to try.

## Benchmark reproducibility (found while rebuilding the reports)
- **The CPU thread count changed results.**
  - The registration, an iterative fit, is bit-identical for a fixed number of threads, but lands slightly elsewhere for a different number.
  - `bench_run.py` derived the thread count from `--workers`, so November's runs and today's disagree a little:
    - sofa v2.3.1 moved from 21.61 to 21.30 dB, and the main-set mean from 18.04 to 17.99 (#0016);
    - on the monuments, single scores moved by up to 0.7 dB (625: v2.3 12.24 → 12.94; generation only 10.89 → 10.15; #0017).
  - Torch's random surface sampling also draws different points per thread count. That changed the splat training data, so the report process trained its own toy splat.
  - **Fix:** every cached benchmark stage, and the splat export, runs with 8 threads (`bench_eval.STAGE_THREADS`), and the registration cache is keyed by that number. Results no longer depend on `--workers`.
  - **Takeaway:** on one example, differences below ~0.3 dB (0.7 dB on the monuments) are within the registration's sensitivity. For example, v2.3 vs v2.3.1 read +0.02 dB (3–3) in #0016 and now reads +0.17 dB (4–2). That's noise, not a change.
- **Concurrent exports.**
  - Stopping a run with `pkill` left its worker processes alive, and they evaluated the same examples as the next run.
  - Both processes wrote the splat training data into the same folder, and two splats were trained on the mixture.
  - Those splats were deleted and everything was rerun cleanly. Each process now exports into its own temporary folder, which is moved into the splat's keyed folder.
- Cache files are now written atomically (a temporary file, then a rename).
- The report script's default output folder now depends on the example set (`report_<set>`), so a monuments report no longer overwrites the main one.

## Conclusion
- **Decision (plan §5): go to S2.**
  - On dense captures, splats alone beat the fused pipeline on appearance (5 of 6).
  - They don't beat it on geometry, unseen sides or thin parts, and they fail on sparse captures.
  - The deliverable is a complete model with photo-faithful colours, so S1 alone isn't it. The S1 splat stays as the appearance reference and as a viewing format.
- **What S2 has to deliver:** v2.3.1's geometry and completeness with the splat's appearance. The 5–6 dB gap breaks down into:
  1. the outline: a silhouette (alpha) fit plus per-photo camera refinement;
  2. colours that agree with the photos because they're fitted, not projected.

  Both are in S2's design (§3.2): an alpha loss, per-photo camera and exposure corrections, and small offsets along the normal.
- **Acceptance (plan §5, unchanged):** beat v2.3.1 on held-out PSNR without losing IoU, with paired wins ≥ 4/6. The S1 splat (23.0 / 24.1 dB) is the level to approach.

## Next
1. **S2:** Gaussians (surfels) on the registered generated mesh, with per-photo camera and exposure corrections and an alpha loss (plan §3.2). Benchmark method `fused_splat`.
2. **ComfyUI:** a "YSDA Train Object Splat (Brush)" node and the workflow's "S" group come with S2. Until then the splats open in Load 3D as `3d/ysda_bench/<example>/splat_dense.ply`.
3. **Optional S1 tuning,** only if dense captures become a use case of their own: stronger growth (more Gaussians), 30k steps, 2DGS-style meshing.
