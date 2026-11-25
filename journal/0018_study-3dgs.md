# 0018 — Study: 3D Gaussian Splatting, and how it could solve our problem

- **Date:** 2026-11-25
- **Status:** proposal written, for review: [06_plan_3dgs.md](../06_plan_3dgs.md)
- **Stage(s):** planning
- **Builds on:** #0016 (benchmark), #0017 (sparse captures)

## Question
Can 3DGS (Gaussian splats) solve "photos from arbitrary angles → a model whose colours match the real object" better than the current pipeline? How would it fit on this Mac and in ComfyUI?

## What was looked at
- **The method:** the representation and EWA projection, front-to-back compositing, optimisation and density control. Also the known failure modes: cameras, few photos, background, exposure, soft geometry, unseen parts.
- **Variants:** meshing (2DGS, SuGaR, GOF), sparse views (FSGS, DNGaussian), pose-free (CF-3DGS, InstantSplat), feed-forward (pixelSplat, MVSplat, NoPoSplat, AnySplat), generative (LGM, GS-LRM, TripoSplat), next-best-view (FisherRF).
- **This machine:**
  - ComfyUI already has a `Splat` type, a PyTorch EWA renderer (**Render Splat**), **Splat to Mesh**, splat viewing in Load 3D (`.ply/.spz/.splat/.ksplat`), and **TripoSplat** (image → splat).
  - No trainer, though. **Brush** (Apache-2.0) has a native Apple Silicon build and trains from COLMAP data on RGBA images.
  - gsplat and the original 3DGS code are CUDA-only.

## Conclusion
- 3DGS is strong exactly where the benchmark found us weak:
  - edge coverage (#0016: full-mask PSNR 3–3 against reconstruction only);
  - the colour ceiling (19 vs 27 dB on synthetic objects);
  - camera errors, once poses are optimised (#0017).
- It is weak where the pipeline is already strong: completeness, robustness to few photos, mesh output.
- **Proposal:** a Gaussian appearance and camera-refinement layer on the registered generated mesh (track S2). It sits next to an "object splat" baseline from dense captures (S1, Brush) and exploratory pose-free options for sparse captures (S3).
- First step, S0 (½ day): train the toy with Brush and score the splat in the benchmark.
