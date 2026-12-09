# Journal

Every iteration or experiment gets an entry, **including failures and dead ends**. The goal is to never re-try something blindly, and to be able to answer "why is it done this way?" months later.

## Rules

- One file per experiment: `NNNN_short-slug.md`. Numbers are sequential and never reused.
- Copy [`TEMPLATE.md`](TEMPLATE.md). Fill in the **hypothesis before running** and the **results/conclusion after**.
- Record exact inputs: dataset name, workflow file, git commit, model files, and any parameters that differ from defaults.
- Put small artifacts (contact sheets, renders, plots, metrics) in `assets/NNNN_*`. Big outputs (meshes, point clouds) stay in `~/ComfyUI-Shared/output/ysda/NNNN/` and are referenced by path.
- Final models of an iteration go into `models/<dataset>/<version>_<method>.glb`, with a row in `models/README.md`.
- Statuses: `planned` → `running` → `done` / `failed` / `abandoned`.
- Add a line to the index below for every entry.

## Index

| # | Date | Title | Status | One-line outcome |
|---|---|---|---|---|
| [0001](0001_environment-setup.md) | 2026-11-02 | Environment: ComfyUI + comfy-mcp + DA3 on Mac | done | Works; DA3 must run in fp32 on MPS (fp16 crashes the server) |
| [0002](0002_toy-dataset.md) | 2026-11-04 | Reference dataset: plush rocket toy (21 photos) | done | Good capture; mixed lenses/EXIF rotation and fuzzy fur are the main challenges |
| [0003](0003_pipeline-v0.md) | 2026-11-04 | Pipeline v0: masks + DA3 + voxel carving + vertex colours | done | Works on the toy: right shape and colour placement, blobby; fixed DA3 OOM (attention) and intrinsics scale |
| [0004](0004_diagnostics.md) | 2026-11-06 | Per-stage diagnostics vs KIRI/Polycam | done | Bottleneck = DA3 cross-view inconsistency (~1.8%, no DA3 setting fixes it); carving shaves, averaging blurs → next: bundle adjustment |
| [0005](0005_v1-colmap-cameras.md) | 2026-11-06 | v1: COLMAP SfM cameras (+ distortion, near-object depth scale, registration checks) | done | IoU 0.813 → 0.895 (strict hull 0.956), face much sharper; 17/21 photos kept; next: mesh-based visibility for colours |
| [0006](0006_study-uniforge3d.md) | 2026-11-07 | Study: UniForge3D + Mac feasibility; plan v2 | done | New main direction; port needed (CUDA deps), DINOv3 gated; Track B = native TRELLIS.2 + our structure |
| [0007](0007_v1-1-mesh-visibility.md) | 2026-11-07 | v1.1: mesh z-buffer visibility + looser carving; held-out evaluation | done | Held-out full-mask PSNR 13.7 → 17.4 dB, IoU 0.88 → 0.92; fuller shape, slightly softer face |
| [0008](0008_v1-2-tsdf-upright.md) | 2026-11-09 | v1.2: TSDF fusion in hull (rejected) + upright orientation (adopted) | done | TSDF: sharper face XOR full silhouette, never beats v1.1; found a ~4% DA3 depth bias. Upright from floor plane works |
| [0009](0009_v2-0-uniforge3d-on-mac.md) | 2026-11-09 | v2.0: UniForge3D running on Apple Silicon (pure-torch shims) | done | Works without source changes; case01 in 16 min on M3 Max; vertex colours instead of UV bake |
| [0010](0010_v2-1-uniforge3d-toy.md) | 2026-11-09 | v2.1: UniForge3D on real toy photos (K=4, K=8) | done | Best geometry so far, complete & upright; K=8 more photo-faithful (grey face plate, fur), K=4 crisper face; 28/33 min |
| [0011](0011_v2-comfyui-workflow.md) | 2026-11-09 | v2 in ComfyUI: UniForge3D workflow (subprocess node, preview/full) | done | Nodes tested offline (preview 283 s); workflow ysda_photos_to_3d_v2_uniforge3d |
| [0012](0012_v2-2-v2-3-register-recolour.md) | 2026-11-09 | v2.2 + v2.3: register UniForge3D to COLMAP, colour from photos | done | Held-out IoU 0.962 (v1.2: 0.925); PSNR 17.2 (v1.2: 17.6); clean face, complete; raw mesh needs culling + abs-cos; 1st Desktop run hit an inference-mode bug (fixed), UniForge3D runs now cached |
| [0013](0013_v2-3-1-repair-generated-mesh.md) | 2026-11-09 | v2.3.1: tiny holes in the final model = the Mac port skipped UniForge3D's mesh clean-up; repair node (narrow-band remesh) | done | Open edges 442k → 0, open bottom capped; held-out PSNR 17.8 / 20.6 (v1.2: 17.6 / 20.0), IoU 0.962 |
| [0014](0014_summary-v2-3-1-pipeline.md) | 2026-11-10 | Summary: how the v2.3.1 pipeline works, differences from UniForge3D, advantages, planned improvements | done | Overview document (no new experiment) |
| [0015](0015_ablation-holes-vs-generation-only.md) | 2026-11-10 | Ablation: do the holes explain the low generation-only score? | done | No (11.08 raw vs 11.00 repaired). ~5 dB is a global colour cast (fixed by a 12-number colour map: 15.96), the rest is photo detail; combined 17.88 still ahead |
| [0016](0016_benchmark-v1-six-objects.md) | 2026-11-11 | Benchmark v1: every approach on 6 objects (3 real, 3 synthetic) | done | Combined best overall (PSNR 18.0 vs 17.1, IoU 0.961 vs 0.939) and on geometry (Chamfer 0.6 vs 1.6%); full-mask PSNR vs reconstruction only 3–3 (edge coverage); 3/5 CO3D videos fail at COLMAP |
| [0017](0017_monuments-sparse-own-captures.md) | 2026-11-25 | Own sparse captures: three monuments (4–9 photos) | done | COLMAP fails on all three, so DA3 cameras are used (camera check 0.51–0.69). Generation gives complete models (reconstruction: blobs/shards); scores partly agree (arch IoU 0.60 vs 0.15). Next: per-photo camera refinement |
| [0018](0018_study-3dgs.md) | 2026-11-25 | Study: 3D Gaussian Splatting for our problem | proposal | Proposed: Gaussian appearance + camera refinement on the generated mesh (S2), plus an object-splat baseline with Brush (S1); plan in 06_plan_3dgs.md |
| [0019](0019_3dgs-s1-object-splats.md) | 2026-12-04 | 3DGS S0/S1: object splats (Brush) on the benchmark | done | Splat best on held-out photos (PSNR 23.0 vs 18.0, 5 of 6), mostly by covering the outline (covered pixels: +1.0 dB median); generation still wins on geometry (Chamfer 0.61 vs 1.56%), unseen sides and sparse captures. Decision: go to S2. Benchmark now independent of the thread count |
| [0020](0020_3dgs-s2-surfels-on-generated-mesh.md) | 2026-12-04 | 3DGS S2: Gaussian surfels fitted on the generated mesh (registration warp, camera/exposure corrections, view dependence); ComfyUI workflow v2.4 | done | Held-out PSNR 25.4 vs 18.0 (v2.3.1), 6–0, and vs 23.0 for the S1 splat (5 of 6); IoU 0.984; GLB 20.1 dB, best mesh on all 9 examples; monuments: the GLB is best, the surfel render needs better cameras (S3) |
| [0021](0021_plan-next-best-view.md) | 2026-12-08 | Plan: next-best-view suggestions with visualisation (07_plan_nbv.md) | proposal | Per-surfel uncertainty from S2, candidate views on the upright hemisphere, information gain + registrability, greedy; 4 visual outputs. Prototype on the toy: 23% unseen, all photos from 30–72°, suggestions low near the floor (8–22°) |
| [0022](0022_nbv-n0-module-and-visuals.md) | 2026-12-09 | NBV N0: module ysda3d/nbv.py, visual outputs on 4 objects, first unit tests | done | Unseen surface found: toy's low sides, the plant's pot walls (video shot from 55–75°), shoe's low sides, monument's pedestal; 3 suggestions cut it by 5–25 points; registrability makes chains of views; sparse captures need the bridging term (N1) |
| [0023](0023_nbv-n1-comfyui-bridging.md) | 2026-12-09 | NBV N1: ComfyUI node + workflow v2.5; no height limit; underneath ignored; photo groups from COLMAP or a calibrated test; bridging | done (offline) | 3 suggestions: unseen 15→9% (toy), 42→15% (plant), 8→5% (shoe), 55→36% (monument, eye-level gap-filling); spreading off by default (plant: 21% vs 15%) |
