# YSDA 3D reconstruction — photos → textured 3D model in ComfyUI

**Start here: [the project report](report/README.md)** — what the pipeline does, how it works, examples (a real ComfyUI run, more objects, next-best-view suggestions) and measured quality.

## Goal

Build a **ComfyUI pipeline** that takes **a set of photos of one object, taken from arbitrary angles**, and produces a **textured 3D model of that object alone** (background ignored).

**"Textured" means the model looks like the real object in its colouring.** Viewed from any angle, the colours, markings and their placement match the photos: the toy's face, pink cheeks, red fins and white feet are in the right places with the right colours. The deliverable is a GLB mesh with a UV colour texture taken from the real photos. Physically based materials (separate roughness/metal maps) are not a goal.

**Reference input:** [`data/toy`](data/README.md), 21 handheld iPhone photos of a plush toy on a parquet floor ([journal 0002](journal/0002_toy-dataset.md)). The pipeline must handle captures like this.

Constraints:
- runs locally on a MacBook Pro (M3 Max, 64 GB, Apple GPU via MPS, no CUDA);
- uses **open models and open-source components**, reusing as much existing work as possible;
- ComfyUI orchestrates everything, and Claude drives it through comfy-mcp.

**Extension (not part of v1):** the pipeline suggests the camera angles to photograph next, to improve the model, and visualises them (next-best-view, NBV).

## Documents

| File | Contents |
|---|---|
| [report/](report/README.md) | **Project report** (December 2026), for sharing: the pipeline, examples and results |
| [01_roadmap.md](01_roadmap.md) | High-level path: architecture, design decisions, milestones, risks |
| [02_prototype_plan.md](02_prototype_plan.md) | Detailed execution plan for the first working prototype and how to iterate on it |
| [03_literature.md](03_literature.md) | Reading list: the math and machinery behind every stage, plus a suggested reading order |
| [04_plan_v2_recon_plus_generation.md](04_plan_v2_recon_plus_generation.md) | **Current main direction:** reconstruction + generation (UniForge3D), Mac feasibility, iterations v2.0–v2.4 |
| [06_plan_3dgs.md](06_plan_3dgs.md) | **Plan:** solving the problem with 3D Gaussian Splatting, as an appearance and camera-refinement layer on top of the generated mesh. S0/S1 (object splats with Brush) done in journal 0019; S2 (surfels fitted on the generated mesh) done in journal 0020, the best method so far; in ComfyUI as workflow v2.4 |
| [07_plan_nbv.md](07_plan_nbv.md) | **Plan (N0–N1 done, journals 0022–0023; in ComfyUI as workflow v2.5):** next-best-view suggestions on top of S2, shown as an uncertainty map, a "where to stand" map, previews of the photos to take and cameras in ComfyUI's 3D viewer |
| [bench/nbv/](bench/nbv/README.md) | **Next-best-view outputs** on four objects: uncertainty maps, where-to-stand maps, previews and instructions (journal 0022) |
| [05_benchmark_plan.md](05_benchmark_plan.md) | **Benchmark:** every approach scored on several real and synthetic objects, averaged; cached so reruns are fast |
| [bench/report/](bench/report/README.md) | **Benchmark report:** input photos, held-out photos vs every method's render, and views of every method's model, for each example |
| [bench/report_monuments/](bench/report_monuments/README.md) | **Report on our own sparse captures** (three monuments, 4–9 photos): the same views and metrics; the cameras are unreliable, see journal 0017 |
| [journal/](journal/README.md) | **One entry per iteration/experiment**, including failures, so we never repeat what we already tried |
| [data/](data/README.md) | Capture datasets (input photos) |
| [models/](models/README.md) | Result GLB per iteration, for side-by-side comparison |

## Repo layout

```
README.md, 01_roadmap.md … 05_benchmark_plan.md
journal/        experiment log (NNNN_slug.md, TEMPLATE.md, assets/)
data/<name>/    captures (input photos)
models/<name>/  result GLB per iteration
ysda3d/         pure-Python pipeline code (no ComfyUI imports)
comfy_nodes/    thin ComfyUI wrappers around ysda3d
workflows/      API-format and UI-format workflow JSON
scripts/        data sync, synthetic rendering, evaluation
tests/          unit tests
```

## Current state (2026-11-04)

- Comfy Desktop runs ComfyUI 0.39.2 at `127.0.0.1:8188`.
- comfy-cli and comfy-mcp work, so Claude can build, validate, run and inspect workflows.
- Models available: **Depth Anything 3 Base** (multi-view depth + camera poses; must load as **fp32** on MPS) and **BiRefNet** (background removal).
- A smoke test of DA3 multi-view runs in about 3 s for 2 views (`~/ComfyUI-Shared/claude-workflows/da3_multiview_smoke_fp32.api.json`).
