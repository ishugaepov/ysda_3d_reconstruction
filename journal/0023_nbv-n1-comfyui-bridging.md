# 0023 — NBV step N1: in ComfyUI (workflow v2.5), no height limit, underneath ignored, bridging

- **Date:** 2026-12-09
- **Status:** done, tested offline; the live ComfyUI run needs a Desktop restart
- **Stage(s):** E (next-best-view), step N1 of [07_plan_nbv.md](../07_plan_nbv.md)
- **Builds on:** #0022 (N0)

## Decisions (from the review)
- **Show every next best view, with no height limit.** Candidates now cover the whole sphere above the floor, up to 85° (nearly straight down).
- **Turning the object over is out of scope; anything underneath is ignored.**

## What changed in `ysda3d/nbv.py`
- **Ignored surface.** A surfel counts only if some candidate camera sees it at least 15° off the surface; a grazing view says nothing about its colour.
  - The rest is the underside and anything hidden under the object (the bottoms of the feet): 7–17% of the surface on the examples below.
  - It is drawn grey, never counts as unseen, and never adds to a gain.
- **Photo groups.** Which of the existing photos feature matching can link together.
  - From COLMAP's outcome when it is known: every photo COLMAP registered is in one model, as on all dense examples and always in ComfyUI, where the COLMAP node drops unregistered photos.
  - Otherwise (the DA3 fallback, #0017), a geometric test: two photos are linked if either sees ≥ 10% of its visible surface in the other from within 45°.
  - Calibrated on the benchmark, the test reproduces COLMAP's outcome on all eight examples: one group for every capture it registered (toy, cup, plant, sofa, shoe), and 2–3 groups for the monuments, where it failed.
  - A stricter test (30°, 30%) gave the dense captures 2–4 false groups.
  - New suggestions keep the strict 30° / 30% registrability as a safety margin.
- **Bridging** switches on automatically when the photos fall into more than one group.
  - A candidate's score adds its progress towards another group, in 30° steps (capped at 1), or 1 if it links two groups.
  - The instructions say when a suggestion bridges, and how many groups are left.
- **Spreading** is optional (`spread_deg`) and off by default.
  - On the plant, spreading the three picks 45° apart (left, right, back) leaves 21% of the surface unseen, against 15% for the plain greedy chain down the left side.
  - So by the model's own measure the chain wins. N2 will check this against image quality.

## Results (3 suggestions each; report: [bench/nbv/](../bench/nbv/README.md))
| example | photos | groups | ignored | unseen now → after | suggestions |
|---|---|---|---|---|---|
| toy | 14 | 1 | 10% | 15% → **9%** | back-right 22°; back-right −2° (through #1); front 10° |
| CO3D plant | 37 | 1 | 7% | 42% → **15%** | left 42° → 15° → −13° (a chain) |
| GSO shoe | 20 | 1 | 17% | 8% → **5%** | back −1°; back-right −6° (through #1); front-left −1° |
| monument 616 | 3 | **3** | 14% | 55% → **36%** | back, left and front-right, all at eye level, each stepping into a gap between photos |

- The monument's suggestions moved from low views of the pedestal (N0) to eye-level views in the gaps: the bridging.
- Three photos can't close two gaps of 120°+, so all 3 groups remain. More suggestions would close them.

## ComfyUI
- **YSDA Fit Surfels To Photos (S2)** has a new 5th output, `surfels`: the fit, mesh, corrected cameras, masks, photo names and upright frame. Node F's `fit` now carries the photo names.
- **New node "YSDA Next Best Views (NBV)".**
  - Widgets: suggestions (3), spread_deg (0), bridging (auto).
  - Outputs:
    - **scene** (MESH, for Save 3D Model): the model by uncertainty, your photos as dark frustums, the suggestions in red/orange/gold, the floor;
    - **where_to_stand**, **previews** and **uncertainty** (IMAGE);
    - **instructions** (STRING).
  - It runs outside inference mode on cloned inputs (journal 0012).
  - Tested offline under `torch.inference_mode()` on the toy's S2 fit: 64 s, same suggestions as the script, a 44 MB GLB.
- **Workflow v2.5** (`scripts/make_workflow.py --v25`) is v2.4 plus group N. It's installed in Comfy Desktop's workflow list as `ysda_photos_to_3d_v2_5_nbv`.
- **Tests:** 4 unit tests pass (`tests/test_nbv.py`): pixel shares, the gain formula, the ignored underneath, and bridging into the gaps between two groups.

## Next
- **N2, simulated capture:** start from 6 photos and add 3 at a time, chosen by NBV, NBV-spread, random, evenly spread or coverage-only. Measure held-out quality against the number of photos, on synthetic objects (rendered at the chosen views) and on real captures (chosen from unused photos).
- **N3:** a live capture session.
- **Live check in ComfyUI:** run workflow v2.5 once Desktop has restarted.
