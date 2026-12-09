# 0022 — NBV step N0: the next-best-view module and its visual outputs

- **Date:** 2026-12-09
- **Status:** done
- **Stage(s):** E (next-best-view), step N0 of [07_plan_nbv.md](../07_plan_nbv.md)
- **Builds on:** #0021 (plan and prototype), #0020 (S2)

## Question
Does the prototype's method, turned into a module, give sensible uncertainty maps and suggestions on objects other than the toy? The test set:
- a dense video shot from above (the CO3D plant);
- a synthetic object (the GSO shoe);
- a sparse capture (monument 616, 3 photos).

## What was built
- **`ysda3d/nbv.py`**, working from an S2 fit (#0020):
  - `observe`: how many pixels of a view show each surfel.
  - `information` / `uncertainty`: a 4×4 information matrix per surfel, covering colour plus viewing direction.
  - `candidates`: a sphere at the photos' distance and lens, above the floor and below a height limit.
  - `suggest`: greedy expected information gain, with registrability (≥ 30% of the view shared within 30° with a photo or an earlier suggestion).
  - `instructions`, plus four visual outputs:
    - the uncertainty map, now and after the suggestions;
    - the "where to stand" map;
    - previews with the unseen parts in magenta;
    - a 3D scene (model, camera frustums, floor) as one vertex-coloured mesh.
- **No second renderer.**
  - With every surfel colour at 0.5 and view dependence off, the gradient of the summed (masked) render with respect to surfel *i*'s colour is exactly σ′(0)·Σₚ mₚαₚwᵢₚ/Σwₚ.
  - So one backward pass through the unchanged `surfels.render` gives every surfel's pixel share.
  - `surfels.py` is untouched, so the S2 caches stay valid.
- **`scripts/nbv_report.py`** runs it on benchmark examples. Report: [bench/nbv/](../bench/nbv/README.md). The 3D scenes go to `~/ComfyUI-Shared/input/3d/ysda_bench/<example>/nbv_scene.glb`; ComfyUI's loader reads all four (29–42 MB, with colours).
- **`tests/test_nbv.py`**: the repo's first unit tests (3, on a small synthetic sphere, CPU, 7 s).
  - The pixel shares add up to the image's alpha.
  - The gain formula equals the log-determinant increase.
  - A sphere photographed only from the front is fully uncertain at the back, and NBV picks the back; with the default limit the pick is registrable.

## Results (3 suggestions each)
| example | photos | photos' heights (angle from the centre) | unseen now | unseen after | suggestions | time |
|---|---|---|---|---|---|---|
| toy | 14 | 30–72° | 23.5% | 17.6% | back-right 22°; back-right −2° (just above the floor, through #1); front 10° | 61 s |
| CO3D plant | 37 | 55–75° | **46.1%** | 21.4% | left 42° → 15° (through #1) → −13° (through #2) | 149 s |
| GSO shoe | 20 | 24–75° | 23.3% | 18.8% | back −1°; back-right −6° (through #1); front-left −1° | 68 s |
| monument 616 | 3 | −1–3° (eye level) | 60.7% | 40.4% | back-left −17°; back-left −31° (through #1); front-right −10° | 47 s |

"Unseen" means the posterior std of the surface colour is above 0.8 of the prior's.

## Findings
1. **The uncertainty maps show what each capture missed:**
   - toy: the low sides and under the feet;
   - plant: the pot's walls, most of its surface, since the video was shot entirely from 55–75° above;
   - shoe: the low sides, the same views the benchmark holds out as "low views";
   - monument: the pedestal, and the sides between the three photos.
2. **Registrability shapes the suggestions into chains.** No existing photo is within 30° of the most valuable views, so the picks step towards them. On the plant: 42° → 15° → −13° down one side, each reachable through the previous one. In effect: "work your way down in steps".
3. **On sparse captures with big gaps, the suggestions stay near the photos.** Monument 616's photos are 120–135° apart. The candidates in the gaps can't be registered (greyed on the map), so the picks are lower views next to existing photos, mostly of the pedestal. Closing the gaps needs the plan's "bridging" term: views that connect two photos, about 30° apart.
4. **Concentration on one side.** Greedy with chaining can spend all its picks on one side (the plant's left), while the right and back walls are just as unseen. For 3 photos, a lower ring around the object might be the better advice. N2 should decide this, chaining against spreading.
5. **Cost:** 47–149 s per object, most of it one render per candidate (270–330 candidates at half resolution).

## Next
- **N1:**
  - ComfyUI: the S2 node gets a `surfels` output, plus a node "YSDA Next Best Views" and workflow v2.5.
  - In nbv.py: the bridging term for sparse captures and an option to spread suggestions around the object.
- **N2:** simulated capture (synthetic + real pool), comparing NBV, NBV-spread, random, evenly spread and coverage-only.
- **N3:** a live capture session.
