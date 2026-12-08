# 0021 — Plan: next-best-view suggestions, with visualisation

- **Date:** 2026-12-08
- **Status:** proposal written, for review: [07_plan_nbv.md](../07_plan_nbv.md)
- **Stage(s):** planning (stage E, the NBV extension); a throwaway prototype on the toy
- **Builds on:** #0020 (S2 surfels), #0017 (sparse captures), the earlier sketches in 02 §4 and 04 v2.4

## Question
How should the pipeline suggest the next photos to take, and how should it show them?

## What was done
- A plan ([07_plan_nbv.md](../07_plan_nbv.md)) built on S2:
  - per-surfel uncertainty from how much each photo constrains the surfel's colour, and from which directions (closed form, from the S2 renderer);
  - candidate cameras on the upright hemisphere;
  - expected information gain, with a constraint that new photos stay registrable;
  - greedy selection;
  - four visual outputs plus instructions;
  - a ComfyUI node / workflow v2.5;
  - evaluation by simulated capture (synthetic and real) and a live session.
- A prototype on the toy's S2 fit (14 photos), outside the pipeline, made the plan's pictures: `assets/0021_nbv_*`.

## Prototype results (toy)
- **Unseen surface.** 23% of the surface is nearly unseen (posterior std > 0.8 of the prior): the lower sides near the floor, under the feet, between the right fin and the body.
- **Where the photos are.** All 14 were taken from 30–72° above the floor.
- **The three suggestions**, all low:

  | rank | where | height | nearest photo (angle away) | registrable |
  |---|---|---|---|---|
  | 1 | behind and to the right (154°) | 22° | IMG_4512 (27°) | 0.34 |
  | 2 | front (347°) | 10° | IMG_4505 (29°) | 0.35 |
  | 3 | behind and to the left (197°) | 8° | IMG_4513 (23°) | 0.93 |

- **Effect.** Together they bring the unseen share to 19%; the rest is mostly the underside.
- **Cost.** Under a minute: one render per photo and per candidate (269 candidates).
- **A calibration lesson.** Measuring observation by squared pixel shares (the textbook Fisher diagonal) made 99.9% of the surface look unseen, since about four surfels share each pixel. Pixel area per surfel is the right unit.

## Next
Review of the plan; then N0–N3 as laid out in its §6, with your input:
- the constraints (maximum camera height for large objects, excluded sectors);
- a capture session following the suggestions.
