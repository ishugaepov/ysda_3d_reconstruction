# Photos → textured 3D model, in ComfyUI on a Mac

*Project report, December 2026. The code, the ComfyUI workflows and the full experiment journal are in this repository
([journal index](../journal/README.md)).*

**In short:** take a few dozen ordinary photos of an object from any angles. ComfyUI, running locally on a MacBook Pro (Apple M3 Max, no CUDA, open models only), then:
- turns them into a **complete 3D model of the object alone**, coloured from the photos;
- tells you **where to take the next photos** to improve it.

![photos vs model](img/toy_photos_vs_model.jpg)
*Top: six of the 21 phone photos of a toy. Bottom: the 3D model, rendered from the same cameras.*

## 1. What it does
- **Input:** ordinary photos taken from arbitrary angles, here 21 iPhone photos of a plush toy on a parquet floor, mixing the main and ultra-wide lenses. There's no turntable, no markers and no special lighting.
- **Outputs:**
  1. **A GLB model:** a closed mesh with colours from the photos, upright and centred, for any 3D viewer.
  2. **A Gaussian-splat file (`.ply`)** of the same object, for photo-realistic viewing.
  3. **Next-best-view suggestions:** a 3D scene with the suggested camera positions, a map of where to stand, previews of the photos to take, and written instructions.
- **Where it runs:** one ComfyUI workflow (`ysda_photos_to_3d_v2_5_nbv`) on the Mac's GPU, with open models only.
- **Time:** 13.5 minutes for the toy when the generation step is cached. The first run adds about 30 minutes of generation.

## 2. How it works
```
photos ─► A. masks ─► B. cameras ────────────────────────────────────┐
              │                                                      ▼
              └──► G. generation ─► G1. repair ─► F. fit to the photos ─► S. appearance fit ─► GLB + splat
                                                                              └──► N. next best views
```

| Stage | What it does | How | In the toy run |
|---|---|---|---|
| **A. Masks** | Separates the object from the background in every photo | BiRefNet, in ComfyUI | the yellow outline below |
| **B. Cameras** | Works out where each photo was taken from, and the lens | Depth Anything 3 (multi-view depth and poses), refined by COLMAP bundle adjustment | 17 of 21 photos registered; 4 rejected for too few matches |
| **G. Generation** | Builds a complete 3D shape with colours from 8 of the photos, including the parts nobody photographed | UniForge3D, a 2026 research model, which we ported to Apple GPUs | about 30 min for 8 views, cached on reruns |
| **G1. Repair** | Closes the holes left because the port skips the original's mesh clean-up, and caps the open bottom | our narrow-band remesh | 441,777 open mesh edges → 0 |
| **F. Fit** | Aligns the generated model with the photos' cameras and colours it from the photos wherever they see it | a 7-parameter silhouette fit, plus projection of the photos | outline overlap (IoU) 0.68 → 0.96; 72% of the surface coloured from photos |
| **S. Appearance fit** | Fits the model's appearance to the photos | inspired by 3D Gaussian Splatting, see below | 154 s |
| **N. Next best views** | Suggests the next photos to take | see below | about 1 min |

How S works:
- **Surfels:** about 0.66 M small flat Gaussians are placed on the model's surface.
- **What gets optimised,** until the renders reproduce the photos:
  - their colours, including how the colour changes with viewpoint;
  - small corrections to the shape;
  - small per-photo corrections to camera and exposure.
- **Implementation:** our own differentiable renderer, in PyTorch on the Apple GPU.

How N works:
- **Uncertainty:** it measures how well the photos pin down each part of the surface.
- **Candidates:** it tries about 300 camera positions around the object.
- **Selection:** it picks the photos that would add the most information while staying close enough to existing photos to be matched.

![pipeline stages on the toy](img/toy_stages.jpg)
*The toy through the stages:*
- *the generator's guess has the right shape, but cartoonish colours;*
- *fitting to the photos brings in the real colours and fur;*
- *the last panel shows how well each part of the surface is covered by the photos (green = well, yellow = weakly, magenta = never).*

The final model from all sides:

![final model](img/toy_model_views.jpg)

## 3. Where to take the next photos
After building the model, the workflow says what's missing and where to stand to get it. Here is the toy run, unedited:

> Surface (nearly) never photographed: 15% now, 8% after these 3 photos (10% is underneath or otherwise out of reach from above the floor: ignored).
>
> Your 17 photos were taken 30–73° above the horizontal (seen from the object's centre), from 1.5–3.0 object heights above the floor. Directions are as seen from your first photo (IMG_4505.jpeg): 'right' = to its right.
>
> #1: back-right (154° around from the front), 22° up, 1.2 object heights above the floor; nearest photo IMG_4512.jpeg (26° away), lower than it. Same distance as your photos. Sees 12% of the surface no photo has seen yet. Overlaps 40% with IMG_4512.jpeg.
>
> #2: back-right (147° around from the front), -2° up, 0.2 object heights above the floor; nearest photo IMG_4512.jpeg (50° away), lower than it. Same distance as your photos. Sees 23% of the surface no photo has seen yet. Overlaps 94% with #1 (take it after #1).
>
> #3: front (347° around from the front), 10° up, 0.7 object heights above the floor; nearest photo IMG_4505.jpeg (30° away), lower than it. Same distance as your photos. Sees 14% of the surface no photo has seen yet. Overlaps 33% with IMG_4505.jpeg.

In words: every photo was taken from well above the toy, so the lower sides were never seen. All three suggestions are low, and the second is reachable only through the first, so that the photos can still be matched to each other.

**Where to stand** (left) and **what each suggested photo would show** (right; magenta = not photographed yet):

<img src="img/toy_nbv_map.png" width="45%"> <img src="img/toy_nbv_previews.jpg" width="53%">

- **How to read the map:** the object is in the centre, seen from above, with the first photo at the top. The further out, the lower the camera; the bold ring is level with the object's centre.
- **What's on it:**
  - squares are your photos;
  - discs are candidate camera positions, coloured by how much they would add (magenta = most), and greyed if a photo there couldn't be matched to the others;
  - circled numbers are the suggestions.

**In ComfyUI's 3D viewer** the same suggestions appear as coloured camera frustums around the model, next to your photos' cameras:

![3D scene](img/toy_nbv_scene.jpg)

**One more case: a plant filmed from above** (CO3D video, 37 frames, all taken 55–75° above it).
- Most of the pot's walls were never photographed, which is the magenta below.
- The suggestions work their way down the side, to 42°, then 15°, then −13°, each reachable from the previous one.
- Unseen surface: 42% → 15%.

![plant uncertainty](img/plant_nbv_uncertainty.jpg)

<img src="img/plant_nbv_map.png" width="55%">

## 4. A monument: what's missing and where to go
An own capture: 4 photos of a seated statue in a park, taken about 120° apart from eye level. Three build the model; the fourth is held out to check it.
- **The hard case.** Photos this far apart can't be matched to each other, so COLMAP registers none of them. This example therefore runs through the benchmark, with Depth Anything 3's camera estimates; the ComfyUI workflow currently stops at its COLMAP step on such captures.
- **Orientation.** "Front" below means where the first photo (002) was taken, which happens to show the statue's back.

![the three photos](img/monument_photos.jpg)

**How well each part is seen** (green = well, yellow = weakly, magenta = never), now and after the three suggested photos:

![monument uncertainty](img/monument_uncertainty.jpg)

With three photos, 55% of the surface is (nearly) unseen. That includes the left side of the pedestal, the area under the figure's knees and the bench, and the tops of the hat and the pedestal. Another 14% is underneath and ignored.

**Where to stand** (left) and **what each suggested photo would show** (right; magenta = not photographed yet):

<img src="img/monument_nbv_map.png" width="45%"> <img src="img/monument_nbv_previews.jpg" width="53%">

**In ComfyUI's 3D viewer:** the three photos as dark camera frustums and the suggestions in colour, around the model coloured by uncertainty:

![monument 3D scene](img/monument_nbv_scene.jpg)

The written suggestions, unedited:

> Your photos fall into 3 groups that feature matching can't link (too far apart, too little shared view), so COLMAP can't put them in one model; the suggestions also close those gaps, in steps of about 30°. Groups left after the suggestions: 3.
>
> #1: back (200° around from the front), -3° up, 0.5 object heights above the floor; nearest photo 003 (27° away), about the same height as it. Same distance as your photos. Sees 12% of the surface no photo has seen yet. Overlaps 36% with 003. It steps into a gap between groups of your photos.
>
> #2: left (252° around from the front), -3° up, 0.5 object heights above the floor; nearest photo 003 (26° away), about the same height as it. Same distance as your photos. Sees 15% of the surface no photo has seen yet. Overlaps 41% with 003. It steps into a gap between groups of your photos.
>
> #3: front-right (25° around from the front), -10° up, 0.4 object heights above the floor; nearest photo 002 (28° away), about the same height as it. Same distance as your photos. Sees 5% of the surface no photo has seen yet. Overlaps 39% with 002. It steps into a gap between groups of your photos.

In words:
- Every suggestion stays at eye level, within about 30° of an existing photo so that it can be matched to it, and steps into one of the gaps.
- Together the three cut the unseen surface to 36%.
- They can't close gaps of 120°, though: each needs about three steps. Asking for six suggestions cuts the unseen surface to 29% and joins two of the three groups.

## 5. How good is it?
**How it's measured:**
- For each object, a few photos are **held out**. The model is built from the others, rendered from the held-out photos' cameras, and compared with them.
- Two numbers come out of that:
  - **photo match (PSNR):** in decibels, higher is better; +3 dB roughly halves the squared error;
  - **outline overlap (IoU):** from 0 to 1.
- On synthetic objects the true shape is known, so the **shape error** is measured too: the mean distance to the true surface, as a % of the object's size.

![held-out comparison](img/heldout.jpg)
*Held-out photos (left) against each approach's render from the same camera, with its photo match.*

Six objects (three real, three synthetic), averaged:

| Approach | Photo match (PSNR) | Outline (IoU) | Shape error (synthetic) |
|---|---|---|---|
| reconstruction only (classical: cameras + depth + carving) | 17.1 dB | 0.939 | 1.57% |
| generation only (UniForge3D's own colours) | 11.3 dB | 0.961 | 0.61% |
| generation fitted to the photos, photo colours (v2.3.1) | 18.0 dB | 0.961 | 0.61% |
| a plain 3D Gaussian splat of the photos (Brush) | 23.0 dB | 0.976 | 1.56% (mesh extracted from it) |
| **this pipeline, GLB (v2.4)** | **20.1 dB** | **0.978** | **0.51%** |
| **this pipeline, surfels / splat view (v2.4)** | **25.4 dB** | **0.984** | (same shape as the GLB) |

**What the table shows:**
- **The final model beats the earlier pipeline on every object:**
  - the surfels match held-out photos better than v2.3.1 on all 6 (median +6.9 dB);
  - so does the GLB (+2.5 dB).
- **Against the plain Gaussian splat:**
  - the surfels win on 5 of 6 objects (the exception is a shiny steel cup);
  - they keep the generator's complete shape, where the splat has none for unseen sides and thin parts.
- **On synthetic objects,** the surfels reach 28.8 dB, above even the true mesh coloured from the photos (27.0 dB).

The benchmark's full reports, with every object and approach: [bench/report/](../bench/report/README.md) and [bench/report_monuments/](../bench/report_monuments/README.md).

## 6. Running it
- **Hardware and host:** a Mac with Apple silicon and Comfy Desktop; tested on an M3 Max (64 GB) with ComfyUI 0.39.2 and PyTorch 2.12.
- **Nodes:** this repository's node pack, `comfy_nodes/ysda3d_nodes`, linked into ComfyUI's `custom_nodes`, plus `pycolmap` in ComfyUI's Python environment.
- **Models:**
  - BiRefNet and Depth Anything 3 Base (load DA3 as fp32);
  - UniForge3D's weights (27 GB) with DINOv3, run through our Mac port in `v2/uniforge_mac`, in its own environment.
- **Setup details:** journals [0001](../journal/0001_environment-setup.md), [0005](../journal/0005_v1-colmap-cameras.md), [0009](../journal/0009_v2-0-uniforge3d-on-mac.md) and [0011](../journal/0011_v2-comfyui-workflow.md). It's a research setup, and so far it has run on one machine.
- **The workflow:** [`workflows/photos_to_3d_v2_5_nbv.ui.json`](../workflows/photos_to_3d_v2_5_nbv.ui.json). To use it:
  1. Put the photos in a folder under ComfyUI's `input/`.
  2. Enter the folder name, and choose the 8 photos for the generator; the first is the front.
  3. Run.

## 7. Limitations
1. **Sparse captures with large gaps between photos** (fewer than about 10, far apart). COLMAP can't register them, so the ComfyUI workflow stops; the benchmark uses Depth Anything 3's camera estimates instead. Those are too inconsistent for the photo-based colouring, which comes out noisy; the generator's own colours can look better. Better cameras for few photos is the next step, and the next-best-view suggestions (§4) show how to close the gaps.
2. **Parts no photo sees,** such as the underside, keep the generator's shape and colours, which are a guess. The uncertainty map shows exactly where.
3. **The GLB** has per-vertex colours (no texture image yet) and no view dependence. It's about 5 dB behind the surfel view on held-out photos.
4. **Generation** takes about 30 minutes for 8 views.
5. **Next-best-view** is checked visually and against the model's own uncertainty. The real test is still to come: whether following the suggestions improves the model faster than other strategies, in simulated captures and in a live session.
6. **Licences:** UniForge3D's weights and the CO3D data are for non-commercial use only (below).

## 8. Credits and licences
| Component | Role | Licence |
|---|---|---|
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | host application | GPL-3.0 |
| BiRefNet | background removal | MIT |
| Depth Anything 3 (Base) | depth and initial cameras | Apache-2.0 |
| COLMAP / pycolmap | bundle adjustment | BSD |
| UniForge3D (W. Chen et al., 2026) | 3D generation | weights CC BY-NC 4.0 |
| Brush | the plain-splat baseline in §5 only | Apache-2.0 |
| CO3D (Meta AI) | the cup and plant videos | CC BY-NC 4.0 |
| Google Scanned Objects (Google) | the synthetic objects | CC BY 4.0 |
| the toy and the monuments | own photos | — |

## 9. Further reading
- **How the pipeline came together:** [journal 0014](../journal/0014_summary-v2-3-1-pipeline.md) (summary of v2.3.1); the plans for [reconstruction + generation](../04_plan_v2_recon_plus_generation.md), [3D Gaussian Splatting](../06_plan_3dgs.md) and [next-best-view](../07_plan_nbv.md).
- **The benchmark:** [plan](../05_benchmark_plan.md) and [journal 0016](../journal/0016_benchmark-v1-six-objects.md).
- **The appearance fit (S2):** [journal 0020](../journal/0020_3dgs-s2-surfels-on-generated-mesh.md).
- **Next-best-view:** journals [0021](../journal/0021_plan-next-best-view.md)–[0023](../journal/0023_nbv-n1-comfyui-bridging.md), and the outputs on four objects in [bench/nbv/](../bench/nbv/README.md).

*Figures: `scripts/make_report.py`, from the ComfyUI run of 2026-12-10 (run id in `img/run.json`) and the benchmark's caches.*
