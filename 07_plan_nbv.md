# 07 — Plan: next-best-view suggestions, with visualisation

*Draft for review, 2026-12-08. A proposal. The pictures below come from a throwaway prototype run on the toy's S2 fit
([journal 0020](journal/0020_3dgs-s2-surfels-on-generated-mesh.md)); nothing is in the pipeline yet. It builds on the
earlier NBV sketches ([02_prototype_plan.md](02_prototype_plan.md) §4, [04 plan](04_plan_v2_recon_plus_generation.md)
v2.4, [06_plan_3dgs.md](06_plan_3dgs.md) §3.4).*

> **Status, 2026-12-09 (later):** N1 is done ([journal 0023](journal/0023_nbv-n1-comfyui-bridging.md)).
> - NBV is a ComfyUI node in workflow v2.5.
> - Decisions from the review: no height limit; anything underneath is ignored (grey); turning the object over is out of scope.
> - Photo groups come from COLMAP's outcome or a calibrated test, and bridging switches on for sparse captures.
> - Next: N2 (simulated capture) and N3 (live session).
>
> **Status, 2026-12-09:** N0 is done ([journal 0022](journal/0022_nbv-n0-module-and-visuals.md)).
> - `ysda3d/nbv.py` produces all visual outputs on four objects (report: [bench/nbv/](bench/nbv/README.md)).
> - The uncertainty maps find what each capture missed, e.g. the plant's pot walls in a video shot from above.
> - Two things to add in N1: a bridging term for sparse captures, and an option to spread suggestions around the object.

## 0. Summary
- **Goal.** After a capture, the pipeline says where to take the next few photos so the model improves the most, and it shows this four ways:
  - on the model;
  - on a top-down map of the space around the object;
  - as previews of the photos to take;
  - as cameras in ComfyUI's 3D viewer.
- **Why now.** S2 gives NBV what it needs:
  - a model registered to the real cameras;
  - a renderer that measures exactly how much each photo constrains each piece of surface;
  - the generated mesh, which can predict views of parts nobody photographed.
- **How:**
  1. **Uncertainty per piece of surface** (surfel): how strongly the photos pin down its colour, and from which directions. It comes in closed form from one render per photo. The generator's guess counts as a weak prior.
  2. **Candidate cameras** on the upright hemisphere around the object, with the distance and lens of your photos, above the floor and within reach.
  3. **Score:** the expected information gain. A constraint requires each new photo to overlap enough with existing ones that it can be registered (COLMAP needs ≲ 30° of viewpoint change; that's what failed on the monuments, #0017).
  4. **Greedy selection** of 3–5 views. The objective is submodular, so greedy is near-optimal.
  5. **Visual outputs** plus text instructions relative to your own photos.
- **Prototype on the toy** (14 photos):
  - 23% of the surface is nearly unseen: the lower sides near the floor, under the feet, between the right fin and the body.
  - All 14 photos were taken from 30–72° above the floor. The three suggestions are low (8–22°): behind and to the right, at the front, and behind and to the left.
  - They bring the unseen share down to 19%. Most of the rest is the underside, which no camera above the floor can see.
  - It runs in under a minute.
- **Validation:** "simulated capture", on synthetic objects (we can render any view) and on real captures (choosing among unused photos). It's compared against random and evenly spread views, then tested in a real capture session that follows the suggestions.
- **Effort:** about 3–4 days in N0–N3 (§6). Your input: one capture session, plus decisions on the constraints (§1).

## 1. What NBV has to do here
- **A person with a phone, not a robot.**
  - Suggestions must be easy to follow ("where you took IMG_4512, but crouch down to near the floor").
  - They must tolerate imprecise execution: a suggestion is a region, not an exact pose.
- **Physical limits:**
  - no camera below the floor;
  - reachable heights (about 2 m for a monument);
  - a distance similar to your photos, so resolution matches; closer detail views are optional.
  - The underside can only be seen by turning the object over: a separate suggestion, out of scope for now.
- **Keep the capture registrable.** A new photo must share enough of its view with existing ones for feature matching. On sparse captures this matters more than anything: COLMAP registered 0–3 of the monument photos.
- **Prioritise what the deliverable needs:** surfaces whose colour is the generator's guess, or was only seen poorly (grazing angle, low resolution, one view only).

## 2. What we already have
| Ingredient | Where | Used for |
|---|---|---|
| Upright frame: floor up, first photo = front | `recon.upright_frame` | candidate hemisphere; instructions |
| Complete registered mesh (generated, repaired, S2-warped) | nodes G, F, S | visibility from any camera; previews of unseen parts |
| S2 surfels and their z-buffer-gated renderer | `ysda3d/surfels.py` | information per surfel per photo; previews |
| Cameras of your photos (COLMAP or DA3, S2-corrected) | nodes B, S | where your photos are; overlap |
| Synthetic objects we can render from anywhere | `ysda3d/synth.py`, benchmark | simulated capture (evaluation) |
| ComfyUI's 3D viewer (GLB with vertex colours) and image previews | ComfyUI | visual outputs |

## 3. Method
### 3.1 How well is each piece of surface known?
- **Per photo.** The S2 renderer blends surfel colours per pixel with weights $w_{ip}$, and its alpha is $\alpha_p$. For photo $j$ and surfel $i$:
  - $f_{ij}=\sum_p m_p\,\alpha_p\,w_{ip}/\sum_k w_{kp}$ is how many of the photo's pixels show this surfel, with $m_p$ the photo's object mask;
  - $d_{ij}$ is the direction it's seen from.
- **Information per surfel:** a 4×4 matrix $M_i=\sum_j f_{ij}\,y_{ij}y_{ij}^\top$ with $y=(1,\ \beta\,d)$.
  - The constant component is the colour itself.
  - The direction part ($\beta=0.5$) rewards seeing a surface from new angles. That helps view-dependent appearance (the cup's steel, #0020) and constrains its shape.
- **Prior and posterior.**
  - The generator's guess counts as half a typical single observation: precision $\lambda$.
  - The posterior covariance is $(M_i+\lambda I)^{-1}$.
  - Shown is $u_i=\sqrt{\lambda\,[(M_i+\lambda I)^{-1}]_{00}}$: the colour's posterior std relative to the prior. 1 means never seen; it falls with every good observation.
- This is a Laplace (Gauss–Newton) approximation of the posterior, as in FisherRF and Bayes' Rays. It's in closed form because the S2 render is linear in the colours: one forward render per photo, no gradients.
- **Geometry** is covered only indirectly: an unseen surfel's shape is as unknown as its colour. A direct geometry term is an option for later (§3.6).
- The prototype's first version used squared pixel shares (the textbook Fisher diagonal). That made every surfel look unseen, because the diagonal ignores that about four surfels share each pixel. Pixel area is the right unit here.

### 3.2 Candidate views
- **Directions:** about 270, evenly spread over the upright hemisphere (a Fibonacci lattice), from 5° to 80° above the floor.
- **Distance and lens:** the median of your photos. Every candidate looks at the object's centre.
- **Constraints:**
  - above the floor;
  - height ≤ $h_{max}$ (default: 1.25 × your highest photo; set it for large objects);
  - optional excluded sectors, such as a wall behind the object.
- **Optional:** a second ring at 0.6× the distance, for detail.

### 3.3 Score and selection
- **Expected gain** of a candidate $v$, from rendering it with the model's own alpha as the expected mask:
  $G(v)=\sum_i \log\!\big(1+f_{iv}\,y_{iv}^\top(M_i+\lambda I)^{-1}y_{iv}\big)$.
  This is the log-determinant gain, exact through the matrix determinant lemma, since one photo sees a surfel from one direction.
- **Registrability** $R(v)$: the share of $v$'s visible surface that an existing photo sees from within 30°. Candidates need $R\ge0.3$; the map greys out the others.
- **Optional bridging bonus** for sparse captures: candidates that overlap two existing photos which don't overlap each other. They connect COLMAP's view graph, which is exactly the monuments' failure.
- **Greedy:** pick the best candidate, add its information to the $M_i$ (rank-1 updates), repeat $k$ times.
  - Log-det gains are monotone submodular, so greedy is within $(1-1/e)$ of the best set (Nemhauser et al. 1978; Krause & Golovin 2014).
  - Each next pick avoids re-covering what the previous one sees.

### 3.4 The visual outputs (pictures from the prototype on the toy)
1. **Uncertainty map on the model.** Green = well photographed, yellow = weakly, magenta = never seen (the generator's guess). Shown now, and after the suggested photos.

   ![uncertainty](journal/assets/0021_nbv_uncertainty.jpg)

2. **"Where to stand" map.**
   - The hemisphere around the object seen from above: front (your first photo) at the top. Distance from the centre shows how low the camera is: the rim is floor level, the centre straight down.
   - Your photos are squares. Candidates are discs coloured by expected gain, greyed if they wouldn't register. Suggestions are circled and numbered.
   - Here: your photos are all from 30–72°, and the gain is near the floor, mostly behind the toy.

   ![where to stand](journal/assets/0021_nbv_where_to_stand.png)

3. **Previews of the suggested photos.** What each would show (the S2 render), with the parts not photographed yet in magenta: here the lower sides and the back of the fins.

   ![previews](journal/assets/0021_nbv_previews.jpg)

4. **3D scene for ComfyUI's viewer**, one GLB you can orbit:
   - the model, coloured by uncertainty;
   - your photos as dark camera frustums (with a small triangle marking "up");
   - the suggestions as red, orange and gold frustums;
   - a grey disc for the floor.

   ![scene](journal/assets/0021_nbv_scene.jpg)

5. **Instructions**, per suggestion, relative to your photos. For example, from the prototype:
   - **#1:** where you took IMG_4512 (behind and to the right), but crouch to about 20° above the floor; IMG_4512 was taken from about 50°. Same distance.
   - **#2:** in front, below IMG_4505 (your first photo), about 10° above the floor.
   - **#3:** behind and to the left, below IMG_4513 and IMG_4514, nearly at floor level (8°).

   Each also gets the share of the unseen surface it covers, and the share of the hemisphere's gain left after it.

### 3.5 The capture loop
1. Take the suggested photos and add them to the input folder.
2. Re-run the workflow:
   - COLMAP re-runs with all photos (2–4 min);
   - UniForge3D is cached while its input views stay the same;
   - F + S2 + NBV take about 6 min.
3. Look at the new suggestions and the shrinking magenta; stop when the map is green where it matters.
- **Later:**
  - register new photos incrementally against the S2 model (a pose from the render, then photometric refinement) instead of re-running COLMAP;
  - re-run generation only when new photos show that the generator got a part wrong.

### 3.6 Options for later
- **Geometry uncertainty.** A Hutchinson estimate of the Fisher diagonal for S2's offsets and lattice: a few random backward passes per candidate, about 1 min in total. It rewards silhouette views of unseen parts.
- **The generator's own uncertainty.** UniForge3D with 2–3 seeds: where they disagree, the generator is guessing (+15–35 min per seed). Or UniForge3D's per-voxel routing support (04 plan), which says which input views it used for each region.
- **Turning the object over,** when the underside matters. This needs two captures merged.

## 4. In ComfyUI
- **Node "YSDA Next Best Views (NBV)".**
  - Input: a new `surfels` output of the S2 node (the fit, cameras, upright frame).
  - Widgets: number of suggestions (3), maximum height, minimum elevation, detail ring on/off.
  - Outputs:
    - **scene** (MESH): Save 3D Model shows it in the viewer;
    - **uncertainty model** (MESH);
    - **where-to-stand map** and **previews** (IMAGE);
    - **instructions** (STRING).
- **Workflow v2.5** = v2.4 + group N.
- Everything is computed from the S2 fit in about a minute, so the suggestions update on every run.

## 5. Evaluation
- **E1, simulated capture on synthetic objects** (GSO sofa, mug, shoe, plus two more):
  - Start from 6 views, with the generator run on only those 6.
  - Then 3 rounds of +3 views, chosen by:
    - **NBV**;
    - **random**;
    - **evenly spread** (farthest from existing directions, the usual "go around the object" advice);
    - **coverage only** (unseen area, without the direction term).
  - Chosen views are rendered with `synth.py` (true cameras), then S2 is refitted.
  - Scoring uses a fixed held-out set (the side ring and the low views).
  - Metrics: held-out PSNR / IoU against the number of photos, and the photos needed to reach 95% of the full capture's quality.
- **E2, simulated capture on real photos** (toy: 21 photos; CO3D cup and plant: 40 frames): start from 6 and choose among the unused photos, whose cameras are known. Same strategies, fixed held-out photos.
- **E3, live.** You photograph the toy (or a monument) following the suggestions; this is compared against the same number of extra photos you'd choose yourself.
- **Budget:** an S2 refit takes about 4 min per round. E1 is about 3 h of compute (overnight); E2 about 2 h.
- **Expected:**
  - NBV ≥ evenly spread > random, most clearly when the start leaves a side or a height band unseen (like the toy's low views) and on asymmetric objects.
  - On sparse captures, registrability and bridging matter most.

## 6. Iterations, effort, decision points
| Step | What | Estimate | Done when |
|---|---|---|---|
| **N0** | `ysda3d/nbv.py`: uncertainty from S2, the visual outputs (prototype → module) | ½ day | toy + 2 more objects look right — **done** (#0022, 4 objects) |
| **N1** | Candidates, gain, registrability, greedy; ComfyUI node + workflow v2.5 | 1 day | suggestions and visuals in ComfyUI — **done** (#0023; tested offline) |
| **N2** | Simulated capture (E1, E2); compare strategies; tune β, λ, overlap | 1–2 days, mostly compute | NBV needs fewer photos than random and evenly spread to reach the target |
| **N3** | Live capture loop with you (E3) | ½ day + your session | following the suggestions beats your own choice of extra photos |
| N4 (optional) | Geometry / generator uncertainty; incremental registration of new photos | 1–2 days | |

**Decision after N2:** if NBV doesn't beat "evenly spread", ship the visual outputs (uncertainty map, where-to-stand map, previews) with the simpler coverage-based suggestions. The visual outputs are useful on their own.

## 7. Risks and open questions
1. **Geometry.** The measure is about colour, so wrong geometry in unseen parts is covered only indirectly. Remedy: N4 options.
2. **Scale.** COLMAP's frame has no metric scale, so instructions are relative to your photos: angles, "same distance as IMG_4512", heights in object heights.
3. **Registering new photos.** Re-running COLMAP can still fail on sparse captures; the registrability constraint and the bridging bonus aim to prevent it.
4. **The underside** can't be seen from above the floor. The map shows it; fixing it needs a turn-over and a merge of two captures.
5. **Shiny surfaces.** The direction term could pull suggestions to many angles of one shiny spot; β limits it, and N2 tunes it.
6. **Imprecise execution.** The gain landscape is smooth (broad coloured regions on the map), so nearby positions are nearly as good.
7. **Unreliable cameras** (the monuments, camera check 0.5–0.7). The uncertainty map is then less trustworthy, and suggestions that bridge your photos are the most useful output.

## 8. References
- C. Connolly — *The Determination of Next Best Views*, ICRA 1985.
- W. Scott, G. Roth, J.-F. Rivest — *View Planning for Automated Three-Dimensional Object Reconstruction and Inspection*, ACM Computing Surveys 2003.
- S. Isler, R. Sabzevari, J. Delmerico, D. Scaramuzza — *An Information Gain Formulation for Active Volumetric 3D Reconstruction*, ICRA 2016.
- G. Nemhauser, L. Wolsey, M. Fisher — *An Analysis of Approximations for Maximizing Submodular Set Functions*, Math. Programming 1978; A. Krause, D. Golovin — *Submodular Function Maximization*, 2014.
- W. Jiang, B. Lei, K. Daniilidis — *FisherRF: Active View Selection and Uncertainty Quantification for Radiance Fields using Fisher Information*, ECCV 2024.
- X. Pan et al. — *ActiveNeRF*, ECCV 2022; L. Goli et al. — *Bayes' Rays: Uncertainty Quantification for Neural Radiance Fields*, CVPR 2024.
- M. Hutchinson — *A Stochastic Estimator of the Trace of the Influence Matrix*, 1989 (for the optional geometry term).
- Product references: Apple Object Capture's and RealityScan's capture guides.
