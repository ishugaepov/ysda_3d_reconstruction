# 06 — Plan: solving the problem with 3D Gaussian Splatting (3DGS)

*Written 2026-11-25 as a proposal. It builds on what the benchmark measured ([05_benchmark_plan.md](05_benchmark_plan.md),
journals 0016–0017) and on what is already available on this Mac.*

> **Status, 2026-12-04:** S0 and S1 are done ([journal 0019](journal/0019_3dgs-s1-object-splats.md)).
> - The object splat is the best method so far on held-out photos: full-mask PSNR 23.0 vs 18.0 for v2.3.1, better on 5 of 6 examples.
> - Most of that lead comes from covering the outline. On covered pixels it's a median +1.0 dB.
> - Generation still wins on geometry (Chamfer 0.61 vs 1.56%), unseen sides and thin parts, and splats fail on the sparse monuments.
> - **Decision: go to S2**, with the S1 splat as the appearance level to approach.
>
> **Status, 2026-12-04 (later):** S2 is done ([journal 0020](journal/0020_3dgs-s2-surfels-on-generated-mesh.md)) and passes its test.
> - Held-out PSNR 25.4 dB against 18.0 for v2.3.1 (wins 6 of 6) and 23.0 for the S1 splat (better on 5 of 6), IoU 0.984.
> - The GLB form gains 2.5 dB and is the best mesh on all nine examples, the monuments included.
> - In ComfyUI it's group S of workflow v2.4. Next: S3, cameras for sparse captures.

## 0. Summary
- **What 3DGS is.** A photoreal 3D representation made of a few hundred thousand to a few million coloured, semi-transparent 3D Gaussians. They are optimised by gradient descent until their renders match calibrated photos, and they render in real time.
- **What it is good at** is exactly our current weak spot: appearance fidelity (fur, fine texture, sheen) and pixel-accurate agreement with the photos, edges included.
- **What it is bad at** is exactly what the current pipeline already solves:
  - it needs accurate cameras and many photos;
  - it cannot invent parts nobody photographed;
  - its geometry is soft, so a mesh takes an extra step.
- **Proposal:** use 3DGS as the **appearance and refinement layer** of the current pipeline, not as a replacement. Three tracks:
  1. **S1, object splats from dense captures (baseline, "3DGS alone").**
     - Masks + COLMAP cameras (both exist) → an object-only splat trained with **Brush**: Apache-2.0, a native Apple Silicon build, trains from COLMAP data on transparent images.
     - Then a mesh from the splat. The splat itself can already be viewed in ComfyUI.
  2. **S2, Gaussians on the generated mesh (recommended main line).**
     - Gaussians are placed on the registered UniForge3D mesh and optimised against the photos, together with **per-photo camera corrections** and exposure.
     - Parts no photo sees keep the generator's colours.
     - Complete like v2.3.1, photoreal like 3DGS. The photometric fit also absorbs the camera errors that hurt the monuments (#0017).
  3. **S3, sparse and pose-free captures (exploratory).** 2–8 photos: S2 started from DA3 cameras, or pose-free splatting methods.
- **First step (S0, about half a day):** install Brush, train the toy from our COLMAP cameras + RGBA photos, look at it in ComfyUI, and add a `splat_*` method to the benchmark. The decision point is after S1.

## 1. 3DGS in brief
*Kerbl, Kopanas, Leimkühler, Drettakis, SIGGRAPH 2023.*

### 1.1 Representation
A scene is a set of $N$ Gaussians. Gaussian $i$ has:
- a mean $\mu_i \in \mathbb{R}^3$;
- a covariance $\Sigma_i = R_i S_i S_i^\top R_i^\top$, with $R_i$ from a unit quaternion and $S_i = \mathrm{diag}(s_i)$ (this parametrisation keeps $\Sigma_i$ positive semi-definite during optimisation);
- an opacity $\alpha_i \in (0,1)$, a sigmoid of a free parameter;
- a colour $c_i(\mathbf d)$ that depends on the viewing direction $\mathbf d$: spherical harmonics up to degree 3, i.e. 16 coefficients per channel.

That is 59 numbers per Gaussian. A typical object has 0.2–2 M Gaussians.

### 1.2 Rendering (splatting)
- **Projection** to camera $(W, t)$: the mean maps to $\mu' = \pi(W\mu + t)$.
- **Image-space covariance** from the local affine (EWA) approximation, with $J$ the Jacobian of the perspective projection at the Gaussian's centre (Zwicker et al., *EWA Splatting*, 2002):

  $$\Sigma' = J\,W\,\Sigma\,W^\top J^\top$$

- **Compositing:** every pixel $x$ blends the Gaussians covering it front to back,

  $$C(x)=\sum_i c_i\,\alpha_i G_i(x)\prod_{j<i}\bigl(1-\alpha_j G_j(x)\bigr), \qquad G_i(x)=e^{-\frac12 (x-\mu'_i)^\top \Sigma'^{-1}_i (x-\mu'_i)}.$$

  The same sum with $c_i \to 1$ gives the pixel's opacity (alpha), and with $c_i \to$ depth gives a depth map.
- This is the volume-rendering integral (as in NeRF), but over explicit primitives instead of an MLP sampled along rays.
- **Why it's fast:** the image is split into 16×16 tiles, each Gaussian is listed in the tiles its 3σ ellipse touches, one radix sort orders them by (tile, depth), and each tile composites its list with early termination.

### 1.3 Optimisation
- **Initialisation:** one Gaussian per SfM point, scaled by the distance to its neighbours.
- **Each step:** render a training view and minimise $\mathcal L = (1-\lambda)\,L_1 + \lambda\,\text{D-SSIM}$ with $\lambda = 0.2$, using Adam on every parameter. Every step is differentiable in closed form: compositing, projection, covariance parametrisation, spherical harmonics.
- **Adaptive density control,** every ~100 steps:
  - Gaussians with large screen-space position gradients are *cloned* if small (under-reconstruction) or *split* if large (over-reconstruction);
  - nearly transparent ones are pruned;
  - opacities are reset periodically.
  - Newer schemes keep a fixed Gaussian budget, e.g. 3DGS-MCMC (Kheradmand et al., 2024).
- **Typical cost:** 30k steps, about 40 min on a desktop CUDA GPU for 100–300 photos (Mip-NeRF 360: ~27 dB PSNR), and >100 fps at 1080p afterwards.

### 1.4 Failure modes that matter for us
| Failure | Why | Usual remedy |
|---|---|---|
| **Camera errors** | Gaussians explain the photos *given* the cameras; one pixel of pose error shows as blur or ghosting | Optimise the poses jointly (CF-3DGS, InstantSplat) |
| **Few photos** (< ~10) | Each view is overfitted: floaters, "billboards" facing the cameras | Monocular-depth regularisation (FSGS, DNGaussian); pose-free initialisation from dense matchers (InstantSplat) |
| **Background** | Without masks the whole room is modelled | Train on transparent (RGBA) images, or with an alpha loss |
| **Exposure / white-balance drift** between photos | It shows up as colour flicker | Per-photo affine colour or bilateral grids |
| **Soft geometry** | It's a volume, not a surface; depth is fuzzy | Mesh extraction methods: 2DGS, SuGaR, GOF, PGSR, or an iso-surface of the density |
| **Unseen parts** | Nothing constrains them: empty, or floaters | A prior; for us, the generator |

## 2. What 3DGS changes for our problem
| Requirement | v2.3.1 (today) | 3DGS alone | Generated mesh + Gaussians (S2) |
|---|---|---|---|
| Any number of photos, any angles | yes (generation fills in) | dense captures only | yes |
| Object only (no background) | masks | RGBA training | masks |
| Colours faithful to the photos (fur, sheen) | per-vertex projection, blurred by alignment errors, no view dependence | **best** | **best** |
| Complete (back, underside) | yes | no | yes |
| Robust to camera errors | weak (#0017) | weak, unless poses are optimised | **yes** (per-photo corrections) |
| Mesh (GLB) output | yes | needs extraction | yes (generated mesh, appearance baked) |
| On this Mac, open source | yes | Brush (Apache-2.0, Metal) | own PyTorch renderer on MPS, or Brush |
| Next-best-view signal | observed / generated map | per-Gaussian coverage, Fisher information | both |

The benchmark's open problems, and how 3DGS addresses them:
1. **Edge coverage and alignment of the fused model (#0016).** Against reconstruction only, full-mask PSNR is 3–3, because the fused model misses 1–2% of the object's pixels. 3DGS fits the rendered *alpha* to the masks, which is exactly this failure.
2. **The colour ceiling.** On synthetic objects the true mesh with our per-vertex colouring reaches 27.0 dB; our methods reach 19.2–19.8 dB. Per-vertex colours are projected independently from each photo; nothing is *optimised* to reproduce the photos. Gaussians are.
3. **Cameras on sparse captures (#0017).** Photometric pose refinement during the Gaussian fit is the per-photo camera refinement proposed there.

## 3. Proposed solution
```
photos ─ A. masks ─ B. cameras (COLMAP | DA3 fallback) ────────────────────────────────────────┐
             │                                                                                 │
             └─ G. UniForge3D → G1 repair → F. register (v2.2) ──► complete mesh, camera frame ─┤
                                                                                               ▼
        S. Gaussian appearance layer (new): Gaussians on the mesh, fitted to the masked photos
             optimised: colour (SH), opacity, tangent scales, small normal offsets,
                        a camera correction and an exposure per photo
             kept:      on the mesh surface; unseen Gaussians at the generator's colours
                                                                                               ▼
        outputs: splat (.ply / .spz, ComfyUI 3D viewer)  +  mesh with baked appearance (GLB)  +  refined cameras
```

### 3.1 S1: object splats from dense captures (the "3DGS alone" baseline)
- **Inputs:** our masks and COLMAP cameras, exported as a COLMAP model (`cameras.txt`, `images.txt`, `points3D.txt`) plus RGBA images (photo + mask alpha). Brush trains on these, forcing the splat to be transparent where the photos are.
- **Mesh** (three options, compared on the synthetic ground truth):
  - (a) ComfyUI's **Splat to Mesh** (density grid, automatic iso-level, surface nets);
  - (b) depth fusion: render depth from the splat at the training cameras, then TSDF;
  - (c) a 2DGS-style surfel model, if a trainer for it runs here (2DGS gives the most accurate geometry, but its reference code is CUDA-only).
- **Colours on the mesh:** render the splat from many directions and bake per-vertex colours. Splat renders are clean and consistent, unlike raw photos.
- **Expectation:**
  - excellent on dense captures (the CO3D cup and plant with 40 frames, the GSO renders with 20 views);
  - holes where nothing was seen;
  - fails on the monuments (4–9 photos).
- **What it's for:** an honest upper bound for "photos only", and a strong appearance baseline.
- **Outcome (journal 0019):**
  - Mesh option (a) failed: ComfyUI's Splat to Mesh returns empty or partial meshes on our splats, and crashes on MPS with `min_component` > 0.
  - Instead, points sampled inside the Gaussians are closed by our narrow-band remesh, with photo colours. Options (b) and (c) weren't needed for the decision.
  - The expectations held: best appearance on dense captures, weak on unseen sides, failure on the monuments.

### 3.2 S2: Gaussians on the generated mesh (recommended)
- **Initialisation:**
  - sample 0.3–1 M points on the repaired, registered UniForge3D mesh;
  - one flat Gaussian per point, oriented by the surface normal (normal scale ≪ tangent scales, i.e. a surfel as in 2DGS);
  - initial colours from v2.3.1: photo colours where observed, generator colours elsewhere.
- **Optimised:**
  - per Gaussian: spherical-harmonic colours (degree 0–2), opacity, tangent scales, a bounded offset along the normal (a few mm), a small rotation within the tangent plane;
  - per photo: a camera correction $(\delta R, \delta t, \delta f)$ and an affine colour (exposure, white balance).
- **Losses:**
  - $L_1$ + D-SSIM on the masked training photos;
  - an **alpha loss**, the rendered coverage against the mask: the edge-coverage problem, attacked directly.
- **Regularisers:**
  - offsets ≤ ε, and normals consistent with the mesh, so the surfels stay on the surface;
  - unobserved Gaussians pulled to the colour-mapped generator colours (the prior);
  - camera corrections pulled to the COLMAP or DA3 solution.
- **Densification:** only along the mesh (split a surfel in place), which keeps the Gaussian count bounded and the geometry intact.
- **Outputs:**
  - a splat for viewing;
  - the mesh with appearance baked from the optimised Gaussians (vertex colours, or a UV texture later);
  - refined cameras, also useful for evaluation (#0017).
- **Why it should work:**
  - geometry comes from the generator: complete and robust;
  - appearance comes from a photo-consistent *fit*: sharp and aligned;
  - camera errors are absorbed by explicit, regularised per-photo corrections.
- **Renderer** (the main implementation choice). Because the Gaussians sit on a known mesh, we don't need the general sorted compositing of 3DGS:
  - **visibility** comes from the mesh's z-buffer at each camera (our exact rasteriser, `bench_eval.render_mesh`);
  - a Gaussian contributes to a pixel only if it is within τ of the visible surface depth;
  - **colour** is the EWA-weighted, normalised blend of those Gaussians: $C(x)=\sum_i w_i(x)\,c_i \big/ \sum_i w_i(x)$ with $w_i = \alpha_i G_i(x)$;
  - **coverage** is a soft union of the $w_i$.
  - This is *differentiable surface splatting* (Yifan et al., SIGGRAPH Asia 2019; Zwicker et al., 2001). It's differentiable with respect to colours, opacities, scales, offsets and cameras, needs no sorting, and is a few `scatter_add` passes in PyTorch on MPS.
  - The cost is one surface layer per pixel. That's right for opaque objects; fur and translucency may need 2–3 layers later.
  - ComfyUI's **Render Splat** (a PyTorch EWA rasteriser) is the reference for checking our renders.
- **Alternative renderer:** extend Brush (Rust, Burn) with mesh anchoring and camera optimisation. It's faster at run time but more work, in a codebase we don't control. Decide after S0, once we know whether Brush already optimises cameras.

### 3.3 S3: sparse and pose-free captures (exploratory)
- **Problem:** COLMAP registers 0–3 photos of the monuments (#0017), and DA3's cameras disagree (camera check 0.51–0.69).
- **Options, in order of promise:**
  1. S2 itself, starting from DA3 cameras, with the per-photo corrections driven by photometric *and* silhouette losses. It needs no new models.
  2. InstantSplat-style: initial Gaussians from dense point maps (DA3, or VGGT, which is already inside UniForge3D; or MASt3R, CC BY-NC-SA), then a few hundred steps of joint pose + Gaussian optimisation.
  3. Feed-forward, pose-free splats (the NoPoSplat / AnySplat family) as fast previews; quality and licences to check.
  - ComfyUI also ships **TripoSplat**, a generative image → splat model (DINOv3 + Flux2 VAE conditioning, 32k–1M Gaussians). It works from a single image, so it's a generator like UniForge3D, not a reconstruction; useful as a comparison.

### 3.4 Next-best-view with splats
- **Coverage per Gaussian:** how many photos see it, from which angles and at what resolution. This is a finer version of today's observed/generated split (about three quarters of the toy's surface is observed).
- **Fisher information (FisherRF, ECCV 2024):** a candidate camera's expected information gain is computed from the Fisher information of the Gaussian parameters it would observe. A diagonal approximation is cheap from the rendering Jacobians, and FisherRF picks several views greedily, one at a time.
- **Output:** candidate views on the upright view sphere, ranked. Previews come from the splat where it's supported and from the generated mesh where it isn't, which is what the NBV plan (v2.4) asked for.

## 4. On this Mac and in ComfyUI
- **Trainer:**
  - **Brush**: v0.3.0 has an `aarch64-apple-darwin` build; Apache-2.0; WebGPU/Metal through the Burn framework; CLI plus live viewer. It reads COLMAP or Nerfstudio data, and takes RGBA images ("forces the splat to match the transparency") or a `masks` folder. Its viewer reads `.ply`. Its README claims it is generally faster than gsplat.
  - **Verified in S0 (journal 0019):**
    - CLI training with standard 3DGS PLY export;
    - 10k steps in 2.5–4.5 min per object, ending at about 100k Gaussians;
    - **no camera optimisation**, so S2 needs its own optimiser, as planned;
    - the release download needed no allowlist change.
- **Alternatives:**
  - *OpenSplat* (C++, Metal backend, AGPL-3.0: copyleft, fine for research);
  - *gsplat* / the original code / *nerfstudio splatfacto*: CUDA only, so not on this Mac;
  - our own PyTorch renderer on MPS (S2).
- **Already in ComfyUI** (`comfy_extras/nodes_gaussian_splat.py`, `nodes_triposplat.py`, `nodes_load_3d.py`):
  - a `Splat` type, with **Get Splat** / **Create 3D File (from Splat)**;
  - **Render Splat** (perspective-correct EWA rasteriser; image + mask; colour, depth, normal or clay; turntables), with cameras from **Create Camera Info**;
  - **Splat to Mesh**, **Merge Splats**, **Transform Splat**;
  - **Load 3D / Preview 3D**, which show `.ply`, `.spz`, `.splat` and `.ksplat`;
  - **TripoSplat**.
- **New nodes** (same pattern as YSDA UniForge3D: subprocess, progress bar, cache):
  - **YSDA Train Object Splat (Brush)**: S1;
  - **YSDA Gaussian Appearance (on mesh)**: S2, in-process on MPS;
  - **YSDA Bake Splat to Mesh**.
  - The v2.3 workflow gains an "S" group after F.
- **Benchmark:**
  - **Methods:** `splat_dense` (S1, scored by rendering the splat at the held-out cameras), `splat_dense_mesh` (S1 → mesh) and `fused_splat` (S2: mesh with baked appearance, plus the splat itself).
  - **Metrics:** the current ones, plus SSIM (cheap). LPIPS would need a pretrained network download, so it's optional.
  - **Caveat:** splats are view-dependent while baked meshes are not, so both forms are reported.

## 5. Iterations, effort, decision points
| Step | What | Estimate | Done when |
|---|---|---|---|
| **S0** | Install Brush; export a COLMAP model + RGBA for the toy; train; view in ComfyUI; render held-out views | ½ day | a toy splat, with held-out PSNR measured |
| **S1** | Object splats on the dense benchmark examples; the three mesh options; `splat_*` methods | 1 day | a table vs v1.2 / v2.3.1, incl. geometry on GSO |
| **S2** | Gaussians on the generated mesh (PyTorch, MPS), camera and exposure corrections | 2–3 days | beats v2.3.1 on held-out PSNR without losing IoU on the main set; paired wins ≥ 4/6 — **done** (#0020): 6/6, +6.9 dB median |
| **S3** | Sparse captures: S2 from DA3 cameras on the monuments; optionally pose-free initialisation | 1–2 days | camera check ≥ 0.8 after refinement, so the monument scores mean something |
| **S4** | NBV from splat coverage / Fisher information | 2 days | ranked suggested views with previews in ComfyUI |

**Decision after S1:** if splats alone beat the fused pipeline on dense captures, use S1 there and S2 for everything else. If not, go straight to S2. A splat ships as the viewing format either way; the GLB stays the portable deliverable.

**Taken 2026-12-04 (journal 0019): go to S2.** Splats beat the fused pipeline on dense-capture appearance (5 of 6), but not on geometry, unseen sides or thin parts.

## 6. Risks and open questions
1. **Brush on the M3 Max:** speed, memory, and its CLI (export, step count, masks). If it can't optimise cameras, S2 needs our own optimiser, which is the plan anyway.
2. **Our PyTorch splatting on MPS (S2):** the surface-gated design is cheap but has one layer. Fur and translucent parts may look flatter than with full 3DGS compositing.
3. **Meshes from splats (S1):** density iso-surfaces are bumpy. 2DGS / GOF are better, but their reference trainers are CUDA-only.
4. **Baking loses view dependence.** A GLB with vertex colours or a UV texture is diffuse, so the splat stays the best way to *look* at a model. ComfyUI's viewer handles both.
5. **Licences:**
   - Brush: Apache-2.0 ✓;
   - OpenSplat: AGPL-3.0;
   - MASt3R / DUSt3R: CC BY-NC-SA;
   - VGGT weights: non-commercial (to check);
   - TripoSplat: to check.
   All fine for this research project; it matters only if the pipeline is ever distributed.
6. **Evaluation fairness:** score splats and meshes with the same held-out protocol and report both. On the synthetic examples, geometry comes from the extracted meshes against the true mesh.

## 7. References
- B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis — *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023 (arXiv 2308.04079).
- M. Zwicker, H. Pfister, J. van Baar, M. Gross — *EWA Splatting*, IEEE TVCG 2002; *Surface Splatting*, SIGGRAPH 2001.
- W. Yifan, F. Serena, S. Wu, C. Öztireli, O. Sorkine-Hornung — *Differentiable Surface Splatting for Point-based Geometry Processing*, SIGGRAPH Asia 2019.
- B. Huang et al. — *2D Gaussian Splatting for Geometrically Accurate Radiance Fields*, SIGGRAPH 2024 (arXiv 2403.17888).
- A. Guédon, V. Lepetit — *SuGaR*, CVPR 2024 (arXiv 2311.12775); Z. Yu et al. — *Gaussian Opacity Fields*, SIGGRAPH Asia 2024 (arXiv 2404.10772); *PGSR* (2024).
- Z. Yu et al. — *Mip-Splatting: Alias-free 3D Gaussian Splatting*, CVPR 2024 (arXiv 2311.16493).
- S. Kheradmand et al. — *3D Gaussian Splatting as Markov Chain Monte Carlo*, NeurIPS 2024 (arXiv 2404.09591).
- Sparse views:
  - Z. Zhu et al. — *FSGS: Real-Time Few-shot View Synthesis using Gaussian Splatting*, ECCV 2024 (arXiv 2312.00451);
  - J. Li et al. — *DNGaussian*, CVPR 2024 (arXiv 2403.06912).
- Unknown or inaccurate poses:
  - Y. Fu et al. — *COLMAP-Free 3D Gaussian Splatting*, CVPR 2024 (arXiv 2312.07504);
  - Z. Fan et al. — *InstantSplat: Sparse-view SfM-free Gaussian Splatting in Seconds* (arXiv 2403.20309).
- Feed-forward:
  - D. Charatan et al. — *pixelSplat*, CVPR 2024 (arXiv 2312.12337);
  - Y. Chen et al. — *MVSplat*, ECCV 2024 (arXiv 2403.14627);
  - B. Ye et al. — *No Pose, No Problem* (NoPoSplat), ICLR 2025 (arXiv 2410.24207);
  - *AnySplat* (2025).
- Generative splats:
  - J. Tang et al. — *LGM*, ECCV 2024 (arXiv 2402.05054);
  - K. Zhang et al. — *GS-LRM*, ECCV 2024 (arXiv 2404.19702);
  - TripoSplat (in ComfyUI).
- W. Jiang, B. Lei, K. Daniilidis — *FisherRF*, ECCV 2024 (arXiv 2311.17874).
- Point maps for initialisation: DUSt3R (CVPR 2024), MASt3R (ECCV 2024), VGGT (CVPR 2025), Depth Anything 3 (2025). See [03_literature.md](03_literature.md) §3.
- Software:
  - Brush ([github.com/ArthurBrussee/brush](https://github.com/ArthurBrussee/brush), Apache-2.0);
  - OpenSplat (AGPL-3.0);
  - gsplat (Apache-2.0, CUDA; its docs derive the forward and backward passes, arXiv 2409.06765).
