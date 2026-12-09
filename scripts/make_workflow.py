"""Generate ComfyUI UI-format workflows with per-stage diagnostics.

  python3 scripts/make_workflow.py workflows/photos_to_mesh_v0_diagnostics.ui.json        # v0
  python3 scripts/make_workflow.py workflows/photos_to_mesh_v1_colmap.ui.json --v1        # v1: + COLMAP cameras
  python3 scripts/make_workflow.py workflows/photos_to_mesh_v1_1.ui.json --v11            # v1.1: + mesh visibility
  python3 scripts/make_workflow.py workflows/photos_to_mesh_v1_2.ui.json --v12            # v1.2: + upright output
  python3 scripts/make_workflow.py workflows/photos_to_3d_v2_uniforge3d.ui.json --v2      # v2: UniForge3D
  python3 scripts/make_workflow.py workflows/photos_to_3d_v2_3_fused.ui.json --v23        # v2.3: UniForge3D + repair, registration + photo colours
  python3 scripts/make_workflow.py workflows/photos_to_3d_v2_4_surfels.ui.json --v24      # v2.4: v2.3 + S2 surfel fit (3DGS plan)
  python3 scripts/make_workflow.py workflows/photos_to_3d_v2_5_nbv.ui.json --v25          # v2.5: v2.4 + next-best-view suggestions
"""
import json
import sys
import uuid

nodes, links = [], []


# NOTE: node-to-node data (photo names, input folder) uses custom socket types (YSDA_NAMES, YSDA_DIR), never
# forceInput STRING: tools disagree on whether forceInput widgets take a widgets_values slot (journal 0011).
def node(nid, type_, pos, size, widgets=(), outputs=(), title=None):
    n = {"id": nid, "type": type_, "pos": pos, "size": size, "flags": {}, "order": nid, "mode": 0,
         "inputs": [], "outputs": [{"name": o[0], "type": o[1], "links": []} for o in outputs],
         "properties": {"Node name for S&R": type_}, "widgets_values": list(widgets)}
    if title:
        n["title"] = title
    nodes.append(n)
    return n


def link(src, out_idx, dst, in_name, type_):
    lid = len(links) + 1
    src["outputs"][out_idx]["links"].append(lid)
    dst["inputs"].append({"name": in_name, "type": type_, "link": lid})
    links.append([lid, src["id"], out_idx, dst["id"], len(dst["inputs"]) - 1, type_])


X0, X1, X2, X3 = 40, 420, 840, 1300

if "--v23" in sys.argv or "--v24" in sys.argv or "--v25" in sys.argv:
    # v2.3: reconstruction (DA3 + COLMAP cameras) + generation (UniForge3D), fused by registration + photo colours
    # v2.4: + S. the S2 surfel fit on top of F (06_plan_3dgs.md, journal 0020)
    v25 = "--v25" in sys.argv
    v24 = "--v24" in sys.argv or v25
    load = node(1, "YSDALoadImageFolder", [X0, 80], [320, 110], ["toy", 1024],
                [("images", "IMAGE"), ("valid_mask", "MASK"), ("names", "YSDA_NAMES")])
    bgm = node(2, "LoadBackgroundRemovalModel", [X0, 260], [320, 60], ["birefnet.safetensors"],
               [("BACKGROUND_REMOVAL", "BACKGROUND_REMOVAL")])
    da3m = node(3, "LoadDA3Model", [X0, 380], [320, 90], ["depth_anything_3_base.safetensors", "fp32"],
                [("DA3_MODEL", "DA3_MODEL")])
    rmbg = node(4, "RemoveBackground", [X1, 80], [300, 50], [], [("mask", "MASK")])
    link(bgm, 0, rmbg, "bg_removal_model", "BACKGROUND_REMOVAL"); link(load, 0, rmbg, "image", "IMAGE")
    ov = node(5, "YSDAMaskOverlay", [X1, 170], [300, 70], [], [("overlay", "IMAGE")])
    link(load, 0, ov, "images", "IMAGE"); link(rmbg, 0, ov, "mask", "MASK"); link(load, 1, ov, "valid_mask", "MASK")
    pv_mask = node(6, "PreviewImage", [X1, 280], [380, 400], [], [], title="A. Masks")
    link(ov, 0, pv_mask, "images", "IMAGE")
    # reconstruction branch: cameras
    da3 = node(7, "YSDADepthAnything3Multiview", [X2, 80], [320, 110], [504, "cam_dec"], [("da3_geometry", "DA3_GEOMETRY")])
    link(da3m, 0, da3, "da3_model", "DA3_MODEL"); link(load, 0, da3, "images", "IMAGE")
    ref = node(8, "YSDARefineCamerasCOLMAP", [X2, 230], [340, 260], ["toy", 1024, 1600, 200, True],
               [("da3_geometry", "DA3_GEOMETRY"), ("object_mask", "MASK"), ("valid_mask", "MASK"), ("report", "STRING")])
    link(da3, 0, ref, "da3_geometry", "DA3_GEOMETRY"); link(rmbg, 0, ref, "object_mask", "MASK")
    link(load, 1, ref, "valid_mask", "MASK"); link(load, 2, ref, "names", "YSDA_NAMES")
    txt_ref = node(9, "PreviewAny", [X2, 520], [340, 380], [], [("STRING", "STRING")], title="B. COLMAP report")
    link(ref, 3, txt_ref, "source", "*")
    # generation branch
    prep = node(10, "YSDAPrepareUniForge3DInputs", [X3 - 40, 80], [380, 200],
                ["toy", "IMG_4505,IMG_4507,IMG_4509,IMG_4511,IMG_4513,IMG_4515,IMG_4518,IMG_4520", 8],
                [("input_dir", "YSDA_DIR"), ("preview", "IMAGE"), ("selected", "STRING")],
                title="G0. Views for UniForge3D (first = anchor/front)")
    link(rmbg, 0, prep, "object_mask", "MASK"); link(load, 1, prep, "valid_mask", "MASK"); link(load, 2, prep, "names", "YSDA_NAMES")
    pv_views = node(11, "PreviewImage", [X3 - 40, 320], [380, 380], [], [], title="G0. Selected views")
    link(prep, 1, pv_views, "images", "IMAGE")
    uf = node(12, "YSDAUniForge3D", [X3 - 40, 730], [380, 130], ["full", 42, "fixed"],
              [("model_3d", "FILE_3D_GLB"), ("mesh", "MESH"), ("shape512_3d", "FILE_3D_GLB"), ("report", "STRING")],
              title="G. UniForge3D (Mac) — ≈ 35 min for 8 views")
    link(prep, 0, uf, "input_dir", "YSDA_DIR")
    # G1: repair the generated mesh right away (uses only the mesh; journal 0013), so G's preview shows the clean model
    rep = node(18, "YSDARepairGeneratedMesh", [X3 - 40, 890], [380, 200], [512, 1.0, 1.0, True],
               [("mesh", "MESH"), ("report", "STRING")], title="G1. Repair generated mesh (close holes + open bottom)")
    link(uf, 1, rep, "mesh", "MESH")
    txt_rep = node(19, "PreviewAny", [X3 - 40, 1120], [380, 200], [], [("STRING", "STRING")], title="G1. Repair report")
    link(rep, 1, txt_rep, "source", "*")
    save_gen = node(13, "SaveGLB", [X3 - 40, 1350], [380, 420], ["ysda/v2_3_generated"], [],
                    title="G. Generated model (repaired, albedo colours)")
    link(rep, 0, save_gen, "mesh", "MESH")
    # fusion: register + photo colours
    fit = node(14, "YSDAFitGeneratedMesh", [X3 + 380, 80], [380, 230], ["IMG_4505", "photos (v2.3)", 300],
               [("mesh", "MESH"), ("preview", "IMAGE"), ("report", "STRING"), ("fit", "YSDA_FIT")],
               title="F. Fit generated mesh to photos (v2.2 registration + v2.3 photo colours)")
    link(rep, 0, fit, "mesh", "MESH"); link(ref, 0, fit, "da3_geometry", "DA3_GEOMETRY")
    link(ref, 1, fit, "object_mask", "MASK"); link(ref, 2, fit, "valid_mask", "MASK"); link(load, 2, fit, "names", "YSDA_NAMES")
    pv_fit = node(15, "PreviewImage", [X3 + 380, 340], [760, 380], [], [], title="F. Photos (top) vs fused model (bottom)")
    link(fit, 1, pv_fit, "images", "IMAGE")
    txt_fit = node(16, "PreviewAny", [X3 + 380, 740], [360, 300], [], [("STRING", "STRING")], title="F. Registration report")
    link(fit, 2, txt_fit, "source", "*")
    save = node(17, "SaveGLB", [X3 + 760, 740], [480, 480], ["ysda/v2_3"], [],
                title="F. v2.3 model (GLB, upright)" if v24 else "Final model (GLB, upright)")
    link(fit, 0, save, "mesh", "MESH")
    X4 = X3 + 1300
    if v24:
        s2 = node(20, "YSDAFitSurfels", [X4, 80], [400, 150], [1500, "auto", 0, "fixed"],
                  [("mesh", "MESH"), ("splat", "FILE_3D_PLY"), ("preview", "IMAGE"), ("report", "STRING"),
                   ("surfels", "YSDA_SURFELS")],
                  title="S. Fit surfels to photos (S2) — ≈ 3-8 min")
        link(fit, 3, s2, "fit", "YSDA_FIT")
        pv_s2 = node(21, "PreviewImage", [X4, 260], [760, 380], [], [], title="S. Photos (top) vs surfel renders (bottom)")
        link(s2, 2, pv_s2, "images", "IMAGE")
        txt_s2 = node(22, "PreviewAny", [X4, 660], [360, 300], [], [("STRING", "STRING")], title="S. Surfel fit report")
        link(s2, 3, txt_s2, "source", "*")
        save_s2 = node(23, "SaveGLB", [X4 + 380, 660], [480, 480], ["ysda/v2_4"], [], title="Final model (GLB, upright, S2)")
        link(s2, 0, save_s2, "mesh", "MESH")
        save_sp = node(24, "SaveGLB", [X4 + 380, 1160], [480, 480], ["ysda/v2_4_surfels"], [],
                       title="S. Surfels as a splat (.ply, view only)")
        link(s2, 1, save_sp, "mesh", "FILE_3D_PLY")
    X5 = X4 + 920
    if v25:
        nb = node(25, "YSDANextBestViews", [X5, 80], [400, 170], [3, 0.0, "auto"],
                  [("scene", "MESH"), ("where_to_stand", "IMAGE"), ("previews", "IMAGE"), ("uncertainty", "IMAGE"),
                   ("instructions", "STRING")], title="N. Next best views — ≈ 1-3 min")
        link(s2, 4, nb, "surfels", "YSDA_SURFELS")
        txt_nb = node(26, "PreviewAny", [X5, 280], [420, 360], [], [("STRING", "STRING")], title="N. Where to take the next photos")
        link(nb, 4, txt_nb, "source", "*")
        pv_map = node(27, "PreviewImage", [X5 + 440, 80], [460, 520], [], [], title="N. Where to stand (seen from above)")
        link(nb, 1, pv_map, "images", "IMAGE")
        save_nb = node(28, "SaveGLB", [X5, 660], [420, 480], ["ysda/v2_5_nbv_scene"], [],
                       title="N. 3D: model by uncertainty, your cameras (dark), suggestions (red, orange, gold)")
        link(nb, 0, save_nb, "mesh", "MESH")
        pv_prev = node(29, "PreviewImage", [X5 + 440, 620], [460, 300], [], [], title="N. Suggested photos (magenta = not seen yet)")
        link(nb, 2, pv_prev, "images", "IMAGE")
        pv_unc = node(30, "PreviewImage", [X5 + 440, 940], [460, 300], [], [], title="N. Uncertainty now / after the suggestions")
        link(nb, 3, pv_unc, "images", "IMAGE")
    groups = [
        {"title": "0/A. Photos + masks", "bounding": [X0 - 20, 20, 820, 680], "color": "#3f789e"},
        {"title": "B. Reconstruction: DA3 + COLMAP cameras", "bounding": [X2 - 20, 20, 380, 900], "color": "#b58b2a"},
        {"title": "G. Generation: UniForge3D + repair", "bounding": [X3 - 60, 20, 420, 1780], "color": "#a1309b"},
        {"title": "F. Fusion: register + photo colours", "bounding": [X3 + 360, 20, 900, 1240], "color": "#2a6b8e"},
    ] + ([{"title": "S. Surfels fitted to the photos (S2)", "bounding": [X4 - 20, 20, 900, 1640], "color": "#3d8a4a"}]
         if v24 else []) + ([{"title": "N. Next best views: where to take the next photos", "bounding": [X5 - 20, 20, 940, 1260],
                              "color": "#8a6d3d"}] if v25 else [])
    nodes.sort(key=lambda n: n["id"])
    wf = {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": max(n["id"] for n in nodes),
          "last_link_id": len(links), "nodes": nodes, "links": links, "groups": groups, "config": {}, "extra": {},
          "version": 0.4}
    json.dump(wf, open(sys.argv[1], "w"), indent=1)
    print("wrote", sys.argv[1], len(nodes), "nodes", len(links), "links")
    sys.exit(0)

if "--v2" in sys.argv:
    # v2: photos -> masks -> RGBA views -> UniForge3D (Mac port, subprocess) -> GLB
    load = node(1, "YSDALoadImageFolder", [X0, 80], [320, 110], ["toy", 1024],
                [("images", "IMAGE"), ("valid_mask", "MASK"), ("names", "YSDA_NAMES")])
    bgm = node(2, "LoadBackgroundRemovalModel", [X0, 260], [320, 60], ["birefnet.safetensors"],
               [("BACKGROUND_REMOVAL", "BACKGROUND_REMOVAL")])
    rmbg = node(3, "RemoveBackground", [X1, 80], [300, 50], [], [("mask", "MASK")])
    link(bgm, 0, rmbg, "bg_removal_model", "BACKGROUND_REMOVAL"); link(load, 0, rmbg, "image", "IMAGE")
    ov = node(4, "YSDAMaskOverlay", [X1, 170], [300, 70], [], [("overlay", "IMAGE")])
    link(load, 0, ov, "images", "IMAGE"); link(rmbg, 0, ov, "mask", "MASK"); link(load, 1, ov, "valid_mask", "MASK")
    pv_mask = node(5, "PreviewImage", [X1, 280], [380, 420], [], [], title="A. Masks (all photos)")
    link(ov, 0, pv_mask, "images", "IMAGE")
    prep = node(6, "YSDAPrepareUniForge3DInputs", [X2, 80], [380, 200],
                ["toy", "IMG_4505,IMG_4509,IMG_4513,IMG_4518", 4],
                [("input_dir", "YSDA_DIR"), ("preview", "IMAGE"), ("selected", "STRING")],
                title="G0. Views for UniForge3D (first = anchor/front; empty list = K evenly spaced)")
    link(rmbg, 0, prep, "object_mask", "MASK"); link(load, 1, prep, "valid_mask", "MASK"); link(load, 2, prep, "names", "YSDA_NAMES")
    pv_views = node(7, "PreviewImage", [X2, 320], [420, 420], [], [], title="G0. Selected RGBA views")
    link(prep, 1, pv_views, "images", "IMAGE")
    txt_sel = node(8, "PreviewAny", [X2, 760], [420, 160], [], [("STRING", "STRING")], title="G0. Selected photos")
    link(prep, 2, txt_sel, "source", "*")
    uf = node(9, "YSDAUniForge3D", [X3, 80], [360, 130], ["full", 42, "fixed"],
              [("model_3d", "FILE_3D_GLB"), ("mesh", "MESH"), ("shape512_3d", "FILE_3D_GLB"), ("report", "STRING")],
              title="G. UniForge3D (Mac) — full ≈ 30 min, preview ≈ 5 min")
    link(prep, 0, uf, "input_dir", "YSDA_DIR")
    save = node(10, "SaveGLB", [X3 + 400, 80], [480, 520], ["ysda/v2_uniforge3d"], [], title="Final model (GLB)")
    link(uf, 0, save, "mesh", "FILE_3D_GLB")
    save512 = node(11, "SaveGLB", [X3 + 400, 640], [480, 460], ["ysda/v2_uniforge3d_shape512"], [],
                   title="Intermediate: shape-512 geometry")
    link(uf, 2, save512, "mesh", "FILE_3D_GLB")
    txt = node(12, "PreviewAny", [X3, 260], [360, 520], [], [("STRING", "STRING")], title="G. Report (stage timings)")
    link(uf, 3, txt, "source", "*")
    groups = [
        {"title": "0/A. Photos + masks", "bounding": [X0 - 20, 20, 820, 700], "color": "#3f789e"},
        {"title": "G0. Input adapter (RGBA at photo resolution)", "bounding": [X2 - 20, 20, 460, 920], "color": "#8A8"},
        {"title": "G. UniForge3D: joint reconstruction + generation", "bounding": [X3 - 20, 20, 920, 1100], "color": "#a1309b"},
    ]
    nodes.sort(key=lambda n: n["id"])
    wf = {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": max(n["id"] for n in nodes),
          "last_link_id": len(links), "nodes": nodes, "links": links, "groups": groups, "config": {}, "extra": {},
          "version": 0.4}
    json.dump(wf, open(sys.argv[1], "w"), indent=1)
    print("wrote", sys.argv[1], len(nodes), "nodes", len(links), "links")
    sys.exit(0)
# Stage 0: inputs
load = node(1, "YSDALoadImageFolder", [X0, 80], [320, 110], ["toy", 1024],
            [("images", "IMAGE"), ("valid_mask", "MASK"), ("names", "YSDA_NAMES")])
bgm = node(2, "LoadBackgroundRemovalModel", [X0, 260], [320, 60], ["birefnet.safetensors"],
           [("BACKGROUND_REMOVAL", "BACKGROUND_REMOVAL")])
da3m = node(3, "LoadDA3Model", [X0, 380], [320, 90], ["depth_anything_3_base.safetensors", "fp32"],
            [("DA3_MODEL", "DA3_MODEL")])
# Stage A: masks
rmbg = node(4, "RemoveBackground", [X1, 80], [300, 50], [], [("mask", "MASK")])
link(bgm, 0, rmbg, "bg_removal_model", "BACKGROUND_REMOVAL"); link(load, 0, rmbg, "image", "IMAGE")
ov = node(5, "YSDAMaskOverlay", [X1, 170], [300, 70], [], [("overlay", "IMAGE")])
link(load, 0, ov, "images", "IMAGE"); link(rmbg, 0, ov, "mask", "MASK"); link(load, 1, ov, "valid_mask", "MASK")
pv_mask = node(6, "PreviewImage", [X1, 280], [380, 420], [], [], title="A. Masks (yellow = outline)")
link(ov, 0, pv_mask, "images", "IMAGE")
# Stage B: cameras + depth
da3 = node(7, "YSDADepthAnything3Multiview", [X2, 80], [320, 110], [504, "cam_dec"], [("da3_geometry", "DA3_GEOMETRY")])
link(da3m, 0, da3, "da3_model", "DA3_MODEL"); link(load, 0, da3, "images", "IMAGE")
dprev = node(8, "YSDADepthPreview", [X2, 230], [320, 70], [], [("depth", "IMAGE"), ("confidence", "IMAGE")])
link(da3, 0, dprev, "da3_geometry", "DA3_GEOMETRY"); link(rmbg, 0, dprev, "object_mask", "MASK")
pv_depth = node(9, "PreviewImage", [X2, 340], [400, 380], [], [], title="B1. DA3 depth (red = near)")
link(dprev, 0, pv_depth, "images", "IMAGE")
pv_conf = node(10, "PreviewImage", [X2, 740], [400, 380], [], [], title="B2. DA3 confidence (bright = confident)")
link(dprev, 1, pv_conf, "images", "IMAGE")
cons = node(11, "YSDACrossViewConsistency", [X2, 1140], [320, 100], [0.02],
            [("per_view", "IMAGE"), ("stats", "STRING"), ("point_cloud", "FILE_3D_PLY")])
link(da3, 0, cons, "da3_geometry", "DA3_GEOMETRY"); link(rmbg, 0, cons, "object_mask", "MASK")
link(load, 1, cons, "valid_mask", "MASK")
pv_cons = node(12, "PreviewImage", [X2, 1280], [600, 420], [], [],
               title="B3. Cross-view consistency: photo | other views here | depth disagreement (blue ok, red bad)")
link(cons, 0, pv_cons, "images", "IMAGE")
txt_cons = node(13, "PreviewAny", [X2 + 620, 1280], [320, 420], [], [("STRING", "STRING")], title="B3. Consistency stats")
link(cons, 1, txt_cons, "source", "*")
save_pc = node(14, "SaveGLB", [X2 + 620, 760], [360, 480], ["ysda/diagnostics/fused_points"], [],
               title="B4. Fused DA3 point cloud (red blobs = cameras)")
link(cons, 2, save_pc, "mesh", "FILE_3D_PLY")
V12 = "--v12" in sys.argv
V11 = "--v11" in sys.argv or V12
V1 = "--v1" in sys.argv or V11
geo_src, geo_out, mask_src, mask_out, valid_src, valid_out = da3, 0, rmbg, 0, load, 1
if V1:
    # Stage B': COLMAP refinement, then the same consistency check on the refined cameras.
    XR = X3 - 40
    ref = node(20, "YSDARefineCamerasCOLMAP", [XR, 80], [340, 260], ["toy", 1024, 1600, 200, True],
               [("da3_geometry", "DA3_GEOMETRY"), ("object_mask", "MASK"), ("valid_mask", "MASK"), ("report", "STRING")])
    link(da3, 0, ref, "da3_geometry", "DA3_GEOMETRY"); link(rmbg, 0, ref, "object_mask", "MASK")
    link(load, 1, ref, "valid_mask", "MASK"); link(load, 2, ref, "names", "YSDA_NAMES")
    txt_ref = node(21, "PreviewAny", [XR, 380], [340, 420], [], [("STRING", "STRING")], title="B'. COLMAP report")
    link(ref, 3, txt_ref, "source", "*")
    cons2 = node(22, "YSDACrossViewConsistency", [XR, 820], [340, 100], [0.02],
                 [("per_view", "IMAGE"), ("stats", "STRING"), ("point_cloud", "FILE_3D_PLY")])
    link(ref, 0, cons2, "da3_geometry", "DA3_GEOMETRY"); link(ref, 1, cons2, "object_mask", "MASK")
    link(ref, 2, cons2, "valid_mask", "MASK")
    pv_cons2 = node(23, "PreviewImage", [XR, 960], [600, 420], [], [],
                    title="B'3. Consistency AFTER COLMAP (compare with B3)")
    link(cons2, 0, pv_cons2, "images", "IMAGE")
    txt_cons2 = node(24, "PreviewAny", [XR + 620, 960], [320, 420], [], [("STRING", "STRING")],
                     title="B'3. Consistency stats AFTER COLMAP")
    link(cons2, 1, txt_cons2, "source", "*")
    save_pc2 = node(25, "SaveGLB", [XR + 360, 380], [360, 460], ["ysda/diagnostics/fused_points_colmap"], [],
                    title="B'4. Fused point cloud, COLMAP cameras")
    link(cons2, 2, save_pc2, "mesh", "FILE_3D_PLY")
    geo_src, geo_out, mask_src, mask_out, valid_src, valid_out = ref, 0, ref, 1, ref, 2
    X3 = X3 + 760
# Stage C/D: reconstruction
rec = node(15, "YSDAReconstructMeshV12" if V12 else "YSDAReconstructMeshV11" if V11 else "YSDAReconstructMesh",
           [X3 + 400, 80], [320, 330 if V12 else 260 if V11 else 180],
           [192, 0.05, 1, "mesh", 2.0, 0, True, "carve", False] if V12 else [192, 0.05, 1, "mesh", 2.0, 0] if V11 else [192, 0.02, 1],
           [("mesh", "MESH"), ("preview", "IMAGE"), ("report", "STRING"), ("silhouettes", "IMAGE")])
link(geo_src, geo_out, rec, "da3_geometry", "DA3_GEOMETRY"); link(mask_src, mask_out, rec, "object_mask", "MASK")
link(valid_src, valid_out, rec, "valid_mask", "MASK")
pv_sil = node(16, "PreviewImage", [X3 + 400, 300], [400, 380], [], [],
              title="C. Carving vs masks (white ok, green = carved away, magenta = extra)")
link(rec, 3, pv_sil, "images", "IMAGE")
pv_cmp = node(17, "PreviewImage", [X3 + 820, 300], [700, 380], [], [], title="D. Photos (top) vs final model (bottom)")
link(rec, 1, pv_cmp, "images", "IMAGE")
txt_rec = node(18, "PreviewAny", [X3 + 400, 700], [400, 360], [], [("STRING", "STRING")], title="C. Reconstruction report")
link(rec, 2, txt_rec, "source", "*")
save = node(19, "SaveGLB", [X3 + 820, 700], [460, 480], ["ysda/v1_2" if V12 else "ysda/v1_1" if V11 else "ysda/v1" if V1 else "ysda/v0"], [], title="Final model (GLB)")
link(rec, 0, save, "mesh", "MESH")

groups = [
    {"title": "0. Inputs", "bounding": [X0 - 20, 20, 360, 480], "color": "#3f789e"},
    {"title": "A. Background removal", "bounding": [X1 - 20, 20, 420, 700], "color": "#8A8"},
    {"title": "B. Depth Anything 3: cameras + depth", "bounding": [X2 - 20, 20, 1000, 1700], "color": "#b58b2a"},
    {"title": "C/D. Surface + colours", "bounding": [X3 + 380, 20, 1160, 1180], "color": "#a1309b"},
]
if V1:
    groups.append({"title": "B'. COLMAP camera refinement (v1)", "bounding": [X3 - 760 - 60, 20, 1000, 1400],
                   "color": "#2a6b8e"})
nodes.sort(key=lambda n: n["id"])
wf = {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": max(n["id"] for n in nodes), "last_link_id": len(links),
      "nodes": nodes, "links": links, "groups": groups, "config": {}, "extra": {}, "version": 0.4}
json.dump(wf, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1], len(nodes), "nodes", len(links), "links")
