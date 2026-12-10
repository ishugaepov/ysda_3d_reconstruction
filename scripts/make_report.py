"""Figures for the shareable report (report/README.md): the toy through the ComfyUI pipeline (from a real v2.5 run),
a gallery of benchmark objects, held-out comparisons, next-best-view examples.

  ~/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/bin/python -I scripts/make_report.py [--prompt latest] [--out report/img]

--prompt: the ComfyUI run (prompt id, or 'latest' = the newest successful run with the NBV node), read through
ComfyUI's history API; its preview images are copied from ComfyUI's temp folder (it's cleared on restart, so run this
soon after the workflow). Benchmark figures come from the benchmark's caches (scripts/bench_run.py).
"""
import argparse
import json
import math
import os
import shutil
import sys
import urllib.request

COMFY = os.path.expanduser("~/ComfyUI-Installs/ComfyUI/ComfyUI")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLB_ROOT = os.path.expanduser("~/ComfyUI-Shared/input/3d/ysda_bench")
OUTPUT = os.path.expanduser("~/ComfyUI-Shared/output")


def stage_run(prompt: str, dst: str) -> dict:
    """Copy a ComfyUI run's images and models into dst; returns {node id: [files]} and its texts."""
    url = "http://127.0.0.1:8188/history" + ("?max_items=20" if prompt == "latest" else f"/{prompt}")
    hist = json.load(urllib.request.urlopen(url, timeout=10))
    runs = [(pid, e) for pid, e in hist.items() if e.get("status", {}).get("status_str") == "success"
            and any(n.get("class_type") == "YSDANextBestViews" for n in e["prompt"][2].values())]
    pid, e = runs[-1]
    os.makedirs(dst, exist_ok=True)
    files, texts = {}, {}
    for nid, o in e["outputs"].items():
        for k in ("images", "3d"):
            for i, it in enumerate(o.get(k, [])):
                root = os.path.join(COMFY, "temp") if it["type"] == "temp" else OUTPUT
                src = os.path.join(root, it.get("subfolder", ""), it["filename"])
                if os.path.exists(src):
                    out = os.path.join(dst, f"{nid}_{i:02d}_{it['filename']}")
                    shutil.copy2(src, out)
                    files.setdefault(nid, []).append(out)
        if "text" in o:
            texts[nid] = o["text"][0] if isinstance(o["text"], list) else o["text"]
    titles = {nid: n.get("_meta", {}).get("title", n.get("class_type")) for nid, n in e["prompt"][2].items()}
    return {"prompt": pid, "files": files, "texts": texts, "titles": titles}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="latest")
    ap.add_argument("--out", default=os.path.join(REPO, "report", "img"))
    ap.add_argument("--staging", default="/tmp/ysda_report_run")
    args = ap.parse_args()
    sys.argv = sys.argv[:1]
    sys.path[:0] = [COMFY, REPO]
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    from comfy_api.latest._util.geometry_types import File3D
    from comfy_extras.nodes_mesh_io import Get3DComponents
    from ysda3d import bench, bench_eval, recon

    os.makedirs(args.out, exist_ok=True)
    run = stage_run(args.prompt, args.staging)
    json.dump({"prompt": run["prompt"], "texts": run["texts"], "titles": run["titles"]},
              open(os.path.join(args.out, "run.json"), "w"), indent=1)
    title_of = {t: nid for nid, t in run["titles"].items()}

    def node_files(prefix):
        nid = next(n for t, n in title_of.items() if t.startswith(prefix))
        return run["files"].get(nid, [])

    def to_pil(x):
        return Image.fromarray((x.clamp(0, 1).numpy() * 255).astype(np.uint8))

    def label(im, text, size=None):
        im = im.copy()
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 18], fill=(255, 255, 255))
        dr.text((4, 3), text, fill=(0, 0, 0))
        return im

    def sheet(rows, pad=6, bg="white"):
        W = max(sum(t.width for t in r) + pad * (len(r) - 1) for r in rows)
        H = sum(max(t.height for t in r) for r in rows) + pad * (len(rows) - 1)
        out = Image.new("RGB", (W, H), bg)
        y = 0
        for r in rows:
            x = 0
            for t in r:
                out.paste(t, (x, y))
                x += t.width + pad
            y += max(t.height for t in r) + pad
        return out

    def load_glb(path):
        m = Get3DComponents.execute(File3D(path)).result[0]
        c = m.vertex_colors[0][:, :3].float() if m.vertex_colors is not None else torch.full_like(m.vertices[0], 0.7)
        return m.vertices[0].float(), m.faces[0].long(), c

    def orbit(v, f, c, az_deg, el_deg, size=360, zoom=1.0):
        mid = (v.max(0).values + v.min(0).values) / 2
        rad = float((v - mid).norm(dim=1).max())
        az, el = math.radians(az_deg), math.radians(el_deg)
        dvec = torch.tensor([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
        C = mid + 3.2 * rad * dvec
        z = -dvec
        up = torch.tensor([0.0, 1.0, 0.0])
        y = -up + (up @ z) * z
        y = y / y.norm()
        R = torch.stack([torch.linalg.cross(y, z), y, z])
        E = torch.eye(4)
        E[:3, :3], E[:3, 3] = R, -R @ C
        fpx = size * 1.45 * zoom
        K = torch.tensor([[fpx, 0, size / 2], [0, fpx, size / 2], [0, 0, 1.0]])
        img, _ = bench_eval.render_mesh(v, f, c, K, E, 0.0, size, size)
        return to_pil(img)

    def crop_to(img, mask, pad_frac=0.12, size=300):
        ys, xs = torch.nonzero(mask, as_tuple=True)
        h = int(ys.max() - ys.min()); w = int(xs.max() - xs.min())
        p = int(pad_frac * max(h, w))
        cy, cx = (int(ys.max()) + int(ys.min())) // 2, (int(xs.max()) + int(xs.min())) // 2
        half = max(h, w) // 2 + p
        H, W = mask.shape
        box = (max(0, cx - half), max(0, cy - half), min(W, cx + half), min(H, cy + half))
        return to_pil(img).crop(box).resize((size, size))

    # ---- 1. toy through the pipeline (the ComfyUI run) ----
    masks = [Image.open(p).convert("RGB") for p in node_files("A. Masks")]
    gen = load_glb(node_files("G. Generated model")[0])
    fused = load_glb(node_files("F. v2.3 model")[0])
    s2 = load_glb(node_files("Final model (GLB, upright, S2)")[0])
    nbv_scene = load_glb(node_files("N. 3D")[0])
    t_mask = label(masks[0].crop((220, 140, 780, 700)).resize((300, 300)), "A. photo + mask (BiRefNet)")
    t_gen = label(orbit(*gen, 20, 15, 300), "G. generated (UniForge3D)")
    t_fused = label(orbit(*fused, 20, 15, 300), "F. fitted to the photos (v2.3.1)")
    t_s2 = label(orbit(*s2, 20, 15, 300), "S. surfel fit, final GLB (v2.4)")
    unc = Image.open(node_files("N. Uncertainty")[0]).convert("RGB")
    t_unc = label(unc.crop((0, 24, 360, 384)).resize((300, 300)), "N. how well each part is seen")
    sheet([[t_mask, t_gen, t_fused, t_s2, t_unc]]).save(os.path.join(args.out, "toy_stages.jpg"), quality=86)

    # photos vs surfel renders (S preview: 6 photos on top, renders below)
    sp = Image.open(node_files("S. Photos")[0]).convert("RGB")
    n = 6
    tw, th = sp.width // n, sp.height // 2
    pairs = []
    for k in range(n):
        ph = torch.from_numpy(np.asarray(sp.crop((k * tw, 0, (k + 1) * tw, th)))).float() / 255
        rd = torch.from_numpy(np.asarray(sp.crop((k * tw, th, (k + 1) * tw, 2 * th)))).float() / 255
        m = (rd < 0.97).any(-1)
        pairs.append([crop_to(ph, m, size=230), crop_to(rd, m, size=230)])
    top = [label(p[0], "photo") for p in pairs]
    bot = [label(p[1], "model (surfels)") for p in pairs]
    sheet([top, bot]).save(os.path.join(args.out, "toy_photos_vs_model.jpg"), quality=86)

    # final GLB from all sides
    views = [(0, 12, "front"), (60, 12, "front-right"), (120, 12, "back-right"), (180, 12, "back"), (270, 12, "left"), (0, 75, "top")]
    sheet([[label(orbit(*s2, a, e, 280), name) for a, e, name in views]]).save(os.path.join(args.out, "toy_model_views.jpg"), quality=86)

    # NBV from the run: map + previews; and the 3D scene
    nmap = Image.open(node_files("N. Where to stand")[0]).convert("RGB")
    nprev = Image.open(node_files("N. Suggested photos")[0]).convert("RGB")
    s1 = orbit(*nbv_scene, 150, 40, 520, zoom=0.9)
    s2_ = orbit(*nbv_scene, 330, 55, 520, zoom=0.9)
    nmap.resize((int(nmap.width * 0.8), int(nmap.height * 0.8))).save(os.path.join(args.out, "toy_nbv_map.png"))
    nprev.save(os.path.join(args.out, "toy_nbv_previews.jpg"), quality=88)
    sheet([[label(s1, "3D view: your photos (dark frustums), suggestions (red #1, orange #2, gold #3)"),
            label(s2_, "same scene from the other side")]]).save(os.path.join(args.out, "toy_nbv_scene.jpg"), quality=86)
    unc.save(os.path.join(args.out, "toy_nbv_uncertainty.jpg"), quality=86)

    # ---- 2. gallery: dense captures (photo + the v2.4 GLB from three sides); sparse own captures (generated vs v2.4) ----
    rows = []
    for name, nice in (("co3d_cup", "cup (phone video, CO3D)"), ("co3d_plant", "plant (phone video, CO3D)"),
                       ("gso_sofa", "toy sofa (synthetic, GSO)"), ("gso_mug", "mug (synthetic, GSO)"),
                       ("gso_shoe", "shoe (synthetic, GSO)")):
        c = bench_eval.Case(bench.load_examples([name])[0])
        i = c.train[0]
        photo = crop_to(c.images[i], c.masks[i] >= 0.5, size=240)
        g = load_glb(os.path.join(GLB_ROOT, name, "fused_splat_mesh.glb"))
        rows.append([label(photo, nice)] + [label(orbit(*g, a, 12, 240), f"v2.4 model, {a}°") for a in (0, 90, 180)])
    sheet(rows).save(os.path.join(args.out, "gallery.jpg"), quality=84)
    rows = []
    for name, nice in (("monument_589", "monument, 7 photos"), ("monument_616", "monument, 4 photos"),
                       ("monument_625", "arch, 6 photos")):
        c = bench_eval.Case(bench.load_examples([name])[0])
        i = c.train[0]
        photo = crop_to(c.images[i], c.masks[i] >= 0.5, size=240)
        gen = load_glb(os.path.join(GLB_ROOT, name, "gen_only.glb"))
        fin = load_glb(os.path.join(GLB_ROOT, name, "fused_splat_mesh.glb"))
        rows.append([label(photo, nice)] + [label(orbit(*gen, a, 10, 240), f"generated, {a}°") for a in (0, 90)]
                    + [label(orbit(*fin, a, 10, 240), f"v2.4 (photo colours), {a}°") for a in (0, 90)])
    sheet(rows).save(os.path.join(args.out, "sparse.jpg"), quality=84)

    # ---- 3. held-out photos vs methods (photos no method saw) ----
    methods = [("recon_v1_2", "reconstruction only"), ("gen_only", "generation only"), ("fused_v2_3_1", "v2.3.1 (fused)"),
               ("splat_dense", "3DGS splat (S1)"), ("fused_splat", "v2.4 surfels (S2)")]
    rows = []
    for name in ("toy", "co3d_cup", "co3d_plant", "gso_mug"):
        c = bench_eval.Case(bench.load_examples([name])[0])
        i = c.held[0]
        S_, H, W = c.masks.shape
        m = c.masks[i] >= 0.5
        row = [label(crop_to(c.images[i], m, size=220), "held-out photo")]
        for mth, nice in methods:
            k1 = recon._k1(c.dist, i)
            if mth in bench_eval.SPLAT_METHODS:
                model, _ = bench_eval.SPLAT_METHODS[mth][1](c)
                img, _ = model.render(c.K[i], c.E[i], k1, H, W)
            else:
                v, f, col = bench_eval.METHODS[mth][1](c)
                img, _ = bench_eval.render_mesh(v, f, col, c.K[i], c.E[i], k1, H, W)
            se = ((img - c.images[i]) ** 2).sum(-1) / 3
            psnr = 10 * np.log10(1 / max(float(se[m].mean()), 1e-10))
            row.append(label(crop_to(img, m, size=220), f"{nice} · {psnr:.1f} dB"))
        rows.append(row)
    sheet(rows).save(os.path.join(args.out, "heldout.jpg"), quality=84)

    # ---- 4. NBV examples from the benchmark (bench/nbv) ----
    nb = os.path.join(REPO, "bench", "nbv")
    pl = Image.open(os.path.join(nb, "co3d_plant", "uncertainty.jpg")).convert("RGB")
    pm = Image.open(os.path.join(nb, "co3d_plant", "where_to_stand.png")).convert("RGB")
    mm = Image.open(os.path.join(nb, "monument_616", "where_to_stand.png")).convert("RGB")
    pl.save(os.path.join(args.out, "plant_nbv_uncertainty.jpg"), quality=84)
    sheet([[pm.resize((520, 561)), mm.resize((520, 561))]]).save(os.path.join(args.out, "nbv_maps.jpg"), quality=86)
    for fn in sorted(os.listdir(args.out)):
        print(fn, os.path.getsize(os.path.join(args.out, fn)) // 1024, "KB")


if __name__ == "__main__":
    main()
