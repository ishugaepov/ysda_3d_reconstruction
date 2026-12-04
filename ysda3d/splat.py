"""Gaussian splats for the pipeline (plan 06_plan_3dgs.md): export a capture for a trainer, load and render splats.

export_colmap: an example's *training* photos as a COLMAP text model + RGBA images (photo + our mask as alpha,
    undistorted to PINHOLE), initial points from a photos-only surface. Brush trains on it with transparency
    forced to match, so the splat holds the object only.
load_ply: the standard 3DGS PLY (positions, f_dc/f_rest SH, logit opacity, log scales, wxyz quaternions).
render: 3DGS-style forward rendering at our cameras (EWA projection with a 0.3 px² low-pass, view-dependent SH
    colour, front-to-back compositing in thin depth slabs; SIMPLE_RADIAL k1 applied to the centres).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
         1.445305721320277, -0.5900435899266435]


# ------------------------------------------------------------------------------------------- export
def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """wxyz quaternion of a rotation matrix (COLMAP's convention for images.txt)."""
    m = R
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def _undistort(img: torch.Tensor, K: torch.Tensor, k1: float) -> torch.Tensor:
    """(H,W,C) image from a SIMPLE_RADIAL camera -> the same camera without distortion (PINHOLE)."""
    if not k1:
        return img
    H, W = img.shape[:2]
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32) + 0.5, torch.arange(W, dtype=torch.float32) + 0.5, indexing="ij")
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    d = 1 + k1 * (x * x + y * y)
    us, vs = K[0, 0] * x * d + K[0, 2], K[1, 1] * y * d + K[1, 2]
    grid = torch.stack([us / W * 2 - 1, vs / H * 2 - 1], -1)[None]
    return F.grid_sample(img.permute(2, 0, 1)[None].float(), grid, mode="bilinear", padding_mode="zeros",
                         align_corners=False)[0].permute(1, 2, 0)


def export_colmap(names, images, masks, valid, K, E, dist, views, init_points, init_colors, out_dir):
    """Write <out_dir>/images/*.png (RGBA) and <out_dir>/sparse/0/{cameras,images,points3D}.txt for `views`.

    images/masks/valid are canvas arrays (S,H,W[,3]); K is canvas intrinsics; E world->camera (COLMAP convention).
    Each photo is cropped to its valid region and undistorted; init points are written without tracks.
    """
    from PIL import Image
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "sparse", "0"), exist_ok=True)
    cams, imgs = [], []
    for n_out, i in enumerate(views, start=1):
        ys, xs = np.nonzero(np.asarray(valid[i]) > 0.5)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        Kc = K[i].clone().float()
        Kc[0, 2] -= x0
        Kc[1, 2] -= y0
        k1 = float(dist[i]) if dist is not None else 0.0
        rgba = torch.cat([torch.as_tensor(images[i][y0:y1, x0:x1]).float(),
                          torch.as_tensor(masks[i][y0:y1, x0:x1]).float()[..., None]], -1)
        rgba = _undistort(rgba, Kc, k1).clamp(0, 1)
        name = os.path.splitext(names[i])[0] + ".png"
        Image.fromarray((rgba.numpy() * 255 + 0.5).astype(np.uint8), "RGBA").save(os.path.join(out_dir, "images", name))
        h, w = rgba.shape[:2]
        cams.append(f"{n_out} PINHOLE {w} {h} {Kc[0, 0]:.6f} {Kc[1, 1]:.6f} {Kc[0, 2]:.6f} {Kc[1, 2]:.6f}")
        Ei = np.asarray(E[i], np.float64)
        q, t = _rotmat_to_quat(Ei[:3, :3]), Ei[:3, 3]
        # two lines per image in COLMAP's format: the pose, then the (here empty) list of 2D points
        imgs.append(f"{n_out} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {n_out} {name}\n\n")
    s0 = os.path.join(out_dir, "sparse", "0")
    open(os.path.join(s0, "cameras.txt"), "w").write("# Camera list\n" + "\n".join(cams) + "\n")
    open(os.path.join(s0, "images.txt"), "w").write("# Image list (no 2D points)\n" + "".join(imgs))
    P = np.asarray(init_points, np.float64)
    Cc = (np.clip(np.asarray(init_colors, np.float64), 0, 1) * 255).astype(int)
    with open(os.path.join(s0, "points3D.txt"), "w") as fh:
        fh.write("# 3D point list (no tracks)\n")
        for k, (p, cc) in enumerate(zip(P, Cc), start=1):
            fh.write(f"{k} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {cc[0]} {cc[1]} {cc[2]} 0\n")
    return out_dir


# ------------------------------------------------------------------------------------------- load
def load_ply(path: str) -> dict:
    """3DGS PLY -> means (N,3), quats wxyz (N,4), scales (N,3), opacity (N,), sh (N,K,3) with K = (deg+1)²."""
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        n = int(next(h.split()[-1] for h in header if h.startswith("element vertex")))
        props = [h.split() for h in header if h.startswith("property")]
        types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}
        if any(p[1] not in types for p in props):
            raise ValueError(f"unsupported PLY property types in {path}")
        dt = np.dtype([(p[2], types[p[1]]) for p in props])
        a = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt, count=n)
    col = lambda k: torch.from_numpy(np.ascontiguousarray(a[k]).astype(np.float32))  # noqa: E731
    names = a.dtype.names
    means = torch.stack([col("x"), col("y"), col("z")], 1)
    dc = torch.stack([col(f"f_dc_{i}") for i in range(3)], 1)[:, None, :]
    rest_names = sorted([k for k in names if k.startswith("f_rest_")], key=lambda k: int(k.split("_")[-1]))
    if rest_names:
        rest = torch.stack([col(k) for k in rest_names], 1).reshape(len(means), 3, -1).transpose(1, 2)  # (N,K-1,3)
        sh = torch.cat([dc, rest], 1)
    else:
        sh = dc
    quats = F.normalize(torch.stack([col(f"rot_{i}") for i in range(4)], 1), dim=-1)
    scales = torch.exp(torch.stack([col(f"scale_{i}") for i in range(3)], 1))
    opacity = torch.sigmoid(col("opacity"))
    return {"means": means, "quats": quats, "scales": scales, "opacity": opacity, "sh": sh}


def sample_points(sp: dict, per_gaussian: int = 8, min_opacity: float = 0.1, seed: int = 0):
    """Points drawn inside each opaque Gaussian (N(μ, Σ), clipped at 1.5σ) and their diffuse colours, for
    meshing: Gaussians are smaller than practical grid cells, so their centres alone leave gaps."""
    keep = sp["opacity"] >= min_opacity
    m, q, s, sh = sp["means"][keep], sp["quats"][keep], sp["scales"][keep], sp["sh"][keep]
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(len(m), per_gaussian, 3, generator=g).clamp(-1.5, 1.5)
    R = _quat_to_rot(q)
    P = m[:, None, :] + torch.einsum("nij,nkj->nki", R, z * s[:, None, :])
    rgb = (SH_C0 * sh[:, 0] + 0.5).clamp(0, 1)
    return P.reshape(-1, 3), rgb[:, None, :].expand(-1, per_gaussian, 3).reshape(-1, 3)


def transform(sp: dict, A: torch.Tensor, scale: float, b: torch.Tensor, keep_view_dependence: bool = False) -> dict:
    """The splat under x -> scale·A·x + b (A a rotation). Higher SH bands would need rotating too; unless
    keep_view_dependence, they are dropped (diffuse colours), which is what a viewing copy needs."""
    qa = torch.from_numpy(_rotmat_to_quat(np.asarray(A, np.float64))).float()
    w1, x1, y1, z1 = qa
    w2, x2, y2, z2 = sp["quats"].unbind(-1)
    q = torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)
    sh = sp["sh"] if keep_view_dependence else sp["sh"][:, :1]
    return {"means": scale * sp["means"] @ A.float().T + b.float(), "quats": F.normalize(q, dim=-1),
            "scales": sp["scales"] * scale, "opacity": sp["opacity"], "sh": sh}


def save_ply(sp: dict, path: str):
    """Standard 3DGS binary PLY (readable by Brush, ComfyUI's Load 3D, SuperSplat, ...)."""
    N, K = len(sp["means"]), sp["sh"].shape[1]
    cols = [("x", sp["means"][:, 0]), ("y", sp["means"][:, 1]), ("z", sp["means"][:, 2])]
    cols += [(n, torch.zeros(N)) for n in ("nx", "ny", "nz")]
    cols += [(f"f_dc_{i}", sp["sh"][:, 0, i]) for i in range(3)]
    if K > 1:
        rest = sp["sh"][:, 1:].transpose(1, 2).reshape(N, -1)        # channel-major, as the 3DGS reference
        cols += [(f"f_rest_{i}", rest[:, i]) for i in range(rest.shape[1])]
    o = sp["opacity"].clamp(1e-6, 1 - 1e-6)
    cols += [("opacity", torch.log(o / (1 - o)))]
    cols += [(f"scale_{i}", torch.log(sp["scales"][:, i].clamp(min=1e-12))) for i in range(3)]
    cols += [(f"rot_{i}", sp["quats"][:, i]) for i in range(4)]
    arr = np.stack([c.float().numpy() for _, c in cols], 1).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % N
    header += "".join(f"property float {n}\n" for n, _ in cols) + "end_header\n"
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(arr.tobytes())


# ------------------------------------------------------------------------------------------- render
def sh_to_rgb(sh: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """View-dependent colour from SH coefficients (N,K,3), K in {1,4,9,16}, unit view directions (N,3)."""
    K = sh.shape[1]
    out = SH_C0 * sh[:, 0]
    if K >= 4:
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        out = out - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
        if K >= 9:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            out = (out + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5] + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6]
                   + SH_C2[3] * xz * sh[:, 7] + SH_C2[4] * (xx - yy) * sh[:, 8])
            if K >= 16:
                out = (out + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
                       + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11] + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                       + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + SH_C3[5] * z * (xx - yy) * sh[:, 14]
                       + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return (out + 0.5).clamp(min=0)


def _quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def render(splat: dict, K: torch.Tensor, E: torch.Tensor, H: int, W: int, k1: float = 0.0, bg: float = 1.0,
           slab: int = 4096, near: float = 1e-3, boxes=(5, 9, 17, 33, 65, 129)):
    """Image (H,W,3) and alpha (H,W) of a splat seen by camera (K, E world->camera); pixel centres at +0.5."""
    m, q, s, o, sh = (splat[k].float() for k in ("means", "quats", "scales", "opacity", "sh"))
    R, t = E[:3, :3].float(), E[:3, 3].float()
    Xc = m @ R.T + t
    z = Xc[:, 2]
    keep = z > near
    Xc, m, q, s, o, sh, z = Xc[keep], m[keep], q[keep], s[keep], o[keep], sh[keep], z[keep]
    x, y = Xc[:, 0] / z, Xc[:, 1] / z
    if k1:
        d = 1 + k1 * (x * x + y * y)
        x, y = x * d, y * d
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = fx * x + cx, fy * y + cy
    # EWA: 2D covariance J W Σ Wᵀ Jᵀ (+ 0.3 px² low-pass, as in 3DGS)
    Rg = _quat_to_rot(q)
    Sig = Rg @ torch.diag_embed(s * s) @ Rg.transpose(1, 2)
    Wc = R[None] @ Sig @ R.T[None]
    J = torch.zeros(len(z), 2, 3)
    J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * Xc[:, 0] / (z * z)
    J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * Xc[:, 1] / (z * z)
    cov = J @ Wc @ J.transpose(1, 2)
    a, b, c = cov[:, 0, 0] + 0.3, cov[:, 0, 1], cov[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp(min=1e-12)
    ca, cb, cc = c / det, -b / det, a / det                                     # conic (inverse covariance)
    lam = 0.5 * (a + c) + torch.sqrt((0.25 * (a - c) ** 2 + b * b).clamp(min=0))
    rad = torch.ceil(3 * torch.sqrt(lam))
    on = (u + rad > 0) & (u - rad < W) & (v + rad > 0) & (v - rad < H) & (o > 1 / 255)
    centres = -torch.linalg.solve(R, t)
    rgb = sh_to_rgb(sh, F.normalize(m - centres, dim=-1))
    idx = torch.nonzero(on).squeeze(1)
    idx = idx[torch.argsort(z[idx])]                                            # front to back
    T = torch.ones(H * W)
    acc = torch.zeros(H * W, 3)
    for k0 in range(0, len(idx), slab):                                         # thin depth slabs
        g = idx[k0:k0 + slab]
        pix_all, al_all, col_all = [], [], []
        prev = 0
        for box in boxes:
            sel = g[(2 * rad[g] + 1 > prev) & (2 * rad[g] + 1 <= box)] if box != boxes[-1] else g[2 * rad[g] + 1 > prev]
            prev = box
            if len(sel) == 0:
                continue
            off = torch.arange(box, dtype=torch.float32) - box // 2
            oy, ox = torch.meshgrid(off, off, indexing="ij")
            px = torch.floor(u[sel])[:, None] + ox.reshape(-1)[None]
            py = torch.floor(v[sel])[:, None] + oy.reshape(-1)[None]
            dx, dy = px + 0.5 - u[sel][:, None], py + 0.5 - v[sel][:, None]
            power = -0.5 * (ca[sel][:, None] * dx * dx + cc[sel][:, None] * dy * dy) - cb[sel][:, None] * dx * dy
            al = (o[sel][:, None] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
            ok = (al >= 1 / 255) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            pix_all.append((py * W + px).long()[ok])
            al_all.append(al[ok])
            col_all.append(rgb[sel][:, None, :].expand(-1, box * box, 3)[ok])
        if not pix_all:
            continue
        pix, al, col = torch.cat(pix_all), torch.cat(al_all), torch.cat(col_all)
        logT = torch.zeros(H * W).index_add_(0, pix, torch.log1p(-al))          # slab transmittance
        wsum = torch.zeros(H * W).index_add_(0, pix, al)
        csum = torch.zeros(H * W, 3).index_add_(0, pix, al[:, None] * col)
        A = 1 - torch.exp(logT)                                                 # slab opacity
        hit = wsum > 0
        acc[hit] += (T[hit] * A[hit])[:, None] * csum[hit] / wsum[hit][:, None]
        T = T * torch.exp(logT)
    img = acc + T[:, None] * bg
    return img.reshape(H, W, 3).clamp(0, 1), (1 - T).reshape(H, W)
