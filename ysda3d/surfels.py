"""S2 of the 3DGS plan (06_plan_3dgs.md §3.2): Gaussian surfels on the registered generated mesh, fitted to the
training photos together with small camera and exposure corrections.

Model
- N surfels sampled on the mesh: anchor p, outward normal n, tangent frame (t1, t2).
- Per surfel: an offset along n (bounded by ±eps), two log tangent scales and an in-plane angle, an opacity and a
  colour (logits).
- Per training photo: a camera correction (rotation, translation; pulled to zero) and an affine colour (gain and
  bias per channel; their mean over the photos is fixed to the identity, so the model's colours stay absolute).
- Global: a similarity correction of the registration about the mesh centre. It is shared by every camera, so,
  unlike the per-photo corrections, it carries over to views that weren't used for fitting.

Renderer (differentiable surface splatting: Zwicker et al. 2001, Yifan et al. 2019)
- Visibility comes from the base mesh's z-buffer. A surfel takes part in a view if it faces the camera and its
  centre isn't behind the visible surface by more than tau; its footprint reaches a pixel unless that pixel shows
  a surface closer than the surfel by more than tau. No sorting is needed: one surface layer per pixel.
- EWA footprint: the projected 3D covariance plus a 0.3 px² low-pass, on a fixed (2R+1)² pixel stencil.
- Colour is the normalised weighted blend of the footprints; alpha = 1 - exp(-sum of weights).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------- geometry helpers
def _skew(k: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(k[..., 0])
    return torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1),
                        torch.stack([k[..., 2], z, -k[..., 0]], -1),
                        torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)


def rodrigues(w: torch.Tensor) -> torch.Tensor:
    """Axis-angle (..., 3) -> rotation matrices (..., 3, 3); smooth at zero."""
    t2 = (w * w).sum(-1)[..., None, None]
    t = torch.sqrt(t2 + 1e-20)
    a = torch.where(t2 < 1e-10, 1 - t2 / 6, torch.sin(t) / t)
    b = torch.where(t2 < 1e-10, 0.5 - t2 / 24, (1 - torch.cos(t)) / (t2 + 1e-20))
    S = _skew(w)
    return torch.eye(3, dtype=w.dtype, device=w.device) + a * S + b * (S @ S)


def sample_surface(v: torch.Tensor, f: torch.Tensor, n: int, seed: int = 0):
    """Area-weighted points on the mesh, with their face ids and barycentric weights."""
    g = torch.Generator().manual_seed(seed)
    tri = v[f]
    area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
    fi = torch.multinomial(area / area.sum(), n, replacement=True, generator=g)
    r1, r2 = torch.rand(n, generator=g).sqrt(), torch.rand(n, generator=g)
    w = torch.stack([1 - r1, r1 * (1 - r2), r1 * r2], -1)
    return (tri[fi] * w[..., None]).sum(1), fi, w


def face_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    tri = v[f]
    return F.normalize(torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)


def signed_volume(v: torch.Tensor, f: torch.Tensor) -> float:
    tri = v[f].double()
    return float((tri[:, 0] * torch.linalg.cross(tri[:, 1], tri[:, 2], dim=-1)).sum() / 6)


def mesh_zbuffer(v: torch.Tensor, f: torch.Tensor, K: torch.Tensor, E: torch.Tensor, k1: float, H: int, W: int,
                 near: float = 1e-4) -> torch.Tensor:
    """Depth of the frontmost surface per pixel centre (H, W), inf where the mesh doesn't cover the pixel.
    Same conventions as bench_eval.render_mesh (k1 applied to the vertices, pixel centres at +0.5)."""
    from .synth import rasterize
    v, f = v.float().cpu(), f.long().cpu()
    K, E = K.float().cpu(), E.float().cpu()
    Xc = v @ E[:3, :3].T + E[:3, 3]
    z = Xc[:, 2]
    good = (z[f] > near).all(1)
    zs = z.clamp(min=near)
    x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
    if k1:
        r2 = x * x + y * y
        x, y = x * (1 + k1 * r2), y * (1 + k1 * r2)
    fg = f[good]
    fid, bary = rasterize(K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2], 1.0 / zs, fg, H, W)
    fid, bary = fid.reshape(-1), bary.reshape(-1, 3)
    depth = torch.full((H * W,), float("inf"))
    cov = fid >= 0
    zinv = (bary[cov] * (1.0 / zs)[fg[fid[cov]]]).sum(1)
    depth[cov] = 1.0 / zinv.clamp(min=1e-12)
    return depth.reshape(H, W)


# ------------------------------------------------------------------------------------------- model
class Surfels(torch.nn.Module):
    def __init__(self, anchor, normal, color, spacing: float, eps: float, opacity: float = 0.9, sh_degree: int = 0,
                 min_opacity: float = 0.5):
        super().__init__()
        n = F.normalize(normal, dim=-1)
        a = torch.where((n[:, :1].abs() < 0.9), torch.tensor([[1.0, 0, 0]]), torch.tensor([[0, 1.0, 0]]))
        t1 = F.normalize(torch.linalg.cross(n, a, dim=-1), dim=-1)
        t2 = torch.linalg.cross(n, t1, dim=-1)
        for name, x in (("anchor", anchor), ("normal", n), ("t1", t1), ("t2", t2), ("c0", color.clamp(0, 1))):
            self.register_buffer(name, x.float().contiguous())
        self.eps, self.min_opacity = float(eps), float(min_opacity)
        N = len(anchor)
        self.offset = torch.nn.Parameter(torch.zeros(N))
        self.log_scale = torch.nn.Parameter(torch.full((N, 2), math.log(0.6 * spacing)))
        self.angle = torch.nn.Parameter(torch.zeros(N))
        o = (opacity - min_opacity) / (1 - min_opacity)
        self.opac = torch.nn.Parameter(torch.full((N,), math.log(o / (1 - o))))
        c = color.float().clamp(0.02, 0.98)
        self.color = torch.nn.Parameter(torch.log(c / (1 - c)))
        # view dependence: real spherical harmonics of degree 1..sh_degree, added to the colour logits
        self.sh = torch.nn.Parameter(torch.zeros(N, (sh_degree + 1) ** 2 - 1, 3))

    def positions(self, idx=None):
        sl = slice(None) if idx is None else idx
        return self.anchor[sl] + (self.eps * torch.tanh(self.offset[sl]))[:, None] * self.normal[sl]

    def axes(self, idx=None):
        """Scaled tangent axes (N,3) x 2 and a thin normal axis: the surfel's covariance is sum a aᵀ."""
        sl = slice(None) if idx is None else idx
        s = self.log_scale[sl].exp()
        c, sn = torch.cos(self.angle[sl])[:, None], torch.sin(self.angle[sl])[:, None]
        t1, t2 = self.t1[sl], self.t2[sl]
        a1 = (c * t1 + sn * t2) * s[:, :1]
        a2 = (-sn * t1 + c * t2) * s[:, 1:]
        a3 = self.normal[sl] * (0.05 * s.min(1).values)[:, None]
        return a1, a2, a3

    def opacity(self, idx=None):
        """Opacity in [min_opacity, 1): surfels sit on the generated surface, so the photos may thin them but not erase
        them (with inconsistent cameras, erasing left holes in unseen views; journal 0020)."""
        o = self.opac if idx is None else self.opac[idx]
        return self.min_opacity + (1 - self.min_opacity) * torch.sigmoid(o)

    def colors(self):
        return torch.sigmoid(self.color)


class Similarity(torch.nn.Module):
    """x -> s R (x - c) + c + t·extent: the correction of the registration (identity at start)."""

    def __init__(self, centre, extent: float):
        super().__init__()
        self.register_buffer("centre", centre.float().reshape(3))
        self.extent = float(extent)
        self.log_s = torch.nn.Parameter(torch.zeros(1))
        self.w = torch.nn.Parameter(torch.zeros(3))
        self.t = torch.nn.Parameter(torch.zeros(3))

    def matrix(self):
        return self.log_s.exp(), rodrigues(self.w)

    def points(self, x):
        s, R = self.matrix()
        return s * (x - self.centre) @ R.T + self.centre + self.t * self.extent

    def vectors(self, a):
        s, R = self.matrix()
        return s * a @ R.T


class Lattice(torch.nn.Module):
    """A smooth non-rigid correction: trilinear interpolation of displacements on an L³ lattice over the mesh's
    box (padded). It absorbs shape differences between the generated mesh and the object (a taper, proportions)
    that a similarity can't; its smoothness and size are regularised."""

    def __init__(self, lo, hi, extent: float, n: int = 8):
        super().__init__()
        pad = 0.05 * (hi - lo) + 1e-6
        self.register_buffer("lo", (lo - pad).float().reshape(3))
        self.register_buffer("hi", (hi + pad).float().reshape(3))
        self.extent, self.n = float(extent), int(n)
        self.disp = torch.nn.Parameter(torch.zeros(n, n, n, 3))       # in units of the extent

    def forward(self, x):
        n = self.n
        t = ((x - self.lo) / (self.hi - self.lo)).clamp(0, 1) * (n - 1)
        i0 = t.floor().clamp(0, n - 2).long()
        fr = t - i0
        out = 0
        for dx in (0, 1):
            wx = fr[:, 0] if dx else 1 - fr[:, 0]
            for dy in (0, 1):
                wy = fr[:, 1] if dy else 1 - fr[:, 1]
                for dz in (0, 1):
                    wz = fr[:, 2] if dz else 1 - fr[:, 2]
                    out = out + (wx * wy * wz)[:, None] * self.disp[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        return x + out * self.extent

    def penalty(self):
        d = self.disp
        smooth = sum(((d.narrow(k, 1, self.n - 1) - d.narrow(k, 0, self.n - 1)) ** 2).sum() for k in range(3))
        return smooth, (d ** 2).sum()


class Warp(torch.nn.Module):
    """Registration correction: the lattice, then the similarity. Vectors at a point are mapped by finite
    differences (the warp is smooth and the vectors short)."""

    def __init__(self, v, extent: float, lattice: int = 8):
        super().__init__()
        self.sim = Similarity(v.mean(0), extent)
        self.lat = Lattice(v.min(0).values, v.max(0).values, extent, lattice) if lattice else None

    def points(self, x):
        return self.sim.points(self.lat(x) if self.lat is not None else x)

    def frame(self, x, vecs):
        """Warped points and warped vectors attached to them."""
        y = self.points(x)
        if self.lat is None:
            return y, [self.sim.vectors(a) for a in vecs]
        return y, [self.points(x + a) - y for a in vecs]


class PhotoCorrections(torch.nn.Module):
    """Per training photo: camera correction (rotation about the camera, translation) and an affine colour."""

    def __init__(self, n: int, extent: float):
        super().__init__()
        self.extent = float(extent)
        self.w = torch.nn.Parameter(torch.zeros(n, 3))
        self.t = torch.nn.Parameter(torch.zeros(n, 3))
        self.log_gain = torch.nn.Parameter(torch.zeros(n, 3))
        self.bias = torch.nn.Parameter(torch.zeros(n, 3))

    def camera(self, j, R, t):
        dR = rodrigues(self.w[j])
        return dR @ R, dR @ t + self.t[j] * self.extent

    def colour(self, j):
        return (self.log_gain[j] - self.log_gain.mean(0)).exp(), self.bias[j] - self.bias.mean(0)


# ------------------------------------------------------------------------------------------- renderer
def sh_basis(d: torch.Tensor, n: int) -> torch.Tensor:
    """Real spherical harmonics of degrees 1..3 (n = 3, 8 or 15 functions) at unit directions d (N,3), without the
    constant term."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    b = [0.4886025 * y, 0.4886025 * z, 0.4886025 * x]
    if n > 3:
        b += [1.0925484 * x * y, 1.0925484 * y * z, 0.3153916 * (3 * z * z - 1), 1.0925484 * x * z,
              0.5462742 * (x * x - y * y)]
    if n > 8:
        xx, yy, zz = x * x, y * y, z * z
        b += [0.5900436 * y * (3 * xx - yy), 2.8906114 * x * y * z, 0.4570458 * y * (4 * zz - xx - yy),
              0.3731763 * z * (2 * zz - 3 * xx - 3 * yy), 0.4570458 * x * (4 * zz - xx - yy),
              1.4453057 * z * (xx - yy), 0.5900436 * x * (xx - 3 * yy)]
    return torch.stack(b[:n], -1)


def render(sf: Surfels, G: Warp | None, K, R, t, k1: float, H: int, W: int, zbuf, tau: float,
           gain=None, bias=None, bg: float = 1.0, radius: int = 3, near: float = 1e-3, bucket: int = 32768):
    """Image (H,W,3) and alpha (H,W) of the surfels seen by camera (K; R, t world->camera), differentiable in
    every surfel parameter, the warp and the camera. zbuf: the (warped) base mesh's depth at this camera (H,W).
    Which surfels take part is decided without gradients; only those are warped and splatted differentiably.
    The lattice moves the surfels; their axes follow the similarity only (the lattice is smooth and its local
    rotation of a surfel-sized axis is negligible)."""
    dev = sf.anchor.device
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def project(Xc):
        z = Xc[:, 2]
        zs = z.clamp(min=near)
        x0, y0 = Xc[:, 0] / zs, Xc[:, 1] / zs
        xd, yd = x0, y0
        if k1:
            r2 = x0 * x0 + y0 * y0
            xd, yd = x0 * (1 + k1 * r2), y0 * (1 + k1 * r2)
        return fx * xd + cx, fy * yd + cy, z, zs, x0, y0

    with torch.no_grad():
        X = sf.positions()
        n = sf.normal
        if G is not None:
            X, n = G.points(X), G.sim.vectors(n)
        Xc = X @ R.T + t
        u, v, z, _, _, _ = project(Xc)
        facing = ((n @ R.T) * Xc).sum(-1) < 0
        iu, iv = torch.floor(u).long(), torch.floor(v).long()
        inside = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        zc = torch.where(inside, zbuf[iv.clamp(0, H - 1), iu.clamp(0, W - 1)], torch.full_like(z, float("inf")))
        keep = (z > near) & facing & (iu >= -radius) & (iu < W + radius) & (iv >= -radius) & (iv < H + radius) \
            & (z < zc + tau)
        sel = torch.nonzero(keep).squeeze(1)
        # Pad the selection to a multiple of `bucket` (padding weighs nothing): on MPS every new tensor shape
        # compiles new kernels, and a visible count that changes every step made long fits ever slower.
        n_real = len(sel)
        size = max(bucket, -(-n_real // bucket) * bucket)
        sel = torch.cat([sel, sel.new_zeros(size - n_real)])
        valid = torch.arange(size, device=dev) < n_real
        iu, iv = iu[sel], iv[sel]
    X = sf.positions(sel)
    a1, a2, a3 = sf.axes(sel)
    if G is not None:
        X = G.points(X)
        a1, a2, a3 = G.sim.vectors(a1), G.sim.vectors(a2), G.sim.vectors(a3)
    u, v, _, zsel, x0s, y0s = project(X @ R.T + t)
    # EWA: Σ2 = Σ_k (J a_k)(J a_k)ᵀ + 0.3 I with J the perspective Jacobian at the centre (distortion ignored)
    sxx = syy = sxy = 0.0
    for a in (a1, a2, a3):
        ac = a @ R.T
        mx = fx * (ac[:, 0] - x0s * ac[:, 2]) / zsel
        my = fy * (ac[:, 1] - y0s * ac[:, 2]) / zsel
        sxx, syy, sxy = sxx + mx * mx, syy + my * my, sxy + mx * my
    sxx, syy = sxx + 0.3, syy + 0.3
    det = (sxx * syy - sxy * sxy).clamp(min=1e-12)
    ca, cb, cc = syy / det, -sxy / det, sxx / det
    op = sf.opacity(sel)
    logit = sf.color[sel]
    if sf.sh.shape[1]:
        centre = -(R.T @ t)
        logit = logit + (sh_basis(F.normalize(X - centre, dim=-1), sf.sh.shape[1])[..., None] * sf.sh[sel]).sum(1)
    col = torch.sigmoid(logit)
    # fixed stencil around the centre pixel
    o = torch.arange(-radius, radius + 1, device=dev)
    oy, ox = torch.meshgrid(o, o, indexing="ij")
    ox, oy = ox.reshape(1, -1), oy.reshape(1, -1)
    with torch.no_grad():
        px, py = iu[:, None] + ox, iv[:, None] + oy
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H) & valid[:, None]
        pix = (py.clamp(0, H - 1) * W + px.clamp(0, W - 1))
        ok &= zsel[:, None] < zbuf.reshape(-1)[pix] + tau
    dx = px.float() + 0.5 - u[:, None]
    dy = py.float() + 0.5 - v[:, None]
    q = ca[:, None] * dx * dx + 2 * cb[:, None] * dx * dy + cc[:, None] * dy * dy
    wgt = op[:, None] * torch.exp(-0.5 * q) * (ok & (q < 9.0)).float()
    pix, wgt2 = pix.reshape(-1), wgt.reshape(-1)
    den = torch.zeros(H * W, device=dev).index_add(0, pix, wgt2)
    num = torch.zeros(H * W, 3, device=dev).index_add(0, pix, (wgt[..., None] * col[:, None]).reshape(-1, 3))
    alpha = 1 - torch.exp(-den)
    c = num / (den[:, None] + 1e-8)
    if gain is not None:
        c = c * gain + bias
    img = alpha[:, None] * c + (1 - alpha[:, None]) * bg
    return img.reshape(H, W, 3), alpha.reshape(H, W)


# ------------------------------------------------------------------------------------------- fitting
def default_count(v, f, K, E, hw, px_per_surfel: float = 1.5, lo: int = 150_000, hi: int = 1_200_000) -> int:
    """Enough surfels for about one per `px_per_surfel` pixels at the median training distance."""
    area = float(torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1).norm(dim=-1).sum() / 2)
    centre = v.mean(0)
    z = torch.stack([(E[i, :3, :3] @ centre + E[i, :3, 3])[2] for i in range(len(E))])
    fpx = (z / K[:, 0, 0]).median()                         # world size of one pixel at the object
    return int(min(hi, max(lo, area / (px_per_surfel * float(fpx) ** 2))))


def fit(*args, **kwargs):
    """Fit surfels on mesh (v, f) (already registered into the cameras' frame), initial per-vertex colours
    `colors`, to training views (K, E, dist, images (S,H,W,3), masks (S,H,W)). Returns a dict of CPU tensors.
    Gradients are switched on here, whatever the caller's mode (the benchmark scores with them off)."""
    with torch.enable_grad():
        return _fit(*args, **kwargs)


def _fit(v, f, colors, K, E, dist, images, masks, *, n_surfels: int | None = None, px_per_surfel: float = 0.5,
        iters: int = 2000,
        device: str = "mps", eps_frac: float = 0.005, tau_frac: float = 0.015, radius: int = 3,
        w_alpha: float = 1.0, w_color_prior: float = 1e-3, w_offset_smooth: float = 0.1, w_cam: float = 1e-2,
        w_expo: float = 1e-3, lattice: int = 8, w_lattice: float = 0.01, lr_lattice: float = 2e-3,
        lr_cam: float = 2e-4, sh_degree: int | None = None, w_sh: float = 1e-3, warmup: int = 300,
        zbuf_every: int = 400, min_opacity: float = 0.5, min_scale: float = 0.5, lattice_cap: float = 0.03,
        seed: int = 0, log=print, progress=None):
    t_start = time.time()
    torch.manual_seed(seed)
    v, f = v.float().cpu(), f.long().cpu()
    S, H, W = masks.shape
    k1s = [float(dist[i]) if dist is not None else 0.0 for i in range(S)]
    if sh_degree is None:            # view dependence needs views to constrain it: 15 functions want >= 12 photos
        sh_degree = 3 if S >= 12 else 1 if S >= 5 else 0
    extent = float((v.max(0).values - v.min(0).values).norm())
    outward = 1.0 if signed_volume(v, f) > 0 else -1.0
    N = n_surfels or default_count(v, f, K.float(), E.float(), (H, W), px_per_surfel)
    P, fi, bw = sample_surface(v, f, N, seed)
    nrm = face_normals(v, f)[fi] * outward
    col = (colors.float()[f[fi]] * bw[..., None]).sum(1)
    area = float(torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1).norm(dim=-1).sum() / 2)
    spacing = math.sqrt(area / N)
    log(f"surfels: {N} (spacing {spacing / extent * 100:.3f}% of the extent), {S} training views {W}x{H}, "
        f"view dependence degree {sh_degree}")
    dev = torch.device(device)
    sf = Surfels(P, nrm, col, spacing, eps_frac * extent, sh_degree=sh_degree, min_opacity=min_opacity).to(dev)
    assert lattice >= 2, "the lattice needs at least 2 nodes per axis"
    G = Warp(v, extent, lattice).to(dev)
    pc = PhotoCorrections(S, extent).to(dev)
    tau = tau_frac * extent
    # offset smoothness: k nearest anchors
    from scipy.spatial import cKDTree
    _, nb = cKDTree(P.numpy()).query(P.numpy(), k=7)
    nb = torch.from_numpy(nb[:, 1:]).long().to(dev)
    imgs = images.float().to(dev)
    msk = masks.float().to(dev)
    target = imgs * msk[..., None] + (1 - msk[..., None])
    Ks, Rs, ts = K.float().to(dev), E[:, :3, :3].float().to(dev), E[:, :3, 3].float().to(dev)

    opt = torch.optim.Adam([
        {"params": [sf.color], "lr": 0.02},
        {"params": [sf.opac], "lr": 0.02},
        {"params": [sf.log_scale, sf.angle], "lr": 0.005},
        {"params": [sf.offset], "lr": 0.01},
        {"params": [G.sim.log_s, G.sim.w, G.sim.t], "lr": 2e-4},
        {"params": [G.lat.disp], "lr": lr_lattice},
        {"params": [pc.w, pc.t], "lr": lr_cam},
        {"params": [pc.log_gain, pc.bias], "lr": 2e-3},
        {"params": [sf.sh], "lr": 0.01},
    ], eps=1e-15)
    late = {3, 4, 5, 6, 7, 8}             # offsets, similarity, lattice, cameras, exposure, view dependence: later
    base_lr = [g["lr"] for g in opt.param_groups]

    def zbuffers():
        with torch.no_grad():
            vg = G.points(v.to(dev)).cpu()
            out = []
            for j in range(S):
                Rj, tj = pc.camera(j, Rs[j], ts[j])
                Ej = torch.eye(4)
                Ej[:3, :3], Ej[:3, 3] = Rj.cpu(), tj.cpu()
                out.append(mesh_zbuffer(vg, f, K[j], Ej, k1s[j], H, W).to(dev))
            return out

    t0 = time.time()
    zb = zbuffers()
    log(f"z-buffers: {time.time() - t0:.1f}s")
    order = torch.randperm(S)
    hist = []
    for it in range(iters):
        if it and it % zbuf_every == 0:
            zb = zbuffers()
        j = int(order[it % S])
        if it % S == S - 1:
            order = torch.randperm(S)
        frac = it / max(1, iters - 1)
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = base_lr[gi] * 0.1 ** frac * (it >= warmup or gi not in late)
        Rj, tj = pc.camera(j, Rs[j], ts[j])
        gain, bias = pc.colour(j)
        img, alpha = render(sf, G, Ks[j], Rj, tj, k1s[j], H, W, zb[j], tau, gain, bias, radius=radius)
        # colours learn only from object pixels (soft mask weight); the outline is the alpha loss's job. Otherwise,
        # wherever a camera disagrees with the others, surfels outside its mask are pushed to the background colour.
        l_img = (msk[j][..., None] * (img - target[j]).abs()).mean()
        l_alpha = (alpha - msk[j]).abs().mean()
        l_prior = ((sf.colors() - sf.c0) ** 2).mean()
        off = torch.tanh(sf.offset)
        l_smooth = ((off[:, None] - off[nb]) ** 2).mean()
        l_cam = (pc.w ** 2).sum() / (math.radians(0.5) ** 2) + (pc.t ** 2).sum() / (0.005 ** 2)
        l_expo = (pc.log_gain ** 2).sum() + (pc.bias ** 2).sum()
        loss = l_img + w_alpha * l_alpha + w_color_prior * l_prior + w_offset_smooth * l_smooth \
            + w_cam * l_cam / S + w_expo * l_expo / S
        if G.lat is not None:
            l_ls, l_lm = G.lat.penalty()
            loss = loss + w_lattice * (l_ls + 0.1 * l_lm)
        if sf.sh.shape[1]:
            loss = loss + w_sh * (sf.sh ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            # Bounds that dense, consistent captures never reach, but that stop inconsistent cameras (the monuments)
            # from erasing surfels (tiny footprints) or bending the mesh far out of shape (journal 0020).
            sf.log_scale.clamp_(math.log(min_scale * spacing), math.log(4 * spacing))
            G.lat.disp.clamp_(-lattice_cap, lattice_cap)
        if progress is not None:
            progress(it + 1, iters)
        if it % 100 == 0 or it == iters - 1:
            with torch.no_grad():
                m = msk[j] >= 0.5
                psnr = float(-10 * torch.log10(((img - imgs[j]) ** 2).mean(-1)[m].mean().clamp(min=1e-10)))
            hist.append((it, psnr, float(l_alpha.detach())))
            mem = torch.mps.current_allocated_memory() / 2 ** 30 if dev.type == "mps" else 0.0
            log(f"  it {it:5d}  view {j:2d}  L1 {float(l_img):.4f}  alpha {float(l_alpha):.4f}  train PSNR(mask) {psnr:.2f}"
                f"  {(time.time() - t0) / (it + 1):.3f}s/it  mps {mem:.1f} GB")
    with torch.no_grad():
        s = float(G.sim.log_s.exp())
        lat_disp = G.lat.disp.norm(dim=-1).max()                    # largest lattice displacement / extent
    out = {
        "anchor": sf.anchor.cpu(), "normal": sf.normal.cpu(), "t1": sf.t1.cpu(), "t2": sf.t2.cpu(),
        "eps": sf.eps, "min_opacity": sf.min_opacity, "offset": sf.offset.detach().cpu(), "log_scale": sf.log_scale.detach().cpu(),
        "angle": sf.angle.detach().cpu(), "opac": sf.opac.detach().cpu(), "color": sf.color.detach().cpu(),
        "sh": sf.sh.detach().cpu(),
        "c0": sf.c0.cpu(),
        "G": {"centre": G.sim.centre.cpu(), "extent": G.sim.extent, "log_s": G.sim.log_s.detach().cpu(),
              "w": G.sim.w.detach().cpu(), "t": G.sim.t.detach().cpu(),
              "lattice": None if G.lat is None else {"lo": G.lat.lo.cpu(), "hi": G.lat.hi.cpu(), "n": G.lat.n,
                                                     "disp": G.lat.disp.detach().cpu()}},
        "photo": {"w": pc.w.detach().cpu(), "t": pc.t.detach().cpu(), "log_gain": pc.log_gain.detach().cpu(),
                  "bias": pc.bias.detach().cpu()},
        "tau": tau, "radius": radius, "history": hist, "seconds": round(time.time() - t_start, 1),
        "similarity": {"scale": s, "rotation_deg": float(G.sim.w.detach().norm() * 180 / math.pi),
                       "translation_frac": float(G.sim.t.detach().norm()), "lattice_max_frac": float(lat_disp)},
    }
    return out


def load(d: dict, device: str = "cpu"):
    """Model dict (from fit) -> (Surfels, Similarity) on `device`."""
    sf = Surfels.__new__(Surfels)
    torch.nn.Module.__init__(sf)
    for name in ("anchor", "normal", "t1", "t2", "c0"):
        sf.register_buffer(name, d[name].to(device))
    sf.eps, sf.min_opacity = d["eps"], d.get("min_opacity", 0.0)
    for name in ("offset", "log_scale", "angle", "opac", "color"):
        setattr(sf, name, torch.nn.Parameter(d[name].to(device), requires_grad=False))
    sh = d.get("sh", torch.zeros(len(d["color"]), 0, 3))
    sf.sh = torch.nn.Parameter(sh.to(device), requires_grad=False)
    g = d["G"]
    G = Warp.__new__(Warp)
    torch.nn.Module.__init__(G)
    G.sim = Similarity(g["centre"], g["extent"])
    G.lat = None
    if g.get("lattice") is not None:
        lt = g["lattice"]
        G.lat = Lattice(lt["lo"], lt["hi"], g["extent"], lt["n"])
        G.lat.lo.copy_(lt["lo"]), G.lat.hi.copy_(lt["hi"])         # stored padded already
    G = G.to(device)
    with torch.no_grad():
        G.sim.log_s.copy_(g["log_s"]), G.sim.w.copy_(g["w"]), G.sim.t.copy_(g["t"])
        if G.lat is not None:
            G.lat.disp.copy_(g["lattice"]["disp"])
    return sf, G


@torch.no_grad()
def render_view(d: dict, v, f, K, E, k1: float, H: int, W: int, device: str = "cpu"):
    """Render the fitted model at an unseen camera (no per-photo corrections): image (H,W,3), alpha (H,W)."""
    sf, G = load(d, device)
    zb = mesh_zbuffer(G.points(v.float().to(device)).cpu(), f, K, E, k1, H, W).to(device)
    img, alpha = render(sf, G, K.float().to(device), E[:3, :3].float().to(device), E[:3, 3].float().to(device), k1,
                        H, W, zb, d["tau"], radius=d["radius"])
    return img.cpu(), alpha.cpu()


@torch.no_grad()
def bake_mesh(d: dict, v, f, k: int = 8):
    """The mesh with the fitted appearance: vertices moved by the surfels' normal offsets and the similarity,
    colours blended from the nearest surfels (Gaussian weights by distance, times opacity)."""
    from scipy.spatial import cKDTree
    sf, G = load(d, "cpu")
    dist, idx = cKDTree(sf.anchor.numpy()).query(v.float().numpy(), k=k)
    dist, idx = torch.from_numpy(dist).float(), torch.from_numpy(idx).long()
    sig = sf.log_scale.exp().mean(1)[idx]
    w = torch.exp(-0.5 * (dist / sig) ** 2) * sf.opacity()[idx] + 1e-12
    w = w / w.sum(1, keepdim=True)
    col = (sf.colors()[idx] * w[..., None]).sum(1)
    off = ((sf.eps * torch.tanh(sf.offset))[idx] * w).sum(1)
    from .recon import vertex_normals
    n = vertex_normals(v.float(), f.long())
    if signed_volume(v.float(), f.long()) < 0:
        n = -n
    return G.points(v.float() + off[:, None] * n), col


def corrected_cameras(d: dict, E: torch.Tensor) -> torch.Tensor:
    """The training cameras (S,4,4) with the fitted per-photo corrections applied."""
    w, t, ext = d["photo"]["w"], d["photo"]["t"], d["G"]["extent"]
    dR = rodrigues(w.float())
    out = E.clone().float()
    out[:, :3, :3] = dR @ E[:, :3, :3].float()
    out[:, :3, 3] = (dR @ E[:, :3, 3].float()[..., None])[..., 0] + t.float() * ext
    return out


def photo_colour(d: dict):
    """Per-photo gain and bias (S,3) of the fitted exposure model: photo ≈ gain · model colour + bias."""
    lg, b = d["photo"]["log_gain"], d["photo"]["bias"]
    return (lg - lg.mean(0)).exp(), b - b.mean(0)


def fit_vertex_colors(v, f, init, K, E, dist, images, masks, gain=None, bias=None, iters: int = 150,
                      w_prior: float = 1e-3, device: str = "mps", log=print):
    """Vertex colours that make the exact mesh render (bench_eval.render_mesh) reproduce the training photos.
    Visibility and barycentric weights come from one exact rasterisation per view, so the render is linear in the
    colours; this minimises its L1 error to the photos (exposure removed with the fitted gain/bias), plus a weak
    pull to `init` so vertices no photo sees keep their colours."""
    from .synth import rasterize
    v, f = v.float().cpu(), f.long().cpu()
    S, H, W = masks.shape
    dev = torch.device(device)
    views = []
    for j in range(S):
        k1 = float(dist[j]) if dist is not None else 0.0
        Xc = v @ E[j, :3, :3].float().T + E[j, :3, 3].float()
        z = Xc[:, 2]
        good = (z[f] > 1e-4).all(1)
        zs = z.clamp(min=1e-4)
        x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
        if k1:
            r2 = x * x + y * y
            x, y = x * (1 + k1 * r2), y * (1 + k1 * r2)
        fg = f[good]
        fid, bary = rasterize(K[j, 0, 0] * x + K[j, 0, 2], K[j, 1, 1] * y + K[j, 1, 2], 1.0 / zs, fg, H, W)
        fid, bary = fid.reshape(-1), bary.reshape(-1, 3)
        sel = (fid >= 0) & (masks[j].reshape(-1) >= 0.5)
        tri = fg[fid[sel]]
        w = bary[sel] / zs[tri]
        w = w / w.sum(1, keepdim=True)
        tgt = images[j].reshape(-1, 3)[sel].float()
        if gain is not None:
            tgt = (tgt - bias[j]) / gain[j]
        views.append((tri.to(dev), w.to(dev), tgt.to(dev)))
    c0 = init.float().clamp(0.02, 0.98).to(dev)
    logit = torch.nn.Parameter(torch.log(c0 / (1 - c0)))
    opt = torch.optim.Adam([logit], lr=0.05)
    for it in range(iters):
        col = torch.sigmoid(logit)
        loss = sum(((col[tri] * w[..., None]).sum(1) - tgt).abs().mean() for tri, w, tgt in views) / S \
            + w_prior * ((col - c0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 50 == 0 or it == iters - 1:
            log(f"  vertex colours it {it:4d}: L1 {float(loss):.4f}")
    return torch.sigmoid(logit).detach().cpu()


def _rot_to_quat(Rm: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (N,3,3) -> unit wxyz quaternions, stable for every angle (largest-component branch)."""
    m = Rm
    t = torch.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                     1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], -1)
    k = t.argmax(-1)
    r = torch.sqrt(t.gather(1, k[:, None]).clamp(min=1e-12))[:, 0] / 2          # the largest |component|
    a = 4 * r
    q = torch.stack([
        torch.stack([r, (m[:, 2, 1] - m[:, 1, 2]) / a, (m[:, 0, 2] - m[:, 2, 0]) / a, (m[:, 1, 0] - m[:, 0, 1]) / a], -1),
        torch.stack([(m[:, 2, 1] - m[:, 1, 2]) / a, r, (m[:, 0, 1] + m[:, 1, 0]) / a, (m[:, 0, 2] + m[:, 2, 0]) / a], -1),
        torch.stack([(m[:, 0, 2] - m[:, 2, 0]) / a, (m[:, 0, 1] + m[:, 1, 0]) / a, r, (m[:, 1, 2] + m[:, 2, 1]) / a], -1),
        torch.stack([(m[:, 1, 0] - m[:, 0, 1]) / a, (m[:, 0, 2] + m[:, 2, 0]) / a, (m[:, 1, 2] + m[:, 2, 1]) / a, r], -1),
    ], 1)
    return F.normalize(q[torch.arange(len(m)), k], dim=-1)


def to_splat(d: dict) -> dict:
    """The surfels as a standard 3DGS splat dict (splat.load_ply's format), diffuse colours, for viewing/export."""
    sf, G = load(d, "cpu")
    with torch.no_grad():
        X, (a1, a2, a3) = G.frame(sf.positions(), list(sf.axes()))
        s = torch.stack([a1.norm(dim=-1), a2.norm(dim=-1), a3.norm(dim=-1)], -1)
        Rm = torch.stack([a1 / s[:, :1], a2 / s[:, 1:2], a3 / s[:, 2:]], -1)          # columns = axes
        Rm = Rm * torch.det(Rm).sign()[:, None, None]
        q = _rot_to_quat(Rm)
        sh = ((sf.colors() - 0.5) / 0.28209479177387814)[:, None, :]
    return {"means": X, "quats": q, "scales": s, "opacity": sf.opacity(), "sh": sh}
