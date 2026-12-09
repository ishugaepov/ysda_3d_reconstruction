"""Next-best-view suggestions (07_plan_nbv.md): where to take the next photos, from the S2 surfel fit.

1. observe(): how many pixels of a view show each surfel (alpha-weighted blend share), from one render of the S2
   model. With all colours at 0.5 and no view dependence, d(sum of the masked render)/d(colour_i) is exactly that
   share times sigmoid'(0), so one backward pass through surfels.render gives every surfel's share at once.
2. information(): per surfel a 4x4 matrix M_i = sum_j f_ij y yᵀ with y = (1, beta·d) (d = viewing direction);
   prior precision lambda = half a typical single observation; uncertainty u_i = posterior std / prior std.
3. candidates(): cameras on a sphere around the object at the photos' median distance and lens, above the floor
   and below a height limit.
4. suggest(): greedy by expected information gain (log-det, via the matrix determinant lemma), with a
   registrability constraint (enough of the view shared with an existing photo within 30°).
5. Visual outputs: uncertainty colours, a top-down "where to stand" map, previews, a 3D scene mesh, instructions.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import bench, recon, surfels

SECTORS = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]
RANK_COLOURS = [(0.90, 0.10, 0.10), (0.98, 0.50, 0.05), (0.90, 0.75, 0.05), (0.55, 0.25, 0.75), (0.10, 0.55, 0.85)]


@dataclass
class Scene:
    """Everything NBV needs: the S2 fit, its mesh, the photos' cameras and the upright frame."""
    d: dict                      # S2 fit (surfels.fit output)
    v: torch.Tensor              # registered mesh (before the S2 warp), world frame
    f: torch.Tensor
    K: torch.Tensor              # training cameras (S,3,3), (S,4,4) world->camera, S2-corrected
    E: torch.Tensor
    k1: list
    masks: torch.Tensor          # (S,H,W)
    names: list
    R_up: torch.Tensor           # rows: right, up, front (front = towards the first photo)
    floor_y: float               # floor height in the upright frame (y = up · x)
    device: str = "mps"
    groups: list | None = None   # which photos feature matching linked (e.g. all of COLMAP's model); None: estimate

    def __post_init__(self):
        self.sf, self.G = surfels.load(self.d, self.device)
        for prm in self.G.parameters():
            prm.requires_grad_(False)
        with torch.no_grad():
            self.vw = self.G.points(self.v.float().to(self.device)).cpu()       # the S2-warped mesh
            self.X = self.G.points(self.sf.positions()).cpu()                   # surfel centres, world frame
            self.N = F.normalize(self.G.sim.vectors(self.sf.normal), dim=-1).cpu()  # surfel normals
        self.S, self.H, self.W = self.masks.shape
        up = self.R_up[1]
        hy = self.vw @ up
        self.centre = (self.vw.max(0).values + self.vw.min(0).values) / 2
        self.height = float(hy.max() - self.floor_y)                           # object height above the floor
        self.C = recon.camera_centers(self.E.float())


def scene_from_case(c, device: str = "mps") -> Scene:
    """A benchmark example (bench_eval.Case) with a cached S2 fit -> Scene. COLMAP's cameras mean every photo was
    registered in one model; with the DA3 fallback (cameras.json, journal 0017) the groups are estimated."""
    import json
    d, r, g, _ = c.surfel_fit()
    tr = c.train
    floor = c.floor()
    R_up = recon.upright_frame(c.t(c.E), floor[0] if floor else None, c.anchor).float()
    v = r["v"].float()
    floor_y = float(floor[1]) if floor else float((v @ R_up[1]).min())
    cams = os.path.join(bench.work_dir(c.ex), "cameras.json")
    da3 = os.path.exists(cams) and json.load(open(cams)).get("source", "").startswith("DA3")
    return Scene(d, v, g["f"].long(), c.K[tr].float(), surfels.corrected_cameras(d, c.E[tr]),
                 [recon._k1(c.dist, i) for i in tr], c.masks[tr].float(),
                 [os.path.splitext(c.names[i])[0] for i in tr], R_up, floor_y, device,
                 None if da3 else [0] * len(tr))


def _scale_K(K: torch.Tensor, ds: int) -> torch.Tensor:
    K = K.clone().float()
    K[:2] /= ds
    K[0, 2] -= 0.5 - 0.5 / ds
    K[1, 2] -= 0.5 - 0.5 / ds
    return K


def observe(sc: Scene, K, E, k1: float, H: int, W: int, mask=None):
    """Visible surfels of one view: (indices, pixel shares f, viewing directions), plus the model's alpha (H,W).
    f_i = sum_p m_p alpha_p w_ip / sum_k w_kp: how many of the view's pixels show surfel i."""
    sf, G, dev = sc.sf, sc.G, sc.device
    color, sh = sf.color, sf.sh
    zero = torch.nn.Parameter(torch.zeros_like(color))
    sf.color, sf.sh = zero, torch.nn.Parameter(torch.zeros(len(color), 0, 3, device=color.device), requires_grad=False)
    try:
        zb = surfels.mesh_zbuffer(sc.vw, sc.f, K, E, k1, H, W).to(dev)
        with torch.enable_grad():
            img, alpha = surfels.render(sf, G, K.float().to(dev), E[:3, :3].float().to(dev), E[:3, 3].float().to(dev),
                                        k1, H, W, zb, sc.d["tau"])
            wsum = img[..., 0] if mask is None else img[..., 0] * mask.to(dev)
            wsum.sum().backward()
        share = (zero.grad[:, 0] / 0.25).cpu()                              # sigmoid'(0) = 1/4
    finally:
        sf.color, sf.sh = color, sh
    sel = torch.nonzero(share > 1e-6).squeeze(1)
    Cv = -(E[:3, :3].float().T @ E[:3, 3].float())
    dirs = F.normalize(sc.X[sel] - Cv, dim=-1)
    return sel, share[sel], dirs, alpha.detach().cpu()


def _y(dirs: torch.Tensor, beta: float) -> torch.Tensor:
    return torch.cat([torch.ones(len(dirs), 1), beta * dirs], 1)


@dataclass
class Information:
    M: torch.Tensor              # (N,4,4) observation information per surfel
    lam: float                   # prior precision
    vis: torch.Tensor            # (N, S + chosen) bool: which views see each surfel
    centres: list                # camera centres of those views
    beta: float

    def uncertainty(self, M=None) -> torch.Tensor:
        """Posterior std of each surfel's mean colour relative to the prior std: 1 = never seen."""
        Minv = torch.linalg.inv((self.M if M is None else M) + self.lam * torch.eye(4))
        return torch.sqrt((self.lam * Minv[:, 0, 0]).clamp(0, 1))


def information(sc: Scene, ds: int = 2, beta: float = 0.5) -> Information:
    H, W = sc.H // ds, sc.W // ds
    N = len(sc.X)
    M = torch.zeros(N, 4, 4)
    vis = torch.zeros(N, sc.S, dtype=torch.bool)
    per_view = []
    for j in range(sc.S):
        m = F.interpolate(sc.masks[j][None, None], size=(H, W), mode="area")[0, 0]
        sel, f, dirs, _ = observe(sc, _scale_K(sc.K[j], ds), sc.E[j], sc.k1[j], H, W, mask=m)
        y = _y(dirs, beta)
        M.index_add_(0, sel, f[:, None, None] * y[:, :, None] * y[:, None, :])
        vis[sel, j] = True
        per_view.append(float(f.median()) if len(f) else 0.0)
    lam = 0.5 * float(np.median([x for x in per_view if x > 0]))
    return Information(M, lam, vis, [sc.C[j] for j in range(sc.S)], beta)


def candidates(sc: Scene, n: int = 600, h_max: float | None = None, el_max: float = 85.0, margin: float = 0.05):
    """Cameras on a sphere around the object centre at the photos' median distance, looking at the centre, with the
    median lens; kept if the camera is above the floor (by `margin` object heights) and, if `h_max` is given, at most
    `h_max` object heights above it. By default there is no height limit."""
    up, right, front = sc.R_up[1], sc.R_up[0], sc.R_up[2]
    dist = float((sc.C - sc.centre).norm(dim=1).median())
    K = sc.K.median(0).values.float()
    out = []
    for k in range(n):                                       # Fibonacci sphere
        zf = 1 - 2 * (k + 0.5) / n
        el = math.asin(zf)
        az = (k * math.pi * (3 - math.sqrt(5))) % (2 * math.pi)
        if math.degrees(el) > el_max:
            continue
        dvec = math.cos(el) * (math.sin(az) * right + math.cos(az) * front) + math.sin(el) * up
        Cw = sc.centre + dist * dvec
        h = (float(Cw @ up) - sc.floor_y) / sc.height
        if h < margin or (h_max is not None and h > h_max):
            continue
        z = F.normalize(sc.centre - Cw, dim=0)
        y = F.normalize(-up + (up @ z) * z, dim=0)
        x = torch.linalg.cross(y, z)
        R = torch.stack([x, y, z])
        E = torch.eye(4)
        E[:3, :3], E[:3, 3] = R, -R @ Cw
        out.append({"az": math.degrees(az) % 360, "el": math.degrees(el), "height": h, "E": E, "K": K, "C": Cw})
    return out


def _overlaps(sc: Scene, info: Information, sel, f, dirs, cos_min: float) -> torch.Tensor:
    """For each view in info.centres (your photos, then earlier suggestions): the share of this view's pixels that
    show surface the other view also sees, from within max_angle (what feature matching needs)."""
    X = sc.X[sel]
    tot = float(f.sum()) + 1e-9
    out = torch.zeros(len(info.centres))
    for j, Cj in enumerate(info.centres):
        seen = info.vis[sel, j]
        if bool(seen.any()):
            cos = (F.normalize(X - Cj, dim=-1) * dirs).sum(-1)
            out[j] = float((f * (seen & (cos > cos_min)).float()).sum()) / tot
    return out


def photo_components(sc: Scene, info: Information, cos_min: float = math.cos(math.radians(45.0)),
                     min_share: float = 0.1) -> list:
    """Groups of your photos that feature matching could link: two photos are linked if either sees at least
    `min_share` of its visible surface in the other from within acos(cos_min). The defaults (45°, 10%) reproduce
    COLMAP's outcome on the benchmark: one group wherever it registered every photo, 2-3 on the monuments where it
    failed. (New suggestions must meet the stricter 30° / 30%, a safety margin.) Uses sc.groups if known."""
    if sc.groups is not None:
        return list(sc.groups)
    S = sc.S
    parent = list(range(S))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for j in range(S):
        idx = torch.nonzero(info.vis[:, j]).squeeze(1)
        if len(idx) == 0:
            continue
        dj = F.normalize(sc.X[idx] - sc.C[j], dim=-1)
        for k in range(S):
            if k == j or root(j) == root(k):
                continue
            seen = info.vis[idx, k]
            cos = (dj * F.normalize(sc.X[idx] - sc.C[k], dim=-1)).sum(-1)
            if float((seen & (cos > cos_min)).float().mean()) >= min_share:
                parent[root(j)] = root(k)
    return [root(j) for j in range(S)]


def _angle_between(a: torch.Tensor, b: torch.Tensor) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(F.normalize(a, dim=0) @ F.normalize(b, dim=0))))))


def suggest(sc: Scene, info: Information, cands: list, k: int = 3, ds: int = 2, min_registrable: float = 0.3,
            max_angle: float = 30.0, bridging: str = "auto", w_bridge: float = 1.0, spread_deg: float = 0.0,
            min_view_angle: float = 15.0, log=print):
    """Greedy over the candidates, k times; each pick's information is added before the next.

    Score: expected information gain (normalised by the round's best), among candidates that share at least
    `min_registrable` of their view with a photo or an earlier pick within `max_angle`.
    - bridging ("auto": when your photos fall into groups feature matching can't relate, as on sparse captures):
      plus w_bridge x the progress towards another group, in steps of max_angle (1 = a gap closed by one step,
      or two groups joined).
    - spread_deg > 0 (only without bridging): fewer picks next to earlier ones (x 1 - exp(-(angle/spread_deg)²)).
    Returns (suggestions, (gain, registrability, via) of every candidate before the first pick, the information
    after the picks, and which surfels some candidate sees at least min_view_angle off the surface; the rest, e.g.
    underneath, can't be photographed from above the floor and is ignored)."""
    H, W = sc.H // ds, sc.W // ds
    cos_min = math.cos(math.radians(max_angle))
    obs = []
    observable = torch.zeros(len(sc.X), dtype=torch.bool)
    sin_min = math.sin(math.radians(min_view_angle))
    for cand in cands:
        sel, f, dirs, _ = observe(sc, _scale_K(cand["K"], ds), cand["E"], 0.0, H, W)
        observable[sel[(sc.N[sel] * dirs).sum(-1).abs() >= sin_min]] = True
        obs.append((sel.int(), f.half(), dirs.half()))
    comp = photo_components(sc, info)
    groups = len(set(comp))
    use_bridge = bridging == "on" or (bridging == "auto" and groups > 1)
    log(f"{groups} group(s) of photos feature matching could relate; bridging {'on' if use_bridge else 'off'}")
    view_dir = [F.normalize(c_ - sc.centre, dim=0) for c_ in info.centres]
    M = info.M.clone()
    u0 = info.uncertainty()
    unseen = (u0 > 0.8) & observable
    chosen, out, first = [], [], None
    for step in range(k):
        Minv = torch.linalg.inv(M + info.lam * torch.eye(4))
        raw = []
        for ci, (sel, f, dirs) in enumerate(obs):
            sel, f, dirs = sel.long(), f.float(), dirs.float()
            y = _y(dirs, info.beta)
            g = float(torch.log1p(f * torch.einsum("ni,nij,nj->n", y, Minv[sel], y)).sum())
            ov = _overlaps(sc, info, sel, f, dirs, cos_min)
            raw.append((g, ov))
        scores = [(g, float(ov.max()) if len(ov) else 0.0, int(ov.argmax()) if len(ov) else -1) for g, ov in raw]
        if first is None:
            first = scores
        ok = [ci for ci, (g, reg, _) in enumerate(scores) if ci not in chosen and reg >= min_registrable]
        if not ok:
            log("no registrable candidate left")
            break
        gmax = max(scores[ci][0] for ci in ok) or 1.0
        best, best_val, best_bridge = None, -1.0, 0.0
        for ci in ok:
            g, ov = raw[ci]
            val, bridge = g / gmax, 0.0
            dvc = F.normalize(cands[ci]["C"] - sc.centre, dim=0)
            if use_bridge:
                reached = {comp[j] for j in range(len(ov)) if ov[j] >= min_registrable}
                if len(reached) >= 2:
                    bridge = 1.0                                     # joins two groups
                else:
                    Vd = torch.stack(view_dir)
                    ct = torch.tensor(comp)
                    ga = Vd[ct == next(iter(reached))]
                    for b in set(comp) - reached:
                        gb = Vd[ct == b]
                        d_ab = math.degrees(math.acos(float((ga @ gb.T).max().clamp(-1, 1))))
                        d_vb = math.degrees(math.acos(float((gb @ dvc).max().clamp(-1, 1))))
                        bridge = max(bridge, min(1.0, max(0.0, d_ab - d_vb) / max_angle))
                val += w_bridge * bridge
            elif spread_deg > 0 and chosen:
                near = min(_angle_between(dvc, F.normalize(cands[c_]["C"] - sc.centre, dim=0)) for c_ in chosen)
                val *= 1 - math.exp(-(near / spread_deg) ** 2)
            if val > best_val:
                best, best_val, best_bridge = ci, val, bridge
        sel, f, dirs = obs[best][0].long(), obs[best][1].float(), obs[best][2].float()
        y = _y(dirs, info.beta)
        M.index_add_(0, sel, f[:, None, None] * y[:, :, None] * y[:, None, :])
        ov = raw[best][1]
        via = int(ov.argmax())
        reached = {comp[j] for j in range(len(ov)) if ov[j] >= min_registrable}
        newvis = torch.zeros(len(M), 1, dtype=torch.bool)
        newvis[sel] = True
        info = Information(info.M, info.lam, torch.cat([info.vis, newvis], 1), info.centres + [cands[best]["C"]], info.beta)
        target = comp[via]
        comp = [target if c_ in reached else c_ for c_ in comp] + [target]      # the pick joins (and links) groups
        view_dir.append(F.normalize(cands[best]["C"] - sc.centre, dim=0))
        covered = float((unseen[sel] & (f > info.lam)).sum()) / max(1, int(unseen.sum()))
        chosen.append(best)
        out.append({"rank": step + 1, "candidate": best, "gain": scores[best][0], "registrable": scores[best][1],
                    "via": sc.names[via] if via < sc.S else f"#{via - sc.S + 1}", "covers_unseen": covered,
                    "bridge": best_bridge, "joins": len(reached) >= 2, "groups_left": len(set(comp[:sc.S])),
                    **{x: cands[best][x] for x in ("az", "el", "height", "E", "K", "C")}})
    return out, first, M, observable


def unseen_fraction(info: Information, M=None, observable=None, threshold: float = 0.8) -> float:
    """Share of the (observable) surface whose colour uncertainty is above `threshold` of the prior's."""
    u = info.uncertainty(M) > threshold
    return float(u[observable].float().mean()) if observable is not None else float(u.float().mean())


# ------------------------------------------------------------------------------------------ text
def photo_positions(sc: Scene):
    """(name, azimuth, elevation, height in object heights) of each photo, in the upright frame."""
    up, right, front = sc.R_up[1], sc.R_up[0], sc.R_up[2]
    out = []
    for j in range(sc.S):
        dv = F.normalize(sc.C[j] - sc.centre, dim=0)
        out.append((sc.names[j], math.degrees(math.atan2(float(dv @ right), float(dv @ front))) % 360,
                    math.degrees(math.asin(float(dv @ up))), (float(sc.C[j] @ up) - sc.floor_y) / sc.height))
    return out


def _angle(a1, e1, a2, e2):
    a1, e1, a2, e2 = map(math.radians, (a1, e1, a2, e2))
    c = (math.cos(e1) * math.cos(e2) * math.cos(a1 - a2) + math.sin(e1) * math.sin(e2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def instructions(sc: Scene, sugg: list) -> str:
    photos = photo_positions(sc)
    hs = [p[3] for p in photos]
    lines = [f"Your {len(photos)} photos were taken {min(p[2] for p in photos):.0f}–{max(p[2] for p in photos):.0f}° above the "
             f"horizontal (seen from the object's centre), from {min(hs):.1f}–{max(hs):.1f} object heights above the floor. "
             f"Directions are as seen from your first photo ({photos[0][0]}): 'right' = to its right.", ""]
    for s in sugg:
        near = sorted(photos, key=lambda p: _angle(s["az"], s["el"], p[1], p[2]))[0]
        dh = s["height"] - near[3]
        how = "about the same height as" if abs(dh) < 0.15 else ("lower than" if dh < 0 else "higher than")
        lines.append(f"#{s['rank']}: {SECTORS[int(((s['az'] + 22.5) % 360) // 45)]} ({s['az']:.0f}° around from the front), "
                     f"{s['el']:.0f}° up, {s['height']:.1f} object heights above the floor; nearest photo {near[0]} "
                     f"({_angle(s['az'], s['el'], near[1], near[2]):.0f}° away), {how} it. Same distance as your photos. "
                     f"Sees {100 * s['covers_unseen']:.0f}% of the surface no photo has seen yet. Overlaps "
                     f"{100 * s['registrable']:.0f}% with {s['via']}"
                     + (f" (take it after {s['via']})." if s["via"].startswith("#") else ".")
                     + (" It links two groups of your photos." if s.get("joins") else
                        " It steps into a gap between groups of your photos." if s.get("bridge", 0) > 0 else ""))
    if sugg and sugg[0].get("groups") and sugg[0]["groups"] > 1:
        lines.insert(1, f"Your photos fall into {sugg[0]['groups']} groups that feature matching can't link (too far "
                        f"apart, too little shared view), so COLMAP can't put them in one model; the suggestions also close "
                        f"those gaps, in steps of about 30°. Groups left after the suggestions: {sugg[-1]['groups_left']}.")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ visuals
def heat(u: torch.Tensor) -> torch.Tensor:
    """Uncertainty -> colour: green (seen well, u <= 0.3) - yellow - magenta (never seen, u = 1); grey for NaN
    (surface no camera above the floor can see, e.g. underneath: ignored)."""
    t = ((u - 0.3) / 0.7).clamp(0, 1)[:, None]
    lo, mid, hi = torch.tensor([0.15, 0.65, 0.3]), torch.tensor([0.98, 0.85, 0.2]), torch.tensor([0.85, 0.1, 0.45])
    c = torch.where(t < 0.5, lo + (mid - lo) * (t / 0.5), mid + (hi - mid) * ((t - 0.5) / 0.5))
    return torch.where(torch.isnan(u)[:, None], torch.tensor([0.72, 0.72, 0.72]), c)


def vertex_uncertainty(sc: Scene, u: torch.Tensor, k: int = 4) -> torch.Tensor:
    """Per-vertex uncertainty from the k nearest surfels (NaN = ignored surface, if all k are)."""
    from scipy.spatial import cKDTree
    _, nn = cKDTree(sc.X.numpy()).query(sc.vw.numpy(), k=k)
    return torch.nanmean(u[torch.from_numpy(nn).long()], dim=1)


def display_similarity(sc: Scene):
    """x -> scale·R_up·x + b: upright, standing on y = 0, unit size (as recon.to_display_upright on the S2 mesh)."""
    vu = sc.vw @ sc.R_up.T
    c = torch.stack([vu[:, 0].mean(), torch.tensor(sc.floor_y), vu[:, 2].mean()])
    s = 1.0 / float((vu - c).abs().max())
    return sc.R_up, s, -c * s


def _prism(a, b, w):
    d = b - a
    d = d / d.norm()
    t = torch.linalg.cross(d, torch.tensor([0.0, 1.0, 0.0])) if abs(float(d[1])) < 0.9 else torch.linalg.cross(d, torch.tensor([1.0, 0, 0]))
    t = t / t.norm()
    u2 = torch.linalg.cross(d, t)
    V = torch.stack([p + w * (ox * t + oy * u2) for p in (a, b) for ox, oy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    Fq = [[k, (k + 1) % 4, 4 + (k + 1) % 4] for k in range(4)] + [[k, 4 + (k + 1) % 4, 4 + k] for k in range(4)]
    return V, torch.tensor(Fq + [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]])


def _frustum(K, E, W, H, to_disp, depth, w):
    R, t = E[:3, :3].float(), E[:3, 3].float()
    Cw = -(R.T @ t)
    Cd = to_disp(Cw[None])[0]
    corners = []
    for px, py in ((0, 0), (W, 0), (W, H), (0, H)):
        dw = R.T @ torch.tensor([(px - float(K[0, 2])) / float(K[0, 0]), (py - float(K[1, 2])) / float(K[1, 1]), 1.0])
        p = to_disp((Cw + dw / dw.norm())[None])[0]
        corners.append(Cd + depth * (p - Cd) / (p - Cd).norm())
    mid = (corners[0] + corners[1]) / 2
    tip = mid + 0.35 * ((corners[0] + corners[1]) / 2 - (corners[2] + corners[3]) / 2)
    segs = [(Cd, x) for x in corners] + [(corners[i], corners[(i + 1) % 4]) for i in range(4)] + \
        [(corners[0] + 0.25 * (corners[1] - corners[0]), tip), (tip, corners[1] + 0.25 * (corners[0] - corners[1]))]
    Vs, Fs, n = [], [], 0
    for a, b in segs:
        V, Fq = _prism(a, b, w)
        Vs.append(V)
        Fs.append(Fq + n)
        n += len(V)
    return torch.cat(Vs), torch.cat(Fs)


def scene_mesh(sc: Scene, u_vert: torch.Tensor, sugg: list):
    """One vertex-coloured mesh in the display frame: the model coloured by uncertainty, your photos as dark camera
    frustums (a small triangle marks 'up'), the suggestions as coloured frustums, and a floor disc."""
    A, s, b = display_similarity(sc)
    to_disp = lambda x: s * x.float() @ A.T + b  # noqa: E731
    vd = to_disp(sc.vw)
    parts = [(vd, sc.f, heat(u_vert))]
    ang = torch.linspace(0, 2 * math.pi, 97)[:-1]
    radius = 1.6 * float(vd[:, [0, 2]].norm(dim=1).max())
    ring = torch.stack([radius * torch.cos(ang), torch.full_like(ang, -0.004), radius * torch.sin(ang)], 1)
    parts.append((torch.cat([torch.tensor([[0.0, -0.004, 0.0]]), ring]),
                  torch.tensor([[0, 1 + (k + 1) % 96, 1 + k] for k in range(96)]), torch.tensor([[0.88, 0.88, 0.86]])))
    dist = float((to_disp(sc.C) - to_disp(sc.centre[None])).norm(dim=1).median())
    for j in range(sc.S):
        V, Fq = _frustum(sc.K[j], sc.E[j], sc.W, sc.H, to_disp, 0.06 * dist, 0.0012 * dist)
        parts.append((V, Fq, torch.tensor([[0.25, 0.25, 0.28]])))
    for k_, sg in enumerate(sugg):
        V, Fq = _frustum(sg["K"], sg["E"], sc.W, sc.H, to_disp, 0.09 * dist, 0.0022 * dist)
        parts.append((V, Fq, torch.tensor([RANK_COLOURS[k_ % len(RANK_COLOURS)]])))
    Vs, Fs, Cs, n = [], [], [], 0
    for V, Fq, Cl in parts:
        Vs.append(V)
        Fs.append(Fq + n)
        Cs.append(Cl.expand(len(V), 3) if len(Cl) == 1 else Cl)
        n += len(V)
    return torch.cat(Vs), torch.cat(Fs), torch.cat(Cs)


def where_to_stand(sc: Scene, cands: list, scores: list, sugg: list, min_registrable: float = 0.3, size: int = 760):
    """Top-down map of the sphere around the object (PIL image): front = your first photo at the top; distance from
    the centre = how low the camera is (centre = straight down, the bold ring = the horizontal through the object's
    centre); squares = your photos; discs = candidates coloured by expected gain (greyed if they wouldn't
    register); circled numbers = the suggestions."""
    from PIL import Image, ImageDraw
    el_min = min([c_["el"] for c_ in cands] + [p[2] for p in photo_positions(sc)] + [0.0]) - 5
    c0, R0 = size // 2, size // 2 - 40
    pos = lambda az, el: (c0 + R0 * (90 - el) / (90 - el_min) * math.sin(math.radians(az)),  # noqa: E731
                          c0 - R0 * (90 - el) / (90 - el_min) * math.cos(math.radians(az)))
    im = Image.new("RGB", (size, size + 60), "white")
    dr = ImageDraw.Draw(im)
    gmax = max(g for g, _, _ in scores) or 1.0
    for cand, (g, reg, _) in zip(cands, scores):
        x, y = pos(cand["az"], cand["el"])
        col = heat(torch.tensor([0.3 + 0.7 * g / gmax]))[0]
        if reg < min_registrable:
            col = 0.45 * col + 0.55 * torch.tensor([0.86, 0.86, 0.86])
        dr.ellipse([x - 8, y - 8, x + 8, y + 8], fill=tuple(int(255 * v) for v in col.tolist()))
    for el in (60, 30, 0, -30):
        if el <= el_min:
            continue
        r = R0 * (90 - el) / (90 - el_min)
        dr.ellipse([c0 - r, c0 - r, c0 + r, c0 + r], outline=(90, 90, 90) if el == 0 else (170, 170, 170), width=2 if el == 0 else 1)
        dr.text((c0 + 4, c0 - r - 13), f"{el}°", fill=(110, 110, 110))
    dr.text((c0 - 55, 6), "FRONT (first photo)", fill=(0, 0, 0))
    for name, az, el, _ in photo_positions(sc):
        x, y = pos(az, el)
        dr.rectangle([x - 5, y - 5, x + 5, y + 5], fill=(30, 30, 30))
        dr.text((x + 7, y - 6), name.replace("IMG_", "").replace("frame", "f"), fill=(30, 30, 30))
    for s in sugg:
        x, y = pos(s["az"], s["el"])
        dr.ellipse([x - 15, y - 15, x + 15, y + 15], outline=(0, 0, 0), width=3)
        dr.text((x - 4, y - 7), str(s["rank"]), fill=(0, 0, 0))
    dr.text((10, size + 2), "Seen from above, object in the centre; the further out, the lower the camera (bold ring = level with", fill=(0, 0, 0))
    dr.text((10, size + 18), "the object's centre). Squares: your photos. Discs: candidate views by expected gain (magenta = most),", fill=(0, 0, 0))
    dr.text((10, size + 34), "greyed where too little overlaps your photos to register. Circled numbers: the suggested next photos.", fill=(0, 0, 0))
    return im


def previews(sc: Scene, sugg: list, u_vert: torch.Tensor, width: int = 380):
    """What each suggested photo would show (the S2 render), with the parts not photographed yet in magenta."""
    from PIL import Image, ImageDraw
    from .bench_eval import render_mesh
    tiles = []
    for s in sugg:
        img, alpha = surfels.render_view(sc.d, sc.v, sc.f, s["K"], s["E"], 0.0, sc.H, sc.W, device=sc.device)
        uimg, cov = render_mesh(sc.vw, sc.f, u_vert[:, None].expand(-1, 3), s["K"], s["E"], 0.0, sc.H, sc.W)
        mix = ((uimg[..., :1] > 0.8) & cov[..., None]).float() * 0.55
        out = img * (1 - mix) + torch.tensor([0.85, 0.1, 0.45]) * mix
        ys, xs = torch.nonzero(alpha > 0.5, as_tuple=True)
        if len(ys) == 0:
            continue
        pad = 20
        y0, y1 = max(0, int(ys.min()) - pad), min(sc.H, int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(sc.W, int(xs.max()) + pad)
        t = Image.fromarray((out[y0:y1, x0:x1].clamp(0, 1).numpy() * 255).astype(np.uint8))
        t = t.resize((width, max(1, int(width * t.height / t.width))))
        tile = Image.new("RGB", (width, t.height + 40), "white")
        tile.paste(t, (0, 40))
        ImageDraw.Draw(tile).text((6, 4), f"#{s['rank']}: {SECTORS[int(((s['az'] + 22.5) % 360) // 45)]}, {s['el']:.0f}° up\n"
                                          "magenta = not photographed yet", fill=(0, 0, 0))
        tiles.append(tile)
    if not tiles:
        return Image.new("RGB", (width, 40), "white")
    sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    return sheet


def orbit_sheet(sc: Scene, rows: list, labels: list, size: int = 360):
    """The model coloured by each per-vertex uncertainty in `rows`, from the front, right, back, left and top."""
    from PIL import Image, ImageDraw
    from .bench_eval import render_mesh
    A, s, b = display_similarity(sc)
    vd = s * sc.vw.float() @ A.T + b
    mid = (vd.max(0).values + vd.min(0).values) / 2
    views = [(0, 15, "front"), (90, 15, "right"), (180, 15, "back"), (270, 15, "left"), (0, 80, "top")]
    sheet = Image.new("RGB", (size * len(views), 24 + size * len(rows)), "white")
    dr = ImageDraw.Draw(sheet)
    for ci, (az_, el_, name) in enumerate(views):
        dr.text((ci * size + size // 2 - 15, 6), name, fill=(0, 0, 0))
        az, el = math.radians(az_), math.radians(el_)
        dvec = torch.tensor([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
        Cc = mid + 2.3 * dvec
        z = -dvec
        upv = torch.tensor([0.0, 1.0, 0.0])
        y = F.normalize(-upv + (upv @ z) * z, dim=0)
        R = torch.stack([torch.linalg.cross(y, z), y, z])
        E = torch.eye(4)
        E[:3, :3], E[:3, 3] = R, -R @ Cc
        K = torch.tensor([[size * 1.3, 0, size / 2], [0, size * 1.3, size / 2], [0, 0, 1.0]])
        for ri, uv in enumerate(rows):
            img, _ = render_mesh(vd, sc.f, heat(uv), K, E, 0.0, size, size)
            sheet.paste(Image.fromarray((img.clamp(0, 1).numpy() * 255).astype(np.uint8)), (ci * size, 24 + ri * size))
    for ri, lab in enumerate(labels):
        dr.text((6, 30 + ri * size), lab, fill=(0, 0, 0))
    return sheet


def run(sc: Scene, k: int = 3, h_max: float | None = None, n_candidates: int = 600, bridging: str = "auto",
        spread_deg: float = 0.0, log=print) -> dict:
    """All NBV outputs for one scene. Surface no candidate camera (above the floor) can see is ignored."""
    import time
    t0 = time.time()
    info = information(sc)
    cands = candidates(sc, n_candidates, h_max)
    sugg, scores, M, observable = suggest(sc, info, cands, k, bridging=bridging, spread_deg=spread_deg, log=log)
    groups = len(set(photo_components(sc, info)))
    for s_ in sugg:
        s_["groups"] = groups
    nan = torch.tensor(float("nan"))
    u0, u1 = info.uncertainty(), info.uncertainty(M)
    u0, u1 = torch.where(observable, u0, nan), torch.where(observable, u1, nan)
    uv0 = vertex_uncertainty(sc, u0)
    out = {"suggestions": sugg, "scores": scores, "candidates": cands, "info": info, "observable": observable,
           "ignored": float(1 - observable.float().mean()), "groups": groups,
           "unseen_now": float((u0[observable] > 0.8).float().mean()), "unseen_after": float((u1[observable] > 0.8).float().mean()),
           "u_now": u0, "u_after": u1, "u_vert_now": uv0, "u_vert_after": vertex_uncertainty(sc, u1),
           "instructions": instructions(sc, sugg)}
    out["map"] = where_to_stand(sc, cands, scores, sugg)
    out["previews"] = previews(sc, sugg, uv0)
    out["scene"] = scene_mesh(sc, uv0, sugg)
    out["uncertainty"] = orbit_sheet(sc, [uv0, out["u_vert_after"]],
                                     [f"now ({sc.S} photos)", f"after the {len(sugg)} suggested photos"])
    out["seconds"] = round(time.time() - t0, 1)
    return out
