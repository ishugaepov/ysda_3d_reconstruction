"""Unit tests for ysda3d/nbv.py (next-best-view), on a tiny synthetic scene on the CPU.

  ~/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/bin/python -I -m unittest discover -s tests -v
"""
import math
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.expanduser("~/ComfyUI-Installs/ComfyUI/ComfyUI"), REPO]

import torch  # noqa: E402

from ysda3d import nbv, surfels  # noqa: E402


def uv_sphere(n_lat=24, n_lon=48, radius=1.0, centre=(0.0, 1.0, 0.0)):
    """Closed UV sphere (outward winding), standing on y = 0."""
    verts = [[0.0, radius, 0.0]]
    for i in range(1, n_lat):
        th = math.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * math.pi * j / n_lon
            verts.append([radius * math.sin(th) * math.cos(ph), radius * math.cos(th), radius * math.sin(th) * math.sin(ph)])
    verts.append([0.0, -radius, 0.0])
    v = torch.tensor(verts) + torch.tensor(centre)
    faces, ring = [], lambda i, j: 1 + (i - 1) * n_lon + j % n_lon
    for j in range(n_lon):
        faces.append([0, ring(1, j + 1), ring(1, j)])
        faces.append([len(verts) - 1, ring(n_lat - 1, j), ring(n_lat - 1, j + 1)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1)
            faces += [[a, b, d], [a, d, c]]
    return v, torch.tensor(faces)


def camera(az_deg, el_deg, dist=4.0, target=(0.0, 1.0, 0.0)):
    az, el = math.radians(az_deg), math.radians(el_deg)
    t = torch.tensor(target)
    C = t + dist * torch.tensor([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    z = (t - C) / (t - C).norm()
    up = torch.tensor([0.0, 1.0, 0.0])
    y = -up + (up @ z) * z
    y = y / y.norm()
    R = torch.stack([torch.linalg.cross(y, z), y, z])
    E = torch.eye(4)
    E[:3, :3], E[:3, 3] = R, -R @ C
    return E


class TinyScene(unittest.TestCase):
    """A sphere photographed only from the front half (azimuths -40..40°)."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        v, f = uv_sphere()
        cls.H = cls.W = 96
        K = torch.tensor([[110.0, 0, 48], [0, 110.0, 48], [0, 0, 1]])
        E = torch.stack([camera(a, 20) for a in (-40, -15, 15, 40)])
        S = len(E)
        images = torch.full((S, cls.H, cls.W, 3), 0.5)
        masks = torch.ones(S, cls.H, cls.W)
        d = surfels.fit(v, f, torch.full_like(v, 0.5), K[None].expand(S, -1, -1), E, None, images, masks, n_surfels=3000,
                        iters=0, device="cpu", log=lambda *a: None)
        R_up = torch.stack([torch.tensor([1.0, 0, 0]), torch.tensor([0.0, 1, 0]), torch.tensor([0.0, 0, 1])])
        cls.sc = nbv.Scene(d, v, f, K[None].expand(S, -1, -1).clone(), E, [0.0] * S, masks, [f"p{i}" for i in range(S)],
                           R_up, 0.0, device="cpu")

    def test_shares_sum_to_alpha(self):
        """Blend shares of all surfels add up to the image's alpha (every covered pixel is split among them)."""
        sel, f, dirs, alpha = nbv.observe(self.sc, self.sc.K[0], self.sc.E[0], 0.0, self.H, self.W)
        self.assertGreater(len(sel), 100)
        self.assertAlmostEqual(float(f.sum()) / float(alpha.sum()), 1.0, places=3)
        self.assertTrue(torch.allclose(dirs.norm(dim=1), torch.ones(len(dirs)), atol=1e-5))

    def test_gain_is_logdet_increase(self):
        """The determinant lemma used by suggest(): log det(M + f y yᵀ) - log det(M) = log(1 + f yᵀ M⁻¹ y)."""
        A = torch.randn(4, 4, dtype=torch.float64)
        M = A @ A.T + 0.1 * torch.eye(4, dtype=torch.float64)
        y = torch.randn(4, dtype=torch.float64)
        fv = 0.7
        lhs = torch.logdet(M + fv * torch.outer(y, y)) - torch.logdet(M)
        rhs = torch.log1p(fv * y @ torch.linalg.solve(M, y))
        self.assertAlmostEqual(float(lhs), float(rhs), places=10)

    def test_uncertainty_and_suggestion(self):
        """Unseen surfels have uncertainty 1; without the registrability limit the best next view is at the back."""
        info = nbv.information(self.sc, ds=1)
        u = info.uncertainty()
        self.assertTrue(torch.all(u <= 1.0 + 1e-6))
        back = self.sc.X[:, 2] < -0.5                     # surface facing away from all four photos
        self.assertGreater(float(u[back].min()), 0.99)
        front = self.sc.X[:, 2] > 0.8
        self.assertLess(float(u[front].median()), 0.8)
        cands = nbv.candidates(self.sc, n=200)
        hs = torch.tensor([c["height"] for c in cands])
        self.assertTrue(bool((hs >= 0.05).all()))
        sugg, scores, M, observable = nbv.suggest(self.sc, info, cands, k=2, ds=1, min_registrable=0.0, log=lambda *a: None)
        self.assertGreater(abs(((sugg[0]["az"] + 180) % 360) - 180), 120)     # the back half
        self.assertLess(nbv.unseen_fraction(info, M, observable), nbv.unseen_fraction(info, None, observable))
        # the bottom of the sphere touches the floor: no camera above the floor sees it, so it is ignored
        bottom = self.sc.X[:, 1] < 0.02                  # within ~11° of straight down
        self.assertGreater(int(bottom.sum()), 0)
        self.assertFalse(bool(observable[bottom].any()))
        # with the default limit the first pick must share enough of its view with one of the photos
        sugg_r, _, _, _ = nbv.suggest(self.sc, info, cands, k=1, ds=1, log=lambda *a: None)
        self.assertGreaterEqual(sugg_r[0]["registrable"], 0.3)


class TwoGroups(unittest.TestCase):
    """Photos in two groups on opposite sides (front and back): feature matching can't relate them."""

    def test_bridging_steps_into_the_gap(self):
        v, f = uv_sphere()
        H = W = 96
        K = torch.tensor([[110.0, 0, 48], [0, 110.0, 48], [0, 0, 1]])
        E = torch.stack([camera(a, 20) for a in (-10, 10, 170, 190)])
        S = len(E)
        d = surfels.fit(v, f, torch.full_like(v, 0.5), K[None].expand(S, -1, -1), E, None, torch.full((S, H, W, 3), 0.5),
                        torch.ones(S, H, W), n_surfels=3000, iters=0, device="cpu", log=lambda *a: None)
        R_up = torch.eye(3)
        sc = nbv.Scene(d, v, f, K[None].expand(S, -1, -1).clone(), E, [0.0] * S, torch.ones(S, H, W),
                       [f"p{i}" for i in range(S)], R_up, 0.0, device="cpu")
        info = nbv.information(sc, ds=1)
        self.assertEqual(len(set(nbv.photo_components(sc, info))), 2)
        cands = nbv.candidates(sc, n=200)
        sugg, _, _, _ = nbv.suggest(sc, info, cands, k=2, ds=1, log=lambda *a: None)
        az = [((s_["az"] + 180) % 360) - 180 for s_ in sugg]        # -180..180, 0 = front
        self.assertTrue(all(25 < abs(a) < 155 for a in az), az)     # in the side gaps, not next to a group
        self.assertGreater(sugg[0]["bridge"], 0)


if __name__ == "__main__":
    unittest.main()
