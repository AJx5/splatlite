import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from splatlite import sfm  # noqa: E402
from splatlite.export import save_ply, save_splat  # noqa: E402
from splatlite.raster import Splat  # noqa: E402
from splatlite.scene import KEYS, Camera, Gaussians, Trainer, psnr, rotation, ssim  # noqa: E402


def cam(W=48, H=40, t=(0., 0., 4.), R=None):
    return Camera(torch.eye(3) if R is None else R, torch.tensor(t), 45., 45., W / 2, H / 2, W, H)


def cloud(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    G = Gaussians(torch.randn(n, 3, generator=g) * .8, torch.rand(n, 3, generator=g), torch.rand(n, generator=g) * .25 + .08)
    with torch.no_grad():
        G.p["quat"].copy_(torch.randn(n, 4, generator=g)); G.p["log_scale"].add_(torch.randn(n, 3, generator=g) * .4); G.p["logit"].copy_(torch.randn(n, generator=g))
    return G


def slow(m, A, ext, col, al, W, H, bg):
    """The blending formula written the obvious way in float64; PyTorch differentiates it."""
    y, x = torch.meshgrid(torch.arange(H) + .5, torch.arange(W) + .5, indexing="ij")
    T, C = torch.ones(H, W, dtype=torch.float64), torch.zeros(H, W, 3, dtype=torch.float64)
    for i in range(len(m)):
        dx, dy = x - m[i, 0], y - m[i, 1]
        e = A[i, 0] * dx * dx + 2 * A[i, 1] * dx * dy + A[i, 2] * dy * dy
        w = torch.where(e < 9, al[i] * torch.exp(-.5 * e), torch.zeros_like(e))
        C = C + (T * w)[..., None] * col[i]; T = T * (1 - w)
    return C + T[..., None] * torch.tensor(bg, dtype=torch.float64)


class Raster(unittest.TestCase):
    def test_image_and_every_gradient_match_autograd(self):
        for W, H, n, seed in ((48, 40, 60, 0), (37, 21, 25, 1), (16, 16, 1, 2)):      # sizes that do and don't fit the 16-pixel tiles
            _, *a = cloud(n, seed).project(cam(W, H)); a = [x.detach() for x in a]
            bg = (.2, .5, .1); want = torch.rand(H, W, 3, generator=torch.Generator().manual_seed(9))
            fast = [x.clone().requires_grad_(i != 2) for i, x in enumerate(a)]
            ref = [x.double().requires_grad_(i != 2) for i, x in enumerate(a)]
            p, q = Splat.apply(*fast, W, H, bg), slow(*ref, W, H, bg)
            self.assertLess(float((p - q).abs().max()), 2e-5)
            ((p - want) ** 2).sum().backward(); ((q - want) ** 2).sum().backward()
            for i in (0, 1, 3, 4):
                scale = float(ref[i].grad.abs().max()) + 1e-9
                self.assertLess(float((fast[i].grad - ref[i].grad).abs().max()) / scale, 2e-3, f"gradient {i}")

    def test_nothing_in_view_shows_background(self):
        g = cloud(5)
        im = g.render(cam(t=(0., 0., -50.)), bg=(.1, .2, .3))
        torch.testing.assert_close(im, torch.tensor([.1, .2, .3]).expand_as(im)); im.sum().backward()

    def test_near_opaque_blob_hides_what_is_behind(self):
        g = Gaussians(torch.tensor([[0., 0, 1], [0, 0, 0]]), torch.tensor([[1., 0, 0], [0, 0, 1]]), torch.tensor([.4, .4]))
        with torch.no_grad():
            g.p["logit"].fill_(8)
        mid = g.render(cam())[20, 24]
        self.assertGreater(float(mid[2]), .9); self.assertLess(float(mid[0]), .05)


class Projection(unittest.TestCase):
    def test_round_blob_has_the_size_perspective_gives_it(self):
        g = Gaussians(torch.zeros(1, 3), torch.ones(1, 3) * .5, torch.tensor([.4]))
        _, m, A, *_ = g.project(cam())
        torch.testing.assert_close(m[0], torch.tensor([24., 20.]))
        self.assertAlmostEqual(float(1 / A[0, 0]), (45 * .4 / 4) ** 2 + .3, places=3); self.assertAlmostEqual(float(A[0, 1]), 0, places=5)

    def test_matches_a_cloud_of_projected_samples(self):
        g = cloud(1, 3)
        with torch.no_grad():
            g.p["log_scale"].copy_(torch.tensor([[.05, .12, .02]]).log()); g.p["xyz"].copy_(torch.tensor([[.3, -.2, .1]]))
        c = cam()
        z = torch.randn(400000, 3, generator=torch.Generator().manual_seed(0)) * g.p["log_scale"].exp()
        X = z @ rotation(g.p["quat"])[0].T + g.p["xyz"] + c.t
        uv = X[:, :2] / X[:, 2:] * 45
        A = g.project(c)[2].detach()
        S = torch.linalg.inv(torch.tensor([[A[0, 0], A[0, 1]], [A[0, 1], A[0, 2]]])) - .3 * torch.eye(2)
        torch.testing.assert_close(torch.cov(uv.T.detach()), S, rtol=.03, atol=.02)

    def test_normalise_does_not_change_the_pictures(self):
        r = torch.Generator().manual_seed(0); cams = []
        for a in (-.4, 0., .5):
            R = torch.tensor([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
            cams.append(cam(R=R, t=(.1, .2, 7.)))
        X = torch.randn(50, 3, generator=r)
        new, Y, _ = sfm.normalise(cams, X)
        for c, d in zip(cams, new):
            p, q = X @ c.R.T + c.t, Y @ d.R.T + d.t
            torch.testing.assert_close(p[:, :2] / p[:, 2:], q[:, :2] / q[:, 2:], atol=1e-4, rtol=1e-4)
        self.assertAlmostEqual(float(torch.stack([c.centre for c in new]).norm(dim=1).mean()), 3, places=3)


class Training(unittest.TestCase):
    def test_recovers_a_scene_from_its_pictures(self):
        torch.manual_seed(0)
        cams = []
        for a in torch.linspace(-.6, .6, 7).tolist():
            R = torch.tensor([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]); cams.append(cam(R=R))
        true = cloud(40, 5)
        with torch.no_grad():
            pics = [true.render(c) for c in cams]
            g = Gaussians(true.p["xyz"] + torch.randn(40, 3) * .08, torch.full((40, 3), .5)); before = psnr(g.render(cams[3]), pics[3])
        T = Trainer(g, 1.0, 300)
        for s in range(300):
            i = [0, 1, 2, 4, 5, 6][s % 6]                            # view 3 is held out
            im, sel, m = g.render(cams[i], keep=True); (im - pics[i]).abs().mean().backward(); T.step(sel, m, cams[i].W)
        with torch.no_grad():
            after = psnr(g.render(cams[3]), pics[3])
        self.assertGreater(after, before + 8)

    def test_density_control_keeps_its_books(self):
        g = cloud(100); T = Trainer(g, 1.0, 100)
        T.acc, T.seen = torch.arange(100.), torch.ones(100)
        c, s, r = T.densify(thresh=50, limit=1000)
        self.assertEqual(len(g), 100 + c + 2 * s - s - r); self.assertEqual(c + s, 49)
        for k in KEYS:
            self.assertEqual(len(T.m[k]), len(g)); self.assertTrue(g.p[k].requires_grad)
        T.acc, T.seen = torch.full((len(g),), 9e9), torch.ones(len(g)); n = len(g)
        T.densify(thresh=0, limit=n + 7); self.assertLessEqual(len(g), n + 7)

    def test_ssim(self):
        a = torch.rand(30, 40, 3); self.assertAlmostEqual(float(ssim(a, a)), 1, places=4); self.assertLess(float(ssim(a, torch.rand(30, 40, 3))), .2)


class Files(unittest.TestCase):
    def test_align_recovers_a_similarity(self):
        r = np.random.default_rng(0); P = r.normal(size=(20, 3)); R = rotation(torch.randn(1, 4))[0].numpy().astype(float)
        s, A, t = sfm.align(P, 2.5 * P @ R.T + [1, 2, 3])
        self.assertAlmostEqual(s, 2.5, places=5); np.testing.assert_allclose(A, R, atol=1e-5); np.testing.assert_allclose(t, [1, 2, 3], atol=1e-5)

    def test_export_sizes_and_values(self):
        g = cloud(30)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); save_ply(g, d / "a.ply"); save_splat(g, [cam()], d / "a.splat", d / "c.json")
            raw = (d / "a.ply").read_bytes(); body = raw.split(b"end_header\n", 1)[1]
            self.assertEqual(len(body), 30 * 17 * 4); np.testing.assert_allclose(np.frombuffer(body, "<f4")[:3], g.p["xyz"][0].detach().numpy())
            self.assertEqual((d / "a.splat").stat().st_size, 30 * 32)

    def test_frame_picker_takes_the_sharp_ones(self):
        import cv2
        r = np.random.default_rng(0); base = cv2.resize(r.integers(0, 255, (30, 40, 3), np.uint8), (160, 120), interpolation=cv2.INTER_NEAREST)
        with tempfile.TemporaryDirectory() as d:
            w = cv2.VideoWriter(f"{d}/v.avi", cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
            for i in range(20):
                w.write(base if i % 5 == 3 else cv2.GaussianBlur(base, (0, 0), 4))
            w.release()
            f = sfm.extract_frames(f"{d}/v.avi", f"{d}/f", count=4)
            self.assertEqual(len(f), 4)
            for p in f:
                self.assertGreater(cv2.Laplacian(cv2.imread(str(p)), cv2.CV_64F).var(), 500)


if __name__ == "__main__":
    unittest.main()
