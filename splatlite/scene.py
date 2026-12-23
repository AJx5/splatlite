"""The scene: a cloud of 3D Gaussians, how they project to an image, and how the cloud grows."""
import math
from dataclasses import dataclass

import torch

from .raster import Splat


@dataclass
class Camera:
    """World to camera: X_cam = R X + t, with x right, y down, z forward. Focal lengths in pixels."""
    R: torch.Tensor
    t: torch.Tensor
    fx: float
    fy: float
    cx: float
    cy: float
    W: int
    H: int
    name: str = ""

    @property
    def centre(self):
        return -self.R.T @ self.t

    def scaled(self, W):
        k = W / self.W
        return Camera(self.R, self.t, self.fx * k, self.fy * k, self.cx * k, self.cy * k, W, round(self.H * k), self.name)


def rotation(q):
    w, x, y, z = (q / q.norm(dim=1, keepdim=True)).unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)


KEYS = ("xyz", "log_scale", "quat", "colour", "logit")


class Gaussians:
    def __init__(self, xyz, colour, scale=None):
        n = len(xyz)
        if scale is None:                                  # start each blob as big as the gap to its neighbours
            d = torch.cat([torch.cdist(c, xyz).topk(4, largest=False).values[:, 1:].mean(1) for c in xyz.split(2000)])
            scale = d.clamp(min=1e-6, max=float(d.quantile(.95)))
        self.p = {"xyz": xyz.clone(), "log_scale": scale.log()[:, None].repeat(1, 3), "quat": torch.tensor([[1., 0, 0, 0]]).repeat(n, 1),
                  "colour": torch.logit(colour.clamp(.01, .99)), "logit": torch.full((n,), math.log(.1 / .9))}
        for v in self.p.values():
            v.requires_grad_(True)

    def __len__(self):
        return len(self.p["xyz"])

    def project(self, cam, near=0.05):
        """3D Gaussians to 2D ones: Sigma' = J R Sigma R' J' (Zwicker et al.; Kerbl et al., eq. 5)."""
        p = self.p
        X = p["xyz"] @ cam.R.T + cam.t
        z = X[:, 2]
        sel = torch.nonzero((z > near) & (X[:, 0].abs() * cam.fx < z * cam.W * 1.2) & (X[:, 1].abs() * cam.fy < z * cam.H * 1.2))[:, 0]
        sel = sel[torch.argsort(z[sel].detach())]          # near to far
        x, y, z = X[sel].unbind(1)
        M = cam.R @ (rotation(p["quat"][sel]) * p["log_scale"][sel].exp()[:, None])     # columns: scaled axes in the camera frame
        a = cam.fx / z[:, None] * (M[:, 0] - (x / z)[:, None] * M[:, 2])                # J M, row 1
        b = cam.fy / z[:, None] * (M[:, 1] - (y / z)[:, None] * M[:, 2])                # J M, row 2
        sxx, sxy, syy = (a * a).sum(1) + .3, (a * b).sum(1), (b * b).sum(1) + .3        # +0.3: never thinner than a pixel
        det = sxx * syy - sxy * sxy
        A = torch.stack([syy / det, -sxy / det, sxx / det], 1)
        m = torch.stack([cam.fx * x / z + cam.cx, cam.fy * y / z + cam.cy], 1)
        ext = 3 * torch.stack([sxx, syy], 1).detach().sqrt()
        return sel, m, A, ext, torch.sigmoid(p["colour"][sel]), torch.sigmoid(p["logit"][sel]).clamp(max=.995)

    def render(self, cam, bg=(0., 0., 0.), keep=False):
        sel, m, A, ext, col, al = self.project(cam)
        if keep:
            m.retain_grad()
        img = Splat.apply(m, A, ext, col, al, cam.W, cam.H, bg)
        return (img, sel, m) if keep else img


class Trainer:
    """Adam with one learning rate per kind of parameter, plus the paper's density control."""

    def __init__(self, g, extent, steps, lr=None):
        self.g, self.extent, self.steps = g, extent, steps
        self.lr = {"xyz": 1.6e-3 * extent, "log_scale": .01, "quat": .003, "colour": .02, "logit": .05, **(lr or {})}
        self.m = {k: torch.zeros_like(v) for k, v in g.p.items()}; self.v = {k: torch.zeros_like(v) for k, v in g.p.items()}
        self.t = 0; self.reset_stats()

    def reset_stats(self):
        self.acc, self.seen = torch.zeros(len(self.g)), torch.zeros(len(self.g))

    @torch.no_grad()
    def step(self, sel, m2d, W):
        self.t += 1
        self.acc.index_add_(0, sel, m2d.grad.norm(dim=1) * W / 2); self.seen.index_add_(0, sel, (m2d.grad.abs().sum(1) > 0).float())
        for k, p in self.g.p.items():
            if p.grad is None:
                continue
            lr = self.lr[k] * (100 ** (-self.t / self.steps) if k == "xyz" else 10 ** (-max(0, self.t / self.steps - .6)))
            self.m[k].mul_(.9).add_(p.grad, alpha=.1); self.v[k].mul_(.999).addcmul_(p.grad, p.grad, value=.001)
            p -= lr * (self.m[k] / (1 - .9 ** self.t)) / ((self.v[k] / (1 - .999 ** self.t)).sqrt() + 1e-15)
            p.grad = None

    @torch.no_grad()
    def densify(self, thresh, limit, min_opacity=.01):
        """Blobs whose image position keeps being pulled around are covering too much: small ones are
        cloned, large ones split in two. Nearly transparent or huge ones are removed."""
        p = self.g.p
        grad = self.acc / self.seen.clamp(min=1)
        hot = (grad > thresh) & (self.seen > 0)
        room = limit - len(self.g)
        if hot.sum() > room:
            best = torch.where(hot, grad, -1.).topk(max(0, room)).indices
            hot = torch.zeros_like(hot); hot[best] = True
        size = p["log_scale"].exp().max(1).values
        split, clone = hot & (size > .012 * self.extent), hot & (size <= .012 * self.extent)
        new = {k: [v[clone]] for k, v in p.items()}
        if split.any():
            R, s = rotation(p["quat"][split]), p["log_scale"][split].exp()
            for _ in range(2):
                for k in KEYS:
                    v = p[k][split]
                    if k == "xyz":
                        v = v + (R @ (torch.randn_like(s) * s)[..., None])[..., 0]
                    new[k].append(v - math.log(1.6) if k == "log_scale" else v)
        keep = ~split & (torch.sigmoid(p["logit"]) > min_opacity) & (size < .35 * self.extent)
        add = sum(len(x) for x in new["xyz"])
        for k in KEYS:
            self.g.p[k] = torch.cat([p[k][keep]] + new[k]).requires_grad_(True)
            for S in (self.m, self.v):
                S[k] = torch.cat([S[k][keep], torch.zeros(add, *S[k].shape[1:])])
        self.reset_stats()
        return int(clone.sum()), int(split.sum()), int((~keep & ~split).sum())

    @torch.no_grad()
    def reset_opacity(self, to=.05):
        self.g.p["logit"].clamp_(max=math.log(to / (1 - to)))
        self.m["logit"].zero_(); self.v["logit"].zero_()


def ssim(a, b, win=11):
    """Mean structural similarity of two (H, W, 3) images."""
    x = torch.arange(win) - win // 2
    k = torch.exp(-x ** 2 / (2 * 1.5 ** 2)); k = (k / k.sum())
    f = lambda im: torch.nn.functional.conv2d(torch.nn.functional.conv2d(im, k.view(1, 1, 1, -1).expand(im.shape[1], 1, 1, -1), groups=im.shape[1]),
                                              k.view(1, 1, -1, 1).expand(im.shape[1], 1, -1, 1), groups=im.shape[1])
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    s = f(torch.cat([a, b, a * a, b * b, a * b], 1))
    ma, mb, aa, bb, ab = s.split(a.shape[1], 1)
    va, vb, cab = aa - ma ** 2, bb - mb ** 2, ab - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean()


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean()))
