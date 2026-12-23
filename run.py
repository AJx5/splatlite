"""Phone video in, flyable 3D scene out.

    python3 run.py my_video.mp4                  # a few minutes on 4 CPU cores, no GPU
    python3 run.py --test                        # the ray-traced test video, scored against its true cameras
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from splatlite import sfm
from splatlite.export import save_ply, save_splat
from splatlite.scene import Gaussians, Trainer, psnr, ssim

HERE = Path(__file__).parent


def score(g, cams, pics):
    with torch.no_grad():
        r = [(psnr(im, p), float(ssim(im, p))) for im, p in ((g.render(c).clamp(0, 1), p) for c, p in zip(cams, pics))]
    return {"psnr": round(float(np.mean([a for a, _ in r])), 2), "ssim": round(float(np.mean([b for _, b in r])), 4)}


def train(cams, pics, xyz, rgb, steps=3000, limit=30000, densify=True, seed=0, log=print, thresh=6e-4):
    torch.manual_seed(seed)
    centre = torch.stack([c.centre for c in cams])
    extent = float((centre - centre.mean(0)).norm(dim=1).max()) * 1.1
    g = Gaussians(xyz, rgb); T = Trainer(g, extent, steps)
    hist, t0, order = [], time.time(), []
    for s in range(1, steps + 1):
        if not order:
            order = torch.randperm(len(cams)).tolist()
        i = order.pop()
        img, sel, m = g.render(cams[i], keep=True)
        loss = .8 * (img - pics[i]).abs().mean() + .2 * (1 - ssim(img, pics[i]))
        loss.backward(); T.step(sel, m, cams[i].W)
        if densify and 200 <= s <= .6 * steps and s % 100 == 0:
            T.densify(thresh, limit)
        if densify and s == int(.3 * steps):
            T.reset_opacity()
        if s % 250 == 0 or s == 1:
            hist.append({"step": s, "loss": round(loss.item(), 4), "splats": len(g), "seconds": round(time.time() - t0, 1)}); log(json.dumps(hist[-1]), flush=True)
    return g, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?"); ap.add_argument("--test", action="store_true")
    ap.add_argument("--frames", type=int, default=60); ap.add_argument("--width", type=int, default=320, help="training image width")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--limit", type=int, default=30000, help="most splats allowed")
    ap.add_argument("--baseline", action="store_true", help="also train without growing the cloud")
    a = ap.parse_args()
    if not (a.video or a.test):
        ap.error("give a video, or --test")
    name = "test" if a.test else Path(a.video).stem
    work = HERE / "work" / name; work.mkdir(parents=True, exist_ok=True)
    video = work / "video.mp4" if a.test else a.video
    cache, out = work / "sfm.pt", {}
    if cache.exists():
        cams, pics, xyz, rgb, out["sfm"] = torch.load(cache, weights_only=False)
    else:
        t = time.time(); n = len(sfm.extract_frames(video, work / "frames", a.frames))
        cams, pics, xyz, rgb = sfm.reconstruct(work / "frames", work)
        out["sfm"] = {"frames": n, "placed": len(cams), "points": len(xyz), "seconds": round(time.time() - t, 1)}
        torch.save((cams, pics, xyz, rgb, out["sfm"]), cache)
    print(out["sfm"], flush=True)
    if a.test:
        out["poses"] = pose_error(cams, np.load(work / "truth.npz"), work / "frames")
        print(out["poses"], flush=True)
    cams, xyz, _ = sfm.normalise(cams, xyz)
    small = [c.scaled(a.width) for c in cams]
    pics = [torch.nn.functional.interpolate(p.permute(2, 0, 1)[None], size=(c.H, c.W), mode="area")[0].permute(1, 2, 0) for p, c in zip(pics, small)]
    held = [i for i in range(len(small)) if i % 8 == 4]                  # every 8th view is never trained on
    keep = [i for i in range(len(small)) if i not in held]
    pick = lambda x, ii: [x[i] for i in ii]
    tr, te = (pick(small, keep), pick(pics, keep)), (pick(small, held), pick(pics, held))
    near = [min(keep, key=lambda j: float((small[j].centre - small[i].centre).norm())) for i in held]
    out["nearest_photo"] = {"psnr": round(float(np.mean([psnr(pics[j], pics[i]) for i, j in zip(held, near)])), 2)}
    out["start"] = score(Gaussians(xyz, rgb), *te)
    if a.baseline:
        g, _ = train(*tr, xyz, rgb, a.steps, densify=False, log=lambda *x, **k: None); out["fixed_cloud"] = {**score(g, *te), "splats": len(g)}; print("fixed cloud", out["fixed_cloud"], flush=True)
    g, hist = train(*tr, xyz, rgb, a.steps, a.limit)
    out["held_out"], out["trained_views"] = score(g, *te), score(g, *tr)
    t = time.time()
    with torch.no_grad():
        for c in small:
            g.render(c)
    out.update(splats=len(g), image=[small[0].W, small[0].H], render_ms=round((time.time() - t) / len(small) * 1e3, 1), history=hist)
    res = HERE / "results" / name; res.mkdir(parents=True, exist_ok=True)
    save_ply(g, res / "scene.ply"); save_splat(g, small, res / "scene.splat", res / "cameras.json")
    (res / "metrics.json").write_text(json.dumps(out, indent=1))
    from PIL import Image
    with torch.no_grad():
        rows = [torch.cat([p, g.render(c).clamp(0, 1)], 1) for c, p in list(zip(*te))[::max(1, len(held) // 3)][:3]]
    Image.fromarray((torch.cat(rows, 0) * 255).byte().numpy()).save(res / "compare.png")
    print({k: v for k, v in out.items() if k != "history"})


def pose_error(cams, truth, frames):
    """Which video frame each kept picture was is unknown to the pipeline; find it by matching the images."""
    import cv2
    cap, vid = cv2.VideoCapture(str(Path(frames).parent / "video.mp4")), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        vid.append(cv2.resize(im, (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32))
    vid = np.stack(vid); idx = [int(((vid - cv2.resize(cv2.imread(str(Path(frames) / c.name)), (80, 60), interpolation=cv2.INTER_AREA)) ** 2).mean((1, 2, 3)).argmin()) for c in cams]
    P = np.stack([c.centre.numpy() for c in cams]).astype(float); Q = np.stack([-truth["R"][i].T @ truth["t"][i] for i in idx])
    s, R, t = sfm.align(P, Q)
    pos = np.linalg.norm(s * P @ R.T + t - Q, axis=1)
    ang = [np.degrees(np.arccos(np.clip((np.trace(c.R.numpy() @ R.T @ truth["R"][i].T) - 1) / 2, -1, 1))) for c, i in zip(cams, idx)]
    path = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
    return {"position_error": round(float(pos.mean()), 4), "path_length": round(float(path), 2), "rotation_error_deg": round(float(np.mean(ang)), 3),
            "focal_error_pct": round(100 * abs(cams[0].fx / float(truth["f"]) - 1), 2)}


if __name__ == "__main__":
    main()
