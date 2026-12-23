"""Video to camera poses: pick sharp frames, then structure from motion with COLMAP (pycolmap)."""
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from .scene import Camera


def extract_frames(video, out, count=60, width=640):
    """Split the video into `count` equal stretches and keep the sharpest frame of each."""
    out = Path(out); shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 2:
        raise ValueError(f"cannot read any video from {video}")
    count = min(count, total)
    best, frame, i, made = -1.0, None, 0, 0
    while True:
        ok, im = cap.read()
        slot = i * count // total
        if (not ok or slot > made) and frame is not None:
            cv2.imwrite(str(out / f"{made:04d}.png"), frame); made += 1; best, frame = -1.0, None
        if not ok:
            break
        if im.shape[1] > width:
            im = cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
        sharp = cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if sharp > best:
            best, frame = sharp, im
        i += 1
    return sorted(out.glob("*.png"))


def reconstruct(images, work):
    """Returns cameras, 3D points and their colours. All frames share one camera, as in a phone video."""
    import pycolmap
    images, work = Path(images), Path(work)
    db = work / "colmap.db"
    db.unlink(missing_ok=True)
    pycolmap.set_random_seed(0)
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"))
    pycolmap.match_exhaustive(db)
    models = pycolmap.incremental_mapping(db, images, work / "sparse")
    if not models:
        raise RuntimeError("COLMAP could not place the frames. Film slowly, with overlap, around something with texture.")
    rec = max(models.values(), key=lambda m: m.num_reg_images())
    flat = work / "undistorted"; shutil.rmtree(flat, ignore_errors=True)
    rec.write(work / "sparse")
    pycolmap.undistort_images(flat, work / "sparse", images)           # remove lens distortion: splats assume a pinhole
    rec = pycolmap.Reconstruction(flat / "sparse")
    cams, pics = [], []
    for im in sorted(rec.images.values(), key=lambda m: m.name):
        if not im.has_pose:
            continue
        c = rec.cameras[im.camera_id]; T = im.cam_from_world().matrix()
        K = c.calibration_matrix()
        cams.append(Camera(torch.tensor(T[:, :3], dtype=torch.float32), torch.tensor(T[:, 3], dtype=torch.float32),
                           float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), c.width, c.height, im.name))
        pics.append(torch.from_numpy(cv2.imread(str(flat / "images" / im.name))[:, :, ::-1].copy()).float() / 255)
    good = [p for p in rec.points3D.values() if p.track.length() >= 3 and p.error < 2]
    return cams, pics, torch.tensor(np.array([p.xyz for p in good]), dtype=torch.float32), torch.tensor(np.array([p.color for p in good]) / 255, dtype=torch.float32)


def normalise(cams, xyz):
    """Move the scene to a standard size and place: the point the cameras look at becomes the origin,
    their average distance to it becomes 3, and the average camera 'up' becomes -y."""
    C = torch.stack([c.centre for c in cams]); D = torch.stack([c.R[2] for c in cams])
    P = torch.eye(3)[None] - D[:, :, None] * D[:, None]                # closest point to all viewing rays
    o = torch.linalg.solve(P.sum(0) + 1e-6 * torch.eye(3), (P @ C[..., None]).sum(0))[:, 0]
    y = torch.stack([c.R[1] for c in cams]).mean(0); y = y / y.norm()
    x = torch.linalg.cross(y, D.mean(0)); x = x / x.norm()
    A = torch.stack([x, y, torch.linalg.cross(x, y)])
    k = 3 / (C - o).norm(dim=1).mean()
    out = []
    for c in cams:                                                     # X_new = k A (X - o)
        R = c.R @ A.T
        out.append(Camera(R, k * (c.t + c.R @ o), c.fx, c.fy, c.cx, c.cy, c.W, c.H, c.name))
    return out, k * (xyz - o) @ A.T, (k, A, o)


def align(P, Q):
    """Best similarity transform taking points P to Q (Umeyama 1991): Q ~ s R P + t."""
    mp, mq = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((Q - mq).T @ (P - mp) / len(P))
    d = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ d @ Vt; s = np.trace(np.diag(S) @ d) / ((P - mp) ** 2).sum(1).mean()
    return s, R, mq - s * R @ mp
