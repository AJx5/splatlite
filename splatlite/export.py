"""Save the scene: .ply in the original paper's layout (opens in other viewers) and a compact .splat for ours."""
import json

import numpy as np
import torch

from .scene import rotation  # noqa: F401  (documents the quaternion order: w, x, y, z)

SH0 = 0.28209479177387814


def save_ply(g, path):
    p = {k: v.detach().numpy() for k, v in g.p.items()}
    n = len(p["xyz"])
    dc = (1 / (1 + np.exp(-p["colour"])) - .5) / SH0                    # the paper stores colour as a harmonic coefficient
    q = p["quat"] / np.linalg.norm(p["quat"], axis=1, keepdims=True)
    data = np.concatenate([p["xyz"], np.zeros((n, 3)), dc, p["logit"][:, None], p["log_scale"], q], 1).astype("<f4")
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    head = "\n".join(["ply", "format binary_little_endian 1.0", f"element vertex {n}"] + [f"property float {k}" for k in names] + ["end_header\n"])
    with open(path, "wb") as f:
        f.write(head.encode()); f.write(data.tobytes())


def save_splat(g, cams, path, cam_path):
    """32 bytes each: 3 x f32 position, 3 x f32 scale, 4 x u8 colour and opacity, 4 x u8 rotation."""
    p = {k: v.detach() for k, v in g.p.items()}
    s, o = p["log_scale"].exp(), torch.sigmoid(p["logit"])
    order = torch.argsort(-(s.prod(1) * o))                             # biggest first, so a partial download already looks right
    out = np.zeros(len(order), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
    out["p"], out["s"] = p["xyz"][order], s[order]
    out["c"] = (torch.cat([torch.sigmoid(p["colour"]), o[:, None]], 1)[order] * 255).round().numpy()
    q = p["quat"][order]; out["q"] = ((q / q.norm(dim=1, keepdim=True)) * 128 + 128).round().clamp(0, 255).numpy()
    path.write_bytes(out.tobytes())
    cam_path.write_text(json.dumps([{"R": c.R.flatten().tolist(), "t": c.t.tolist(), "f": c.fx / c.W, "aspect": c.W / c.H} for c in cams]))
