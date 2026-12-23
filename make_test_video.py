"""Film a small ray-traced scene the way a person would with a phone, and save it as a compressed MP4.

There is no phone in the machine that built this, and a made-up scene has one advantage: the true
camera path is known, so the pose recovery can be scored too. Writes work/test/video.mp4 and truth.npz.
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
W, H, FRAMES, F = 640, 480, 150, 560.0


def noise(p, seed, octaves=5, base=1.0):
    """Smooth value noise at 2D points p (n, 2)."""
    out, amp, tot = np.zeros(len(p), np.float32), 1.0, 0.0
    r = np.random.default_rng(seed)
    for o in range(octaves):
        g = r.random((64, 64), np.float32)
        q = p * base * 2 ** o + 17.3 * o
        i = np.floor(q).astype(int); f = (q - i).astype(np.float32); f = f * f * (3 - 2 * f)
        a, b = i[:, 0] % 64, i[:, 1] % 64; a1, b1 = (a + 1) % 64, (b + 1) % 64
        out += amp * ((g[a, b] * (1 - f[:, 0]) + g[a1, b] * f[:, 0]) * (1 - f[:, 1]) + (g[a, b1] * (1 - f[:, 0]) + g[a1, b1] * f[:, 0]) * f[:, 1])
        tot += amp; amp *= .6
    return out / tot


def mix(a, b, t):
    return np.asarray(a, np.float32) * (1 - t[:, None]) + np.asarray(b, np.float32) * t[:, None]


def wood(p):
    n = noise(p * [1.2, 9], 1, base=1.5)
    line = (np.abs((p[:, 0] * 1.6) % 1 - .5) > .485)
    c = mix([.42, .24, .12], [.80, .56, .33], np.clip(n * 1.6 - .3, 0, 1)); c[line] *= .45
    return c


def wall(p):
    c = mix([.55, .62, .66], [.80, .84, .84], noise(p, 2, base=3))
    for k, (x, y, w, h, col) in enumerate([(-1.9, 1.7, 1.3, .95, [.85, .3, .22]), (.1, 1.9, 1.0, 1.3, [.2, .35, .62]), (1.7, 1.5, 1.2, .8, [.93, .75, .25])]):
        d = np.maximum(np.abs(p[:, 0] - x) / w, np.abs(p[:, 1] - y) / h) * 2
        q = p[d < 1]
        c[(d < 1.08)] = .12
        pat = noise(q, 5 + k, base=5) > .5; ring = np.sin(np.hypot(q[:, 0] - x, q[:, 1] - y) * 40) > .3
        c[d < 1] = np.where((pat ^ ring)[:, None], np.float32(col), np.float32([.95, .93, .88]))
    return c


def box(uv, face):
    n = noise(uv + face[:, None] * 3.1, 20, base=9)
    c = mix([.12, .42, .40], [.25, .68, .60], n)
    c[(np.abs(uv) > .43).any(1)] = [.95, .9, .8]
    chk = (np.floor(uv[:, 0] * 8) + np.floor(uv[:, 1] * 8) + face) % 3 == 0
    c[chk & (np.abs(uv) < .3).all(1)] = [.95, .62, .2]
    return c


BOX_C, BOX_A, BOX_S = np.float32([-.55, .36, .1]), .5, np.float32([.72, .72, .72])
BALL_C, BALL_R = np.float32([.62, .42, .35]), .42
CAN_C, CAN_R, CAN_H = np.float32([.35, 0, -.62]), .22, .62
SUN = np.float32([.45, .8, -.4]) / np.linalg.norm([.45, .8, -.4])


def hit(o, d):
    """Nearest surface along rays: distance, kind (0 floor, 1 wall, 2 box, 3 ball, 4 can, 5 can lid), normal, uv."""
    n = len(d); best, kind, N, uv = np.full(n, 1e9, np.float32), np.full(n, -1), np.zeros((n, 3), np.float32), np.zeros((n, 2), np.float32)

    def take(t, ok, k, nrm, tex):
        m = ok & (t > 1e-3) & (t < best)
        best[m] = t[m]; kind[m] = k; N[m] = nrm[m] if nrm.ndim == 2 else nrm; uv[m] = tex[m]
    with np.errstate(all="ignore"):
        t = -o[:, 1] / d[:, 1]; p = o + t[:, None] * d
        take(t, d[:, 1] < 0, 0, np.float32([0, 1, 0]), p[:, [0, 2]])
        t = (2.2 - o[:, 2]) / d[:, 2]; p = o + t[:, None] * d
        take(t, (d[:, 2] > 0), 1, np.float32([0, 0, -1]), p[:, [0, 1]])
        c, s = np.cos(BOX_A), np.sin(BOX_A); R = np.float32([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        oo, dd = (o - BOX_C) @ R.T, d @ R.T
        t0, t1 = (-BOX_S / 2 - oo) / dd, (BOX_S / 2 - oo) / dd
        lo, hi = np.minimum(t0, t1), np.maximum(t0, t1); ax = lo.argmax(1); t = lo.max(1)
        q = (oo + t[:, None] * dd) / BOX_S; nn = np.zeros((n, 3), np.float32); i = np.arange(n); nn[i, ax] = -np.sign(dd[i, ax])
        other = np.array([[2, 1], [0, 2], [0, 1]])[ax]
        take(t, t < hi.min(1), 2, nn @ R, np.stack([q[i, other[:, 0]] + 10 * (ax * 2 + (nn[i, ax] > 0)), q[i, other[:, 1]]], 1))
        oc = o - BALL_C; b = (oc * d).sum(1); q = b * b - (oc * oc).sum(1) + BALL_R ** 2; t = -b - np.sqrt(q)
        nn = (oc + t[:, None] * d) / BALL_R
        take(t, q > 0, 3, nn, np.stack([np.arctan2(nn[:, 0], nn[:, 2]) * 1.2, np.arcsin(np.clip(nn[:, 1], -1, 1)) * 1.2], 1))
        oc = (o - CAN_C)[:, [0, 2]]; dc = d[:, [0, 2]]; A = (dc * dc).sum(1); b = (oc * dc).sum(1); q = b * b - A * ((oc * oc).sum(1) - CAN_R ** 2); t = (-b - np.sqrt(q)) / A
        p = o + t[:, None] * d - CAN_C; nn = p * [1, 0, 1] / CAN_R
        take(t, (q > 0) & (p[:, 1] > 0) & (p[:, 1] < CAN_H), 4, nn.astype(np.float32), np.stack([np.arctan2(p[:, 0], p[:, 2]) * .5, p[:, 1]], 1))
        t = (CAN_H - o[:, 1]) / d[:, 1]; p = o + t[:, None] * d - CAN_C
        take(t, (d[:, 1] < 0) & (np.hypot(p[:, 0], p[:, 2]) < CAN_R), 5, np.float32([0, 1, 0]), p[:, [0, 2]])
    return best, kind, N, uv


def shade(o, d):
    t, kind, N, uv = hit(o, d)
    c = np.full((len(d), 3), .7, np.float32)
    for k, f in ((0, wood), (1, wall)):
        m = kind == k; c[m] = f(uv[m])
    m = kind == 2; face = np.floor(uv[m, 0] / 10 + .5); c[m] = box(uv[m] - np.stack([face * 10, 0 * face], 1), face)
    m = kind == 3; n = noise(uv[m] + 9, 30, base=5); st = np.sin(uv[m, 1] * 16) > 0; c[m] = np.where(st[:, None], mix([.75, .15, .2], [.95, .35, .3], n), mix([.9, .85, .75], [1, 1, .95], n))
    m = kind == 4; n = noise(uv[m] * [3, 1] + 4, 40, base=8); c[m] = np.where((np.abs(uv[m, 1] - .3) < .16)[:, None], np.where((n > .52)[:, None], np.float32([.95, .95, .9]), np.float32([.15, .15, .45])), mix([.3, .3, .65], [.5, .5, .85], n))
    m = kind == 5; c[m] = mix([.6, .6, .62], [.85, .85, .85], noise(uv[m] + 3, 41, base=14))
    p = o + (t[:, None] - 1e-3) * d + N * 1e-3
    lit = np.clip((N * SUN).sum(1), 0, 1); s = lit > 0
    lit[s] *= (hit(p[s], np.broadcast_to(SUN, p[s].shape))[1] < 2)
    return c * (.42 + .62 * lit[:, None])


def camera_path():
    """An arc around the table with a wobbling hand. Returns world-to-camera R, t (x right, y down, z forward)."""
    r = np.random.default_rng(4); s = np.linspace(0, 1, FRAMES)
    wob = lambda a, f: a * sum(np.sin(2 * np.pi * (f * k * s + r.random())) / k for k in (1, 2.3, 4.1))
    ang = np.radians(-58 + 116 * s) + wob(.02, 1.3)
    rad, h = 3.0 + .35 * np.sin(5 * s) + wob(.03, 2), 1.25 + .55 * np.sin(2 * np.pi * s * 1.4) + wob(.03, 2)
    C = np.stack([rad * np.sin(ang), h, -rad * np.cos(ang)], 1)
    look = np.stack([wob(.05, 1.7), .42 + wob(.04, 2.2), .05 + wob(.04, 1.1)], 1)
    Rs, ts = [], []
    for c, l, roll in zip(C, look, wob(.02, 1.9)):
        z = l - c; z /= np.linalg.norm(z); x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
        R = np.stack([np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y, z]); Rs.append(R); ts.append(-R @ c)
    return np.array(Rs), np.array(ts)


def frame(R, t, ss=2):
    v, u = np.meshgrid((np.arange(H * ss) + .5) / ss, (np.arange(W * ss) + .5) / ss, indexing="ij")
    d = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1).reshape(-1, 3) @ R
    d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
    o = np.broadcast_to((-R.T @ t).astype(np.float32), d.shape)
    im = shade(o, d).reshape(H, ss, W, ss, 3).mean((1, 3))
    return (np.clip(im, 0, 1) ** (1 / 1.6) * 255).astype(np.uint8)


def _job(a):
    return frame(*a)


if __name__ == "__main__":
    from multiprocessing import Pool
    import subprocess
    out = HERE / "work" / "test"; out.mkdir(parents=True, exist_ok=True)
    Rs, ts = camera_path()
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                          "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(out / "video.mp4")], stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for im in pool.imap(_job, list(zip(Rs, ts)), chunksize=2):
            p.stdin.write(im.tobytes())
    p.stdin.close(); p.wait()
    np.savez(out / "truth.npz", R=Rs, t=ts, f=F)
    print("wrote", out / "video.mp4")
