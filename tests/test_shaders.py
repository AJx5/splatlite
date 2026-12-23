"""Run the web viewer's own shaders in an off-screen OpenGL context and compare with the Python renderer.

Needs moderngl and an EGL driver (Mesa's software one is enough); skipped where they are missing.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from splatlite.export import save_splat  # noqa: E402
from splatlite.scene import Gaussians, psnr  # noqa: E402
from test_splatlite import cam, cloud  # noqa: E402

try:
    import moderngl
    GL = moderngl.create_context(standalone=True, backend="egl")
except Exception as e:  # noqa: BLE001
    GL, WHY = None, str(e)


def gpu(path, c, solid=0.):
    js = f"""const S=require({json.dumps(str(ROOT / 'demo/shaders.js'))}),fs=require('fs');const b=fs.readFileSync({json.dumps(str(path))});
    const t=S.texture(b.buffer.slice(b.byteOffset,b.byteOffset+b.length));fs.writeFileSync({json.dumps(str(path) + '.tex')},Buffer.from(t.T.buffer));console.log(JSON.stringify([S.VERT,S.FRAG,t.n,t.h]))"""
    v, f, n, h = json.loads(subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout)
    raw = Path(str(path) + ".tex").read_bytes()
    tex = GL.texture((3072, h), 4, raw, dtype="f4"); tex.filter = (moderngl.NEAREST, moderngl.NEAREST); tex.use(0)
    p = GL.program(vertex_shader=v, fragment_shader=f)
    pos = np.frombuffer(raw, "<f4").reshape(-1, 12)[:n, :3]
    z = pos @ c.R[2].numpy() + float(c.t[2]); order = np.argsort(-z).astype("<u4")             # far to near
    for k, val in dict(R=tuple(c.R.T.flatten().tolist()), t=tuple(c.t.tolist()), focal=(c.fx, c.fy), centre=(c.cx, c.cy), size=(c.W, c.H), blob=.4 if solid else 1., solid=solid, data=0).items():
        if k in p:
            p[k].value = val
    fbo = GL.framebuffer([GL.texture((c.W, c.H), 4, dtype="f4")]); fbo.use(); fbo.clear(0, 0, 0, 0)
    GL.enable(moderngl.BLEND); GL.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
    vao = GL.vertex_array(p, [(GL.buffer(np.float32([[-1, -1], [1, -1], [-1, 1], [1, 1]]).tobytes()), "2f", "corner"), (GL.buffer(order.tobytes()), "1u4/i", "id")])
    vao.render(moderngl.TRIANGLE_STRIP, instances=n)
    return torch.from_numpy(np.frombuffer(fbo.read(components=3, dtype="f4"), "<f4").reshape(c.H, c.W, 3)[::-1].copy())


@unittest.skipIf(GL is None, "no off-screen OpenGL here")
class Shaders(unittest.TestCase):
    def compare(self, g, c):
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            save_splat(g, [c], Path(d) / "a.splat", Path(d) / "c.json")
            return psnr(gpu(Path(d) / "a.splat", c), g.render(c))

    def test_same_picture_as_python(self):
        for n, seed in ((1, 0), (60, 1), (1500, 2)):
            self.assertGreater(self.compare(cloud(n, seed), cam(200, 160)), 40)

    def test_real_scene(self):
        f = ROOT / "results" / "test" / "scene.splat"
        if not f.exists():
            self.skipTest("run.py --test first")
        c = json.loads((f.parent / "cameras.json").read_text())[10]
        from splatlite.scene import Camera
        W, H = 320, round(320 / c["aspect"])
        k = Camera(torch.tensor(c["R"]).view(3, 3), torch.tensor(c["t"]), c["f"] * W, c["f"] * W, W / 2, H / 2, W, H)
        a = np.fromfile(f, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
        T = lambda x: torch.tensor(np.array(x, np.float32))
        g = Gaussians(T(a["p"]), T(a["c"][:, :3]) / 255, torch.ones(len(a)))
        with torch.no_grad():
            g.p["log_scale"].copy_(T(a["s"]).log()); g.p["quat"].copy_((T(a["q"]) - 128) / 128); g.p["logit"].copy_(torch.logit((T(a["c"][:, 3]) / 255).clamp(1e-4, .9999)))
            self.assertGreater(psnr(gpu(f, k), g.render(k)), 40)


if __name__ == "__main__":
    unittest.main()
