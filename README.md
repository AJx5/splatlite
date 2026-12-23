# splatlite

**3D Gaussian Splatting on a CPU: a short video becomes a scene you can fly through in a browser.**

3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) describes a scene as a cloud of soft colored
blobs and trains them until their pictures match the real ones. The original needs an NVIDIA card.
splatlite is a compact version written from the paper that trains on an ordinary processor:

1. **Cameras:** keep the sharpest frame of each stretch of video, then recover every camera position
   and a sparse point cloud with COLMAP (through pycolmap).
2. **Renderer:** project each 3D blob to a 2D ellipse and blend front to back. The blending and its
   gradient are hand-written C, tiled and multithreaded, wrapped as a PyTorch function.
3. **Training:** L1 and SSIM loss, Adam, and the paper's density control: blobs that keep being pulled
   around are split or copied, invisible ones are removed.
4. **Viewer:** a WebGL 2 page with orbit, zoom, the original camera path and a splat-count slider.

![Held-out video frames beside the renders](results/test/compare.png)

## Demo

Open `demo/index.html`. To use your own video (walk slowly around something with texture, 15 to 30 seconds):

```bash
pip install torch pycolmap opencv-python-headless
python3 run.py my_video.mp4
python3 demo/build.py my_video
```

The scene is also saved as a standard `.ply` that other splat viewers open.

## Results

The test video is a ray-traced table scene filmed with a virtual hand-held camera and compressed like a
phone video (`make_test_video.py`). Its true camera path is known, so pose recovery can be scored too.
Pictures are 320 × 240. Every eighth frame was kept out of training and is used for the scores.

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Closest video frame, unchanged | 20.71 | |
| COLMAP points before training | 8.32 | 0.258 |
| Trained, fixed at 6,728 splats | 36.34 | 0.974 |
| **Trained, cloud grows to 29,989** | **39.80** | **0.987** |

- **Growing the cloud is worth 3.5 dB** over training the same COLMAP points at a fixed number.
- **Cameras:** 60 of 60 frames placed, 0.07° average angle error, position error 0.025% of the path length.
- **Time:** about a minute for the cameras and 2.1 minutes of training on 4 CPU cores. One view renders in 11 ms on the CPU.
- **Size:** 29,989 splats in 1.0 MB.
- On the views it trained on it reaches 40.31 dB, so there is little overfitting.

## What needs a GPU

This build is meant for small pictures (320 pixels wide) and up to about 30,000 splats. Full-resolution
training with hundreds of thousands to millions of splats needs an NVIDIA card and the original code or
a library such as gsplat. The camera step, the file formats and the viewer here stay the same.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

14 tests. The main ones compare the C renderer and all of its gradients with a slow PyTorch version,
compare the projection with 400,000 sampled points, recover a small scene from its pictures, and run the
web viewer's own shaders off-screen to check that they draw the same picture as the Python code (needs
`moderngl`, Node and an EGL driver; skipped without them).

## Known limits

- **No real phone video has been run yet.** Real footage adds motion blur, changing exposure and moving
  people, and scores will be lower than on this clean test.
- Color does not change with viewing angle (no spherical harmonics), so shiny things look flat.
- COLMAP needs overlap and texture. Blank walls, mirrors and turning on the spot will fail.

## Credit

- **B. Kerbl, G. Kopanas, T. Leimkühler and G. Drettakis**, *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (SIGGRAPH 2023): the method.
- **J. L. Schönberger and J.-M. Frahm**, *Structure-from-Motion Revisited* (CVPR 2016): COLMAP.
- **M. Zwicker et al.**, *Surface Splatting* (SIGGRAPH 2001): projecting Gaussians to the image.
- **Development:** built with [Claude Code](https://claude.com/claude-code) (Anthropic) as an AI pair programmer.

An independent implementation. No code was copied from the original repository, whose license is for
non-commercial research only.

## License

MIT. See [LICENSE](LICENSE).
