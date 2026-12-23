# splatlite: From Video to a 3D Scene With Gaussian Splatting

## Author & Context

**Author:** Antonio Joseph III
**Context:** Independent AI Engineering Project (2026), built with Claude Code as an AI pair programmer
**Tools:** Python, PyTorch, C, COLMAP, WebGL 2
**Inspired by:** *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (Kerbl, Kopanas, Leimkühler, Drettakis, SIGGRAPH 2023)

## Abstract

splatlite reconstructs a 3D scene from a short video and shows it in a browser, with no graphics card. It recovers the camera path with COLMAP, then optimizes a cloud of 3D Gaussians through a differentiable renderer written in C. On a ray-traced test video at 320 × 240, held-out views reached 39.8 dB PSNR and 0.987 SSIM with 29,989 splats after 2.1 minutes of training on 4 CPU cores. Growing the cloud during training was worth 3.5 dB. No real phone video has been run yet.

## Motivation & Problem Statement

Gaussian splatting is behind many current tools for capturing real places in 3D, yet most people only run the authors' GPU code. Writing the renderer and its gradient by hand shows how the method works, and making it run on a CPU makes it usable on any laptop.

## Objectives

- Go from a video file to a 3D scene with one command.
- Write a differentiable Gaussian renderer and verify every gradient.
- Reproduce the paper's density control and measure what it adds.
- Show the result in a web viewer that draws the same picture.

## Background

A 3D Gaussian has a center and a covariance, stored as three sizes and a rotation. Seen by a camera it is close to a 2D Gaussian with covariance JRΣRᵀJᵀ. Pixels blend splats front to back, each taking a share of the light that is left. Every step is differentiable, so the error between the render and the photo can move, resize, turn, recolor and fade each splat.

## Methodology / Design Approach

### Cameras
The video is cut into 60 stretches and the sharpest frame of each is kept. COLMAP matches features, solves for poses and points with one shared camera, and lens distortion is removed.

### Renderer
The image is cut into 16 × 16 tiles that run in parallel. Within a tile each splat is evaluated for all 256 pixels at once. The backward pass walks from back to front keeping S, the color behind the current splat; the derivative with respect to a splat's weight is T(c − S).

### Training
3,000 steps, one view each. The loss is 0.8 L1 + 0.2 (1 − SSIM). Every 100 steps in the first 60%, splats with a high average image-space gradient are cloned if small or split if large, and nearly transparent ones are removed. Opacity is lowered once at 30%.

### Evaluation
Every eighth frame is held out. Baselines are the nearest video frame, the untrained COLMAP cloud, and training with a fixed number of splats. The test scene is ray-traced so that the true camera path is known.

## Results

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Closest video frame, unchanged | 20.71 | |
| COLMAP points before training | 8.32 | 0.258 |
| Trained, fixed at 6,728 splats | 36.34 | 0.974 |
| **Trained, cloud grows to 29,989** | **39.80** | **0.987** |

COLMAP placed 60 of 60 frames with an average angle error of 0.07° and a position error of 0.025% of the path length. The final scene is 1.0 MB. All 14 tests pass, including a comparison of the web viewer's shaders with the Python renderer.

## Discussion

Density control accounts for much of the quality: the COLMAP points cover textured corners well and plain surfaces badly, and the growing cloud fills in what is missing. The hand-written backward pass needs one extra walk over the splats and no stored graph, which is what makes CPU training practical. The clean test video flatters the result. Real footage brings blur, exposure changes and moving things.

## Conclusion

The full splatting pipeline fits in a few hundred lines and trains in minutes on a processor at small sizes. Next steps are a real phone video, view-dependent color, and full-resolution training on a graphics card.

## Credits & Resources

- B. Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH (2023).
- J. L. Schönberger and J.-M. Frahm, *Structure-from-Motion Revisited*, CVPR (2016): COLMAP.
- M. Zwicker et al., *Surface Splatting*, SIGGRAPH (2001).
- Development: built with Claude Code (Anthropic) as an AI pair programmer.

## GitHub Repository

Not pushed yet. Planned: github.com/AJx5/splatlite
