# Training-Free Robot Video World Modeling with Visual Action Synchronization

Inference demo for the CMSC848N final project by Jiayi Wu, Sihong Wu and Mu Yuan.

A rendered robot motion (the *visual action*) steers a frozen image-to-video model at sampling time.
No weight is trained or updated.

## What the demo does

Given a real first frame and a render of the robot for every future frame, the sampler does three things at each early denoising step:

1. The frozen model guesses the clean video: `x0_hat = x_k - sigma_k * v`.
2. Inside the moving-robot region, the guess is pulled toward the render: `x0_tilde = x0_hat + lambda_k * m * (z_R - x0_hat)`.
3. Denoising continues from the pulled guess along its implied noise. No fresh noise is added.

`lambda_k` is 1 for the first 45% of the steps and falls linearly to 0 at 75%.
After that the model draws the robot by itself, so the output is not a copy of the render.

This demo covers the synchronization-only variant (*Ours-fast* in the report) on Wan2.2-I2V-A14B.
It does not include geometry-based selection, vacated-region handling, or the Cosmos3-Nano backbone.

## Install

```bash
pip install -r requirements.txt
```

Use a PyTorch build that matches your CUDA version.
The checks below were run with Python 3.11, PyTorch 2.15, diffusers 0.43 and transformers 5.27.

## Inputs

| Input | Format |
|---|---|
| `--image` | The real first frame (any image file). |
| `--render` | A video of the rendered robot, pixel-aligned with the camera of the first frame. Frame 0 shows the robot in its pose in the first frame. |
| `--mask` | A video of the robot mask for the same frames (white = robot). If it is omitted, every non-white render pixel counts as robot, which needs a white render background. |
| `--prompt` | A text description of the scene and task. |

All inputs are resized to 832×480. The clip length is the render length, capped by `--frames` (default 149) and rounded down to 4k + 1.

## Run

```bash
python infer.py --image first.png --render render.mp4 --mask mask.mp4 \
    --prompt "A fixed camera view of a Franka robot arm with a parallel gripper picking up the cup. The camera is static; only the robot and the objects it touches move." \
    --out out.mp4
```

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--hold`, `--release` | 0.45, 0.75 | Synchronization schedule, as fractions of the sampling steps. |
| `--steps`, `--guidance`, `--shift` | 40, 3.5, 3 | Sampling settings of the backbone. |
| `--no-sync` | off | Plain image-to-video sampling, the *no action* baseline. |
| `--offload` | off | Keep idle sub-models on the CPU to lower GPU memory. |
| `--save-target` | none | Also save the composite target (render pasted on the first frame). |
| `--seed` | 0 | Random seed. |

Wan2.2-I2V-A14B is large. The report's runs used 80 GB GPUs; use `--offload` and fewer `--frames` on smaller cards.

## Check the installation

```bash
python test_infer.py
```

This runs on a CPU in seconds with a tiny randomly initialized model.
It checks the sampler step against the equations of the report and the wiring into the diffusers pipeline. It does not check video quality.

## Files

| File | Content |
|---|---|
| `infer.py` | The sampler (`SyncScheduler`), mask and target construction, and the command line. |
| `test_infer.py` | The checks above. |

## Note

This is a compact reimplementation of the sampler on top of diffusers, written for release.
The numbers in the report were produced with our internal research code, so outputs can differ slightly from the report.
