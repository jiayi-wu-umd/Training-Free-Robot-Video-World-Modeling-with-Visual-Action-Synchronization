# Training-Free Robot Video World Modeling with Visual Action Synchronization

Inference code, configuration files, evaluation scripts and result tables for the CMSC848N final project by Jiayi Wu, Sihong Wu and Mu Yuan.

A rendered robot motion (the *visual action*) steers a frozen image-to-video model at sampling time.
No weight is trained or updated.

## What the code does

Given a real first frame and a render of the robot for every future frame, the sampler does three things at each early denoising step:

1. The frozen model guesses the clean video: `x0_hat = x_k - sigma_k * v`.
2. Inside the moving-robot region, the guess is pulled toward the render: `x0_tilde = x0_hat + lambda_k * m * (z_R - x0_hat)`.
3. Denoising continues from the pulled guess along its implied noise. No fresh noise is added.

`lambda_k` is 1 for the first 45% of the steps and falls linearly to 0 at 75%.
After that the model draws the robot by itself, so the output is not a copy of the render.

The repository has two parts:

- `infer.py` is a self-contained implementation of the synchronization-only variant (*Ours-fast* in the report) on Wan2.2-I2V-A14B through diffusers. The sections below describe it.
- [`cosmos3/`](cosmos3/) holds the research code for the Cosmos3-Nano backbone: synchronization and geometry-based selection (*Ours-fast* and *Ours*). It has its own README.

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

The same run with the settings of the report, read from a configuration file:

```bash
python infer.py --config configs/ours_fast_wan22.yaml --image first.png --render render.mp4 --mask mask.mp4     --prompt "..." --out ours_fast.mp4
python infer.py --config configs/no_action_wan22.yaml --image first.png --render render.mp4 --mask mask.mp4     --prompt "..." --out no_action.mp4
```

Every key of a configuration file is a command-line option, and an option given on the command line wins.

| File | Content |
|---|---|
| `configs/ours_fast_wan22.yaml` | Ours-fast on Wan2.2-I2V-A14B with the frame plan of the benchmark units (61 frames, 832×480, seed 0). |
| `configs/no_action_wan22.yaml` | The *no action* baseline: the same model, inputs and seed without synchronization. |
| `configs/report_hyperparameters.yaml` | Every hyperparameter of the report, for both variants and both backbones, for reference. |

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

## Evaluate

Fidelity of one generated clip against the real video of the same unit:

```bash
python evaluate.py clip --pred ours_fast.mp4 --real real.mp4 --mask mask.mp4 --lpips --out ours_fast.json
```

This prints PSNR, SSIM, the PSNR inside the robot mask and, with `--lpips`, LPIPS (`pip install lpips`).
As in the report, the metrics are averaged over all predicted frames after the first, and the reference of a predicted frame is the real frame nearest to its time stamp (`--pred-fps`, `--real-fps`).

Difference between two methods, with the paired bootstrap of the report (10,000 resamples over units):

```bash
python evaluate.py compare ours_fast.csv no_action.csv --metric psnr --strata set
```

Each CSV file has one row per unit with a `unit` column and the metric columns.
`--strata set` resamples units within each set, as the pooled rows of the report do.
The command prints the mean paired difference, its 95 % interval and a two-sided p-value.

The adherence metrics of the report use three public estimators that are not part of this repository: SAM 3 (IoU), NormalCrafter (normal error) and CoTracker3 (keypoint error).
Appendix B of the report gives their protocol.

## Results

`results/` holds the evidence behind the tables of the report.

| File | Content |
|---|---|
| `results/main_results.csv` | Every method on every scope (two track averages and six sets): PSNR, SSIM, LPIPS, tLPIPS, FVD, IoU, normal error, keypoint error, PSNR inside the robot mask. |
| `results/criterion.csv` | The success criterion stated before the evaluation, per set and pooled, with 95 % intervals, for both variants and both backbones. |
| `results/paired_differences.csv` | Paired differences between our variants and the training-free baselines over all 595 units, with 95 % intervals and p-values. |
| `results/numbers.json` | Every aggregate that the tables and the text of the report quote; the three CSV files are reshaped from it by `python results/numbers_to_csv.py`. |
| `results/tables_tex/` | The LaTeX tables of the project as generated from the per-unit metrics, including the per-set tables for all six embodiments. |

Column names: `iou_ctrl` is the IoU with the commanded mask (SAM 3), `nerr_ind` the normal error with NormalCrafter, `nerr` the normal error with MoGe-2 (the estimator that the selector of *Ours* also uses), `kp_err` the keypoint error in per cent of the image diagonal, and `psnr_robot` the PSNR inside the robot mask.

To reproduce a row of the main comparison for the variant in this repository:

1. Take the units of a set: the real first frame, the prompt, the robot render and mask, and the real video (the report describes the six sets and their sources).
2. Generate each unit twice with the two configuration files above.
3. Score each clip with `evaluate.py clip` and collect the values in one CSV file per method.
4. Compare the two files with `evaluate.py compare`, and compare the means with the `Ours-fast` and `No action` rows of the Wan2.2-I2V-A14B group in `results/main_results.csv`.

## Check the installation

```bash
python test_infer.py
python test_evaluate.py
```

Both run on a CPU in seconds.
`test_infer.py` uses a tiny randomly initialized model and checks the sampler step against the equations of the report and the wiring into the diffusers pipeline.
`test_evaluate.py` checks the metrics, the bootstrap, the configuration files, and that the CSV files agree with `numbers.json` and with the headline numbers of the report.

## Files

| File | Content |
|---|---|
| `infer.py` | The sampler (`SyncScheduler`), mask and target construction, and the command line. |
| `cosmos3/` | Research code for Cosmos3-Nano: synchronized sampler, geometry-based selection, backbone adapters. |
| `evaluate.py` | Fidelity metrics of a clip and the paired bootstrap. |
| `configs/` | Configuration files. |
| `results/` | Result tables and the numbers behind them. |
| `test_infer.py`, `test_evaluate.py` | The checks above. |
