# Cosmos3-Nano: synchronization and geometry selection

The research code of the project for the frozen Cosmos3-Nano backbone: both variants of the report, *Ours-fast* (synchronization) and *Ours* (synchronization with geometry-based selection).
The same sampler also drives Wan2.2-I2V-A14B through the adapter in `tfr/wan22.py`.

This is the code as of 2 November 2026, the version that produced the results on the ten DROID development episodes (the development ablation in the appendix of the report).
Cluster paths were replaced by environment variables; nothing else was changed.

## Files

| File | Content |
|---|---|
| `tfr/sync_sampler.py` | The sampler loop, the synchronization hook (`RenderSync`), the composite target (`composite_render_video`), the moving-robot mask, and the selector (`GeometrySelector`). |
| `tfr/cosmos_nano.py` | Cosmos3-Nano used as a frozen library: loading, batch building, VAE encode and decode, sigma schedule. |
| `tfr/geometry.py` | The frozen MoGe-2 estimator and the two scores of the selector: normal agreement and depth order. |
| `tfr/wan22.py` | Adapters that expose Wan2.2 to the same sampler. |
| `tfr/data.py` | Episode loading (real video, robot render, mask, normals) and latent-grid helpers. |
| `tfr/metrics.py` | PSNR, SSIM, mask IoU and normal agreement per frame. |
| `scripts/run_episode.py` | One episode with one configuration: generation, videos, metrics. |
| `scripts/run_final_method.sh`, `scripts/run_episode.sbatch` | Slurm launcher with the two final configurations. |

## Setup

1. Install [cosmos-framework](https://github.com/nvidia/cosmos-framework) following its README and download the `nvidia/Cosmos3-Nano` checkpoint.
2. Make the `moge` package of [MoGe](https://github.com/microsoft/MoGe) importable (the code also looks in `cosmos3/third_party/`) and download `Ruicheng/moge-2-vitl-normal`.
3. Set the paths:

```bash
export COSMOS_FRAMEWORK=/path/to/cosmos-framework
export TFR_DATA_ROOT=/path/to/episodes
export COSMOS3_NANO_CKPT=/path/to/Cosmos3-Nano     # optional; default: the Hugging Face cache
export MOGE_WEIGHTS=/path/to/moge-2/model.pt       # optional; default: the Hugging Face cache
```

## Data layout

```
$TFR_DATA_ROOT/<episode>/rgb.mp4            real video; frame 0 is the given first frame
$TFR_DATA_ROOT/<episode>/mask_robot.mp4     robot mask (white = robot)
$TFR_DATA_ROOT/<episode>/normal_robot.mp4   rendered robot normals, OpenGL convention, encoded (n + 1) / 2
$TFR_DATA_ROOT/<episode>/meta.json          {"key", "fps", "task", "embodiment", "source_render": <directory with render.mp4>}
```

All videos of an episode are pixel-aligned and frame-aligned.

## Run

From this directory, with the Python environment of cosmos-framework:

```bash
PY=$COSMOS_FRAMEWORK/.venv/bin/python

# Ours-fast: synchronization, full strength until 45 % of the steps, released at 75 %
$PY scripts/run_episode.py --episode <episode> --variant sync --frames 149 --steps 30 \
    --sync-full-until 0.45 --sync-end 0.75

# Ours: synchronization (35 % / 65 %) with geometry-based selection over 4 candidates
$PY scripts/run_episode.py --episode <episode> --variant sync --frames 149 --steps 30 \
    --select 4 --select-gamma 1.0 --select-start 0.3 --select-end 0.8

# No action: the frozen model with the first frame and the prompt only
$PY scripts/run_episode.py --episode <episode> --variant v2w --frames 149 --steps 30
```

Add `--backbone wan14b --guidance 3.5 --steps 40` for Wan2.2-I2V-A14B.
On a Slurm cluster, `bash scripts/run_final_method.sh <ours|ours-fast> <cosmos|wan14b> [episode ...]` submits one job per episode.

Each run writes `pred.mp4`, `gt.mp4`, `render_instance.mp4`, a side-by-side `grid.mp4`, `run.json` (configuration, timings, sampler trace) and `metrics.json` to `outputs/runs/<episode>/<tag>/`.

`python scripts/run_episode.py --help` lists every option, including earlier design variants that the report discusses as negative results (gradient guidance, first-frame-coloured targets). Two of them, `--variant matcap` and `--flf`, need modules that are not part of this directory.
