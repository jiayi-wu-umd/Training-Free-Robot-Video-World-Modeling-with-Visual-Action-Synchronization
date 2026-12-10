#!/bin/bash
# One episode x one variant on a single GPU.  Usage:
#   sbatch scripts/run_episode.sbatch --episode <uuid> --variant full [--frames 149 --steps 30 ...]
# Memory: 16B bf16 weights (32 GB) + 149-frame activations + VAE decode + MoGe grads -> H200/H100 class.
#SBATCH -J tfr_run
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o slurm_%x_%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export COSMOS_FRAMEWORK=${COSMOS_FRAMEWORK:?path of the cosmos-framework checkout}
export PYTHONPATH="$COSMOS_FRAMEWORK:$SLURM_SUBMIT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"   # submit from the cosmos3/ directory
echo "[sbatch] host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec $COSMOS_FRAMEWORK/.venv/bin/python scripts/run_episode.py "$@"
