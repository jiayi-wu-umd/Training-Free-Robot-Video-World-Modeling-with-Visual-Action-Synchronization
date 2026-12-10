#!/bin/bash
# Final method (2026-10-31): render-target diffusion synchronization (+ geometry particle selection), frozen backbones.
#
#   bash scripts/run_final_method.sh <ours|ours-fast> <cosmos|wan14b> [episode ...]
#
# No episode given -> all 10 prepared DROID episodes (listed in $TFR_DATA_ROOT/selection.json).
# One Slurm job (1 GPU) per episode; outputs: outputs/runs/<episode>/<tag>/{pred,gt,grid,render_instance}.mp4, metrics.json.
#
# Method hyperparameters are IDENTICAL for both backbones; only each model's own sampling defaults differ
# (Cosmos3-Nano 30 steps / CFG 6 / shift 5; Wan2.2-I2V-A14B 40 steps / CFG 3.5 / shift 3).
#   sync target   : render.mp4 robot pixels composited over the first frame, VAE-encoded   (--variant sync)
#   sync region   : moving-robot mask (render change > 12/255), dilated 8 px              (defaults)
#   sync schedule : lambda = 1 until 35 % of steps, linear to 0 at 65 %                    (defaults)
#   selection     : 4 particles, fresh noise, steps 30-80 %, MoGe-2 normal + depth-order  (ours only)
# Ours-fast hold length: 35/65 (default) unless the 45/75 runs (tag *_renderL) turn out better; see notes/METHOD.md.
set -euo pipefail
VARIANT=${1:?ours|ours-fast}
BACKBONE=${2:?cosmos|wan14b}
shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${COSMOS_FRAMEWORK:?path of the cosmos-framework checkout}/.venv/bin/python
cd "$ROOT"
EPS="$*"
[ -z "$EPS" ] && EPS=$($PY -c "import sys; sys.path.insert(0,'.'); from tfr import data; print(' '.join(m['key'] for m in data.list_episodes()))")

SEL="--select 4 --select-gamma 1.0 --select-start 0.3 --select-end 0.8"
case "$BACKBONE" in
  cosmos) BB="--steps 30";                                        PREFIX=f149_s30_g6_seed0 ;;
  wan14b) BB="--backbone wan14b --guidance 3.5 --steps 40";       PREFIX=f149_s40_g3.5_seed0_wan14b ;;
  *) echo "unknown backbone $BACKBONE"; exit 1 ;;
esac
case "$VARIANT" in
  ours)      EXTRA="$SEL"; TAG=${PREFIX}_renderSel ;;
  ours-fast) EXTRA="";     TAG=${PREFIX}_render ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
[ "$BACKBONE" = cosmos ] && [ "$VARIANT" = ours-fast ] && TAG=${PREFIX}_mv_sync   # existing tag of the same config

for ep in $EPS; do
  sbatch --mem=120G -t 06:00:00 -J tfr_final_${VARIANT}_${BACKBONE}_${ep:0:6} \
    scripts/run_episode.sbatch --episode "$ep" --variant sync --frames 149 $BB $EXTRA --tag "$TAG"
done
echo "submitted $(echo $EPS | wc -w) jobs -> tag $TAG"
