#!/bin/bash
# Usage: bash v5/eval_v5.sh <ckpt_path> <out_name>
set -eo pipefail
umask 077
ulimit -c 0
cd "$HOME/WMZ/amp_continuous_v5"
export PATH="$HOME/miniconda3/envs/sugar-lhy/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/v5:$PWD/v5/amp_tasks:$PWD/source/robotlib:$PWD/source/beyondAMP:$PWD/v5/rsl_rl_amp:$PWD/source/third_party/beyondMimic:$PWD/scripts/factoryIsaac:$PWD"
export LD_LIBRARY_PATH="$HOME/miniconda3/envs/sugar-lhy/lib:${LD_LIBRARY_PATH:-}"

CKPT="${1:?need checkpoint path}"
OUT_NAME="${2:?need output name}"
test -s "$CKPT"

card=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',' | awk '$2>20000 && $3<25' | sort -nk3 -rk2 | head -1 | awk '{print $1}')
test -n "$card" || exit 44
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)"
echo "EVAL_V5_GPU=$card CKPT=$CKPT"
timeout -k 20s 600s python v5/eval_continuous_v5.py \
  --target "$CKPT" \
  --num_envs 320 --seed 619 \
  --device=cuda:0 --rldevice=cuda:0 \
  --output "$PWD/results/${OUT_NAME}.npz" \
  --headless \
  --kit_args="--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu=$card --/app/settings/persistent=false"
