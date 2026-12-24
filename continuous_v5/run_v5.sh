#!/bin/bash
# Usage: bash v5/run_v5.sh <num_gpus:1|2> <total_envs> <iters> <lr> <run_name> [warm_start_path] [save_interval]
set -eo pipefail
umask 077
ulimit -c 0
cd "$HOME/WMZ/amp_continuous_v5"
export PATH="$HOME/miniconda3/envs/sugar-lhy/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/v5:$PWD/v5/amp_tasks:$PWD/source/robotlib:$PWD/source/beyondAMP:$PWD/v5/rsl_rl_amp:$PWD/source/third_party/beyondMimic:$PWD/scripts/factoryIsaac:$PWD"
export LD_LIBRARY_PATH="$HOME/miniconda3/envs/sugar-lhy/lib:${LD_LIBRARY_PATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_IB_DISABLE=1

NGPU="${1:?need num_gpus (1 or 2)}"
TOTAL_ENVS="${2:?need total_envs}"
ITERS="${3:?need iters}"
LR="${4:-2e-4}"
RUN_NAME="${5:?need run_name}"
WARM_START="${6:-base_models/model_11750.pt}"
SAVE_INT="${7:-100}"

UTIL_MAX="${V5_UTIL_MAX:-30}"
mapfile -t cards < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',' | awk -v u="$UTIL_MAX" '$2>24000 && $3<u' | sort -k2,2nr -k3,3n | head -"$NGPU" | awk '{print $1}')
echo "SELECTED_CARDS=${cards[*]} NGPU=$NGPU TOTAL_ENVS=$TOTAL_ENVS ITERS=$ITERS LR=$LR"
(( ${#cards[@]} >= NGPU )) || exit 44

export V5_ITERS="$ITERS" V5_LR="$LR" V5_RUN_NAME="$RUN_NAME" V5_WARM_START="$WARM_START" V5_SAVE_INT="$SAVE_INT"

if (( NGPU == 1 )); then
  export V5_CARDS="${cards[0]}" V5_SPLIT="$TOTAL_ENVS" WORLD_SIZE=1 RANK=0
  python v5/worker_v5.py
else
  per=$(( TOTAL_ENVS / NGPU ))
  export V5_CARDS="${cards[0]},${cards[1]}" V5_SPLIT="${per},${per}"
  unset WORLD_SIZE RANK
  python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$NGPU" --max-restarts=0 v5/worker_v5.py
fi
