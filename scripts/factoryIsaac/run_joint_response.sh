#!/usr/bin/env bash
# Run inside an interactive tmux terminal. trainreg remains the Python parent.
set -euo pipefail
PROJECT_ROOT=/home/xiaoji/WMZ/beyondAMP
GPU_INDEX=${1:?Usage: bash run_joint_response.sh PHYSICAL_GPU_INDEX}
[[ "$GPU_INDEX" =~ ^[0-9]+$ ]] || { echo 'GPU index must be numeric'; exit 1; }
PROBE_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
GPU_INFO=$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
IFS=',' read -r GPU_UUID GPU_MEMORY GPU_UTIL <<< "$GPU_INFO"
GPU_UUID=${GPU_UUID//[[:space:]]/}
GPU_MEMORY=${GPU_MEMORY//[[:space:]]/}
GPU_UTIL=${GPU_UTIL//[[:space:]]/}
[[ "$GPU_MEMORY" =~ ^[0-9]+$ && "$GPU_UTIL" =~ ^[0-9]+$ ]] || { echo 'Could not read GPU usage'; exit 1; }
if (( GPU_MEMORY > 8192 || GPU_UTIL > 15 )); then
    echo "GPU $GPU_INDEX is busy (${GPU_MEMORY} MiB, ${GPU_UTIL}%); choose a less busy GPU."
    exit 1
fi
echo "Using physical GPU $GPU_INDEX ($GPU_UUID): ${GPU_MEMORY} MiB, ${GPU_UTIL}% utilization. This is not an exclusive reservation."
cd "$PROJECT_ROOT"
# Match the previously verified runtime, regardless of the caller's current env.
# Isaac activation hooks read optional shell variables and overwrite SCRIPT_DIR.
set +u
source /home/xiaoji/miniconda3/etc/profile.d/conda.sh
conda activate /home/xiaoji/miniconda3/envs/beyondamp
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
PYTHON_BIN=/home/xiaoji/miniconda3/envs/beyondamp/bin/python
LOADER="$PROJECT_ROOT/logs/punch_episode3_direct_20261031/verified_python_pinned.py"
[[ -x "$PYTHON_BIN" && -f "$LOADER" && -f "$PROBE_SCRIPT_DIR/joint_response_probe.py" ]]
PROBE_RUN=$(mktemp -d "$PROJECT_ROOT/logs/joint_response_$(date +%Y%m%d_%H%M%S)_XXXX")
mkdir -p "$PROBE_RUN/kit"
echo "OUTPUT_DIR=$PROBE_RUN"
exec trainreg run -- "$PYTHON_BIN" "$LOADER" "$PROBE_SCRIPT_DIR/joint_response_probe.py" \
    --device=cuda:0 --headless --output-dir="$PROBE_RUN" \
    --kit_args "--portable-root $PROBE_RUN/kit --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu=$GPU_INDEX --/log/file=$PROBE_RUN/kit.log"
