set -eo pipefail
umask 077
ulimit -c 0
export PATH="$HOME/miniconda3/envs/wmz_sugar/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/recovery_v3/amp_tasks:$PWD/source/robotlib:$PWD/source/beyondAMP:$PWD/recovery_v3/rsl_rl_amp:$PWD/source/third_party/beyondMimic:$PWD"
export LD_LIBRARY_PATH="$HOME/WMZ/SUGAR-PartyMimic/runtime/lib:$HOME/miniconda3/envs/wmz_sugar/lib:${LD_LIBRARY_PATH:-}"
exec 9>motion5000/diagnostic.lock
flock -n 9 || exit 17
card=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',' | awk '$1!=7 && $2>34000 && $3<35' | sort -nk3 | head -1 | awk '{print $1}')
test -n "$card" || exit 44
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)"
echo "GPU=$card"
timeout -k 20s 300s python scripts/factoryIsaac/check_recovery_v3.py --target logs/rsl_rl/g1_punch_hit/*extend*/model_5500.pt --num_envs 320 --episodes 320 --seed 619 --device=cuda:0 --rldevice=cuda:0 --output="$PWD/recovery_v3/ball.json" --headless --kit_args="--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu=$card --/app/settings/persistent=false"
