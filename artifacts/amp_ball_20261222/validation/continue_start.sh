#!/bin/bash
set -eo pipefail
umask 077
ulimit -c 0
cd "$HOME/WMZ/amp_ball_20261222"
export PATH="$HOME/miniconda3/envs/wmz_sugar/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/source/amp_tasks:$PWD/source/robotlib:$PWD/source/beyondAMP:$PWD/extend8000/rsl_rl_amp:$PWD/source/third_party/beyondMimic:$PWD"
export LD_LIBRARY_PATH="$HOME/WMZ/SUGAR-PartyMimic/runtime/lib:$HOME/miniconda3/envs/wmz_sugar/lib:${LD_LIBRARY_PATH:-}"
exec 9>train.lock
flock -n 9 || exit 17
tag="extend8000_$(date +%Y%m%d_%H%M%S)"
echo "$tag" > current8000
exec >"$tag.log" 2>&1
trap 'echo $? > "$tag.status"' EXIT
date -Is
card=$(python - <<'PY'
import subprocess,time,statistics,sys
samples=[]
for i in range(5):
    if i:time.sleep(1)
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    samples.append({g:(m,u) for g,m,u in (map(int,line.split(',')) for line in out.splitlines())})
opts=[]
for g in samples[0]:
    free=min(s[g][0] for s in samples); u=statistics.mean(s[g][1] for s in samples)
    print(g,free,u,file=sys.stderr)
    if free>=24000 and u<65 and samples[-1][g][1]<75:opts.append((u,-free,g))
if not opts:sys.exit('No low-load GPU')
print(min(opts)[2])
PY
)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)"
echo "GPU=$card UUID=$CUDA_VISIBLE_DEVICES"
python scripts/factoryIsaac/train_extend8000.py --resume --checkpoint "$PWD"/logs/rsl_rl/g1_punch_hit/*145807/model_5000.pt --task=beyondAMP-PunchHitTask-G1-AMPBasic --num_envs=4096 --max_iterations=3000 --save_interval=250 --seed=42 --device=cuda:0 --rldevice=cuda:0 --run_name="$tag" --headless --kit_args="--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu=$card --/app/settings/persistent=false"
date -Is
