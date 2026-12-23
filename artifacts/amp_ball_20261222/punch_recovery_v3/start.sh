#!/bin/bash
set -eo pipefail
umask 077
ulimit -c 0
cd "$HOME/WMZ/amp_ball_20261222"
export PATH="$HOME/miniconda3/envs/wmz_sugar/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/recovery_v3/amp_tasks:$PWD/source/robotlib:$PWD/source/beyondAMP:$PWD/recovery_v3/rsl_rl_amp:$PWD/source/third_party/beyondMimic:$PWD"
export LD_LIBRARY_PATH="$HOME/WMZ/SUGAR-PartyMimic/runtime/lib:$HOME/miniconda3/envs/wmz_sugar/lib:${LD_LIBRARY_PATH:-}"
step=${1:?checkpoint step}
[[ "$step" =~ ^[0-9]+$ ]] && ((step>=5500 && step<8000)) || exit 15
checkpoint="$PWD/logs/rsl_rl/g1_punch_hit/2026-12-22_21-16-45_extend8000_20261222_211630/model_${step}.pt"
test -s "$checkpoint"
exec 9>train.lock
flock -w 60 9 || exit 17
tag="recovery_v3_$(date +%Y%m%d_%H%M%S)"
echo "$tag" > current_v3
exec >"$tag.log" 2>&1
trap 'echo $? > "$tag.status"' EXIT
date -Is
echo "RESUME_FROM=$checkpoint"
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
    if free>=28000 and u<48 and samples[-1][g][1]<65:opts.append((u,-free,g))
if not opts:sys.exit('No low-load GPU')
print(min(opts)[2])
PY
)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)"
echo "GPU=$card UUID=$CUDA_VISIBLE_DEVICES"
python scripts/factoryIsaac/train_recovery_v3.py --resume --checkpoint "$checkpoint" --task=beyondAMP-PunchHitTask-G1-AMPBasic --num_envs=4096 --max_iterations="$((8000-step))" --save_interval=250 --seed=42 --device=cuda:0 --rldevice=cuda:0 --run_name="$tag" --headless --kit_args="--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu=$card --/app/settings/persistent=false"
date -Is
