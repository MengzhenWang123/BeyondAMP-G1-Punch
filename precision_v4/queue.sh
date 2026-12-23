#!/bin/bash
set -eo pipefail
umask 077
cd "$HOME/WMZ/amp_ball_20261222"
exec 8>precision_v4/queue.lock
flock -n 8 || exit 17
trap 'echo $? > precision_v4/queue.status' EXIT
old=logs/rsl_rl/g1_punch_hit/2026-12-22_21-16-45_extend8000_20261222_211630/model_5750.pt
echo START_12000
date -Is
bash precision_v4/start.sh
read tag < current_v4
test "$(cat "$tag.status")" = 0
for step in 5750 12000 8000 10000 11000; do
    model=$old
    if ((step>5750)); then
        matches=(logs/rsl_rl/g1_punch_hit/*_${tag}/model_${step}.pt)
        model=${matches[0]}
    fi
    test -s "$model"
    for i in {1..30}; do
        rc=0
        bash precision_v4/eval.sh "$model" "eval${step}" > "precision_v4/eval${step}.log" 2>&1 || rc=$?
        if [[ $rc != 44 && $rc != 17 ]]; then break; fi
        sleep 30
    done
    if [[ $rc != 0 ]] || ! test -s "precision_v4/eval${step}/grid.npz"; then echo ERROR_EVAL "$step" "$rc"; exit 45; fi
    grep -E 'PRECISION_3_4_5|V3_SCORE|FINAL_HAND_ERROR' "precision_v4/eval${step}.log"
done
echo DONE
date -Is
