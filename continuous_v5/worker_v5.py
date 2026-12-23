"""Launcher worker for multi-GPU DDP continuous_v5 training via torch.distributed.run."""

import os
import subprocess
import sys

r = int(os.getenv("RANK", "0"))
cards = os.environ["V5_CARDS"].split(",")
card = cards[r]
uuid = subprocess.check_output(
    ["nvidia-smi", "-i", card, "--query-gpu=uuid", "--format=csv,noheader"],
    text=True,
).strip()
os.environ["CUDA_VISIBLE_DEVICES"] = uuid
os.environ["LOCAL_RANK"] = "0"
os.environ["V5_RANK"] = str(r)

split = [int(x) for x in os.environ["V5_SPLIT"].split(",")]
assert len(split) == len(cards) and all(n > 0 for n in split)
os.environ["V5_LOCAL_N"] = str(split[r])
os.environ["V5_TOTAL_N"] = str(sum(split))
print(f"[WORKER] rank={r} card={card} local_envs={split[r]} total_envs={sum(split)}", flush=True)

args = [
    "v5/train_continuous_v5.py",
    "--task=beyondAMP-PunchHitTask-G1-AMPBasic",
    f"--num_envs={split[r]}",
    f"--max_iterations={os.environ['V5_ITERS']}",
    f"--seed={42 + r}",
    "--device=cuda:0",
    "--rldevice=cuda:0",
    f"--warm_start={os.environ.get('V5_WARM_START', 'base_models/model_11750.pt')}",
    f"--warm_start_lr={os.environ.get('V5_LR', '5e-4')}",
    f"--save_interval={os.environ.get('V5_SAVE_INT', '100')}",
    f"--run_name={os.environ['V5_RUN_NAME']}_r{r}",
    "--headless",
    f"--kit_args=--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu={card} --/app/settings/persistent=false",
]
os.execv(sys.executable, [sys.executable] + args)
