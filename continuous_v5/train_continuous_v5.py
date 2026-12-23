"""Training entrypoint for continuous_v5 (supports single-GPU and multi-GPU DDP via amp_sync)."""

import argparse
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

import torch
from importlib.metadata import version
from isaaclab.app import AppLauncher
import argtool as rsl_arg_cli

parser = argparse.ArgumentParser(description="Train continuous_v5 G1 Punch policy.")
parser.add_argument("--task", type=str, default="beyondAMP-PunchHitTask-G1-AMPBasic")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=2000)
parser.add_argument("--rldevice", type=str, default="cuda:0")
parser.add_argument("--warm_start", type=str, required=True, help="Base v4 (101-dim) or v5 (105-dim) checkpoint")
parser.add_argument("--warm_start_lr", type=float, default=5e-4)
parser.add_argument("--save_interval", type=int, default=100)
if version("isaaclab") < "0.21.0":
    parser.add_argument("--cpu", action="store_true", default=False)
rsl_arg_cli.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

local_asset_root = Path.cwd() / "assets" / "isaac" / "5.1"
local_ground = local_asset_root / "Isaac" / "Environments" / "Grid" / "default_environment.usd"
if not local_ground.is_file():
    raise FileNotFoundError(f"Missing local ground asset: {local_ground}")
args_cli.kit_args += (
    f" --/persistent/isaac/asset_root/cloud={local_asset_root}"
    " --/renderer/multiGpu/enabled=false"
    " --/renderer/multiGpu/autoEnable=false"
    " --/renderer/multiGpu/maxGpuCount=1"
)

app_launcher = AppLauncher(args_cli, multi_gpu=False)
simulation_app = app_launcher.app

import gymnasium as gym
import amp_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab.utils.io import dump_yaml


def main():
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg = rsl_arg_cli.parse_rsl_rl_cfg(args_cli.task, args_cli, None)

    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.rldevice
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = args_cli.save_interval

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    run_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        run_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root, run_dir)
    os.makedirs(log_dir, exist_ok=True)

    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        env, func_runner, _ = rsl_arg_cli.prepare_wrapper(env, args_cli, agent_cfg)
        runner = func_runner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        runner.load(os.path.abspath(args_cli.warm_start), load_optimizer=True, warm_start_lr=args_cli.warm_start_lr)

        if runner.log_dir is not None:
            dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
            dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
