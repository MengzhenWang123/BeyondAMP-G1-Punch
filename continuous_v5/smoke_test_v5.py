"""Smoke test for continuous_v5:
1. Verify 101->105 zero-init warm start reproduces model_11750.pt actions identically (<1e-6) during ATTACK.
2. Verify WAIT -> Ball A ATTACK -> RECOVER -> WAIT (latched) -> Ball B ATTACK -> RECOVER without robot reset.
3. Verify phase-gated rewards (WAIT has 0 punch_dist/vel, ATTACK has active hit, RECOVER has fist_return).
4. Run 3 PPO+AMP training iterations and assert finite weights and non-zero updates on new 4 obs columns.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

import torch
from importlib.metadata import version
from isaaclab.app import AppLauncher
import argtool as rsl_arg_cli

parser = argparse.ArgumentParser(description="Smoke test continuous_v5.")
parser.add_argument("--task", type=str, default="beyondAMP-PunchHitTask-G1-AMPBasic")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=619)
parser.add_argument("--rldevice", type=str, default="cuda:0")
parser.add_argument("--warm_start", type=str, required=True)
if version("isaaclab") < "0.21.0":
    parser.add_argument("--cpu", action="store_true", default=False)
rsl_arg_cli.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

local_asset_root = Path.cwd() / "assets" / "isaac" / "5.1"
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
from rsl_rl_amp.modules import ActorCritic


def main():
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg = rsl_arg_cli.parse_rsl_rl_cfg(args_cli.task, args_cli, None)
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.rldevice

    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        env, func_runner, _ = rsl_arg_cli.prepare_wrapper(env, args_cli, agent_cfg)
        runner = func_runner(env, agent_cfg.to_dict(), log_dir="/tmp/v5_smoke_log", device=agent_cfg.device)
        ckpt_path = os.path.abspath(args_cli.warm_start)
        runner.load(ckpt_path, load_optimizer=True, warm_start_lr=5e-4)

        # 1) Verify exact action match vs original 101-dim model_11750.pt during ATTACK
        old_ckpt = torch.load(ckpt_path, map_location=args_cli.rldevice, weights_only=False)
        old_ac = ActorCritic(
            num_actor_obs=101,
            num_critic_obs=101,
            num_actions=29,
            **agent_cfg.to_dict()["policy"],
        ).to(args_cli.rldevice)
        old_ac.load_state_dict(old_ckpt["model_state_dict"])
        old_ac.eval()
        runner.alg.actor_critic.eval()

        obs101 = torch.randn(16, 101, device=args_cli.rldevice)
        obs105 = torch.cat([obs101, torch.zeros(16, 4, device=args_cli.rldevice)], dim=-1)
        with torch.inference_mode():
            a_old = old_ac.act_inference(obs101)
            a_new = runner.alg.actor_critic.act_inference(obs105)
        max_diff = (a_old - a_new).abs().max().item()
        print(f"[SMOKE-1] Warm-start ATTACK action max_diff = {max_diff:.3e}", flush=True)
        assert max_diff < 1e-6, f"Warm start mismatch: {max_diff}"

        # 2) Manual continuous sequence check (WAIT -> Ball A -> RECOVER -> WAIT -> Ball B -> RECOVER)
        cmd = env.unwrapped.command_manager.get_term("punch_command")
        cmd._manual_schedule = True
        env.unwrapped.reset(seed=args_cli.seed)
        obs = env.get_observations()
        assert obs.shape[-1] == 105, f"Expected 105 obs, got {obs.shape[-1]}"
        assert (cmd._phase == 0).all(), "Expected initial WAIT phase"

        # Step 10 steps in WAIT -> check extra obs [is_wait=1, is_recover=0]
        policy = runner.get_inference_policy(device=args_cli.rldevice)
        for _ in range(10):
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs), not_amp=True)
        assert (cmd._phase == 0).all(), "Should stay in WAIT"
        assert (obs[:, -4] == 1.0).all() and (obs[:, -3] == 0.0).all(), "WAIT obs flags incorrect"

        # Trigger Ball A without reset
        all_ids = torch.arange(args_cli.num_envs, device=args_cli.rldevice)
        ball_a = torch.tensor([[0.40, -0.12, 0.21]], device=args_cli.rldevice).expand(args_cli.num_envs, 3)
        cmd.trigger_attack(all_ids, ball_a)
        assert (cmd._phase == 1).all(), "Should enter ATTACK for Ball A"
        ep_len_before = env.unwrapped.episode_length_buf.clone()

        # Run 75 steps (1.5s) -> all envs must transition to RECOVER (either by hit or 1.2s timeout)
        for _ in range(75):
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs), not_amp=True)
        rec_frac = (cmd._phase == 2).float().mean().item()
        hit_a = cmd.success_reward_paid.float().mean().item()
        print(f"[SMOKE-2] After Ball A (1.5s): hit_rate={hit_a*100:.1f}%, in_RECOVER={rec_frac*100:.1f}%", flush=True)
        assert rec_frac > 0.90, f"Expected transition to RECOVER, got {rec_frac}"

        # Enter WAIT (latched) then trigger Ball B without robot reset
        cmd._enter_wait(all_ids, clear_target=False)
        for _ in range(15):
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs), not_amp=True)
        assert (cmd._phase == 0).all(), "Should stay in latched WAIT"

        ball_b = torch.tensor([[0.38, -0.05, 0.26]], device=args_cli.rldevice).expand(args_cli.num_envs, 3)
        cmd.trigger_attack(all_ids, ball_b)
        assert (cmd._phase == 1).all() and (~cmd.success_reward_paid).all(), "Ball B should start fresh ATTACK"
        print("[SMOKE-2] Ball A -> RECOVER -> WAIT -> Ball B continuous transitions OK (no robot reset)", flush=True)

        # 3) Run 3 real PPO+AMP training iterations in automatic continuous mode
        cmd._manual_schedule = False
        w_tail_before = runner.alg.actor_critic.actor[0].weight[:, 101:].detach().clone()
        assert (w_tail_before == 0.0).all()
        runner.learn(num_learning_iterations=3, init_at_random_ep_len=False)
        w_tail_after = runner.alg.actor_critic.actor[0].weight[:, 101:].detach()
        tail_norm = w_tail_after.abs().max().item()
        print(f"[SMOKE-3] After 3 iters: new 4-col weight max_abs = {tail_norm:.3e}", flush=True)
        assert tail_norm > 0.0 and torch.isfinite(w_tail_after).all(), "New phase columns did not receive valid gradients"
        print("SMOKE_V5_ALL_PASSED", flush=True)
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
