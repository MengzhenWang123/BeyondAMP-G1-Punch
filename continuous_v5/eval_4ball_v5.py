"""18s (900-step) no-reset 4-ball continuous evaluation (WAIT -> A -> RECOVER/LATCH -> B -> RECOVER/CLEAR -> C -> RECOVER/LATCH -> D -> RECOVER/WAIT).
Tests both 320-env random 4-ball statistical success rates AND records clean trajectories for MuJoCo video replay.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from importlib.metadata import version
from isaaclab.app import AppLauncher
import argtool as rsl_arg_cli

parser = argparse.ArgumentParser(description="18s 4-ball continuous evaluation for continuous_v5.")
parser.add_argument("--target", type=str, required=True, help="Comma-separated checkpoint paths")
parser.add_argument("--task", type=str, default="beyondAMP-PunchHitTask-G1-AMPBasic")
parser.add_argument("--num_envs", type=int, default=320)
parser.add_argument("--seed", type=int, default=619)
parser.add_argument("--rldevice", type=str, default="cuda:0")
parser.add_argument("--output", type=str, required=True, help="Output base .npz path")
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
from isaaclab.utils.math import quat_apply_inverse


def sample_box(n, device, ranges):
    out = torch.empty((n, 3), device=device)
    for i, b in enumerate(ranges):
        out[:, i].uniform_(*b)
    return out


@torch.inference_mode()
def main():
    ckpt_list = [os.path.abspath(p.strip()) for p in args_cli.target.split(",") if p.strip()]
    for p in ckpt_list:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg = rsl_arg_cli.parse_rsl_rl_cfg(args_cli.task, args_cli, None)
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 22.0  # >18s so timeout never resets during 900-step 4-ball test
    env_cfg.events.reset_robot_joints.params["ready_fraction"] = 1.0
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.rldevice

    # 4-ball timeline (50Hz control steps, 18.0s = 900 steps):
    #   0.. 99 (0.0-2.0s):  WAIT (no ball)
    # 100..194 (2.0-3.9s):  Ball A ATTACK -> RECOVER (Ball A stays in place until 274!)
    # 195..274 (3.9-5.5s):  WAIT with Ball A STILL PRESENT (latched, must NOT re-strike!)
    # 275..369 (5.5-7.4s):  Ball B ATTACK -> RECOVER
    # 370..474 (7.4-9.5s):  WAIT with Ball B REMOVED (no ball)
    # 475..569 (9.5-11.4s): Ball C ATTACK -> RECOVER (Ball C stays in place until 649!)
    # 570..649 (11.4-13.0s):WAIT with Ball C STILL PRESENT (latched, must NOT re-strike!)
    # 650..744 (13.0-14.9s):Ball D ATTACK -> RECOVER
    # 745..899 (14.9-18.0s):WAIT with Ball D REMOVED (final quiet stand)
    schedule = [
        ("A", 100, 195, False, 275),
        ("B", 275, 370, True,  475),
        ("C", 475, 570, False, 650),
        ("D", 650, 745, True,  900),
    ]

    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        env, func_runner, _ = rsl_arg_cli.prepare_wrapper(env, args_cli, agent_cfg)
        runner = func_runner(env, agent_cfg.to_dict(), log_dir=os.path.dirname(ckpt_list[0]), device=agent_cfg.device)

        cmd = env.unwrapped.command_manager.get_term("punch_command")
        robot = cmd.robot
        device = env.unwrapped.device
        n = args_cli.num_envs
        all_ids = torch.arange(n, device=device)
        torso_idx = robot.body_names.index("torso_link")
        ready_xyz = torch.tensor(cmd.cfg.ready_fist_torso, device=device)
        ranges = (cmd.cfg.ranges.pos_x, cmd.cfg.ranges.pos_y, cmd.cfg.ranges.pos_z)

        orig_sample = cmd._sample_physics
        phys_dist = []
        phys_vel = []

        def hook_sample(substep):
            orig_sample(substep)
            d, vp = cmd._hand_target_kinematics()
            phys_dist.append(d.clone())
            phys_vel.append(vp.clone())

        cmd._sample_physics = hook_sample
        cmd._manual_schedule = True

        for ckpt_path in ckpt_list:
            print(f"\n=== 4BALL_EVAL_CKPT {ckpt_path} ===", flush=True)
            runner.load(ckpt_path, load_optimizer=False)
            policy = runner.get_inference_policy(device=device)
            phys_dist.clear()
            phys_vel.clear()

            env.unwrapped.common_step_counter = 0
            cmd._frame_step = -1
            env.unwrapped.reset(seed=args_cli.seed)
            obs = env.get_observations()

            torch.manual_seed(args_cli.seed)
            balls = []
            for idx in range(4):
                b = sample_box(n, device, ranges)
                if idx > 0:
                    prev = balls[-1]
                    for _ in range(10):
                        too_close = (b - prev).norm(dim=-1) < 0.12
                        if not too_close.any():
                            break
                        b[too_close] = sample_box(int(too_close.sum().item()), device, ranges)
                balls.append(b)
            # Make env 0 a clear, diverse 4-corner showcase (mid, high-left-far, low-right-near, high-right)
            balls[0][0] = torch.tensor([0.40, -0.12, 0.21], device=device)
            balls[1][0] = torch.tensor([0.47, -0.02, 0.30], device=device)
            balls[2][0] = torch.tensor([0.33, -0.22, 0.12], device=device)
            balls[3][0] = torch.tensor([0.44, -0.19, 0.28], device=device)

            T = 900
            alive_mask = torch.ones(n, dtype=torch.bool, device=device)
            fell_at = torch.full((n,), -1, dtype=torch.long, device=device)
            hand_spd_hist = torch.zeros((T, n), device=device)
            fist_err_hist = torch.zeros((T, n), device=device)
            tilt_hist = torch.zeros((T, n), device=device)

            k_save = min(8, n)
            traj_root_pos = torch.zeros((T, k_save, 3), device=device)
            traj_root_quat = torch.zeros((T, k_save, 4), device=device)
            traj_jpos = torch.zeros((T, k_save, 29), device=device)
            traj_hand_w = torch.zeros((T, k_save, 3), device=device)
            traj_target_w = torch.zeros((T, k_save, 3), device=device)
            traj_phase = torch.zeros((T, k_save), dtype=torch.long, device=device)
            traj_ball_vis = torch.zeros((T, k_save), dtype=torch.bool, device=device)
            traj_hit = torch.zeros((T, k_save), dtype=torch.bool, device=device)
            traj_ball_id = torch.full((T, k_save), -1, dtype=torch.long, device=device)
            traj_dist = torch.zeros((T, k_save), device=device)
            traj_hand_spd = torch.zeros((T, k_save), device=device)

            cur_ball_id = -1
            cur_ball_vis = False

            for step in range(T):
                for b_idx, (lbl, t_atk, t_wait, clear_flag, _) in enumerate(schedule):
                    if step == t_atk:
                        cmd.trigger_attack(all_ids, balls[b_idx], radius=0.03)
                        cur_ball_id = b_idx
                        cur_ball_vis = True
                        obs = env.get_observations()
                    elif step == t_wait:
                        in_rec = (cmd._phase == 2).nonzero(as_tuple=False).squeeze(-1)
                        if len(in_rec) > 0:
                            cmd._enter_wait(in_rec, clear_target=clear_flag)
                        if clear_flag:
                            cur_ball_vis = False
                        obs = env.get_observations()

                obs, _, done, infos = env.step(policy(obs), not_amp=True)
                newly_fell = alive_mask & done.bool() & (~infos["time_outs"].bool())
                fell_at[newly_fell] = step
                alive_mask &= ~newly_fell

                r = robot.data
                q = r.body_quat_w[:, torso_idx]
                tilt = torch.acos((1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1.0, 1.0)) * 57.29578
                local_hand = quat_apply_inverse(q, cmd.hand_pos_w - r.body_pos_w[:, torso_idx])
                fist_err = (local_hand - ready_xyz).norm(dim=-1)
                hspd = cmd.hand_lin_vel_w.norm(dim=-1)

                hand_spd_hist[step] = hspd
                fist_err_hist[step] = fist_err
                tilt_hist[step] = tilt

                traj_root_pos[step] = r.root_pos_w[:k_save]
                traj_root_quat[step] = r.root_quat_w[:k_save]
                traj_jpos[step] = r.joint_pos[:k_save]
                traj_hand_w[step] = cmd.hand_pos_w[:k_save]
                traj_target_w[step] = cmd.target_pos_w[:k_save]
                traj_phase[step] = cmd._phase[:k_save]
                traj_ball_vis[step] = cur_ball_vis
                traj_hit[step] = cmd.success_reward_paid[:k_save]
                traj_ball_id[step] = cur_ball_id
                traj_dist[step] = (cmd.hand_pos_w[:k_save] - cmd.target_pos_w[:k_save]).norm(dim=-1)
                traj_hand_spd[step] = hspd[:k_save]

            p_dist = torch.stack(phys_dist).cpu().numpy()
            p_vel = torch.stack(phys_vel).cpu().numpy()
            alive_np = alive_mask.cpu().numpy()
            fell_np = fell_at.cpu().numpy()

            all4_hit = alive_np.copy()
            for b_idx, (lbl, t_atk, t_wait, clear_flag, t_end) in enumerate(schedule):
                s0 = t_atk * 4
                lo, hi = s0 + 60, s0 + 240
                ok = (fell_np < 0) | (fell_np * 4 > hi)
                d_w = p_dist[lo:hi + 1]
                v_w = p_vel[lo:hi + 1]
                h3 = ((d_w < 0.03) & (v_w > 0.5)).any(axis=0) & ok
                h4 = ((d_w < 0.04) & (v_w > 0.5)).any(axis=0) & ok
                h5 = ((d_w < 0.05) & (v_w > 0.5)).any(axis=0) & ok
                all4_hit &= h3
                rep_old = 0
                e1 = t_end * 4
                for i in range(n):
                    if not h3[i]:
                        continue
                    t_hit = lo + int(np.argmax((d_w[:, i] < 0.03) & (v_w[:, i] > 0.5)))
                    di = p_dist[t_hit + 1:e1, i]
                    vi = p_vel[t_hit + 1:e1, i]
                    left = np.where(di >= 0.10)[0]
                    if len(left) > 0:
                        j0 = int(left[0])
                        if ((di[j0:] < 0.05) & (vi[j0:] > 0.5)).any():
                            rep_old += 1
                nh = int(h3.sum())
                print(
                    f"BALL_{lbl} | 3/4/5cm={nh}/{int(h4.sum())}/{int(h5.sum())} of {n} "
                    f"({100*nh/n:.2f}%) | repeat={rep_old}/{nh} ({100*rep_old/max(1,nh):.1f}%) | env0_hit={bool(h3[0])}",
                    flush=True,
                )

            print(f"SURVIVAL_18S | {int(alive_np.sum())}/{n} ({100*alive_np.mean():.2f}%)", flush=True)
            print(f"E2E_ALL_4_BALLS_3CM_ALIVE | {int(all4_hit.sum())}/{n} ({100*all4_hit.mean():.2f}%)", flush=True)

            out_path = Path(args_cli.output)
            if len(ckpt_list) > 1:
                out_path = out_path.with_name(f"{out_path.stem}_{Path(ckpt_path).stem}.npz")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_path,
                root_pos=traj_root_pos.cpu().numpy(),
                root_quat=traj_root_quat.cpu().numpy(),
                joint_pos=traj_jpos.cpu().numpy(),
                hand_w=traj_hand_w.cpu().numpy(),
                target_w=traj_target_w.cpu().numpy(),
                phase=traj_phase.cpu().numpy(),
                ball_vis=traj_ball_vis.cpu().numpy(),
                hit=traj_hit.cpu().numpy(),
                ball_id=traj_ball_id.cpu().numpy(),
                dist=traj_dist.cpu().numpy(),
                hand_spd=traj_hand_spd.cpu().numpy(),
                balls=np.stack([b[:k_save].cpu().numpy() for b in balls], axis=0),
                joint_names=robot.joint_names,
            )
            print(f"SAVED_4BALL_NPZ {out_path}", flush=True)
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
