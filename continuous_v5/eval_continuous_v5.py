"""Continuous multi-target evaluation for continuous_v5:
Scripted 10s (500-step) no-reset scenario per episode (320 envs, seed 619, deterministic mean policy):
  0.0 - 2.0s (steps   0.. 99): WAIT (no ball) -> measure standing stability & zero false strikes
  2.0 - 3.2s (steps 100..159): ATTACK Ball A (random 3D target) -> 3/4/5cm hit rate
  3.2 - 5.5s (steps 160..274): RECOVER -> latched WAIT (Ball A stays in place) -> repeat-attack & recovery metrics
  5.5 - 6.7s (steps 275..334): ATTACK Ball B (new random target >=10cm away) -> 3/4/5cm hit rate
  6.7 - 10.0s (steps 335..499): RECOVER -> cleared WAIT -> repeat-attack, final stillness & end-to-end success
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

parser = argparse.ArgumentParser(description="Evaluate continuous_v5 policy on WAIT->A->RECOVER->WAIT->B->RECOVER.")
parser.add_argument("--target", type=str, required=True, help="v5 checkpoint path")
parser.add_argument("--task", type=str, default="beyondAMP-PunchHitTask-G1-AMPBasic")
parser.add_argument("--num_envs", type=int, default=320)
parser.add_argument("--seed", type=int, default=619)
parser.add_argument("--rldevice", type=str, default="cuda:0")
parser.add_argument("--output", type=str, required=True, help="Output .npz path")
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
    ckpt_path = os.path.abspath(args_cli.target)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg = rsl_arg_cli.parse_rsl_rl_cfg(args_cli.task, args_cli, None)
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 12.0  # >10s so timeout never triggers during 500-step scripted scenario
    # Start all eval envs from ready posture with small +/-0.03 rad perturbation (realistic deployment start)
    env_cfg.events.reset_robot_joints.params["ready_fraction"] = 1.0
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.rldevice

    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        env, func_runner, _ = rsl_arg_cli.prepare_wrapper(env, args_cli, agent_cfg)
        runner = func_runner(env, agent_cfg.to_dict(), log_dir=os.path.dirname(ckpt_path), device=agent_cfg.device)
        runner.load(ckpt_path, load_optimizer=False)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        cmd = env.unwrapped.command_manager.get_term("punch_command")
        robot = cmd.robot
        device = env.unwrapped.device
        n = args_cli.num_envs
        all_ids = torch.arange(n, device=device)
        torso_idx = robot.body_names.index("torso_link")
        ready_xyz = torch.tensor(cmd.cfg.ready_fist_torso, device=device)
        ranges = (cmd.cfg.ranges.pos_x, cmd.cfg.ranges.pos_y, cmd.cfg.ranges.pos_z)

        # Hook 200Hz physics sampler to record (dist, vel_proj) at every 5ms substep
        orig_sample = cmd._sample_physics
        phys_dist = []
        phys_vel = []
        phys_phase = []

        def hook_sample(substep):
            orig_sample(substep)
            d, vp = cmd._hand_target_kinematics()
            phys_dist.append(d.clone())
            phys_vel.append(vp.clone())
            phys_phase.append(cmd._phase.clone())

        cmd._sample_physics = hook_sample
        cmd._manual_schedule = True

        env.unwrapped.common_step_counter = 0
        cmd._frame_step = -1
        env.unwrapped.reset(seed=args_cli.seed)
        obs = env.get_observations()

        # Pre-sample Ball A and Ball B (ensure Ball B is >=10cm away from Ball A)
        torch.manual_seed(args_cli.seed)
        ball_a = sample_box(n, device, ranges)
        ball_b = sample_box(n, device, ranges)
        for _ in range(10):
            too_close = (ball_b - ball_a).norm(dim=-1) < 0.10
            if not too_close.any():
                break
            ball_b[too_close] = sample_box(int(too_close.sum().item()), device, ranges)

        # Control-step buffers (500 steps = 10.0s)
        T = 500
        alive_mask = torch.ones(n, dtype=torch.bool, device=device)
        fell_at = torch.full((n,), -1, dtype=torch.long, device=device)

        hand_spd_hist = torch.zeros((T, n), device=device)
        fist_err_hist = torch.zeros((T, n), device=device)
        tilt_hist = torch.zeros((T, n), device=device)
        base_spd_hist = torch.zeros((T, n), device=device)
        phase_hist = torch.zeros((T, n), dtype=torch.long, device=device)

        # Save lightweight replay trajectories for first 16 envs
        k_save = min(16, n)
        traj_root_pos = torch.zeros((T, k_save, 3), device=device)
        traj_root_quat = torch.zeros((T, k_save, 4), device=device)
        traj_jpos = torch.zeros((T, k_save, 29), device=device)
        traj_hand_w = torch.zeros((T, k_save, 3), device=device)
        traj_target_w = torch.zeros((T, k_save, 3), device=device)
        traj_phase = torch.zeros((T, k_save), dtype=torch.long, device=device)

        for step in range(T):
            # Scripted phase events (no robot reset!)
            if step == 100:  # 2.0s: Ball A appears
                cmd.trigger_attack(all_ids, ball_a, radius=0.03)
                obs = env.get_observations()
            elif step == 195:  # 3.9s: RECOVER -> latched WAIT (Ball A still present!)
                in_rec = (cmd._phase == 2).nonzero(as_tuple=False).squeeze(-1)
                if len(in_rec) > 0:
                    cmd._enter_wait(in_rec, clear_target=False)
                obs = env.get_observations()
            elif step == 275:  # 5.5s: Ball B appears at new location
                cmd.trigger_attack(all_ids, ball_b, radius=0.03)
                obs = env.get_observations()
            elif step == 370:  # 7.4s: RECOVER -> cleared WAIT (Ball B removed)
                in_rec = (cmd._phase == 2).nonzero(as_tuple=False).squeeze(-1)
                if len(in_rec) > 0:
                    cmd._enter_wait(in_rec, clear_target=True)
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

            hand_spd_hist[step] = cmd.hand_lin_vel_w.norm(dim=-1)
            fist_err_hist[step] = fist_err
            tilt_hist[step] = tilt
            base_spd_hist[step] = r.root_lin_vel_b.norm(dim=-1)
            phase_hist[step] = cmd._phase

            traj_root_pos[step] = r.root_pos_w[:k_save]
            traj_root_quat[step] = r.root_quat_w[:k_save]
            traj_jpos[step] = r.joint_pos[:k_save]
            traj_hand_w[step] = cmd.hand_pos_w[:k_save]
            traj_target_w[step] = cmd.target_pos_w[:k_save]
            traj_phase[step] = cmd._phase[:k_save]

        # Analyze 200Hz physics records (2000 substeps = 10.0s)
        p_dist = torch.stack(phys_dist).cpu().numpy()   # [2000, N]
        p_vel = torch.stack(phys_vel).cpu().numpy()     # [2000, N]
        p_phase = torch.stack(phys_phase).cpu().numpy() # [2000, N]
        alive_np = alive_mask.cpu().numpy()
        fell_np = fell_at.cpu().numpy()

        def eval_window(start_ctrl, end_ctrl_rec_end, label):
            # Attack window: [start_ctrl*4 + 60, start_ctrl*4 + 240] (0.3s to 1.2s after trigger)
            s0 = start_ctrl * 4
            lo, hi = s0 + 60, s0 + 240
            # Valid only for envs that hadn't fallen before hi
            ok = (fell_np < 0) | (fell_np * 4 > hi)
            d_w = p_dist[lo:hi + 1]
            v_w = p_vel[lo:hi + 1]
            hits = {}
            for cm, rad in ((3, 0.03), (4, 0.04), (5, 0.05)):
                h = ((d_w < rad) & (v_w > 0.5)).any(axis=0) & ok
                hits[cm] = h
            min_d_cm = np.median(d_w.min(axis=0)[ok]) * 100.0

            # Repeat-approach check after first 3cm hit until end_ctrl_rec_end*4 (old 10cm->5cm@0.5m/s metric)
            hit3 = hits[3]
            rep_old = 0
            rep_strict = 0
            e1 = end_ctrl_rec_end * 4
            for i in range(n):
                if not hit3[i]:
                    continue
                h_seq = (d_w[:, i] < 0.03) & (v_w[:, i] > 0.5)
                t_hit = lo + int(np.argmax(h_seq))
                di = p_dist[t_hit + 1:e1, i]
                vi = p_vel[t_hit + 1:e1, i]
                left = np.where(di >= 0.10)[0]
                if len(left) > 0:
                    j0 = int(left[0])
                    if ((di[j0:] < 0.05) & (vi[j0:] > 0.5)).any():
                        rep_old += 1
                    if ((di[j0:] < 0.08) & (vi[j0:] > 0.3)).any():
                        rep_strict += 1
            n_hit3 = int(hit3.sum())
            print(
                f"TASK_{label} | 3/4/5cm={n_hit3}/{int(hits[4].sum())}/{int(hits[5].sum())} of {n} "
                f"({100*n_hit3/n:.2f}%) | median_min_dist={min_d_cm:.2f}cm | "
                f"repeat_5cm_0.5={rep_old}/{n_hit3} ({100*rep_old/max(1,n_hit3):.1f}%) | "
                f"repeat_8cm_0.3={rep_strict}/{n_hit3} ({100*rep_strict/max(1,n_hit3):.1f}%)",
                flush=True,
            )
            return hits[3], rep_old

        hit_a, rep_a = eval_window(100, 275, "A")
        hit_b, rep_b = eval_window(275, 500, "B")

        hs = hand_spd_hist.cpu().numpy()
        fe = fist_err_hist.cpu().numpy()
        tl = tilt_hist.cpu().numpy()
        bs = base_spd_hist.cpu().numpy()

        # Segment stats on surviving envs
        surv = alive_np
        print(f"SURVIVAL_10S | {int(surv.sum())}/{n} ({100*surv.mean():.2f}%)", flush=True)
        for seg_name, a0, a1 in (
            ("WAIT_INIT_0.5_2.0s", 25, 100),
            ("REC_A_4.2_5.5s", 210, 275),
            ("REC_B_8.0_10.0s", 400, 500),
        ):
            print(
                f"SEG_{seg_name} | fist_err_cm={np.median(fe[a0:a1, surv].mean(0))*100:.2f} | "
                f"hand_spd={np.median(hs[a0:a1, surv].mean(0)):.3f} | "
                f"tilt_deg={np.median(tl[a0:a1, surv].mean(0)):.2f} | "
                f"base_spd={np.median(bs[a0:a1, surv].mean(0)):.3f}",
                flush=True,
            )

        both_hit = hit_a & hit_b & surv
        print(f"E2E_BOTH_A_AND_B_3CM_ALIVE | {int(both_hit.sum())}/{n} ({100*both_hit.mean():.2f}%)", flush=True)

        out_path = Path(args_cli.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            root_pos=traj_root_pos.cpu().numpy(),
            root_quat=traj_root_quat.cpu().numpy(),
            joint_pos=traj_jpos.cpu().numpy(),
            hand_w=traj_hand_w.cpu().numpy(),
            target_w=traj_target_w.cpu().numpy(),
            phase=traj_phase.cpu().numpy(),
            ball_a=ball_a[:k_save].cpu().numpy(),
            ball_b=ball_b[:k_save].cpu().numpy(),
            joint_names=robot.joint_names,
        )
        print(f"SAVED_EVAL_NPZ {out_path}", flush=True)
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
