# 【中文学习注释｜服务器原文件】
# 无渲染评估 Punch 检查点：每个环境累积一个回合的命中、最近距离、最高速度；done 时记账。
# 注意：episode（回合）从 reset 到 done；评估 320 个回合不是执行 320 个控制步。
# 讲解按代码段组织；新增注释不参与执行。
"""Evaluate a PunchHit checkpoint; optionally record video and verify target geometry."""

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
from isaaclab import __version__ as omni_isaac_lab_version
from isaaclab.app import AppLauncher

import argtool as rsl_arg_cli  # isort: skip


# 【评估参数】--episodes 是已完成回合目标数量；--max_steps 限制整个并行仿真循环调用 step 的次数。
parser = argparse.ArgumentParser(description="Evaluate a PunchHit checkpoint.")
parser.add_argument("--target", type=str, required=True, help="Checkpoint path")
parser.add_argument("--task", type=str, default="beyondAMP-PunchHitTask-G1-AMPBasic")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--episodes", type=int, default=320)
parser.add_argument("--episode_length_s", type=float, default=None, help="Override evaluation episode duration for matched comparisons")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--rldevice", type=str, default="cuda:3")
parser.add_argument("--max_steps", type=int, default=20000)
parser.add_argument("--output", type=str, default=None)
parser.add_argument("--fixed_target_b", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
parser.add_argument("--video", action="store_true", help="Record evaluation with the actual target visible")
parser.add_argument("--video_length", type=int, default=600)
parser.add_argument("--canonical_reset", action="store_true", help="Fix reset base x/y/yaw for an easy-to-read video")
parser.add_argument("--reachability_json", type=str, default=None, help="Verify URDF IK poses against the actual USD robot")
if omni_isaac_lab_version < "0.21.0":
    parser.add_argument("--cpu", action="store_true", default=False)
rsl_arg_cli.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.episode_length_s is not None and (not math.isfinite(args_cli.episode_length_s) or args_cli.episode_length_s <= 0):
    parser.error("--episode_length_s must be finite and positive")
if args_cli.video:
    args_cli.enable_cameras = True

# 使用与 Isaac Sim 5.1 原始资源一致的本地地面，避免外网访问失败使场景初始化中断。
local_asset_root = Path(__file__).resolve().parents[2] / "assets" / "isaac" / "5.1"
local_ground = local_asset_root / "Isaac" / "Environments" / "Grid" / "default_environment.usd"
if not local_ground.is_file():
    raise FileNotFoundError(f"Missing local ground asset: {local_ground}; see assets/isaac/5.1/manifest.json")
args_cli.kit_args += f" --/persistent/isaac/asset_root/cloud={local_asset_root}"
print(f"[EVAL] local_ground_asset={local_ground}", flush=True)

# 先启动应用，再导入 gym 和任务包。评估仍使用物理仿真，但不需要画面或目标标记。
args_cli.kit_args += (
    " --/renderer/multiGpu/enabled=false"
    " --/renderer/multiGpu/autoEnable=false"
    " --/renderer/multiGpu/maxGpuCount=1"
)
app_launcher = AppLauncher(args_cli, multi_gpu=False)
# 保存启动器创建的仿真应用对象，脚本末尾通过它关闭应用。赋值是引用对象，不是复制一个仿真器。
simulation_app = app_launcher.app

# 输出真正生效的 Kit 线程设置，便于排查运行环境；这里只读取配置，不修改训练逻辑。
import carb.settings
kit_settings = carb.settings.get_settings()
for setting_path in ("/plugins/carb.tasking.plugin/threadCount",
                     "/plugins/omni.tbb.globalcontrol/maxThreadCount",
                     "/renderer/activeGpu",
                     "/renderer/multiGpu/enabled",
                     "/renderer/multiGpu/autoEnable",
                     "/renderer/multiGpu/maxGpuCount"):
    print(f"[RUNTIME] {setting_path}={kit_settings.get(setting_path)}", flush=True)
if (kit_settings.get("/renderer/multiGpu/enabled") is not False
        or kit_settings.get("/renderer/multiGpu/autoEnable") is not False
        or kit_settings.get("/renderer/multiGpu/maxGpuCount") != 1):
    simulation_app.close()
    raise RuntimeError("Single-GPU Kit settings did not take effect; evaluation was not started")


import gymnasium as gym

import amp_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl_amp.runners import OnPolicyRunner


# 【函数总览 _as_bool_tensor】把超时信息转为指定设备上的布尔数组；缺失输入仍返回 None，让调用者处理默认情况。
def _as_bool_tensor(value, device):
    if value is None:
        return None
    return torch.as_tensor(value, device=device, dtype=torch.bool)


# 【函数总览 main】加载策略并评估；循环里按环境统计，done 才结算完整回合，最后写 JSON。
# 结束步通过 pre_reset 回调保存，避免自动重置后丢失终止状态。
def main():
    # 【恢复策略】检查检查点文件存在；从任务注册表获取同任务的环境与网络配置。
    resume_path = os.path.abspath(args_cli.target)
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(resume_path)

    task_name = args_cli.task
    env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
    agent_cfg = rsl_arg_cli.parse_rsl_rl_cfg(task_name, args_cli, None)

    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    # 仅覆盖此次评估的时限，新旧模型使用相同值才能比较。
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    if args_cli.fixed_target_b is not None:
        for axis, value in zip(("pos_x", "pos_y", "pos_z"), args_cli.fixed_target_b):
            setattr(env_cfg.commands.punch_command.ranges, axis, (value, value))
    if args_cli.canonical_reset:
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    output_path = Path(args_cli.output).resolve() if args_cli.output else Path(resume_path).parent / "evaluation" / f"punch_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 数值评估关闭显示；录像时显示实际目标，使用同一段评估循环。
    if hasattr(env_cfg.commands, "punch_command"):
        env_cfg.commands.punch_command.debug_vis = args_cli.video
        if hasattr(env_cfg.commands.punch_command, "visualize"):
            env_cfg.commands.punch_command.visualize = args_cli.video
    if args_cli.video:
        from isaaclab.markers.config import SPHERE_MARKER_CFG
        from isaaclab.envs.common import ViewerCfg
        marker = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Command/punch_target")
        # 显示半径 2.5 厘米，命中判定仍为 8 厘米；小球便于看清手与目标的间隔。
        marker.markers["sphere"].radius = 0.025
        env_cfg.commands.punch_command.goal_pose_visualizer_cfg = marker
        # 使用本地生成的小蓝球标记右腕，避免依赖在线 frame_prim.usd。
        hand_marker = SPHERE_MARKER_CFG.replace(prim_path="/Visuals/Command/hand_pose")
        hand_marker.markers["sphere"].radius = 0.015
        hand_marker.markers["sphere"].visual_material.diffuse_color = (0.1, 0.4, 1.0)
        env_cfg.commands.punch_command.current_pose_visualizer_cfg = hand_marker
        env_cfg.viewer = ViewerCfg(eye=(0.1, -2.7, 0.8), lookat=(0.12, 0.0, 0.1),
                                   env_index=0, origin_type="asset_root", asset_name="robot")

    env = None
    # finally 无论正常结束还是异常都运行，保证环境和仿真应用被关闭。
    try:
        env = gym.make(task_name, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
        if args_cli.video:
            env = gym.wrappers.RecordVideo(env, video_folder=str(output_path.parent / (output_path.stem + "_video")),
                                          step_trigger=lambda step: step == 0,
                                          video_length=args_cli.video_length, disable_logger=True)
        env, func_runner, _ = rsl_arg_cli.prepare_wrapper(env, args_cli, agent_cfg)
        agent_cfg.seed = args_cli.seed
        agent_cfg.device = args_cli.rldevice

        log_dir = os.path.dirname(resume_path)
        runner: OnPolicyRunner = func_runner(
            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
        )
        print(f"[EVAL] algorithm_class={type(runner.alg).__name__}")
        runner.load(resume_path)
        # 取得均值动作推理函数；网络 eval 和 inference_mode 用于评估，之后不做优化器更新。
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        obs = env.get_observations()

        # 拿到命令对象本身，以访问手、目标和命中标志；不是只拿 5 个数字的 command 张量。
        command = env.unwrapped.command_manager.get_term("punch_command")
        device = env.unwrapped.device
        num_envs = env.unwrapped.num_envs
        reachability_results = []
        if args_cli.reachability_json:
            # 静态核对实际 USD 的右腕坐标；不把设定姿态当作策略执行结果。
            from isaaclab.utils.math import quat_apply_inverse
            with open(args_cli.reachability_json, encoding="utf-8") as file:
                solutions = json.load(file)["solutions"]
            robot = command.robot
            env_ids = torch.tensor([0], device=device)
            for solution in solutions:
                root = robot.data.default_root_state[:1].clone()
                root[:, :3] += env.unwrapped.scene.env_origins[:1]
                joint_pos = robot.data.default_joint_pos[:1].clone()
                for name, value in solution["joint_positions"].items():
                    joint_pos[:, robot.joint_names.index(name)] = value
                robot.write_root_state_to_sim(root, env_ids=env_ids)
                robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
                env.unwrapped.sim.forward()
                env.unwrapped.scene.update(env.unwrapped.physics_dt)
                actual = quat_apply_inverse(robot.data.root_quat_w[:1], command.hand_pos_w[:1] - robot.data.root_pos_w[:1])[0]
                target = torch.tensor(solution["target_b"], device=device)
                error = torch.linalg.vector_norm(actual-target).item()
                reachability_results.append({"target_b": solution["target_b"], "actual_usd_wrist_b": actual.tolist(), "error_m": error})
                if error > 0.01:
                    raise AssertionError(f"URDF/USD wrist mismatch: {reachability_results[-1]}")
            env.unwrapped.reset(seed=args_cli.seed)
            obs = env.get_observations()
            print("[EVAL] USD reachability check passed", flush=True)

        def snapshot():
            command._update_command()  # 按控制步计数刷新；重复调用不会额外推进计时。
            delta = command.target_pos_w - command.hand_pos_w
            distance = torch.linalg.vector_norm(delta, dim=-1)
            return {key: value.detach().clone() for key, value in {
                "distance": distance,
                "speed": torch.linalg.vector_norm(command.hand_lin_vel_w, dim=-1),
                "vel_proj": (command.hand_lin_vel_w * delta / distance.unsqueeze(-1).clamp_min(1e-6)).sum(-1),
                "geom_hit": command.geom_hit, "on_time_hit": command.on_time_hit,
                "window": command.is_expected_hit_time, "elapsed": command._elapsed_time[:, 0],
                "target_b": command.target_pos_b, "target_w": command.target_pos_w,
                "hand_w": command.hand_pos_w, "root_w": command.robot.data.root_pos_w,
                "command_counter": command.command_counter,
            }.items()}

        initial_sample = snapshot()
        initial_targets = {key: initial_sample[key].cpu().tolist() for key in ("target_b", "target_w", "root_w")}
        # step 返回前会自动 reset；捕获 reset 前状态，最后一步归入即将结束的回合。
        terminal_sample = {}
        original_pre_reset = env.unwrapped.recorder_manager.record_pre_reset
        def capture_pre_reset(env_ids, *args, **kwargs):
            terminal_sample["ids"] = torch.as_tensor(env_ids, device=device).clone()
            terminal_sample["values"] = snapshot()
            return original_pre_reset(env_ids, *args, **kwargs)
        env.unwrapped.recorder_manager.record_pre_reset = capture_pre_reset
        episode_window_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        trace = []
        episode_results = []
        # 【每环境回合台账】[N] 数组分别记录本回合是否曾命中、最近距离、最高速度；初始距离为无穷大。
        episode_hit = torch.zeros(num_envs, dtype=torch.bool, device=device)
        episode_geom_hit = torch.zeros(num_envs, dtype=torch.bool, device=device)
        episode_min_dist = torch.full((num_envs,), float("inf"), device=device)
        episode_max_speed = torch.zeros(num_envs, device=device)
        episode_max_vel_proj = torch.full((num_envs,), -float("inf"), device=device)

        completed = 0
        successes = 0
        falls = 0
        timeouts = 0
        hit_then_fell = 0
        geom_hit_episodes = 0
        min_distance_sum = 0.0
        min_distance_best = float("inf")
        max_speed_sum = 0.0
        max_vel_proj_sum = 0.0
        total_steps = 0
        first_info_keys = None
        started = time.time()

        # 【评估循环】满足回合目标或达到控制步上限就停止；一个 step 可同时让多个环境结束回合。
        while completed < args_cli.episodes and total_steps < args_cli.max_steps:
            terminal_sample.clear()
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, infos = env.step(actions, not_amp=True)

            total_steps += 1
            dones = torch.as_tensor(dones, device=device, dtype=torch.bool)
            sample = snapshot()
            if terminal_sample:
                ids = terminal_sample["ids"]
                for key in sample:
                    sample[key][ids] = terminal_sample["values"][key][ids]
            dist, vel_proj = sample["distance"], sample["vel_proj"]
            # minimum/maximum 跨本回合逐步累计；|= 表示曾经为真就保留，直到这个环境 done 后清零。
            episode_min_dist = torch.minimum(episode_min_dist, dist)
            episode_max_speed = torch.maximum(episode_max_speed, sample["speed"])
            episode_max_vel_proj = torch.maximum(episode_max_vel_proj, vel_proj)
            episode_geom_hit |= sample["geom_hit"]
            episode_hit |= sample["on_time_hit"]
            episode_window_steps += sample["window"].long()
            if total_steps <= 2000:
                trace.append({"control_step": total_steps, "done": bool(dones[0]),
                              **{key: value[0].cpu().tolist() for key, value in sample.items()}})

            if first_info_keys is None and isinstance(infos, dict):
                first_info_keys = sorted(str(key) for key in infos.keys())

            timeout_value = None
            if isinstance(infos, dict):
                # 兼容 time_outs/timeouts 两种键；缺失时按非超时处理，因此 fall_or_early 不保证全部是真正摔倒。
                timeout_value = infos.get("time_outs", infos.get("timeouts"))
            timeout_mask = _as_bool_tensor(timeout_value, device)
            if timeout_mask is None:
                timeout_mask = torch.zeros_like(dones)

            # 【结束回合才入总表】nonzero 取 done 环境编号；这些编号对应不同机器人的独立回合。
            ended = torch.nonzero(dones, as_tuple=False).flatten().tolist()
            for env_id in ended:
                if completed >= args_cli.episodes:
                    break
                hit = bool(episode_hit[env_id].item())
                geom_hit = bool(episode_geom_hit[env_id].item())
                timed_out = bool(timeout_mask[env_id].item())
                # early_termination = 非超时 done；日志名带 fall，但这里只能确认提前终止，不能单凭它证明摔倒。
                early_termination = not timed_out
                min_distance = float(episode_min_dist[env_id].item())
                max_speed = float(episode_max_speed[env_id].item())
                max_vel_proj = float(episode_max_vel_proj[env_id].item())
                episode_results.append({"env_id": env_id, "on_time_hit": hit, "geom_hit": geom_hit,
                                        "window_steps": int(episode_window_steps[env_id]),
                                        "elapsed_at_done": float(sample["elapsed"][env_id]),
                                        "commands_in_episode": int(sample["command_counter"][env_id]),
                                        "min_distance_m": min_distance, "timeout": timed_out})
                completed += 1
                successes += int(hit)
                falls += int(early_termination)
                timeouts += int(timed_out)
                hit_then_fell += int(hit and early_termination)
                geom_hit_episodes += int(geom_hit)
                min_distance_sum += min_distance
                min_distance_best = min(min_distance_best, min_distance)
                max_speed_sum += max_speed
                max_vel_proj_sum += max_vel_proj
                if completed % max(1, args_cli.num_envs) == 0 or completed == args_cli.episodes:
                    print(
                        f"[EVAL] episodes={completed}/{args_cli.episodes} "
                        f"hit={successes} fall_or_early={falls} timeout={timeouts}"
                    )

            # 仅清零已经 done 的环境台账；其他环境的回合跨下一次循环继续累计。
            episode_hit[dones] = False
            episode_geom_hit[dones] = False
            episode_min_dist[dones] = float("inf")
            episode_max_speed[dones] = 0.0
            episode_max_vel_proj[dones] = -float("inf")
            episode_window_steps[dones] = 0

        elapsed = time.time() - started
        stopped_by_limit = completed < args_cli.episodes
        # 【输出指标】成功率=成功回合数/完成回合数；未完成目标时 stopped_by_step_limit 为真。
        # definition 记录指标具体定义；on_time_hit 同时要求位置、朝向速度和时间窗，区别于同名奖励函数。
        result = {
            "checkpoint": resume_path,
            "algorithm_class": type(runner.alg).__name__,
            "task": task_name,
            "seed": args_cli.seed,
            "num_envs": args_cli.num_envs,
            "episode_length_s": float(env_cfg.episode_length_s),
            "control_dt_s": float(env.unwrapped.step_dt),
            "max_episode_steps": int(env.unwrapped.max_episode_length),
            "requested_episodes": args_cli.episodes,
            "completed_episodes": completed,
            "simulation_steps": total_steps,
            "elapsed_seconds": round(elapsed, 3),
            "hit_successes": successes,
            "hit_success_rate": successes / completed if completed else None,
            "fall_or_early_termination": falls,
            "fall_or_early_termination_rate": falls / completed if completed else None,
            "timeouts": timeouts,
            "timeout_rate": timeouts / completed if completed else None,
            "hit_then_fell": hit_then_fell,
            "geom_hit_episodes": geom_hit_episodes,
            "geom_hit_rate": geom_hit_episodes / completed if completed else None,
            "mean_min_hand_distance_m": min_distance_sum / completed if completed else None,
            "best_min_hand_distance_m": min_distance_best if completed else None,
            "mean_max_hand_speed_mps": max_speed_sum / completed if completed else None,
            "mean_max_forward_hand_speed_mps": max_vel_proj_sum / completed if completed else None,
            "stopped_by_step_limit": stopped_by_limit,
            "info_keys": first_info_keys,
            "task_revision": "punch_target_clock_fix_20261021",
            "fixed_target_b": args_cli.fixed_target_b,
            "canonical_reset": args_cli.canonical_reset,
            "physics_dt": env.unwrapped.physics_dt,
            "control_dt": env.unwrapped.step_dt,
            "target_ranges_b": {name: getattr(command.cfg.ranges, name) for name in ("pos_x", "pos_y", "pos_z")},
            "initial_targets": initial_targets,
            "usd_reachability": reachability_results,
            "episodes_with_open_window": sum(row["window_steps"] > 0 for row in episode_results),
            "episode_results": episode_results,
            "terminal_measurements": "captured before automatic reset",
            "definition": {
                "success": "command.on_time_hit became true during the episode",
                "geom_hit": "command.geom_hit became true during the episode",
                "distance": "minimum Euclidean distance between selected hand and target",
                "hand_speed": "maximum norm of selected hand linear velocity",
                "forward_hand_speed": "maximum velocity projected toward the target",
                "fall_or_early_termination": "done is true while time_outs is false",
                "timeout": "done is true while time_outs is true",
            },
        }

        # 写 JSON 便于复查和对比检查点；没有完成回合时相关平均值为 None。
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
        with open(output_path.with_suffix(".trace.json"), "w", encoding="utf-8") as file:
            json.dump(trace, file, indent=2)

        print("[EVAL] completed")
        print(json.dumps(result, indent=2))
        print(f"[EVAL] result_file={output_path}")
    except BaseException:
        # 先打印异常，再关闭 Kit；快速关闭可能终止进程，不能等到关闭后才显示 traceback。
        print("[EVAL] FAILED before completion:", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        # Kit 快速关闭会使用自身的退出码；显式标记失败，避免异常被误报成退出码 0。
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
