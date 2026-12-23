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
from importlib.metadata import version
omni_isaac_lab_version=version('isaaclab')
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
@torch.inference_mode()
def main():
    # 【恢复策略】检查检查点文件存在；从任务注册表获取同任务的环境与网络配置。
    resume_path = os.path.abspath(args_cli.target)
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(resume_path)

    task_name = args_cli.task
    env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
    agent_cfg = rsl_arg_cli.parse_rsl_rl_cfg(task_name, args_cli, None)

    env_cfg.sim.device = args_cli.device
    env_cfg.commands.punch_command.hit_check.pos_eps = .03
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
        runner.load(resume_path,load_optimizer=False)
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
            env.unwrapped.reset(seed=eval_seed)
            obs = env.get_observations()
            print("[EVAL] USD reachability check passed", flush=True)

        import numpy as np
        from isaaclab.utils.math import quat_apply,quat_apply_inverse
        robot=command.robot
        assert not command.cfg.train_course and command.cfg.hit_check.pos_eps==0.03 and torch.cuda.device_count()==1
        feet=[robot.body_names.index(k+'_ankle_roll_link') for k in ['left','right']]
        torso=robot.body_names.index('torso_link')
        # Record 3/4/5 cm for each physics tick under identical conditions.
        geometry = command._geometry
        sample = command._sample_physics
        hits = torch.zeros(num_envs,3,dtype=torch.bool,device=device)
        radii = torch.tensor([.03,.04,.05],device=device)
        frames=[]
        def measure(substep):
            sample(substep)
            ticks=(command._env.common_step_counter-command._sampled_at_step)*4+substep
            d=command.target_pos_w-command.hand_pos_w
            length=d.norm(dim=-1)
            v=(command.hand_lin_vel_w*(d/length.clamp_min(1e-6)[:,None])).sum(-1)
            frames.append(torch.stack([ticks.float(),length,v],1))
            eligible=(ticks>=60)&(ticks<=240)&(v>.5)
            hits.logical_or_((length[:,None]<radii)&eligible[:,None])
        command._sample_physics=measure
        def snap():
            command._refresh_time_flags();command._update_hit_info()
            delta=command.target_pos_w-command.hand_pos_w
            dist=delta.norm(dim=-1)
            speed=(command.hand_lin_vel_w*delta).sum(-1)/dist.clamp_min(1e-6)
            r=robot.data
            q=r.body_quat_w[:,torso]
            tilt=torch.acos((1-2*(q[:,1]**2+q[:,2]**2)).clamp(-1,1))*57.29578
            return torch.cat([torch.stack([dist,speed,command.is_expected_hit_time.float(),command.on_time_hit.float(),tilt,command.hand_lin_vel_w.norm(dim=1)],1),r.root_pos_w,r.root_quat_w,r.joint_pos,command.hand_pos_w,command.target_pos_w,r.body_pos_w[:,feet].flatten(1),quat_apply_inverse(r.body_quat_w[:,torso],command.hand_pos_w-r.body_pos_w[:,torso]),command._strict_step[:,None].float()],1)
        terminal={}
        orig=env.unwrapped.recorder_manager.record_pre_reset
        def pre(ids,*a,**kw):
            terminal['v']=snap()
            return orig(ids,*a,**kw)
        env.unwrapped.recorder_manager.record_pre_reset=pre
        print('MODEL_PHASE',resume_path,command._phase_mix,'ACTIVE_RADIUS',command.cfg.hit_check.pos_eps,flush=True)
        for mode,n in [('random',320),('grid',288)]:
            env.unwrapped.common_step_counter=0
            command._frame_step=-1
            if mode=='grid':
                em=env.unwrapped.event_manager
                em.get_term_cfg('reset_base').params['pose_range']={k:(0.,0.) for k in ('x','y','yaw')}
                em.get_term_cfg('reset_robot_joints').params.update(position_range=(1.,1.),velocity_range=(0.,0.))
            env.unwrapped.reset(seed=args_cli.seed)
            if mode=='grid':
                t=torch.tensor([[.4,y,z] for z in (.32,.21,.10) for y in (0.,-.12,-.24)],device=device).repeat(32,1)
                assert (robot.data.joint_pos[:n]-robot.data.joint_pos[0]).abs().max()<.001
                command._p_target_b[:n]=t
                command._p_target_w[:n]=quat_apply(robot.data.root_quat_w[:n],t)+robot.data.root_pos_w[:n]
                initial=t+command._noise(t)
                command._observed[:n]=initial;command._frames[:,:n]=initial[None]
            obs=env.get_observations()
            targets=command.target_pos_b.clone()
            records=[torch.cat([snap(),torch.zeros(num_envs,2,device=device)],1)]
            frames.clear()
            samples=[]
            for step in range(150):
                hits.zero_()
                terminal.clear()
                obs,_,done,infos=env.step(policy(obs),not_amp=True)
                samples.append(hits.clone())
                a=snap()
                if 'v' in terminal:a[done.bool()]=terminal['v'][done.bool()]
                records.append(torch.cat([a,done.float()[:,None],infos['time_outs'].float()[:,None]],1))
            a=torch.stack(records)[:,:n].cpu().numpy()
            assert np.isfinite(a).all() and a[:,:,-2].any(0).all()
            stop=a[:,:,-2].argmax(0)
            valid=np.arange(len(a))[:,None]<=stop
            strict=(a[:,:,57]>0)&valid
            coarse=(a[:,:,0]<.03)&(a[:,:,1]>.5)&(np.arange(151)[:,None]>=25)&(np.arange(151)[:,None]<=50)&valid
            fine=(a[:,:,3]>0)&valid
            assert not (coarse&~strict).any() and not (strict&~fine).any()
            paid=fine.any(0)
            events=torch.stack(samples).cpu().numpy()[:,:n,:]&valid[1:,:,None]
            assert np.array_equal(events[:,:,0],fine[1:])
            raw=torch.stack(frames).cpu().numpy()[:,:n,:]
            assert raw.shape==(600,n,3)
            tick,dist,vel=raw.transpose(2,0,1)
            assert (tick[np.repeat(valid[1:],4,axis=0)]==np.broadcast_to(np.arange(1,601)[:,None],tick.shape)[np.repeat(valid[1:],4,axis=0)]).all()
            for lo,hi in [(100,200),(60,240)]:
                check=((tick>=lo)&(tick<=hi)&(vel>.5)&np.repeat(valid[1:],4,axis=0))[:,:,None] & (dist[:,:,None]<np.array([.03,.04,.05],np.float32))
                out=check.any(0)
                print('WINDOW',mode,lo,hi,out.sum(0),flush=True)
                if lo==100: assert np.array_equal(out[:,0],strict.any(0))
                else: assert np.array_equal(out,events.any(0))
            counts=events.any(0).sum(0)
            print('PRECISION_3_4_5_CM',mode,n,counts.tolist(),flush=True)
            stable=paid & (stop==150)
            err=np.linalg.norm(a[126:,stable,54:57]-np.array(command.cfg.ready_fist_torso),axis=-1)
            print('FINAL_HAND_ERROR_CM',mode,np.median(err.mean(0))*100,flush=True)
            print('V3_SCORE',mode,n,'hit50',coarse.any(0).sum(),'strict200',strict.any(0).sum(),'wide200',paid.sum(),'early_term',(stop<150).sum(),'last_speed',np.median(a[126:,stable,5].mean(0)),'last_tilt',np.median(a[126:,stable,4].mean(0)),flush=True)
            if mode=='grid':print('V3_GRID',paid.reshape(-1,9).sum(0).tolist(),flush=True)
            np.savez_compressed(output_path.with_name(mode+'.npz'),a=a,raw=raw,hits345=events,targets=targets[:n].cpu().numpy(),names=robot.joint_names,limits=robot.data.joint_pos_limits[0].cpu().numpy(),seed=args_cli.seed)
            print('MOTION',mode,a.shape,paid.sum(),flush=True)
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
