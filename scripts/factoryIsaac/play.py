# 【中文学习注释｜服务器原文件】
# 播放已有检查点：构造同类环境/网络 → runner.load → act_inference → env.step。
# 同时导出部署文件；循环里不调用 loss.backward 或 Adam.step，不做训练。
# 讲解按代码段组织；新增注释不参与执行。
"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import pickle
import tqdm
from isaaclab import __version__ as omni_isaac_lab_version
from isaaclab.app import AppLauncher

# local imports
import argtool as rsl_arg_cli  # isort: skip

# add argparse arguments
# 【命令行】--target 是检查点路径；--length 是播放控制步上限；--num_envs 是同时播放的机器人环境数。
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
if omni_isaac_lab_version < "0.21.0":
    parser.add_argument("--cpu", action="store_true", default=False, help="Use CPU pipeline.")
parser.add_argument("--target", type=str, default=None, help="If use, direct point to the target ckpt")

parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
# parser.add_argument("--run", type=str, default=".*", help="Name of the run.")
# parser.add_argument("--ckpt", type=str, default=".*", help="Name of the ckpt.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during playing.")
parser.add_argument("--length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--rldevice", type=str, default="cuda:0", help="Device for rl")

parser.add_argument("--collect", action="store_true", default=False, help="Record data during playing.")
parser.add_argument("--web", action="store_true", default=False, help="Web videos during playing.")
parser.add_argument("--local", action="store_true", default=False, help="Using asset in local buffer")

parser.add_argument("--determine",action="store_true", default=False, help="Clear reset terms" )

# append RSL-RL cli arguments
rsl_arg_cli.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# always enable cameras to record video
# 录像或 web 模式请求摄像头；仿真应用必须先启动，再导入依赖运行中应用的仿真模块。
if args_cli.video or args_cli.web:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import gymnasium as gym
import os
import torch

import amp_tasks
# import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab.utils.dict import print_dict

# Import extensions to set up environment tasks
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from rsl_rl_amp.runners import OnPolicyRunner
from beyondAMP.isaaclab.rsl_rl.exporter import export_policy_as_jit, export_policy_as_onnx

# 【函数总览 main】输入来自 args_cli；读取配置/检查点，导出策略并循环播放，最终关闭环境。
# 【导出】pth 保存完整 Python 网络对象；ONNX/JIT 是部署计算图。此处只导出策略，不导出 AMP 训练循环。
def main():
    """Play with RSL-RL agent. base branch"""
    task_name = args_cli.task
    # 【定位检查点】先确定 run_path，再按 --task 决定从旧 pickle 还是任务注册表恢复配置。
    if args_cli.target is None:
        raise ValueError("Please using the target specified way.")
    else:
        resume_path = os.path.abspath(args_cli.target)
        log_root_path = os.path.dirname(os.path.dirname(resume_path))
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        log_dir = os.path.dirname(resume_path)
        run_path = os.path.dirname(resume_path)
    
    # --collect 额外逐步写数据；这不等于专家动作生成或训练。
    if args_cli.collect:
        sample_dir = os.path.join(run_path, "samples")
        os.makedirs(sample_dir, exist_ok=True)
        output_file = os.path.join(sample_dir, "total_data.pkl")
    
    # 【恢复配置】未指定 task 时读取当次训练的 args/env/agent.pkl；指定时重新使用当前注册的配置。
    if task_name is None:
        assert os.path.exists(os.path.join(run_path, "params", "args.pkl")), "No task specified."
        with open(os.path.join(run_path, "params", "args.pkl"), "rb") as f:
            args_old = pickle.load(f)
        task_name = args_old.task

        with open(os.path.join(run_path, "params", "env.pkl"), "rb") as f:
            env_cfg = pickle.load(f)
            
        with open(os.path.join(run_path, "params", "agent.pkl"), "rb") as f:
            agent_cfg = pickle.load(f)
    else:
        env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
        agent_cfg = rsl_arg_cli.parse_rsl_rl_cfg(task_name, args_cli, None)

    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    # 【播放可视化】打开目标球标记；这是服务器原有播放改动，本次只添加说明。
    if hasattr(env_cfg.commands, "punch_command"):
        # Replay-only visualization: keep training behavior unchanged.
        env_cfg.commands.punch_command.debug_vis = True
        from isaaclab.markers.config import SPHERE_MARKER_CFG

        target_marker_cfg = SPHERE_MARKER_CFG.replace(
            prim_path="/Visuals/Command/punch_target"
        )
        target_marker_cfg.markers["sphere"].radius = 0.08
        env_cfg.commands.punch_command.goal_pose_visualizer_cfg = target_marker_cfg
        # 回放时缩小手部坐标轴，避免遮住目标和身体。
        env_cfg.commands.punch_command.current_pose_visualizer_cfg.markers["frame"].scale = (0.15, 0.15, 0.15)

    from isaaclab.envs.common import ViewerCfg
    
    
    # 相机 eye/lookat 是观察视角；env_index 选择跟随哪一个环境，和训练小批编号无关。
    env_cfg.viewer = ViewerCfg(
        eye = (2.3, 2.3, 1.8),
        # eye = (0.0, 0.0, 10.0),
        # asset_root 会加上基座位置；对准基座附近以显示全身。
        lookat = (0.0, 0.0, 0.0),
        env_index = 20,
        origin_type = "asset_root",
        # origin_type = "env",
        asset_name = "robot",
    )
    
    env_cfg.curriculum = None
    # if args_cli.determine:
    #     set_determine_reset(env_cfg)
    
    # env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.3, 0.8)
    # env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    # env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    
    # env_cfg.commands.base_velocity.debug_vis = False
    # env_cfg.scene.height_scanner.debug_vis = False

    # 覆盖并行环境数，并把相机环境编号限制到有效范围。
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
        if hasattr(env_cfg, "viewer") and hasattr(env_cfg.viewer, "env_index"):
            env_cfg.viewer.env_index = min(env_cfg.viewer.env_index, env_cfg.scene.num_envs - 1)

    # 【创建和包装】录像需要 rgb_array；prepare_wrapper 与训练入口共用同一套环境适配逻辑。
    render_mode = "rgb_array" if args_cli.video or args_cli.web else None
    # create isaac environment
    env = gym.make(task_name, cfg=env_cfg, render_mode=render_mode)
    
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.length if args_cli.length > 0 else 0,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        # print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.rldevice

    env, func_runner, learn_cfg = rsl_arg_cli.prepare_wrapper(env, args_cli, agent_cfg)

    # runner 仍要创建网络结构，之后 load 才把检查点中的权重数值写进去。
    runner:OnPolicyRunner = func_runner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    runner.load(resume_path)
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    # obtain the trained policy for inference
    # get_inference_policy 返回绑定方法 act_inference；policy(obs) 因而直接输出 actor 的均值动作。
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # reset environment
    obs = env.get_observations()

    # export policy
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    os.makedirs(export_model_dir, exist_ok=True)
    torch.save(runner.alg.actor_critic, os.path.join(export_model_dir, "policy.pth"))
    export_policy_as_onnx(runner.alg.actor_critic, export_model_dir, filename="policy.onnx")
    export_policy_as_jit(runner.alg.actor_critic, None, export_model_dir, filename="policy.pt")
    # export_policy_as_jit(runner.alg.policy, runner.alg.policy.actor_obs_normalizer, export_model_dir, filename="policy.pt")

    print(f"[INFO]: Saving policy to: {export_model_dir}")

    pbar = tqdm.tqdm(range(args_cli.length)) if args_cli.length>0  else tqdm.tqdm()
    
    step = 0
    try:
        # simulate environment
        # 【每个控制步】读取当前观测 → 算动作 → 推进环境 → 接收下一观测；不收集 PPO 训练表。
        while simulation_app.is_running():
            # run everything in inference mode
            # inference_mode 关闭本段自动求导记录；eval 模式和关闭求导是两种不同设置。
            with torch.inference_mode():
                # agent stepping
                actions = policy(obs)
                # env stepping
                # not_amp=True 走 wrapper 的四项返回接口，跳过供 AMP runner 使用的七项接口。
                obs, rewards, dones, infos = env.step(actions, not_amp=True)

            step += 1
            pbar.update() 
            if args_cli.collect:
                # trans = [obs.data, actions.data, rewards.data, dones.data, ppo_runner.alg.actor_critic.laction.data]
                # 写入的是 step 返回后的 obs 和刚才执行的 actions；不要把它当作已对齐的完整 (s_t,a_t,s_{t+1})。
                trans = [obs.data, actions.data, rewards.data, dones.data]
                with open(output_file, 'ab') as f:
                    pickle.dump(trans, f)
            # 当前条件是 length < step，严格大于才停；理解边界时按源码，不把它说成恰好 length 次。
            if args_cli.length > 0 and args_cli.length < step:
                break

    except KeyboardInterrupt:
        pass

    # close the simulator
    # 关闭环境，入口末尾再关闭仿真应用；保存视频等资源的清理在相应包装器中完成。
    env.close()


if __name__ == "__main__":
    # run the main execution
    main()
    # close sim app
    simulation_app.close()
