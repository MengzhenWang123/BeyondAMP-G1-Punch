# 【中文学习注释｜服务器原文件】
# Isaac Lab 训练入口。命令行 → argtool 加载配置 → gym.make 创建环境 → AMPEnvWrapper → runner.learn。
# 先读本文件，再读 amp_on_policy_runner.py；物理奖励不在入口计算。
# 讲解按代码段组织；新增注释不参与执行。
# 【准备工具】argparse 负责把命令行文字解析成 Python 对象；例如 --seed 42 变成 args_cli.seed=42。
import argparse
from pathlib import Path
# os 提供路径拼接等系统工具；这里还没有创建环境、网络或仿真程序。
import os
# 导入 Isaac Lab 的版本字符串，并给它起别名；as 表示换一个当前文件使用的名字。
from importlib.metadata import version
omni_isaac_lab_version=version('isaaclab')
# assert 是运行时检查：条件为假就报错。这里直接比较版本字符串，不能等同于严格的语义版本比较。
assert omni_isaac_lab_version > "0.21.0"
# AppLauncher 负责启动仿真应用。先启动应用，再导入后面的仿真相关模块，是这个脚本的执行顺序。
from isaaclab.app import AppLauncher
# local imports
# 导入同目录 argtool.py，别名 rsl_arg_cli；配置加载、环境包装和 runner 选择都要跳到它看。
import argtool as rsl_arg_cli  # isort: skip

# add argparse arguments
# 【段落 1：声明命令行选项】创建解析器；add_argument 只登记选项规则，不执行训练。
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")

# --task：任务注册名称，make_cfgs 会用它查找环境配置和训练配置。type=str 表示按字符串读取。
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
# --alg：登记算法名称选项，默认 PPO；真正创建哪种算法要继续追训练配置的 class_name，不能仅凭此默认值判断。
parser.add_argument("--alg", type=str, default="PPO", help="Name of the algorithm.")
# --cfg：登记配置对象选项；当前 make_cfgs 主线并未直接读取这个字段，不能认为声明选项就已经启用某功能。
parser.add_argument("--cfg", type=str, default=None, help="Directly using the target cfg object.")
# --num_envs：并行环境数量 N。N=2048 表示同时训练 2048 个机器人环境，不是训练 2048 个回合。
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--max_iterations", type=int, default=None, help="Number of training iterations in this run")
# 可选覆盖模型保存间隔；不传时沿用任务配置。每 100 个训练轮次保存一次可减少崩溃丢失的进度。
parser.add_argument("--save_interval", type=int, default=None, help="Save a checkpoint every N training iterations")
parser.add_argument("--reset_optimizer", action="store_true", help="Resume network weights with a fresh optimizer")
# --seed：随机种子；相同种子有助于复现，但不能保证所有 GPU/仿真计算都严格确定。
parser.add_argument("--seed", type=int, default=42, help="Seed used for the environment")
# --replicate：登记旧实验目录选项；本 main 调用 make_cfgs 而不是 load_cfgs，不能据此认为已经恢复了旧实验。
parser.add_argument("--replicate", type=str, default=None, help="Replicate old experiment with same configuration.")

# --rldevice 指神经网络计算设备；与 AppLauncher 的 --device（此脚本用于仿真设备）是不同设置。
parser.add_argument("--rldevice", type=str, default="cuda:0", help="Device for rl")
# action="store_true"：命令行出现 --video 时为 True；不出现时为 False。
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
# 录像片段的控制步长度，默认 200。注意下方录像字典实际使用 args_cli.length，存在字段名不一致的核查点。
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
# 每隔多少个环境调用步触发一次录像；不是 PPO 的学习遍数或模型保存间隔。
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
# 登记 --local 布尔选项；此脚本主线没有直接使用它，是否生效应追其他配置逻辑。
parser.add_argument("--local", action="store_true", default=False, help="Using asset in local buffer")

# append RSL-RL cli arguments
# 跳到 argtool.add_rsl_rl_args：补充 --resume、--checkpoint、实验名和日志设置等选项。
rsl_arg_cli.add_rsl_rl_args(parser)
# append AppLauncher cli args
# 补充仿真应用需要的命令行参数，例如设备、无界面运行等；具体规则由 Isaac Lab 提供。
AppLauncher.add_app_launcher_args(parser)
# 真正读取命令行，返回 Namespace 对象 args_cli；之后用 args_cli.task 等属性访问选项。
args_cli = parser.parse_args()
if args_cli.max_iterations is not None and args_cli.max_iterations <= 0:
    parser.error("--max_iterations must be positive")
if args_cli.save_interval is not None and args_cli.save_interval <= 0:
    parser.error("--save_interval must be positive")
# 与已验证评估入口使用相同的本地地面资产，避免训练启动依赖外网。
local_asset_root = Path(__file__).resolve().parents[2] / "assets" / "isaac" / "5.1"
local_ground = local_asset_root / "Isaac" / "Environments" / "Grid" / "default_environment.usd"
if not local_ground.is_file():
    raise FileNotFoundError(f"Missing local ground asset: {local_ground}")
args_cli.kit_args += f" --/persistent/isaac/asset_root/cloud={local_asset_root}"

# launch omniverse app
# 【段落 2：启动仿真应用】调用类创建 AppLauncher 对象；从这里开始涉及实际仿真运行环境。
# 单卡训练必须同时关闭 Kit 的多 GPU 和自动启用；仅指定 --device 不能限制占卡数量。
# CUDA_VISIBLE_DEVICES 应在启动 Python 前设置；--device 使用可见 CUDA 设备中的编号。
# 渲染设备的物理编号可由 --kit_args 的 /renderer/activeGpu 单独指定；不修改共享安装。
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
    raise RuntimeError("Single-GPU Kit settings did not take effect; training was not started")

# 原作者的说明字符串，没有赋给变量；放在这里不会调用任何训练逻辑。
"""Rest everything follows."""

# gymnasium 用于按任务名创建环境；as gym 是给模块取短名字。
import gymnasium as gym
# 重复导入 os；Python 会复用已导入模块，不会因此再启动一次环境。
import os
# PyTorch 提供张量（多维数字数组）、神经网络和自动求导功能。
import torch
# 导入日期时间类；本文件后续未直接使用，日志目录时间戳在 argtool 中生成。
from datetime import datetime

# 允许 CUDA 矩阵乘法使用 TF32（硬件支持时）；这是计算精度/性能设置，不是学习率。
torch.backends.cuda.matmul.allow_tf32 = True
# 允许 cuDNN 使用 TF32；是否实际使用取决于硬件和运算类型。
torch.backends.cudnn.allow_tf32 = True
# 不强制 cuDNN 使用确定性算法，因此相同种子不意味着逐位相同结果。
torch.backends.cudnn.deterministic = False
# 关闭 cuDNN 的 benchmark 算法搜索；不代表关闭神经网络训练。
torch.backends.cudnn.benchmark = False

# parse_env_cfg 用于从任务注册表解析环境配置；get_checkpoint_path 在本文件实际恢复分支中未被调用。
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
# 导入格式化打印字典的工具，用于显示录像设置。
from isaaclab.utils.dict import print_dict
# 导入 YAML 保存工具：把配置写成人可读文件，便于复现实验。
from isaaclab.utils.io import dump_yaml

# 导入任务包，执行其中的任务注册逻辑；这样 gym.make 才能识别相应任务名。
import amp_tasks

# 导入 AMP runner 类；下方的类型标注使用它，但真正构造的 runner 仍由 func_runner 决定。
from rsl_rl_amp.runners.amp_on_policy_runner import AMPOnPolicyRunner

# 【函数总览 main：把配置、环境和训练组织器接起来】
# 输入：前面已经解析好的 args_cli；输出：无显式返回值。
# 顺序：加载配置 → 创建环境 → 包装环境 → 创建 runner → 可选恢复 → 保存配置 → learn → 关闭环境。
# main 本身不写 PPO 损失；采样组织看 runner，网络更新看 AMPPPO。
def main():
    # 【段落 3：获取四项配置结果】多变量赋值按返回顺序接收，不是创建四份同样的数据。
    # 跳到 argtool.make_cfgs：parse_env_cfg 创建 env_cfg；parse_rsl_rl_cfg 从注册信息取得 agent_cfg。
    # task_name 是环境名；env_cfg 管物理仿真/观测/奖励；agent_cfg 管网络/PPO/AMP；log_dir 是日志路径。
    task_name, env_cfg, agent_cfg, log_dir = rsl_arg_cli.make_cfgs(args_cli, parse_env_cfg, None)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.save_interval is not None:
        agent_cfg.save_interval = args_cli.save_interval
        
    # env_cfg.scene.terrain.terrain_generator.num_cols = 2
    # 设置仿真设备，例如 cuda:0；这是写配置属性，此时还没用 gym.make 创建环境。
    env_cfg.sim.device = args_cli.device
    # 把随机种子写入环境配置，供环境创建/重置时使用。
    env_cfg.seed = args_cli.seed
    if hasattr(env_cfg.commands,'punch_command'):
        assert torch.cuda.device_count()==1 and agent_cfg.num_steps_per_env==24
        assert args_cli.resume and not args_cli.reset_optimizer and 0<args_cli.max_iterations<=2500
        env_cfg.commands.punch_command.train_course=False
        env_cfg.events.reset_robot_joints.params["ready_fraction"]=.7
    # create isaac environment
    # 【段落 4：创建真实环境对象】gym.make 根据任务注册名调用环境构造器，把 env_cfg 传入。
    # 三元表达式 A if 条件 else B：录像开启时请求 rgb_array 图像，否则不请求该渲染模式。
    # 环境将负责执行动作、推进物理仿真、计算任务奖励和 done；这些不在 AMPPPO.act 内完成。
    env = gym.make(task_name, cfg=env_cfg, 
                   render_mode="rgb_array" if args_cli.video else None)
    
    # wrap for video recording
    # 仅录像开关为 True 时进入分支；if 下面缩进的语句属于这一分支。
    if args_cli.video:
        # 录像设置字典：video_folder 是输出目录；lambda step 是一个接收步数的匿名函数。
        # step % interval == 0 表示步数整除录像间隔时触发。
        # 【原源码核查点】这里取 args_cli.length，而本文件声明的是 --video_length；需核对依赖是否另行声明 length。
        # 本次注释保留原语句，不把这个字段差异悄悄改掉。
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.length,
            "disable_logger": True,
        }
        # print 把文字显示到终端；不会改动环境状态。
        print("[INFO] Recording videos during training.")
        # 打印录像字典，nesting=4 指显示格式的嵌套缩进。
        print_dict(video_kwargs, nesting=4)
        # 给原环境套上 RecordVideo 包装器；之后通过包装后的 env 调用 step 时可记录视频。** 展开字典为关键字参数。
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # 把同一个种子写入训练配置；与环境种子分别保存。
    agent_cfg.seed = args_cli.seed
    # 设置神经网络训练设备；由 --rldevice 指定，不是上一行 env_cfg.sim.device 的自动别名。
    agent_cfg.device = args_cli.rldevice
    
    # 【段落 5：适配环境接口】跳到 argtool.prepare_wrapper：创建 AMPEnvWrapper，准备专家运动数据集。
    # 返回 env（包装后的环境）、func_runner（runner 类/可调用对象）、learn_cfg（learn 的参数字典）。
    # 包装器把 Isaac Lab 的返回值整理成 runner 需要的形式，还提供 get_amp_observations。
    env, func_runner, learn_cfg = rsl_arg_cli.prepare_wrapper(env, args_cli, agent_cfg)
    # 调用 func_runner 创建训练组织器，通常进入 AMPOnPolicyRunner.__init__。
    # agent_cfg.to_dict() 把配置对象转为字典；runner 再从 policy/algorithm 等键取设置。
    # runner: AMPOnPolicyRunner 中的冒号只是类型提示，不会强制 func_runner 必须构造此类。
    runner: AMPOnPolicyRunner = func_runner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    
    # save resume path before creating a new log_dir
    # 【段落 6：可选恢复】命令行启用 --resume 时，才从检查点加载之前的参数。
    if args_cli.resume:
        # get path to previous checkpoint
        # 这里直接使用 --checkpoint 提供的路径；没有实际调用下方注释掉的 get_checkpoint_path。
        resume_path = args_cli.checkpoint
        # get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        # f"...{变量}..." 把实际检查点路径填入打印文字。
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        # 跳到 runner.load：恢复 actor/critic、判别器、归一化器，并按选项恢复 Adam 状态。
        runner.load(resume_path, load_optimizer=not args_cli.reset_optimizer)

    # dump the configuration into log-directory
    # 【段落 7：保存本次配置】写环境 YAML，包含观测、奖励、仿真等设置；不是模型参数文件。
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    # 写训练 YAML，包含网络结构、PPO 设置和 AMP 设置。
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    # vars(args_cli) 取得命令行对象的属性字典，保存为 args.yaml。
    dump_yaml(os.path.join(log_dir, "params", "args.yaml"), vars(args_cli))
    # 再用 pickle 保存环境配置对象；与 YAML 的人可读形式不同。
    rsl_arg_cli.dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    # 保存训练配置对象为 agent.pkl，供项目中的配置恢复工具使用。
    rsl_arg_cli.dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)
    # 保存命令行对象为 args.pkl；这不是保存 rollout 数据。
    rsl_arg_cli.dump_pickle(os.path.join(log_dir, "params", "args.pkl"), args_cli)

    # run training
    # 【段落 8：开始训练】**learn_cfg 把字典键值展开成参数。
    # 例如 {"num_learning_iterations":100,"init_at_random_ep_len":True} 等价于显式传这两个参数。
    # 下一跳：amp_on_policy_runner.py 的 learn()；它才开始 rollout 采样与网络更新循环。
    runner.learn(**learn_cfg)

    # close the simulator
    # learn 返回后关闭环境并释放环境相关资源；如果之前抛出异常，本代码没有 finally 保证走到这里。
    env.close()


# 仅用 python 直接运行此文件时进入该分支；导入模块时不进入。但前面的顶层启动代码仍会在导入时执行。
if __name__ == "__main__":
    # run the main execution
    # 调用 main，顺序执行上面的环境创建和训练流程。
    main()
    # close sim app
    # main 正常结束后关闭仿真应用；env.close 和 simulation_app.close 关闭的对象层次不同。
    simulation_app.close()

