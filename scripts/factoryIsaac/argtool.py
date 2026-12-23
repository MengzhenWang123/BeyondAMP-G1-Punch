# 【中文学习注释｜服务器原文件】
# 入口脚本共用的接线工具：命令行覆盖配置、构造日志目录、包装环境、选择 runner。
# 配置对象只是说明怎么创建环境/网络；make_cfgs 不会执行 PPO 更新。
# 讲解按代码段组织；新增注释不参与执行。
# 推迟类型注解的求值；TYPE_CHECKING 分支里的类型仅服务编辑器，不必在运行时导入。
from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

# 【函数总览 add_rsl_rl_args】输入 argparse 解析器；登记实验名、恢复路径和日志选项；原地修改解析器，无显式返回值。
def add_rsl_rl_args(parser: argparse.ArgumentParser):
    """Add RSL-RL arguments to the parser.

    Args:
        parser: The parser to add the arguments to.
    """
    # create a new argument group
    # 【登记参数】add_argument_group 只把选项归组显示；命令行真正读取发生在入口的 parse_args。
    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")
    # -- experiment arguments
    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    # -- load arguments
    arg_group.add_argument("--resume", action="store_true", help="Whether to resume from a checkpoint.")
    # arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger", type=str, default=None, choices={"wandb", "tensorboard", "neptune"}, help="Logger module to use."
    )
    arg_group.add_argument(
        "--log_project_name", type=str, default=None, help="Name of the logging project when using wandb or neptune."
    )


# 【函数总览 parse_rsl_rl_cfg】按任务注册信息获得训练配置，再用命令行覆盖；返回训练配置对象，供 runner 构造时读取。
def parse_rsl_rl_cfg(task_name: str, args_cli: argparse.Namespace, rsl_rl_cfg=None) -> RslRlOnPolicyRunnerCfg:
    """Parse configuration for RSL-RL agent based on inputs.

    Args:
        task_name: The name of the environment.
        args_cli: The command line arguments.

    Returns:
        The parsed configuration for RSL-RL agent based on inputs.
    """
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    if rsl_rl_cfg is None:
        # load the default configuration
        # task_name 来自 --task；查询任务注册时的 rsl_rl_cfg_entry_point，得到具体训练配置对象。
        rsl_rl_cfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")

    # override the default configuration with CLI arguments
    # 【覆盖配置】只对提供了值的选项写属性；例如 --seed 42 覆盖默认种子。不是复制整个配置类。
    if args_cli.seed is not None:
        rsl_rl_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        rsl_rl_cfg.resume = args_cli.resume
    # if args_cli.load_run is not None:
    #     rsl_rl_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        rsl_rl_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.run_name is not None:
        rsl_rl_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        rsl_rl_cfg.logger = args_cli.logger
    # set the project name for wandb and neptune
    # wandb/neptune 的项目名称只在相应 logger 下覆盖；具体 runner 是否支持该 logger 还要看其实现。
    if rsl_rl_cfg.logger in {"wandb", "neptune"} and args_cli.log_project_name:
        rsl_rl_cfg.wandb_project = args_cli.log_project_name
        rsl_rl_cfg.neptune_project = args_cli.log_project_name

    return rsl_rl_cfg

import yaml
import os
from datetime import datetime
import pickle

# 【函数总览 update_object_from_dict】把字典逐层写入已有对象；不认识的字段只打印警告；返回原对象引用。
def update_object_from_dict(obj, data):
    # data.items() 逐个取出键和值；嵌套字典递归修改已有子对象，普通值用 setattr 写属性。
    for key, value in data.items():
        if hasattr(obj, key):
            if isinstance(value, dict):
                nested_obj = getattr(obj, key)
                update_object_from_dict(nested_obj, value)
            else:
                setattr(obj, key, value)
        else:
            print(f"Warning: Object has no attribute '{key}'")
    return obj

# 【函数总览 update_object_from_yaml】输入已有对象和 YAML 路径；读字典后调用上一函数；返回更新后的对象。
def update_object_from_yaml(obj, file_path:str):
    # with 管理文件关闭；safe_load 读出字典，然后递归写回传入的同一个配置对象。
    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)
        obj = update_object_from_dict(obj, data)
    return obj

# 【函数总览 make_cfgs】输入命令行和环境配置解析函数；返回任务名、环境配置、训练配置、日志路径四项。
def make_cfgs(args_cli, parse_env_cfg, runner_cfg=None):
    """Train with RSL-RL agent."""

    task_name = args_cli.task

    # 【加载两类配置】环境配置控制仿真/动作/奖励；训练配置控制网络/PPO/AMP，两者职责不同。
    env_cfg = parse_env_cfg(task_name, device=args_cli.device, num_envs=args_cli.num_envs)

    agent_cfg: RslRlOnPolicyRunnerCfg = parse_rsl_rl_cfg(task_name, args_cli, runner_cfg)

    # specify directory for logging experiments
    # 【日志路径】join 拼接目录，abspath 转绝对路径；时间戳区分不同实验运行。此处未启动训练。
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    agent_cfg.seed = args_cli.seed

    return task_name, env_cfg, agent_cfg, log_dir

# 【函数总览 load_cfgs】从旧运行目录读 args/env/agent 的 pickle；可覆盖 agent YAML；返回四项供入口复用。
def load_cfgs(args_cli, modified=False):
    """
    Note that if modified, this will update the saved pickle file.
    """
    # 【复用旧实验】args.pkl 查任务名；env.pkl/agent.pkl 保存的是 Python 配置对象，不是 actor 参数。
    task_dir = args_cli.replicate
    task_dir = os.path.abspath(task_dir)
    log_root_path = os.path.dirname(task_dir)
    with open(os.path.join(task_dir, "params", "args.pkl"), "rb") as f:
        args_old = pickle.load(f)
        task_name = args_old.task

    with open(os.path.join(task_dir, "params", "env.pkl"), "rb") as f:
        env_cfg = pickle.load(f)
        # Do not modify the env, env file will have function handles.
        # if modified: env_cfg = update_object_from_yaml(env_cfg, os.path.join(task_dir, "params", "env.yaml"))

    with open(os.path.join(task_dir, "params", "agent.pkl"), "rb") as f:
        agent_cfg: RslRlOnPolicyRunnerCfg = pickle.load(f)
        # modified=True 才用 YAML 覆盖 agent 配置；当前代码没有把覆盖后的对象再次 pickle 写回。
        if modified: agent_cfg = update_object_from_yaml(agent_cfg, os.path.join(task_dir, "params", "agent.yaml"))

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    return task_name, env_cfg, agent_cfg, log_dir


# 【函数总览 prepare_wrapper】输入 gym 环境和训练配置；返回包装环境、runner 构造类、learn 参数字典。
def prepare_wrapper(env, args_cli, agent_cfg) -> Tuple[RslRlVecEnvWrapper, callable, dict]:
    print("Using main branch.")
    from beyondAMP.isaaclab.rsl_rl import AMPEnvWrapper

    # 【关键连接】motion_dataset 传配置时由 AMPEnvWrapper 创建 WeightedMotionDataset；None 表示无专家数据。
    env = AMPEnvWrapper(env, motion_dataset=getattr(agent_cfg, "amp_data", None))
    # learn_cfg 是关键字参数字典。**learn_cfg 会展开为 learn(num_learning_iterations=..., init_at_random_ep_len=True)。
    learn_cfg = {
        "num_learning_iterations": agent_cfg.max_iterations,
        "init_at_random_ep_len": True
    }
    
    # runner_type 可能直接是类，也可能是字符串；callable 判断能否调用，eval 在当前命名空间解析字符串。
    if hasattr(agent_cfg, "runner_type"):
        func_runner = agent_cfg.runner_type
        if not callable(func_runner):
            func_runner = eval(func_runner)
    else:
        # 没有 runner_type 时走普通 OnPolicyRunner；不是所有任务都自动使用 AMPOnPolicyRunner。
        from rsl_rl_amp.runners import OnPolicyRunner
        func_runner = OnPolicyRunner

    return env, func_runner, learn_cfg


# 【函数总览 dump_pickle】输入路径和对象；把配置/命令行等写入文件，便于播放脚本复用。
def dump_pickle(fpath, obj):
    with open(fpath, "wb") as f:
        # pickle.dump 序列化对象到已打开文件；和保存神经网络 state_dict 是不同的持久化用途。
        pickle.dump(obj, f)        

