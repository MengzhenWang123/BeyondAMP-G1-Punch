# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# 【中文学习注释｜服务器原文件】
# 训练库的配置字段定义；MISSING需要具体任务填值，带类型提示不等于运行时强制类型检查。
# 阅读本文件理解参数语义，再看G1 agents/amp_ppo_cfg.py取得当前实际数值。
# 部分通用字段本地runner/算法并未消费；注释明确区分“声明字段”和“已实现行为”。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

# from .rnd_cfg import RslRlRndCfg
# from .symmetry_cfg import RslRlSymmetryCfg

#########################
# Policy configurations #
#########################


# 【类总览 RslRlPpoActorCriticCfg】前馈策略/价值网络的配置模板。
@configclass
class RslRlPpoActorCriticCfg:
    """Configuration for the PPO actor-critic networks."""

    # 类名字符串，runner用它选择实现类；它不是模型权重文件名。
    class_name: str = "ActorCritic"
    """The policy class name. Default is ActorCritic."""

    # 动作探索σ的初始值；fixed_std=False时之后由Adam学习。
    init_noise_std: float = MISSING
    """The initial noise standard deviation for the policy."""

    # 配置保留的标准差表示选项；当前ActorCritic实现未读取此选项，不可只因字段存在就认为已启用。
    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    # actor各隐藏层的神经元数；最后的动作输出层由实现按num_actions添加。
    actor_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the actor network."""

    # critic隐藏层宽度；最后输出一个价值V。
    critic_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the critic network."""

    # Linear之间的非线性函数名字，如elu；不是最后动作分布的类型。
    activation: str = MISSING
    """The activation function for the actor and critic networks."""


# 【类总览 RslRlPpoActorCriticRecurrentCfg】RNN策略模板，需额外核对字段名与实现参数对应。
@configclass
class RslRlPpoActorCriticRecurrentCfg(RslRlPpoActorCriticCfg):
    """Configuration for the PPO actor-critic networks with recurrent layers."""

    # 类名字符串，runner用它选择实现类；它不是模型权重文件名。
    class_name: str = "ActorCriticRecurrent"
    """The policy class name. Default is ActorCriticRecurrent."""

    # 循环网络类型lstm/gru；当前主任务使用前馈ActorCritic，不走RNN。
    rnn_type: str = MISSING
    """The type of RNN to use. Either "lstm" or "gru"."""

    # 此配置叫rnn_hidden_dim，但ActorCriticRecurrent参数叫rnn_hidden_size；扩展RNN时须核对传参映射。
    rnn_hidden_dim: int = MISSING
    """The dimension of the RNN layers."""

    # 循环网络堆叠层数，与PPO学习遍数无关。
    rnn_num_layers: int = MISSING
    """The number of RNN layers."""


############################
# Algorithm configurations #
############################


# 【类总览 RslRlPpoAlgorithmCfg】PPO优化超参数模板；不是算法本身。
@configclass
class RslRlPpoAlgorithmCfg:
    """Configuration for the PPO algorithm."""

    # 类名字符串，runner用它选择实现类；它不是模型权重文件名。
    class_name: str = "PPO"
    """The algorithm class name. Default is PPO."""

    # 同一张新采样PPO表重复学几遍；5遍不是5回合，也不是重复执行5遍老师动作。
    num_learning_epochs: int = MISSING
    """The number of learning epochs per update."""

    # 每遍将PPO表分几小批；4批表示每批算loss/backward/step一次，便于内存和随机优化。
    num_mini_batches: int = MISSING
    """The number of mini-batches per update."""

    # Adam参数更新步长，例1e-3=0.001；不是仿真时间步。
    learning_rate: float = MISSING
    """The learning rate for the policy."""

    # fixed保持学习率；adaptive按新旧动作分布KL调步长。
    schedule: str = MISSING
    """The learning rate schedule."""

    # 折扣因子γ，控制较远未来奖励的权重；0.99表示向后每步再乘0.99。
    gamma: float = MISSING
    """The discount factor."""

    # GAE的λ，控制多步价值误差累计衰减；与γ共同作用。
    lam: float = MISSING
    """The lambda parameter for Generalized Advantage Estimation (GAE)."""

    # 总loss中负熵项权重，鼓励保留动作探索。
    entropy_coef: float = MISSING
    """The coefficient for the entropy loss."""

    # adaptive参考的策略分布KL尺度；不是奖励阈值或命中率。
    desired_kl: float = MISSING
    """The desired KL divergence."""

    # actor/critic参数梯度的整体L2长度上限；与PPO动作密度比裁剪不同。
    max_grad_norm: float = MISSING
    """The maximum gradient norm."""

    # critic价值误差在总loss中的权重。
    value_loss_coef: float = MISSING
    """The coefficient for the value loss."""

    # 是否比较普通价值误差与限制价值变化后的误差；详看AMPPPO.update。
    use_clipped_value_loss: bool = MISSING
    """Whether to use clipped value loss."""

    # PPO比例裁剪ε，0.2对应候选ratio限制[0.8,1.2]；并非硬限制所有策略参数只变20%。
    clip_param: float = MISSING
    """The clipping parameter for the policy."""

    # 本地PPO/AMPPPO构造器未使用此保留字段；当前优势在RolloutStorage里全表标准化。
    normalize_advantage_per_mini_batch: bool = False
    """Whether to normalize the advantage per mini-batch. Default is False.

    If True, the advantage is normalized over the mini-batches only.
    Otherwise, the advantage is normalized over the entire collected trajectories.
    """

    # symmetry_cfg: RslRlSymmetryCfg | None = None
    # """The symmetry configuration. Default is None, in which case symmetry is not used."""

    # rnd_cfg: RslRlRndCfg | None = None
    # """The configuration for the Random Network Distillation (RND) module. Default is None,
    # in which case RND is not used.
    # """


#########################
# Runner configurations #
#########################


# 【类总览 RslRlOnPolicyRunnerCfg】采样轮次、保存、日志、网络与算法的总配置模板。
@configclass
class RslRlOnPolicyRunnerCfg:
    """Configuration of the runner for on-policy algorithms."""

    # 随机种子；帮助复现，不保证并行GPU物理计算逐位相同。
    seed: int = 42
    """The seed for the experiment. Default is 42."""

    # 神经网络运算设备；入口的仿真设备可独立设置。
    device: str = "cuda:0"
    """The device for the rl-agent. Default is cuda:0."""

    # 每训练轮次每环境收集的控制步数T，主任务24；不是回合长度。
    num_steps_per_env: int = MISSING
    """The number of steps per environment per update."""

    # 训练组织轮次数；每轮含T步采样、目标计算和多小批更新。
    max_iterations: int = MISSING
    """The maximum number of iterations."""

    # 通用配置字段；当前runner无通用actor观测归一化路径，AMP有独立Normalizer，不能混同。
    empirical_normalization: bool = MISSING
    """Whether to use empirical normalization."""

    # actor/critic网络配置对象，runner稍后据此创建有权重的网络实例。
    policy: RslRlPpoActorCriticCfg = MISSING
    """The policy configuration."""

    # PPO/AMP超参数配置对象，runner将其字段展开传给算法构造器。
    algorithm: RslRlPpoAlgorithmCfg = MISSING
    """The algorithm configuration."""

    # 环境执行前对动作数值限幅；与ratio/value/梯度三种裁剪分别独立。
    clip_actions: float | None = None
    """The clipping value for actions. If ``None``, then no clipping is done.

    .. note::
        This clipping is performed inside the :class:`RslRlVecEnvWrapper` wrapper.
    """

    # 每多少训练轮次保存一次检查点；不是控制步或回合间隔。
    save_interval: int = MISSING
    """The number of iterations between saves."""

    # 实验日志的一级目录名。
    experiment_name: str = MISSING
    """The experiment name."""

    # 当次运行目录后缀，用于区分实验。
    run_name: str = ""
    """The run name. Default is empty string.

    The name of the run directory is typically the time-stamp at execution. If the run name is not empty,
    then it is appended to the run directory's name, i.e. the logging directory's name will become
    ``{time-stamp}_{run_name}``.
    """

    # 日志后端选项；当前runner实际使用TensorBoard SummaryWriter，需核对是否实现其他后端。
    logger: Literal["tensorboard", "neptune", "wandb"] = "tensorboard"
    """The logger to use. Default is tensorboard."""

    # 通用日志配置项目名，实际是否生效由runner实现决定。
    neptune_project: str = "isaaclab"
    """The neptune project name. Default is "isaaclab"."""

    # 通用日志配置项目名，实际是否生效由runner实现决定。
    wandb_project: str = "isaaclab"
    """The wandb project name. Default is "isaaclab"."""

    # 恢复开关；网络/Adam从检查点加载，环境轨迹通常重新采样。
    resume: bool = False
    """Whether to resume. Default is False."""

    # 查找历史运行目录的规则；具体入口可能改用显式checkpoint路径。
    load_run: str = ".*"
    """The run directory to load. Default is ".*" (all).

    If regex expression, the latest (alphabetical order) matching run will be loaded.
    """

    # 检查点文件匹配规则或覆盖值，需结合入口实际加载分支。
    load_checkpoint: str = "model_.*.pt"
    """The checkpoint file to load. Default is ``"model_.*.pt"`` (all).

    If regex expression, the latest (alphabetical order) matching file will be loaded.
    """
