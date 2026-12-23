# 【中文学习注释｜服务器原文件】
# 普通 PPO 对照配置：只用任务奖励学习，不增加 AMP 专家判别器训练。
# 与 amp_ppo_cfg.py 对照时看 algorithm 类型和 AMP 特有字段。
# 讲解按代码段组织；新增注释不参与执行。
from isaaclab.utils import configclass
from beyondAMP.isaaclab.rsl_rl.configs.rl_cfg import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from . import general

# 继承基础 runner 配置；class 字段保存设置，实例化配置并不等于创建 actor 或执行训练。
@configclass
class G1FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 每训练轮次每环境收集的控制步数T，主任务24；不是回合长度。
    num_steps_per_env = 24
    # 训练组织轮次数；每轮含T步采样、目标计算和多小批更新。
    max_iterations = 10000
    # 每多少训练轮次保存一次检查点；不是控制步或回合间隔。
    save_interval = 500
    # 实验日志的一级目录名。
    experiment_name = general.experiment_name
    # 当次运行目录后缀，用于区分实验。
    run_name = "ppo"
    # 通用配置字段；当前runner无通用actor观测归一化路径，AMP有独立Normalizer，不能混同。
    empirical_normalization = True
    # actor/critic网络配置对象，runner稍后据此创建有权重的网络实例。
    # 【传入配置字段】
    # init_noise_std：动作探索σ的初始值；fixed_std=False时之后由Adam学习。
    # actor_hidden_dims：actor各隐藏层的神经元数；最后的动作输出层由实现按num_actions添加。
    # critic_hidden_dims：critic隐藏层宽度；最后输出一个价值V。
    # activation：Linear之间的非线性函数名字，如elu；不是最后动作分布的类型。
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    # PPO/AMP超参数配置对象，runner将其字段展开传给算法构造器。
    # 【传入配置字段】
    # value_loss_coef：critic价值误差在总loss中的权重。
    # use_clipped_value_loss：是否比较普通价值误差与限制价值变化后的误差；详看AMPPPO.update。
    # clip_param：PPO比例裁剪ε，0.2对应候选ratio限制[0.8,1.2]；并非硬限制所有策略参数只变20%。
    # entropy_coef：总loss中负熵项权重，鼓励保留动作探索。
    # num_learning_epochs：同一张新采样PPO表重复学几遍；5遍不是5回合，也不是重复执行5遍老师动作。
    # num_mini_batches：每遍将PPO表分几小批；4批表示每批算loss/backward/step一次，便于内存和随机优化。
    # learning_rate：Adam参数更新步长，例1e-3=0.001；不是仿真时间步。
    # schedule：fixed保持学习率；adaptive按新旧动作分布KL调步长。
    # gamma：折扣因子γ，控制较远未来奖励的权重；0.99表示向后每步再乘0.99。
    # lam：GAE的λ，控制多步价值误差累计衰减；与γ共同作用。
    # desired_kl：adaptive参考的策略分布KL尺度；不是奖励阈值或命中率。
    # max_grad_norm：actor/critic参数梯度的整体L2长度上限；与PPO动作密度比裁剪不同。
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )