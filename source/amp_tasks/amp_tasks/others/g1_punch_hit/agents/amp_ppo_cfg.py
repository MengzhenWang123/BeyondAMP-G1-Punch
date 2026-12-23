# 【中文学习注释｜服务器原文件】
# G1 Punch 主线训练参数。调用链：任务注册 → argtool → runner → AMPPPOWeighted。
# 超参数不是靠 AMPPPO.__init__ 默认值猜的：这里显式传入的值优先。
# 讲解按代码段组织；新增注释不参与执行。
from isaaclab.utils import configclass
from beyondAMP.isaaclab.rsl_rl.configs.rl_cfg import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from beyondAMP.isaaclab.rsl_rl.configs.amp_cfg import \
    MotionDatasetCfg, AMPObsBaiscCfg, AMPPPOAlgorithmCfg, AMPRunnerCfg, AMPPPOWeightedAlgorithmCfg
from beyondAMP.obs_groups import AMPObsBaiscTerms, AMPObsSoftTrackTerms, AMPObsHardTrackTerms

from robotlib.robot_keys.g1_29d import g1_key_body_names, g1_anchor_name
from amp_tasks.amp_task_demo_data_cfg import file_punch

from . import general

# 【类总览 G1FlatAMPRunnerCfg】当前主任务的具体配置；同时指定采样、PPO、判别器和专家数据。
@configclass
class G1FlatAMPRunnerCfg(AMPRunnerCfg):
    # 【采样设置】每个训练轮次，每环境收集 24 个控制步；环境若中途 done，可重置后继续收集。
    num_steps_per_env = 24
    # 训练组织轮次数；每轮含T步采样、目标计算和多小批更新。
    max_iterations = 10000
    # 每多少训练轮次保存一次检查点；不是控制步或回合间隔。
    save_interval = 500
    # 实验日志的一级目录名。
    experiment_name = general.experiment_name
    # 当次运行目录后缀，用于区分实验。
    run_name = "amp"
    # 通用配置字段；当前runner无通用actor观测归一化路径，AMP有独立Normalizer，不能混同。
    empirical_normalization = True
    # 【网络】actor/critic 各是 512→256→128 的隐藏层，最终 actor 输出每关节动作均值，critic 输出一个价值。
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
    # 【算法】选 AMPPPOWeighted，继承 AMPPPO 的所有损失，再定期更新专家转移的采样权重。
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
    # rescore_interval：每多少次update重评专家转移并改采样权重；None关闭，初始计数0会首轮触发。
    # 【学习遍数与小批】5 遍×每遍 4 小批=20 次 Adam 更新；重复使用这轮已采集的同一张 PPO 数据表。
    # 例如 N=2048、T=24，共49152条，每小批12288条；每条含观测、实际动作、旧策略信息和学习目标。
    # 每100次 update 触发专家重评分；初始 rescore_ptr=0，所以第一次 update 后也满足取模条件。
    algorithm = AMPPPOWeightedAlgorithmCfg(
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
        rescore_interval=100,
    )
    # 【专家数据】配置路径、身体名、锚点名和 AMP 特征顺序；wrapper 根据它创建 WeightedMotionDataset。
    # Basic 单帧特征顺序是 [joint_pos,joint_vel]；29关节时 F=58，两帧判别器输入为116。
    # 仿真用相对默认关节值，专家文件直接读原始字段；数值零点、顺序、单位要对应，不能只看维数相同。
    amp_data = MotionDatasetCfg(
        motion_files=[file_punch],
        body_names = g1_key_body_names,
        anchor_name = g1_anchor_name,
        amp_obs_terms = AMPObsBaiscTerms,
    )
    # 【AMP 网络和奖励】判别器两层256隐藏单元；AMP奖励先乘0.5，再按 0.3×AMP+0.7×任务 混合。
    amp_discr_hidden_dims = [256, 256]
    # 原始AMP风格奖励的缩放系数，之后才和任务奖励线性混合。
    amp_reward_coef = 0.5
    # 任务奖励混合比例α；总奖励=(1-α)AMP+α任务。
    amp_task_reward_lerp = 0.7
