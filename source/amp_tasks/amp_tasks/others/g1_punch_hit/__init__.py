# 【中文学习注释｜服务器原文件】
# 把两个任务名注册到 Gym；物理环境配置相同，训练配置分别选择普通 PPO 和 AMP。
# 讲解按代码段组织；新增注释不参与执行。
import gymnasium as gym

from . import g1_punch_amp_only_env_cfg
from .agents import amp_ppo_cfg, base_ppo_cfg

##
# Register Gym environments.
##

# 【普通 PPO 对照】任务名后缀 PPO 对应 G1FlatPPORunnerCfg，不创建 AMP 判别器。
gym.register(
    id="beyondAMP-PunchHitTask-G1-PPO",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_punch_amp_only_env_cfg.G1FlatEnvCfg,
        "rsl_rl_cfg_entry_point": base_ppo_cfg.G1FlatPPORunnerCfg,
    },
)

# 【主学习任务】后缀 AMPBasic 对应 G1FlatAMPRunnerCfg；Basic 指 AMP 观测特征版本，算法实际为 AMPPPOWeighted。
gym.register(
    id="beyondAMP-PunchHitTask-G1-AMPBasic",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_punch_amp_only_env_cfg.G1FlatEnvCfg,
        "rsl_rl_cfg_entry_point": amp_ppo_cfg.G1FlatAMPRunnerCfg,
    },
)