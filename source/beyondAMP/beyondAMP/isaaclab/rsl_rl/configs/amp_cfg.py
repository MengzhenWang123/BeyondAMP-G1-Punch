# 【中文学习注释｜服务器原文件】
# 在普通PPO配置上增加AMP数据、判别器、奖励混合和带权采样设置。
# 讲解按代码段组织；新增注释不参与执行。
from typing import List
from isaaclab.utils import configclass
from .rl_cfg import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from beyondAMP.obs_groups import AMPObsBaiscCfg
from rsl_rl_amp.runners.amp_on_policy_runner import AMPOnPolicyRunner
from beyondAMP.motion.motion_dataset import MotionDatasetCfg
from dataclasses import MISSING

# 【类总览 AMPPPOAlgorithmCfg】选择基础AMPPPO并配置AMP回放容量。
@configclass
class AMPPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):    
    # 类名字符串，runner用它选择实现类；它不是模型权重文件名。
    class_name="AMPPPO"
    # 机器人AMP转移回放容量，跨轮次保留；不是当轮PPO的T×N容量。
    amp_replay_buffer_size: int = 100000

# 【类总览 AMPPPOWeightedAlgorithmCfg】选择加权专家采样扩展；具体任务可覆盖重评分间隔。
@configclass
class AMPPPOWeightedAlgorithmCfg(AMPPPOAlgorithmCfg):    
    # 类名字符串，runner用它选择实现类；它不是模型权重文件名。
    class_name="AMPPPOWeighted"
    # 每多少次update重评专家转移并改采样权重；None关闭，初始计数0会首轮触发。
    rescore_interval: int = 50

# 【类总览 AMPRunnerCfg】选择AMPOnPolicyRunner并补充AMP专属参数；MISSING项由任务配置提供。
@configclass
class AMPRunnerCfg(RslRlOnPolicyRunnerCfg):
    # runner实现类对象，入口prepare_wrapper据此选择构造器。
    runner_type:             type[AMPOnPolicyRunner] = AMPOnPolicyRunner
    # 专家运动数据配置；wrapper读文件创建数据集，而非actor/critic网络。
    amp_data:               MotionDatasetCfg = MISSING
    # 原始AMP风格奖励的缩放系数，之后才和任务奖励线性混合。
    amp_reward_coef:        float = MISSING
    # 判别器隐藏层宽度；输入为两帧AMP特征，输出1个原始分数。
    amp_discr_hidden_dims:  List[int] = MISSING
    # The coef to consider the task, 1 to only consider task and 0 to only consider amp
    # 任务奖励混合比例α；总奖励=(1-α)AMP+α任务。
    amp_task_reward_lerp:   float = 0.9
    # 用关节范围缩放的动作σ下限系数；0不提供正的探索下限。
    amp_min_normalized_std: float = 0.0 # recmended for no minimal explore std. since the action limit may large 