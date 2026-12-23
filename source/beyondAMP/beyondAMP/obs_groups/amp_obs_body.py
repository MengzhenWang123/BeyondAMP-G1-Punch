# 【中文学习注释｜服务器原文件】
# 身体特征扩展，用于对照Basic。Soft包含关节状态、身体朝向和速度；Hard再加入身体位置。
# Soft/Hard是这里的特征组合名称，不表示PPO裁剪强弱，也不是当前Punch默认启用项。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

from isaaclab.utils import configclass

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm

import beyondAMP.mdp as mdp

from .amp_obs_base import AMPObsBaseCfg

# Terms with only body reference motion
    
"""
Example
```
@configclass
class G1FlatEnvSoftTrackCfg(G1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.amp = \
            AMPObsSoftTrackCfg().adjust_key_body_indexes(
                ["body_quat_w", "body_lin_vel_w", "body_ang_vel_w"],
                g1_key_body_names
                )
```
"""
    
# 【类总览 AMPObsBodySoftTrackCfg】身体Soft特征组；先学Basic，再按身体维数扩展理解。
@configclass
class AMPObsBodySoftTrackCfg(AMPObsBaseCfg):
    # 【Soft列顺序】关节角、关节速度、K个身体四元数、线速度、角速度；单帧维数2J+10K。
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    body_quat_w = ObsTerm(func=mdp.body_quat_w)
    body_lin_vel_w = ObsTerm(func=mdp.body_lin_vel_w)
    body_ang_vel_w = ObsTerm(func=mdp.body_ang_vel_w)

# 这张特征名表用于专家数据，必须与仿真观测的身体选择、顺序和单位一致。
AMPObsSoftTrackTerms = ["joint_pos", "joint_vel", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"]

# 【类总览 AMPObsBodyHardTrackCfg】身体Hard特征组，在Soft基础上再约束位置分布。
@configclass
class AMPObsBodyHardTrackCfg(AMPObsBaseCfg):
    # 【Hard列顺序】再加K个身体的三维位置；单帧维数2J+13K。
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    body_pos_w = ObsTerm(func=mdp.body_pos_w)
    body_quat_w = ObsTerm(func=mdp.body_quat_w)
    body_lin_vel_w = ObsTerm(func=mdp.body_lin_vel_w)
    body_ang_vel_w = ObsTerm(func=mdp.body_ang_vel_w)
    
AMPObsHardTrackTerms = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"]
