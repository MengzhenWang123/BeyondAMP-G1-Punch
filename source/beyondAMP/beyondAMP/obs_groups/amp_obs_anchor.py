# 【中文学习注释｜服务器原文件】
# 锚点特征扩展：锚点是选定的参考身体（如torso_link），不是额外的神经网络。
# anchor_*复用body_*函数，靠asset_cfg选择哪个身体；需保证配置确实选中了锚点。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

from isaaclab.utils import configclass

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm

import beyondAMP.mdp as mdp

from .amp_obs_base import AMPObsBaseCfg

# Terms with anchor reference motion

"""
Example, note that the anchor and the body shares the same func
```
@configclass
class G1FlatEnvSoftTrackCfg(G1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.amp = \
            AMPObsSoftTrackCfg().adjust_key_body_indexes(
                ["body_quat_w", "body_lin_vel_w", "body_ang_vel_w"],
                g1_anchor_name
                )
```
"""

# 【类总览 AMPObsAnchorHardTrackCfg】以单个参考身体补充AMP状态的观测组，用于可选任务扩展。
@configclass
class AMPObsAnchorHardTrackCfg(AMPObsBaseCfg):
    # 关节状态加锚点位置/朝向/速度；单锚点额外3+4+3+3=13维。
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    anchor_pos_w = ObsTerm(func=mdp.anchor_pos_w)
    anchor_quat_w = ObsTerm(func=mdp.anchor_quat_w)
    anchor_lin_vel_w = ObsTerm(func=mdp.anchor_lin_vel_w)
    anchor_ang_vel_w = ObsTerm(func=mdp.anchor_ang_vel_w)
    
# 专家拼接顺序表；显式反斜杠续行的两行原样保留，避免注释插入破坏Python语法。
AMPObsAnchorHardTrackTerms = \
    ["joint_pos", "joint_vel", "anchor_pos_w", "anchor_quat_w", "anchor_lin_vel_w", "anchor_ang_vel_w"]