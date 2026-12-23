# 【中文学习注释｜服务器原文件】
# 将仿真缓存中的身体状态取出、选身体并展平为观测特征。
# N个环境、K个关键身体时，位置/速度[N,K,3]展平成[N,3K]；四元数[N,K,4]变[N,4K]。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


# 【函数总览 body_pos_w】取指定身体世界位置，减并行环境原点后展平。
def body_pos_w(
    env:ManagerBasedRLEnv, 
    asset_cfg:SceneEntityCfg=SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # 减去各并行环境的世界原点，消除场景平铺偏移；仍是世界朝向坐标，不是旋转到机器人身体坐标。
    body_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids] - env.scene.env_origins.unsqueeze(1)
    # reshape保留第0维环境，合并身体与xyz维；例如2环境×3身体×3坐标→[2,9]。
    return body_pos_w.reshape(env.num_envs, -1)

# 【函数总览 body_quat_w】取指定身体世界朝向四元数后展平。
def body_quat_w(
    env:ManagerBasedRLEnv, 
    asset_cfg:SceneEntityCfg=SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # 四元数[w,x,y,z]描述朝向，不是4个关节角；按body_ids选择身体。
    body_quat = asset.data.body_quat_w[:, asset_cfg.body_ids]
    return body_quat.reshape(env.num_envs, -1)
    
# 【函数总览 body_lin_vel_w】取指定身体世界线速度后展平，单位米/秒。
def body_lin_vel_w(
    env:ManagerBasedRLEnv, 
    asset_cfg:SceneEntityCfg=SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_lin_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids]
    return body_lin_vel_w.reshape(env.num_envs, -1)

# 【函数总览 body_ang_vel_w】取指定身体世界角速度后展平，单位弧度/秒。
def body_ang_vel_w(
    env:ManagerBasedRLEnv, 
    asset_cfg:SceneEntityCfg=SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_ang_vel_w = asset.data.body_ang_vel_w[:, asset_cfg.body_ids]
    return body_ang_vel_w.reshape(env.num_envs, -1)

# anchor_*直接绑定同一个body_*函数；差别来自asset_cfg选了哪个身体，不是另写一套变换。
anchor_pos_w = body_pos_w
anchor_quat_w = body_quat_w
anchor_lin_vel_w = body_lin_vel_w
anchor_ang_vel_w  = body_ang_vel_w


# 【函数总览 base_lin_vel_yaw】将根线速度转到仅偏航坐标系，输出[N,3]。
def base_lin_vel_yaw(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Base linear velocity in yaw-only frame (ignores pitch/roll).
    
    Suitable for crawling robots where body is tilted but velocity should
    be measured relative to the horizontal facing direction.
    
    Returns:
        Linear velocity [vx, vy, vz] in yaw-only frame.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # Get root linear velocity in world frame
    root_lin_vel_w = asset.data.root_lin_vel_w
    # Get yaw-only quaternion (ignores pitch/roll)
    # 只保留基座偏航角，忽略前俯/侧倾；逆旋转把世界速度转到水平朝向坐标。
    yaw_quat = math_utils.yaw_quat(asset.data.root_quat_w)
    # Transform to yaw-only frame
    root_lin_vel_yaw = math_utils.quat_apply_inverse(yaw_quat, root_lin_vel_w)
    return root_lin_vel_yaw


# 【函数总览 base_ang_vel_yaw】将根角速度转到仅偏航坐标系，输出[N,3]。
def base_ang_vel_yaw(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Base angular velocity in yaw-only frame (ignores pitch/roll).
    
    Suitable for crawling robots where body is tilted but angular velocity
    should be measured relative to the horizontal facing direction.
    
    Returns:
        Angular velocity [wx, wy, wz] in yaw-only frame.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # Get root angular velocity in world frame
    root_ang_vel_w = asset.data.root_ang_vel_w
    # Get yaw-only quaternion (ignores pitch/roll)
    # 角速度也采用仅偏航的坐标系；改变表示方向，不修改仿真真实角速度。
    yaw_quat = math_utils.yaw_quat(asset.data.root_quat_w)
    # Transform to yaw-only frame
    root_ang_vel_yaw = math_utils.quat_apply_inverse(yaw_quat, root_ang_vel_w)
    return root_ang_vel_yaw