# 【中文学习注释｜服务器原文件】
# 可选命中终止函数；当前 G1FlatEnvCfg 并未把它注册进 TerminationsCfg，所以不是主任务默认结束条件。
# 讲解按代码段组织；新增注释不参与执行。
import torch

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.assets import Articulation
    from .commands import UniformPunchCommand

# 【函数总览 hit_target】计算几何命中布尔条件，供可选终止项调用；先注意下面的接口核查点。
def hit_target(
    env: "ManagerBasedRLEnv",
    command_name: str,
):
    # 【接口核查】get_command 通常返回数字命令向量；下面却按带cfg/hand_pos_w的对象使用，应与get_term接口区分。
    # 此处保留原实现，不把“存在这个函数”说成“主线运行时一定会执行”。
    command: "UniformPunchCommand" = env.command_manager.get_command(command_name)
    pos_eps      = command.cfg.hit_check.pos_eps 
    vel_min      = command.cfg.hit_check.vel_min 
    hand_pos_w   = command.hand_pos_w
    hand_vel_w   = command.hand_lin_vel_w
    target_pos_w = command.target_pos_w
    
    # 几何条件=手离目标足够近且向目标速度够快；这里没有叠加预期时间窗。
    dist = torch.norm(hand_pos_w - target_pos_w, dim=-1)

    dir_vec = target_pos_w - hand_pos_w
    dir_unit = dir_vec / dir_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    vel_proj = torch.sum(hand_vel_w * dir_unit, dim=-1)

    geom_hit = (dist < pos_eps) & (vel_proj > vel_min)
    # 返回每环境布尔值；若注册成 DoneTerm，True 才会被管理器作为结束条件使用。
    return geom_hit
