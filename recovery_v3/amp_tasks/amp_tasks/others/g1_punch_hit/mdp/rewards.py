# 【中文学习注释｜服务器原文件】
# 拳击任务奖励的原始公式，输出均为[N]每环境一分；权重在 G1PunchRewardsCfg，环境最终汇总由 RewardManager 完成。
# 这里的任务奖励还不是最终训练奖励；runner 用判别器将它与 AMP 风格奖励混合。
# 讲解按代码段组织；新增注释不参与执行。
import torch

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.assets import Articulation
    from .commands import UniformPunchCommand


# 【函数总览 punch_dist_reward_raw】输入环境/命令名；输出exp(-手目标距离)，不加时窗。
def punch_dist_reward_raw(
    env: "ManagerBasedRLEnv",
    command_name: str
):
    # 取命令对象，读其中被选择的手和目标；冒号后的字符串只是类型提示，不创建新对象。
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    hand_pos_w = command.hand_pos_w
    target_pos_w = command.target_pos_w
    # 距离d=√((手x-目标x)^2+...+z差^2)；奖励exp(-d)，距离0得1、距离1米约0.368。
    dist = torch.norm(hand_pos_w - target_pos_w, dim=-1)
    return torch.exp(-dist)
# 【函数总览 punch_dist_reward】调用原始距离奖励，再用出拳时窗做0/1开关。
def punch_dist_reward(
    env: "ManagerBasedRLEnv",
    command_name: str
):
    raw = punch_dist_reward_raw(env, command_name)
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    # 时间窗布尔值转0/1；窗外乘0，窗内保留距离奖励；reshape(-1)保证每环境一维数组。
    return (raw * (command.is_punch_action_time & ~command.success_reward_paid).float()).reshape(-1)


# 【函数总览 punch_velocity_reward_raw】输出手朝目标方向的非负速度投影，鼓励向目标挥拳。
def punch_velocity_reward_raw(
    env: "ManagerBasedRLEnv",
    command_name: str,
):
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    hand_pos_w = command.hand_pos_w
    hand_vel_w = command.hand_lin_vel_w
    target_pos_w = command.target_pos_w
    # 指向目标的单位向量与手速度点乘。例：目标正前方，手前进1m/s得1，后退1m/s得-1。
    dir_vec = target_pos_w - hand_pos_w
    dir_unit = dir_vec / dir_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    vel_proj = torch.sum(hand_vel_w * dir_unit, dim=-1)
    # 只保留朝目标前进的非负分量，背离目标不获得此项正奖励。
    return torch.clamp(vel_proj, min=0.0)
# 【函数总览 punch_velocity_reward】给速度投影奖励加出拳时窗开关。
def punch_velocity_reward(
    env: "ManagerBasedRLEnv",
    command_name: str,
):
    raw = punch_velocity_reward_raw(env, command_name)
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    return (raw * (command.is_punch_action_time & ~command.success_reward_paid).float()).reshape(-1)


# 【函数总览 punch_on_time_hit_reward】输出期望命中时间窗×手总速度；当前实现不验证是否命中。
def punch_on_time_hit_reward(
    env: "ManagerBasedRLEnv",
    command_name: str,
):
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    # 【按实际源码理解】这里取 is_expected_hit_time，没有取 on_time_hit；因此只要求时间窗，不检查几何命中。
    on_time_hit = command.is_expected_hit_time.float()
    hand_vel_w = command.hand_lin_vel_w
    # 本项=时间窗0/1×手速度大小；只要窗内手移动就可能得分，和评估里的命中成功率不是同一指标。
    return (on_time_hit * torch.norm(hand_vel_w, dim=-1)).reshape(-1)


# 【首次成功奖励】只在本回合首次满足评估的距离、朝向速度和时间条件时返回1。
def punch_success_reward(env: "ManagerBasedRLEnv", command_name: str):
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    # RewardManager早于CommandManager.compute执行，必须用当前物理状态刷新判定。
    command._refresh_time_flags()
    command._update_hit_info()
    first_hit = command.on_time_hit & ~command.success_reward_paid
    # 仅第一次命中时记录恢复起点。未打中的回合统一在 1.2 秒后恢复。
    command._recover_at.copy_(torch.where(first_hit,command._elapsed_time[:,0],command._recover_at))
    command.success_reward_paid |= first_hit
    # 权重50 × 控制步长0.02 = 任务奖励1；再混合0.7，实际训练奖励增加0.7。
    return first_hit.float()


# 【函数总览 punch_post_hit_stability_reward_raw】输出exp(-基座角速度模长)，鼓励身体稳定。
def punch_post_hit_stability_reward_raw(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_name: str = "robot",
):
    robot: "Articulation" = env.scene[asset_name]
    # 用基座角速度大小衡量抖动；速度越小，exp(-大小)越接近1。
    base_ang_vel = robot.data.root_ang_vel_b
    return torch.exp(-torch.norm(base_ang_vel, dim=-1))
# 【函数总览 punch_post_hit_stability_reward】动作窗结束后才返回稳定奖励；复用raw函数。
def punch_post_hit_stability_reward(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_name: str = "robot",
):
    raw = punch_post_hit_stability_reward_raw(env, command_name, asset_name)
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    # 出拳动作窗结束后才开启稳定奖励；命名 post_hit 并不意味着先检查真实命中。
    return (raw * command.is_post_action.float()).reshape(-1)


# 这些奖励在成功奖励之后求值。给收拳留出移动时间，再要求低速。
def _recovery_gate(command, delay=0., ramp=.35):
    age = command._elapsed_time[:,0] - command._recover_at
    return ((age - delay)/ramp).clamp(0.,1.)


def fist_return(env,command_name):
    from isaaclab.utils.math import quat_apply_inverse
    c=env.command_manager.get_term(command_name)
    d=c.robot.data
    local=quat_apply_inverse(d.body_quat_w[:,c._torso],c.hand_pos_w-d.body_pos_w[:,c._torso])
    err2=(local-c._ready_xyz).square().sum(-1)
    return _recovery_gate(c) * torch.exp(-err2 / .30**2)


def torso_upright(env,command_name):
    c=env.command_manager.get_term(command_name)
    q=c.robot.data.body_quat_w[:,c._torso]
    # 1-cos(倾角)，转身本身不会改变该值。
    tilt_error=2*(q[:,1].square()+q[:,2].square())
    return _recovery_gate(c)*torch.exp(-12.*tilt_error)


def fist_late_speed(env,command_name):
    c=env.command_manager.get_term(command_name)
    speed=c.hand_lin_vel_w.norm(dim=1)
    return _recovery_gate(c,delay=.6,ramp=.3)*((speed-.2)/1.3).clamp(0.,1.)
