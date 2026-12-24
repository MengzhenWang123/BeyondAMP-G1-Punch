"""Phase-gated task rewards for continuous WAIT -> ATTACK -> RECOVER -> WAIT punch control."""

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.assets import Articulation
    from .commands import UniformPunchCommand


def punch_dist_reward_raw(env: "ManagerBasedRLEnv", command_name: str):
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    dist = torch.norm(command.hand_pos_w - command.target_pos_w, dim=-1)
    return torch.exp(-dist)


def punch_dist_reward(env: "ManagerBasedRLEnv", command_name: str):
    raw = punch_dist_reward_raw(env, command_name)
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    active = command.is_attack & command.is_punch_action_time & ~command.success_reward_paid
    return (raw * active.float()).reshape(-1)


def punch_velocity_reward_raw(env: "ManagerBasedRLEnv", command_name: str):
    from isaaclab.utils.math import quat_apply_inverse
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    dir_vec = command.target_pos_w - command.hand_pos_w
    dir_unit = dir_vec / dir_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    hand_vel_w = command.hand_lin_vel_w
    vel_proj = torch.sum(hand_vel_w * dir_unit, dim=-1)
    vx_b = quat_apply_inverse(command.robot.data.root_quat_w, hand_vel_w)[:, 0]
    cos_align = (vel_proj / hand_vel_w.norm(dim=-1).clamp_min(1e-6)).clamp(0.0, 1.0)
    # v5.6: only reward forward aligned punch velocity, capped at 1.5 m/s for calm real-robot speed
    forward_mask = (vx_b > 0.0).float()
    return torch.clamp(vel_proj, min=0.0, max=1.5) * cos_align * forward_mask


def punch_velocity_reward(env: "ManagerBasedRLEnv", command_name: str):
    raw = punch_velocity_reward_raw(env, command_name)
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    active = command.is_attack & command.is_punch_action_time & ~command.success_reward_paid
    return (raw * active.float()).reshape(-1)


def punch_on_time_hit_reward(env: "ManagerBasedRLEnv", command_name: str):
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    return (command.is_expected_hit_time.float() * torch.norm(command.hand_lin_vel_w, dim=-1)).reshape(-1)


def punch_success_reward(env: "ManagerBasedRLEnv", command_name: str):
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    command._refresh_time_flags()
    command._update_hit_info()
    first_hit = command.is_attack & command.on_time_hit & ~command.success_reward_paid
    if first_hit.any():
        command.success_reward_paid |= first_hit
    return first_hit.float()


def punch_post_hit_stability_reward(env: "ManagerBasedRLEnv", command_name: str, asset_name: str = "robot"):
    robot: "Articulation" = env.scene[asset_name]
    command: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    base_ang_vel = robot.data.root_ang_vel_b
    raw = torch.exp(-torch.norm(base_ang_vel, dim=-1))
    return (raw * (~command.is_attack).float()).reshape(-1)


def _recover_gate(command: "UniformPunchCommand", delay: float = 0.0, ramp: float = 0.30, hit_scaled: bool = True):
    age = command._recover_elapsed[:, 0]
    g = ((age - delay) / ramp).clamp(0.0, 1.0) * command.is_recover.float()
    if hit_scaled:
        # Full recovery reward only after a real hit; missed timeout gets 25% base stability credit
        scale = torch.where(command.success_reward_paid, torch.ones_like(g), torch.full_like(g, 0.25))
        g = g * scale
    return g


def fist_return(env: "ManagerBasedRLEnv", command_name: str):
    from isaaclab.utils.math import quat_apply_inverse
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    d = c.robot.data
    local = quat_apply_inverse(d.body_quat_w[:, c._torso], c.hand_pos_w - d.body_pos_w[:, c._torso])
    err2 = (local - c._ready_xyz).square().sum(-1)
    err = err2.clamp_min(1e-8).sqrt()
    # Active in RECOVER (ramped, hit-scaled) and WAIT (full); wide+linear kernel avoids Gaussian deadzone
    gate = _recover_gate(c, delay=0.0, ramp=0.30) + c.is_wait.float()
    return gate.clamp(0.0, 1.0) * (0.5 * torch.exp(-err2 / (0.45 ** 2)) + 0.5 * torch.exp(-err / 0.25))


def torso_upright(env: "ManagerBasedRLEnv", command_name: str):
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    q = c.robot.data.body_quat_w[:, c._torso]
    tilt_error = 2.0 * (q[:, 1].square() + q[:, 2].square())
    gate = _recover_gate(c, delay=0.0, ramp=0.25) + c.is_wait.float()
    return gate.clamp(0.0, 1.0) * torch.exp(-15.0 * tilt_error)


def fist_late_speed(env: "ManagerBasedRLEnv", command_name: str):
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    speed = c.hand_lin_vel_w.norm(dim=1)
    gate = _recover_gate(c, delay=0.40, ramp=0.25, hit_scaled=False) + c.is_wait.float()
    return gate.clamp(0.0, 1.0) * ((speed - 0.12) / 1.0).clamp(0.0, 1.0)


def wait_ready_pose(env: "ManagerBasedRLEnv", command_name: str):
    """v5.5: Encourage Expert Frame-179 boxing guard (11 upper-body joints, per-joint mean wide+linear kernel)."""
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    d = c.robot.data
    diff = d.joint_pos[:, c._upper_joint_ids] - c._upper_guard_pos
    q_mse = (diff.square() * c._upper_joint_weights).sum(-1)
    q_mae = (diff.abs() * c._upper_joint_weights).sum(-1)
    gate = _recover_gate(c, delay=0.20, ramp=0.35) + c.is_wait.float()
    return gate.clamp(0.0, 1.0) * (0.5 * torch.exp(-q_mse / 0.35) + 0.5 * torch.exp(-q_mae / 0.45))


def fist_overspeed_penalty(env: "ManagerBasedRLEnv", command_name: str):
    """v5.6: penalize fist linear speed above 1.8 m/s to keep peak punch speed in 1.6-2.1 m/s calm safe band."""
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    speed = c.hand_lin_vel_w.norm(dim=1)
    return ((speed - 1.8) / 1.0).clamp(0.0, 3.0)


def wait_stillness(env: "ManagerBasedRLEnv", command_name: str):
    """Encourage low joint velocity and low base velocity during WAIT and late RECOVER."""
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    d = c.robot.data
    jvel2 = d.joint_vel.square().mean(-1)
    bvel2 = d.root_lin_vel_b.square().sum(-1) + 0.5 * d.root_ang_vel_b.square().sum(-1)
    gate = _recover_gate(c, delay=0.45, ramp=0.30) + c.is_wait.float()
    return gate.clamp(0.0, 1.0) * torch.exp(-2.0 * jvel2 - 3.0 * bvel2)


def repeat_punch_penalty(env: "ManagerBasedRLEnv", command_name: str):
    """Penalize re-approaching or re-striking a latched target during RECOVER or WAIT."""
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    # 1) Physics-step re-entry after leaving >=10cm
    viol = c.repeat_violation.float()
    # 2) Continuous deterrent: non-attack with latched target, moving toward target fast
    non_atk = (~c.is_attack) & c._has_latched_target
    dist, vel_proj = c._hand_target_kinematics()
    near_reapproach = non_atk & c._left_after_attack & (dist < 0.14) & (vel_proj > 0.25)
    soft = torch.where(near_reapproach, (vel_proj / 1.0).clamp(0.0, 1.0), torch.zeros_like(vel_proj))
    return (viol + 0.5 * soft).clamp(0.0, 1.5)


def base_yaw_rate_penalty(env: "ManagerBasedRLEnv", command_name: str):
    """v5.8: penalize pelvis yaw angular velocity across all phases to prevent foot-pivoting spin."""
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    return c.robot.data.root_ang_vel_b[:, 2].square().clamp(0.0, 4.0)


def base_heading_hold(env: "ManagerBasedRLEnv", command_name: str):
    """v5.8: reward keeping pelvis heading close to episode-initial yaw (waist_yaw remains free to twist)."""
    c: "UniformPunchCommand" = env.command_manager.get_term(command_name)
    q = c.robot.data.root_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    dyaw = torch.atan2(torch.sin(yaw - c._init_yaw), torch.cos(yaw - c._init_yaw))
    return torch.exp(-dyaw.square() / (0.15 ** 2))
