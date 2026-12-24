"""Continuous v5 G1 Punch environment config (12s no-reset episodes, 105-dim obs, phase-gated rewards)."""

from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm

from robotlib.beyondMimic.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from amp_tasks.others.amp_env_cfg import AMPEnvCfg, RewardsCfg, EventCfg, ObservationsCfg
from beyondAMP.obs_groups import AMPObsBaiscCfg

from . import mdp as punch_mdp
from isaaclab.envs import mdp


GUARD_JOINT_OVERRIDES = {
    # v5.5 Expert Frame-179 retracted boxing guard (right_elbow=-0.70 has 0.19 rad margin from -0.89 soft limit)
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": 0.35,
    "right_shoulder_roll_joint": -0.38,
    "right_shoulder_yaw_joint": -0.05,
    "right_elbow_joint": -0.70,
    "left_shoulder_pitch_joint": -0.13,
    "left_shoulder_roll_joint": 0.30,
    "left_shoulder_yaw_joint": 0.03,
    "left_elbow_joint": -0.40,
}


def reset_mixed_joints(env, env_ids, position_range, velocity_range, ready_fraction=0.7):
    import torch
    if ready_fraction == 0.0:
        return mdp.reset_joints_by_scale(env, env_ids, position_range, velocity_range)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ready = torch.rand(len(env_ids), device=env.device) < ready_fraction
    ready_ids = env_ids[ready]
    other_ids = env_ids[~ready]
    if len(ready_ids) > 0:
        # Reset ready envs directly into Candidate-3 boxing guard posture (+/-0.03 rad)
        robot = env.scene["robot"]
        q = robot.data.default_joint_pos[ready_ids].clone()
        for jname, jval in GUARD_JOINT_OVERRIDES.items():
            if jname in robot.joint_names:
                q[:, robot.joint_names.index(jname)] = jval
        q += torch.empty_like(q).uniform_(-0.03, 0.03)
        limits = robot.data.soft_joint_pos_limits[ready_ids]
        q = q.clamp(limits[..., 0], limits[..., 1])
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ready_ids)
    if len(other_ids) > 0:
        mdp.reset_joints_by_scale(env, other_ids, position_range, velocity_range)


def vision_target(env, command_name):
    return env.command_manager.get_term(command_name).actor_command


@configclass
class G1PunchCommands:
    punch_command = punch_mdp.UniformPunchCommandCfg(
        asset_name="robot",
        hand_names=["right_wrist_yaw_link"],
        resampling_time_range=(1.0e9, 1.0e9),
        guard_joint_overrides=GUARD_JOINT_OVERRIDES,
    )


@configclass
class G1PunchObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        punch_command = ObsTerm(func=vision_target, params={"command_name": "punch_command"})

    @configclass
    class PrivilegedCfg(ObservationsCfg.PrivilegedCfg):
        punch_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "punch_command"})

    @configclass
    class AMPAbsCfg(AMPObsBaiscCfg):
        # v5.3 fix: match expert punch.npz absolute physical joint_pos (was joint_pos_rel)
        joint_pos = ObsTerm(func=mdp.joint_pos)

    policy = PolicyCfg()
    critic = PrivilegedCfg()
    amp = AMPAbsCfg()


@configclass
class G1PunchRewardsCfg(RewardsCfg):
    # v5.3: 3cm punch dominant + 2.0 m/s velocity cap + >2.4 m/s overspeed penalty + chest-guard WAIT/RECOVER
    punch_dist_reward = RewTerm(punch_mdp.punch_dist_reward, params={"command_name": "punch_command"}, weight=1.2)
    punch_velocity_reward = RewTerm(punch_mdp.punch_velocity_reward, params={"command_name": "punch_command"}, weight=0.8)
    punch_on_time_hit_reward = RewTerm(punch_mdp.punch_on_time_hit_reward, params={"command_name": "punch_command"}, weight=0.0)
    punch_success_reward = RewTerm(punch_mdp.punch_success_reward, params={"command_name": "punch_command"}, weight=250.0)
    punch_post_hit_stability_reward = RewTerm(punch_mdp.punch_post_hit_stability_reward, params={"command_name": "punch_command"}, weight=0.30)

    # v5.5: Expert Frame-179 guard WAIT/RECOVER (strong non-deadzone upper-body guard 2.50, ATTACK free to lean/crouch)
    fist_return = RewTerm(punch_mdp.fist_return, params={"command_name": "punch_command"}, weight=1.50)
    torso_upright = RewTerm(punch_mdp.torso_upright, params={"command_name": "punch_command"}, weight=0.60)
    fist_late_speed = RewTerm(punch_mdp.fist_late_speed, params={"command_name": "punch_command"}, weight=-1.20)
    wait_ready_pose = RewTerm(punch_mdp.wait_ready_pose, params={"command_name": "punch_command"}, weight=2.50)
    wait_stillness = RewTerm(punch_mdp.wait_stillness, params={"command_name": "punch_command"}, weight=1.00)
    repeat_punch_penalty = RewTerm(punch_mdp.repeat_punch_penalty, params={"command_name": "punch_command"}, weight=-4.00)
    fist_overspeed_penalty = RewTerm(punch_mdp.fist_overspeed_penalty, params={"command_name": "punch_command"}, weight=-3.50)
    # v5.8: eliminate +130 deg pelvis foot-pivoting spin while keeping waist_yaw free to twist
    base_yaw_rate_penalty = RewTerm(punch_mdp.base_yaw_rate_penalty, params={"command_name": "punch_command"}, weight=-1.50)
    base_heading_hold = RewTerm(punch_mdp.base_heading_hold, params={"command_name": "punch_command"}, weight=0.80)


@configclass
class G1PunchEvents(EventCfg):
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=reset_mixed_joints,
        mode="reset",
        params={
            "ready_fraction": 0.7,
            "position_range": (-1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.reset_to_ref_motion_dataset = None


@configclass
class G1FlatEnvCfg(AMPEnvCfg):
    observations = G1PunchObservationsCfg()
    rewards = G1PunchRewardsCfg()
    events = G1PunchEvents()
    commands = G1PunchCommands()

    def __post_init__(self):
        super().__post_init__()
        # 12s continuous episode (600 control steps) -> 2-3 sequential tasks without robot reset
        self.episode_length_s = 12.0
        self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = G1_ACTION_SCALE
