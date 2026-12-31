"""Multi-terrain + PhysX soft-contact + tight-PD + 5-frame proprioceptive history AMP walking config for Unitree G1 29-DoF."""

from __future__ import annotations

import math
import torch

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from robotlib.beyondMimic.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from beyondAMP.obs_groups import AMPObsBaiscCfg
from ... import mdp as core_mdp
from ... import mdp as vel_mdp


# ---------------------------------------------------------------------------
# 4-Terrain Mild Curriculum (Flat + Micro-Rough + Mild Slope + Low Bumps)
# Combined with PhysX compliant_contact to accurately model EVA foam mats
# without inflating whole-body PD randomization.
# ---------------------------------------------------------------------------
MULTI_TERRAIN_SOFT_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.30),
        "rough_micro": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.35,
            noise_range=(-0.02, 0.02),
            noise_step=0.005,
            border_width=0.25,
        ),
        "slope_mild": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.0, 0.12),  # 0 .. 6.9 deg
            platform_width=2.0,
            border_width=0.25,
        ),
        "bumps_low": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.15,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.30, 0.80),
            obstacle_height_range=(0.01, 0.03),  # 1 .. 3 cm mat seams / thresholds
            num_obstacles=50,
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)


def _mean_terrain_z(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    hits_z = sensor.data.ray_hits_w[..., 2]
    finite = torch.isfinite(hits_z)
    safe_z = torch.where(finite, hits_z, torch.zeros_like(hits_z))
    denom = finite.sum(dim=1).clamp(min=1).to(safe_z.dtype)
    return safe_z.sum(dim=1) / denom


def safe_height_scan(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, offset: float = 0.77) -> torch.Tensor:
    """Privileged Critic height scan with NaN/Inf protection."""
    sensor = env.scene.sensors[sensor_cfg.name]
    rel = sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - offset
    return torch.nan_to_num(rel, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)


def terrain_rel_base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """Slope-invariant pelvis height penalty relative to local terrain under robot."""
    asset = env.scene[asset_cfg.name]
    ground_z = _mean_terrain_z(env, sensor_cfg)
    return torch.square(asset.data.root_pos_w[:, 2] - (ground_z + target_height))


def feet_clearance_terrain(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    command_name: str = "base_velocity",
    target_height: float = 0.11,
    std: float = 0.05,
    tanh_mult: float = 2.0,
) -> torch.Tensor:
    """Slope-invariant swinging-foot clearance reward above local terrain."""
    asset = env.scene[asset_cfg.name]
    ground_z = _mean_terrain_z(env, sensor_cfg).unsqueeze(1)
    foot_h = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - ground_z
    foot_err = torch.square(foot_h - target_height)
    foot_vel_xy = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2)
    vel_gate = torch.tanh(tanh_mult * foot_vel_xy)
    rew = torch.exp(-torch.sum(foot_err * vel_gate, dim=1) / std)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return rew * (cmd_norm > 0.1).float()


def root_height_below_terrain_min(
    env: ManagerBasedRLEnv,
    minimum_height: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """Slope-invariant fall termination (never falsely triggers on downhill slopes)."""
    asset = env.scene[asset_cfg.name]
    ground_z = _mean_terrain_z(env, sensor_cfg)
    return (asset.data.root_pos_w[:, 2] - ground_z) < minimum_height


@configclass
class WalkMTSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=MULTI_TERRAIN_SOFT_CFG,
        max_init_terrain_level=3,
        collision_group=-1,
        # PhysX 5 implicit compliant contact models EVA foam mat vertical compliance (~3-7 mm)
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            compliant_contact_stiffness=60000.0,
            compliant_contact_damping=1500.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # Privileged local terrain scanner (training Critic + slope-invariant rewards ONLY; NEVER in Actor!)
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.0, 0.6]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class WalkMTEventsCfg:
    # Wide floor friction covering smooth lab tiles and rubber/EVA foam mats
    physics_material = EventTerm(
        func=core_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.25, 1.35),
            "dynamic_friction_range": (0.25, 1.15),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 64,
        },
    )
    # Real BrainCo Revo 2 dexterous hands (+0.30..0.55 kg per wrist)
    add_hand_mass = EventTerm(
        func=core_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*wrist_yaw_link"),
            "mass_distribution_params": (0.30, 0.55),
            "operation": "add",
        },
    )
    # Head Gemini 335 + bracket + battery payload variance
    add_torso_mass = EventTerm(
        func=core_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 2.5),
            "operation": "add",
        },
    )
    # Tightened whole-body QDD actuator PD randomization (+/-10% kp, +/-15% kd)
    # so locomotion stays crisp instead of conservative; foam compliance is handled by PhysX + multi-terrain.
    randomize_gains = EventTerm(
        func=core_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.90, 1.10),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    # Slightly softer ankle band for parallel-linkage compliance (~0.83..1.14 combined)
    randomize_ankle_gains = EventTerm(
        func=core_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*ankle.*"),
            "stiffness_distribution_params": (0.92, 1.04),
            "damping_distribution_params": (0.92, 1.06),
            "operation": "scale",
        },
    )
    reset_base = EventTerm(
        func=core_mdp.reset_root_state_uniform,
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
        func=core_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.90, 1.10), "velocity_range": (-0.5, 0.5)},
    )
    push_robot = EventTerm(
        func=core_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 7.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-0.5, 0.5)}},
    )


@configclass
class WalkMTCommandsCfg:
    base_velocity = vel_mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 10.0),
        rel_standing_envs=0.15,  # 15% zero-cmd standing for rock-solid Walk->Punch handoff
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=vel_mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.7), lin_vel_y=(-0.25, 0.25), ang_vel_z=(-0.6, 0.6)
        ),
        limit_ranges=vel_mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.4, 0.9), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.8, 0.8)
        ),
    )


@configclass
class WalkMTActionsCfg:
    # Exact same G1_ACTION_SCALE as v6.0 Punch for seamless Walk<->Punch switching on PC2
    joint_pos = core_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=G1_ACTION_SCALE, use_default_offset=True
    )


@configclass
class WalkMTObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Real-robot blind proprioceptive Actor: NO base_lin_vel, NO height_scan, 5-frame history (96*5 = 480 dims)."""
        base_ang_vel = ObsTerm(func=core_mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-100, 100))
        projected_gravity = ObsTerm(func=core_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=core_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=core_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), clip=(-100, 100))
        joint_vel_rel = ObsTerm(func=core_mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5), clip=(-100, 100))
        last_action = ObsTerm(func=core_mdp.last_action, clip=(-12, 12))

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged Critic: sees true base_lin_vel + local height_scan (77 rays) + 5-frame history."""
        base_lin_vel = ObsTerm(func=core_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=core_mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=core_mdp.projected_gravity)
        velocity_commands = ObsTerm(func=core_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=core_mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=core_mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=core_mdp.last_action)
        height_scan = ObsTerm(
            func=safe_height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.77},
        )

        def __post_init__(self):
            self.history_length = 5
            self.concatenate_terms = True

    @configclass
    class AMPObsCfg(AMPObsBaiscCfg):
        # Match expert NPZ absolute physical joint_pos & joint_vel (terrain-elevation invariant!)
        joint_pos = ObsTerm(func=core_mdp.joint_pos)
        joint_vel = ObsTerm(func=core_mdp.joint_vel)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    amp: AMPObsCfg = AMPObsCfg()


@configclass
class WalkMTRewardsCfg:
    # -- Velocity tracking (task)
    track_lin_vel_xy = RewTerm(
        func=core_mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=core_mdp.track_ang_vel_z_exp,
        weight=1.2,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    alive = RewTerm(func=core_mdp.is_alive, weight=0.25)

    # -- Stability & smoothness
    base_linear_velocity = RewTerm(func=core_mdp.lin_vel_z_l2, weight=-1.5)
    base_angular_velocity = RewTerm(func=core_mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=core_mdp.flat_orientation_l2, weight=-3.0)
    base_height = RewTerm(
        func=terrain_rel_base_height_l2,
        weight=-8.0,
        params={"target_height": 0.77, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    joint_vel = RewTerm(func=core_mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=core_mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=core_mdp.action_rate_l2, weight=-0.04)
    dof_pos_limits = RewTerm(func=core_mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=vel_mdp.energy, weight=-2e-5)

    # -- Posture regularization (keep arms light so AMP natural swing shines)
    joint_deviation_arms = RewTerm(
        func=core_mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*"])},
    )
    joint_deviation_waists = RewTerm(
        func=core_mdp.joint_deviation_l1,
        weight=-0.8,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist.*"])},
    )
    joint_deviation_legs = RewTerm(
        func=core_mdp.joint_deviation_l1,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    # -- Terrain-aware feet & zero-cmd stillness for clean Walk->Punch handoff
    feet_clearance = RewTerm(
        func=feet_clearance_terrain,
        weight=0.8,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "command_name": "base_velocity",
            "target_height": 0.11,
            "std": 0.05,
            "tanh_mult": 2.0,
        },
    )
    feet_slide = RewTerm(
        func=vel_mdp.feet_slide,
        weight=-0.25,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    feet_stumble = RewTerm(
        func=vel_mdp.feet_stumble,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")},
    )
    stand_still = RewTerm(
        func=vel_mdp.stand_still,
        weight=-0.4,
        params={"command_name": "base_velocity"},
    )
    feet_contact_without_cmd = RewTerm(
        func=vel_mdp.feet_contact_without_cmd,
        weight=0.4,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    undesired_contacts = RewTerm(
        func=core_mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
        },
    )


@configclass
class WalkMTTerminationsCfg:
    time_out = DoneTerm(func=core_mdp.time_out, time_out=True)
    base_height = DoneTerm(
        func=root_height_below_terrain_min,
        params={"minimum_height": 0.35, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    bad_orientation = DoneTerm(func=core_mdp.bad_orientation, params={"limit_angle": 0.85})


@configclass
class WalkMTCurriculumCfg:
    terrain_levels = CurrTerm(func=vel_mdp.terrain_levels_vel)
    lin_vel_cmd_levels = CurrTerm(func=vel_mdp.lin_vel_cmd_levels)
    ang_vel_cmd_levels = CurrTerm(func=vel_mdp.ang_vel_cmd_levels)


@configclass
class G1WalkMultiTerrainAMPEnvCfg(ManagerBasedRLEnvCfg):
    scene: WalkMTSceneCfg = WalkMTSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: WalkMTObservationsCfg = WalkMTObservationsCfg()
    actions: WalkMTActionsCfg = WalkMTActionsCfg()
    commands: WalkMTCommandsCfg = WalkMTCommandsCfg()
    rewards: WalkMTRewardsCfg = WalkMTRewardsCfg()
    terminations: WalkMTTerminationsCfg = WalkMTTerminationsCfg()
    events: WalkMTEventsCfg = WalkMTEventsCfg()
    curriculum: WalkMTCurriculumCfg = WalkMTCurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 20 * 2**15

        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
