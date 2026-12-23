# 【中文学习注释｜服务器原文件】
# 管理器式环境的公共配置：scene物理世界、actions动作解释、observations输入、rewards任务评分、terminations回合结束、events随机化。
# 这是配置定义；对应管理器在环境运行时调用 func 指定的函数。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg

##
# Pre-defined configs
##
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from beyondAMP.obs_groups import AMPObsBaiscCfg

import beyondAMP.mdp as mdp

##
# Scene definition
##

# 基座扰动的平移/旋转速度范围；x/y/z 是直线方向，roll/pitch/yaw 是绕轴旋转。
VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}


# 【类总览 MySceneCfg】定义地面、机器人占位、灯光和接触传感器。
@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    # 【场景】平地材质决定接触摩擦和弹性；visual_material 只影响外观，不是 AMP 学习目标。
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    # robots
    # MISSING 表示基类未指定具体机器人；G1FlatEnvCfg.__post_init__ 会填入 G1 资产配置。
    robot: ArticulationCfg = MISSING
    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    # 接触传感器为各刚体保存近期接触力；奖励和非法接触终止项通过它检测接触。
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    )


##
# MDP settings
##


# 【类总览 CommandsCfg】公共命令占位；Punch 子类提供目标位置/时序命令。
@configclass
class CommandsCfg:
    pass


# 【类总览 ActionsCfg】说明策略的数字如何变成仿真器里的关节位置目标。
@configclass
class ActionsCfg:
    # 【动作语义】策略输出经 scale 缩放后加默认关节角，作为关节位置目标；不是直接给每个关节一个力矩。
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)


# 【类总览 ObservationsCfg】划分 actor、critic 和判别器三个输入组。
@configclass
class ObservationsCfg:
    # 【类总览 ObservationsCfg.PolicyCfg】actor 使用的状态项集合，按配置顺序拼接。
    @configclass
    class PolicyCfg(ObsGroup):
        # 【actor观测】投影重力、基座速度、关节状态和上一次动作拼接；观测是当前机器人信息，动作是策略发出的控制量。
        projected_gravity   = ObsTerm(func=mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot")})
        base_lin_vel        = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5))
        base_ang_vel        = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        # joint_pos_rel 是实际关节角减默认关节角；joint_vel_rel 类似；noise 表示观测扰动，不改真实物理关节状态。
        joint_pos           = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel           = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions             = ObsTerm(func=mdp.last_action)
        # 【函数总览 ObservationsCfg.PolicyCfg.__post_init__】配置实例创建后的补充设置；不是训练循环，执行时机与 actor 的 train() 无关。
        def __post_init__(self):
            # 启用观测噪声，并将本组各项在特征维拼为一个向量。
            self.enable_corruption = True
            self.concatenate_terms = True

    # 【类总览 ObservationsCfg.PrivilegedCfg】价值网络使用的观测，本例不加 actor 那些观测噪声。
    @configclass
    class PrivilegedCfg(ObsGroup):
        # 【critic观测】本配置使用无噪声状态；critic 可看到比 actor 更干净的信息，这叫非对称 actor-critic。
        projected_gravity   = ObsTerm(func=mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot")})
        base_lin_vel        = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel        = ObsTerm(func=mdp.base_ang_vel)
        joint_pos           = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel           = ObsTerm(func=mdp.joint_vel_rel)
        actions             = ObsTerm(func=mdp.last_action)

    # observation groups
    # policy、critic、amp 是三个不同用途的观测组；AMP特征送判别器，不自动等于 actor 输入。
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()
    amp:    AMPObsBaiscCfg = AMPObsBaiscCfg()


# 【类总览 EventCfg】按 startup/reset/interval 调用随机化或重置函数。
@configclass
class EventCfg:
    # startup
    # 【启动随机化】startup 在初始化阶段改变接触材质/质心，让策略适应模型差异。
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # 【重置事件】可从专家运动抽一帧作为初始姿态；G1 Punch 子类把此项设为 None，因此当前 Punch 不走此重置。
    reset_to_ref_motion_dataset = EventTerm(
        func=mdp.reset_to_ref_motion_dataset,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0, 0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "joint_position_range": (0.0, 0.0),
            "joint_velocity_range": (0.0, 0.0),
        },
    )

    # interval
    # 【间隔事件】随机推机器人，培养抗扰动能力；interval_range_s 是事件间隔秒数，不是 PPO 迭代数。
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )


# 【类总览 RewardsCfg】公共任务评分项；只定义函数和权重，运行时才计算。
@configclass
class RewardsCfg:
    # 【任务奖励】正权重鼓励存活；负权重惩罚动作突变、越关节软限位和不希望的接触。
    # RewTerm 绑定函数/参数/权重；Isaac Lab RewardManager 再按其步长规则汇总为环境返回的任务奖励。
    alive = RewTerm(func=mdp.is_alive, weight=2)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    # 正则表达式排除脚踝和指定手腕刚体；实际排除哪些身体由传感器名称匹配决定。
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )


# 【类总览 TerminationsCfg】定义哪些条件结束单环境回合。
@configclass
class TerminationsCfg:
    # 【结束回合】time_out 是时间截断；接触/低高度/坏朝向是提前终止。它们与 rollout 收满24步是不同事件。
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg(
            "contact_forces", 
            body_names="torso_link"
        ), "threshold": 1.0},
    )
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


# 【类总览 CurriculumCfg】课程学习占位，当前没有添加课程项。
@configclass
class CurriculumCfg:
    pass


##
# Environment configuration
##


# 【类总览 AMPEnvCfg】把上述配置装配成完整环境；具体机器人和拳击行为在 G1 子类中补齐。
@configclass
class AMPEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    # 默认并行4096个环境，可被 --num_envs 覆盖；scene 参数没有决定每回合多少步。
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # 【函数总览 AMPEnvCfg.__post_init__】配置实例创建后的补充设置；不是训练循环，执行时机与 actor 的 train() 无关。
    def __post_init__(self):
        """Post initialization."""
        # general settings
        # 【时间单位】每控制步推进4个物理子步；每物理步0.005秒，因此控制周期0.02秒（50Hz）。
        # 10秒回合上限约500控制步；24步采样片段约0.48秒，所以一个回合通常跨多个训练轮次。
        self.decimation = 4
        self.episode_length_s = 10.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # viewer settings
        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
