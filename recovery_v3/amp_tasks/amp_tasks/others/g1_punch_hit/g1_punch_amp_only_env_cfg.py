# 【中文学习注释｜服务器原文件】
# 在公共 AMP 环境上添加 G1 资产、拳击命令、奖励和重置规则。
# 真正的任务奖励公式跳到 mdp/rewards.py；AMP风格奖励跳到 rsl_rl_amp/modules/amp_discriminator.py。
# 讲解按代码段组织；新增注释不参与执行。
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import EventTermCfg  as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm

from robotlib.beyondMimic.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from robotlib.robot_keys.g1_29d import g1_key_body_names

from amp_tasks.others.amp_env_cfg import AMPEnvCfg, RewardsCfg, EventCfg, ObservationsCfg
from beyondAMP.obs_groups import AMPObsBaiscCfg, AMPObsBodySoftTrackCfg, AMPObsBodyHardTrackCfg

from . import mdp as punch_mdp
from isaaclab.envs import mdp

def reset_mixed_joints(env,env_ids,position_range,velocity_range,ready_fraction=0.):
    import torch
    # 评估默认保留旧初始化。训练入口设置为 0.7，独立地为每个重置环境抽样。
    if ready_fraction == 0.:
        return mdp.reset_joints_by_scale(env,env_ids,position_range,velocity_range)
    if env_ids is None:
        env_ids=torch.arange(env.num_envs,device=env.device)
    ready=torch.rand(len(env_ids),device=env.device)<ready_fraction
    mdp.reset_joints_by_offset(env,env_ids[ready],(-.03,.03),(0.,0.))
    mdp.reset_joints_by_scale(env,env_ids[~ready],position_range,velocity_range)


def vision_target(env,command_name):
    return env.command_manager.get_term(command_name).actor_command

# 【类总览 G1PunchCommands】指定拳击命令对象、资产名称与使用的手。
@configclass
class G1PunchCommands:
    # 手选择列表这里只有右手；命令向量包含目标3维、进度1维、手编号1维。
    punch_command = punch_mdp.UniformPunchCommandCfg(
        asset_name="robot",
        hand_names=["right_wrist_yaw_link"],
        # 每回合一个固定世界目标；reset 时重采样，回合内不会自动换题。
        resampling_time_range=(1.0e9, 1.0e9),
    )

# 【类总览 G1PunchObservationsCfg】继承普通机器人观测，再给 actor/critic 添加任务目标。
@configclass
class G1PunchObservationsCfg(ObservationsCfg):
    # 【类总览 G1PunchObservationsCfg.PolicyCfg】继承父类的状态项，并额外暴露拳击命令。
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        # 把生成的拳击命令加入 actor 输入，让机器人知道目标；critic 也加入同一命令。
        punch_command   = ObsTerm(func=vision_target, params={"command_name": "punch_command"})
    
    # 【类总览 G1PunchObservationsCfg.PrivilegedCfg】critic 同样看到拳击命令，预测当前任务的未来混合收益。
    @configclass
    class PrivilegedCfg(ObservationsCfg.PrivilegedCfg):
        punch_command   = ObsTerm(func=mdp.generated_commands, params={"command_name": "punch_command"})
    
    # actor/critic网络配置对象，runner稍后据此创建有权重的网络实例。
    policy = PolicyCfg()
    critic = PrivilegedCfg()
        
# 【类总览 G1PunchRewardsCfg】注册四个拳击任务奖励；这些函数每次计算返回每环境一个数字。
@configclass
class G1PunchRewardsCfg(RewardsCfg):
    # 【拳击奖励】保留距离/朝向速度/稳定项，关闭总手速项，新增一次性成功项；权重之和无需为1。
    punch_dist_reward = RewTerm(
        punch_mdp.punch_dist_reward,
        params={"command_name": "punch_command"},
        weight=0.3
    )
    punch_velocity_reward = RewTerm(
        punch_mdp.punch_velocity_reward,
        params={"command_name": "punch_command"},
        weight=0.3
    )
    # 旧函数只奖励时间窗内总手速，不检查命中；本实验关闭。
    punch_on_time_hit_reward = RewTerm(
        punch_mdp.punch_on_time_hit_reward,
        params={"command_name": "punch_command"},
        weight=0.0
    )
    # 每回合首次真正按时命中才发一次，RewardManager还会乘控制步长。
    punch_success_reward = RewTerm(
        punch_mdp.punch_success_reward,
        params={"command_name": "punch_command"},
        weight=50.0
    )
    punch_post_hit_stability_reward = RewTerm(
        punch_mdp.punch_post_hit_stability_reward,
        params={"command_name": "punch_command"},
        weight=0.3
    )

    # 三项均有界，RewardManager 会再乘以 0.02s。减速项使用负权重。
    fist_return = RewTerm(punch_mdp.fist_return,params={"command_name":"punch_command"},weight=.14)
    torso_upright = RewTerm(punch_mdp.torso_upright,params={"command_name":"punch_command"},weight=.10)
    fist_late_speed = RewTerm(punch_mdp.fist_late_speed,params={"command_name":"punch_command"},weight=-.06)

# 【类总览 G1PunchEvents】随机重置基座/关节，关闭参考运动重置。
@configclass
class G1PunchEvents(EventCfg):
    # 【重置】随机化基座位置/偏航和关节状态；reset 只针对已结束回合或显式重置的环境。
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=reset_mixed_joints,
        mode="reset",
        params={
            "ready_fraction": 0.0,
            "position_range": (-1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )
    # 【函数总览 G1PunchEvents.__post_init__】先保留父类初始化规则，再关闭参考运动重置事件。
    def __post_init__(self):
        super().__post_init__()
        # 禁用继承来的专家姿态重置，所以当前任务并非每个回合都从老师的一帧开始。
        self.reset_to_ref_motion_dataset = None

# 【类总览 G1FlatEnvCfg】组合具体 G1、拳击观测、命令、奖励和事件。
@configclass
class G1FlatEnvCfg(AMPEnvCfg):
    observations = G1PunchObservationsCfg()
    rewards = G1PunchRewardsCfg()
    events = G1PunchEvents()
    commands = G1PunchCommands()
    # 【函数总览 G1FlatEnvCfg.__post_init__】先设通用物理时间参数，再填 G1 模型和动作缩放。
    def __post_init__(self):
        super().__post_init__()
        # 单目标短回合实验：控制步 0.02 秒，3 秒对应最多 150 个控制步。
        # 保留原命中窗口；首次成功发奖后不立即结束，继续运行至时限或失败。
        self.episode_length_s = 3.0
        # 【装配机器人】replace 生成适配当前环境路径的资产配置；关节动作 scale 来自机器人控制参数。
        self.scene.robot = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = G1_ACTION_SCALE
        
