# 【中文学习注释｜服务器原文件】
# 拳击任务的目标和状态管理器。它生成“要往哪里打/何时打/用哪只手”的命令，不生成策略动作。
# N=并行环境数；[N,3] 每行一个三维位置；_w=世界坐标系，_b=基座坐标系。
# 讲解按代码段组织；新增注释不参与执行。
import torch
from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.assets import Articulation
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG

# 【类总览 UniformPunchCommand】CommandTerm 子类，维护目标/计时/命中，供观测、奖励和评估共用。
class UniformPunchCommand(CommandTerm):
    """Uniform punch target command (position + time + hand)."""

    cfg: "UniformPunchCommandCfg"

    # 【函数总览 UniformPunchCommand.__init__】输入配置和环境；调用父类接好设备/环境数量，再建立逐环境状态表。
    def __init__(self, cfg: "UniformPunchCommandCfg", env):
        if len(cfg.resampling_time_range) != 2:
            raise ValueError("resampling_time_range must contain two values; use (1.0e9, 1.0e9) for one target per episode")
        super().__init__(cfg, env)

        # self.robot 引用 env.scene 中已有机器人对象；类似 C++ 指针/引用，未复制一台机器人。
        self.robot: Articulation = env.scene[cfg.asset_name]

        # hand body indices (0: left, 1: right)
        # 把配置的身体名称查成仿真器身体编号；preserve_order=True 保持名称列表顺序。
        self.hand_ids = torch.tensor(
            self.robot.find_bodies(cfg.hand_names, preserve_order=True)[0],
            device=self.device,
            dtype=torch.long,
        )

        assert len(self.hand_ids)==1
        self._body = int(self.hand_ids[0].item())
        self._offset = torch.tensor(cfg.fist_offset, device=self.device).expand(self.num_envs,3)
        # 评估默认用最终范围及 5cm，只有训练入口开启课程。
        self._observed = torch.zeros((self.num_envs,3), device=self.device)
        self._frames = torch.zeros((3,self.num_envs,3), device=self.device)
        self._slow = torch.zeros((self.num_envs,1),dtype=torch.bool,device=self.device)
        self._radius = torch.full((self.num_envs,),cfg.hit_check.pos_eps,device=self.device)
        self._frame_step = -1
        self._episode_counts = torch.zeros(2,device=self.device,dtype=torch.long)
        self._valid_episode = torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        # 物理步每 5ms 采样，单个控制步内任一物理步达标都保留。
        self._sub_hit = torch.zeros_like(self._valid_episode)
        self._sub_geom = torch.zeros_like(self._valid_episode)
        self._legacy_seen = torch.zeros_like(self._valid_episode)
        self._legacy_total = torch.zeros((),device=self.device,dtype=torch.long)
        self._strict_seen = torch.zeros_like(self._valid_episode)
        self._strict_total = torch.zeros_like(self._legacy_total)
        self._strict_step = torch.zeros_like(self._valid_episode)
        self._recover_at = torch.full((self.num_envs,),1.20,device=self.device)
        self._torso = self.robot.body_names.index('torso_link')
        # 实测默认站姿下拳端相对 torso_link 的位置，单位米。
        self._ready_xyz = torch.tensor(cfg.ready_fist_torso,device=self.device)
        self._phase_mix = 1.0
        self._sub_index = 0
        self._collecting = False
        self._sampler_ready = False
        # command buffers
        # 【每环境状态表】分配目标位置、手编号、计时和布尔标志；zeros 只是初始值，新命令产生后才更新。
        self._p_target_b    = torch.zeros((self.num_envs, 3), device=self.device)
        self._p_target_w    = torch.zeros((self.num_envs, 3), device=self.device)
        self._hand_id       = torch.zeros((self.num_envs, 1), device=self.device)

        # internal clock (time since command was sampled)
        self._elapsed_time = torch.zeros((self.num_envs, 1), device=self.device)
        # 用控制步计数计算经过时间；重复读取不多计时，自动 reset 后从 0 开始。
        self._sampled_at_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        
        self.on_time_hit = torch.zeros((self.num_envs, ), device=self.device).bool()
        self.geom_hit = torch.zeros((self.num_envs, ), device=self.device).bool()
        # 每环境记录本回合是否已领取成功奖励；当前任务每回合仅一个命令。
        self.success_reward_paid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._is_punch_action_time = torch.zeros((self.num_envs, ), device=self.device).bool()
        self._is_expected_hit_time = torch.zeros((self.num_envs, ), device=self.device).bool()
        self._is_pre_action = torch.ones((self.num_envs, ), device=self.device).bool()
        self._is_post_action = torch.zeros((self.num_envs, ), device=self.device).bool()

    # --------------------------------------------------------------------- #
    # Sampling
    # --------------------------------------------------------------------- #

    # 【函数总览 UniformPunchCommand._resample_command】输入需要更新的环境编号；抽目标、变换世界位置、可选抽手并清计时。
    def _resample_command(self, env_ids: torch.Tensor):
        """Sample a new punch command."""
        # 【采样目标】ranges 是区间配置，不是策略网络；env_ids 指这次要重采样的环境编号。
        cfg = self.cfg.ranges
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        ranges, radius = self.course()
        samples = torch.empty((len(env_ids), 3), device=self.device)
        for axis, bounds in enumerate(ranges):
            samples[:,axis].uniform_(*bounds)
        self._p_target_b[env_ids] = samples
        self._radius[env_ids] = radius
        # 首帧已经定位才发指令。清空该环境上回合的历史，避免跳到旧目标。
        initial = samples + self._noise(samples)
        self._frames[:,env_ids] = initial.unsqueeze(0)
        self._observed[env_ids] = initial
        self._slow[env_ids] = torch.rand((len(env_ids),1),device=self.device)<0.5
        if not self._sampler_ready:
            self._bind_physics_sampler(self._env)
            self._sampler_ready = True
        was_valid=self._valid_episode[env_ids]
        self._legacy_total += (self._legacy_seen[env_ids] & was_valid).sum()
        self._strict_total += (self._strict_seen[env_ids] & was_valid).sum()
        self._strict_seen[env_ids] = False
        self._strict_step[env_ids] = False
        self._recover_at[env_ids] = self.cfg.ranges.punch_expected_time_range[1]
        self._legacy_seen[env_ids] = False
        self._sub_hit[env_ids] = False
        self._sub_geom[env_ids] = False
        self._episode_counts[0] += was_valid.sum()
        self._episode_counts[1] += (self.success_reward_paid[env_ids] & was_valid).sum()
        self._valid_episode[env_ids] = True

        # base (anchor) pose in world
        # 【坐标变换】世界目标 = R(基座朝向)×基座系目标 + 基座世界位置；quat_apply 用四元数表示的旋转。
        base_pos_w = self.robot.data.root_pos_w[env_ids]        # (N, 3)
        base_quat_w = self.robot.data.root_quat_w[env_ids]      # (N, 4)
        # convert to world frame and store persistently
        self._p_target_w[env_ids] = quat_apply(base_quat_w, self._p_target_b[env_ids]) + base_pos_w


        # 双手模式才随机选0/1；单手模式维持默认0，即 hand_ids 列表中第一个身体，不意味着左手。
        if self.cfg.use_duel_hand:
            # which hand to use: 0 = left, 1 = right
            self._hand_id[env_ids, 0] = torch.randint(
                low=0, high=2, size=(len(env_ids),), device=self.device
            )

        # reset timer
        # 新命令重置计时和命中记录；后续 _update_hit_info 每次覆盖命中，不是“曾命中过就永久为真”。
        self._elapsed_time[env_ids, 0] = 0.0
        self._sampled_at_step[env_ids] = self._env.common_step_counter
        self.on_time_hit[env_ids] = False
        self.geom_hit[env_ids] = False
        # 只清除本次reset/新命令对应环境的领取记录，不影响仍在运行的环境。
        self.success_reward_paid[env_ids] = False
        self._is_pre_action[env_ids] = True
        self._is_post_action[env_ids] = False
        self._refresh_time_flags()

    # 【函数总览 UniformPunchCommand._update_command】推进计时，更新时窗标志和命中；本函数不调用 PPO、不修改网络参数。
    def _update_command(self):
        """
        Update internal timer.
        Resampling is event-driven (typically by task or reset),
        so we do NOT auto-resample here.
        """
        self._refresh_time_flags()

        # 开关打开才随基座移动重算相对目标；世界目标保持不动。默认开启，_p_target_b 表达当前基座看到的固定世界目标。
        if self.cfg.update_base_frame_target:
            # recompute target in current base frame from fixed world target
            base_pos_w = self.robot.data.root_pos_w        # (N, 3)
            base_quat_w = self.robot.data.root_quat_w      # (N, 4)
            self._p_target_b = quat_apply_inverse(base_quat_w, self._p_target_w - base_pos_w)
        
        self._update_hit_info()
        self._advance_camera()

    def course(self):
        cfg=self.cfg
        full=(cfg.ranges.pos_x, cfg.ranges.pos_y, cfg.ranges.pos_z)
        if not cfg.train_course:
            return full,cfg.hit_check.pos_eps
        it=self._env.common_step_counter / cfg.steps_per_iteration
        spread=max(0.,min(1.,(it-500)/2000))
        tighten=max(0.,min(1.,(it-1500)/1500))
        bounds=[tuple(a+(b-a)*spread for a,b in zip(start,end))
                for start,end in zip(cfg.start_box,full)]
        return bounds,0.08+(cfg.hit_check.pos_eps-0.08)*tighten

    def _noise(self, xyz):
        # 数值模拟视觉误差，尚未用实机采集的误差分布拟合。
        return torch.randn_like(xyz).clamp(-3,3)*self.cfg.camera_sigma_m

    def _advance_camera(self):
        step=self._env.common_step_counter
        if step==self._frame_step:
            return
        self._frame_step=step
        # 50 Hz 控制、30 Hz 采样，帧间保持上一个测量。每回合延迟 1 或 2 个控制步。
        if step*self.cfg.camera_hz//50 != (step-1)*self.cfg.camera_hz//50:
            self._observed.copy_(self._p_target_b + self._noise(self._p_target_b))
        self._frames[step%3].copy_(self._observed)

    @property
    def actor_command(self):
        k=self._env.common_step_counter
        xyz=torch.where(self._slow,self._frames[(k-2)%3],self._frames[(k-1)%3])
        return torch.cat([xyz,self.skill_progress,self._hand_id],dim=-1)


    def _refresh_time_flags(self):
        # common_step_counter 每执行一个控制步加 1。step_dt=physics_dt×decimation。
        # 奖励先于 CommandManager.compute 执行，因此奖励读取时也刷新，避免时间窗滞后一拍。
        self._elapsed_time[:, 0] = (
            self._env.common_step_counter - self._sampled_at_step
        ) * self._env.step_dt
        # update time-based flags
        # 【时间窗】从[N,1]压成[N]，每环境按当前时间判断是否可出拳、是否预期命中、是否结束动作。
        t = self._elapsed_time.squeeze(-1)
        self._is_punch_action_time = (
            self.cfg.ranges.punch_action_time_range[0] <= t
        ) & (
            t <= self.cfg.ranges.punch_action_time_range[1]
        )
        self._is_expected_hit_time = (
            self.cfg.ranges.punch_expected_time_range[0] <= t
        ) & (
            t <= self.cfg.ranges.punch_expected_time_range[1]
        )
        self._is_pre_action = t < self.cfg.ranges.punch_action_time_range[0]
        self._is_post_action = t > self.cfg.ranges.punch_action_time_range[1]
        
    # 【函数总览 UniformPunchCommand._update_metrics】计算逐环境日志数据，便于监控目标误差和手速。
    def _update_metrics(self):
        # compute hand-to-target position error
        # metrics 只记录日志：手到目标距离、手总速度；不会直接触发网络反向传播。
        error_vec = self.hand_pos_w - self.target_pos_w
        self.metrics["punch/hand_pos_error"] = torch.norm(error_vec, dim=-1)
        
        # compute hand linear speed
        self.metrics["punch/hand_speed"] = torch.norm(self.hand_lin_vel_w, dim=-1)
        
        # log elapsed time
        # self.metrics["punch/elapsed_time"] = self._elapsed_time.squeeze(-1)
        
        # log hit-related flags (cast to float)
        # self.metrics["punch/geom_hit"] = self.geom_hit.float()
        # self.metrics["punch/on_time_hit"] = self.on_time_hit.float()
        # self.metrics["punch/is_action_time"] = self._is_punch_action_time.float()
        # self.metrics["punch/is_expected_hit_time"] = self._is_expected_hit_time.float()

    # 【函数总览 UniformPunchCommand._update_hit_info】由位置、速度和时窗更新本控制时刻的命中标志。
    def _bind_physics_sampler(self, env):
        # 仅在当前任务实例内挂接。reset 的场景刷新不计为物理步。
        assert env.cfg.decimation == 4 and abs(env.physics_dt - .005) < 1.e-8
        original_pre = env.recorder_manager.record_pre_step
        original_update = env.scene.update
        def begin_control_step(*args, **kwargs):
            result = original_pre(*args, **kwargs)
            self._sub_index = 0
            self._strict_step.zero_()
            self._sub_hit.zero_()
            self._sub_geom.zero_()
            self._collecting = True
            return result
        def after_physics(*args, **kwargs):
            result = original_update(*args, **kwargs)
            if self._collecting:
                self._sub_index += 1
                self._sample_physics(self._sub_index)
                self._collecting = self._sub_index < env.cfg.decimation
            return result
        env.recorder_manager.record_pre_step = begin_control_step
        env.scene.update = after_physics

    def _sample_physics(self, substep):
        # common_step_counter 在四个物理步全部结束后才加一，按整数物理步比较边界。
        env = self._env
        ticks = (env.common_step_counter - self._sampled_at_step) * env.cfg.decimation + substep
        lo, hi = self.cfg.ranges.punch_expected_time_range
        inside = (ticks >= round(lo/env.physics_dt)) & (ticks <= round(hi/env.physics_dt))
        matches = self._geometry()
        self._sub_geom |= matches
        self._sub_hit |= matches & inside
        # 原标准并行记账。同一回合即使提前获得新奖励，也继续测原窗口。
        strict = matches & (ticks >= round(.5/env.physics_dt)) & (ticks <= round(1./env.physics_dt))
        self._strict_step |= strict
        self._strict_seen |= strict
        if substep == env.cfg.decimation:
            self._legacy_seen |= strict

    def _update_hit_info(self):
        # 读取本控制步内累计的结果，重复读不会推进时钟或再次发奖。
        self.geom_hit = self._sub_geom.clone()
        self.on_time_hit = self._sub_hit.clone()

    def _geometry(self):
        pos_eps      = self._radius 
        vel_min      = self.cfg.hit_check.vel_min 
        hand_pos_w   = self.hand_pos_w
        hand_vel_w   = self.hand_lin_vel_w
        target_pos_w = self.target_pos_w

        # geometry
        # 【命中判定】先算距离，再算“朝向目标”的手速度分量。仅很快但背离目标不算命中。
        dist = torch.norm(hand_pos_w - target_pos_w, dim=-1)

        dir_vec = target_pos_w - hand_pos_w
        # 单位方向=目标差向量/长度；clamp_min(1e-6) 防止除零。点乘投影可正可负，单位为米/秒。
        dir_unit = dir_vec / dir_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        vel_proj = torch.sum(hand_vel_w * dir_unit, dim=-1)

        # geom_hit = 距离<该回合半径 且 朝向速度>0.5米/秒；on_time 再要求预期时间窗为真。
        geom_hit = (dist < pos_eps) & (vel_proj > vel_min)
        return geom_hit

    # --------------------------------------------------------------------- #
    # Interface
    # --------------------------------------------------------------------- #

    # 【函数总览 UniformPunchCommand.hand_indices】property 属性访问时执行：返回每环境当前选手对应的仿真身体编号。
    @property
    def hand_indices(self):
        # _hand_id 是列表内部选择编号，hand_ids 是仿真身体编号；两级索引把“第几只手”映射成实际身体。
        hand_id = self._hand_id[:, 0].long()
        hand_indices = self.hand_ids[hand_id]
        return hand_indices
    
    # 【函数总览 UniformPunchCommand.hand_pos_w】property，按环境/手编号从仿真缓存取世界位置[N,3]。
    @property
    def hand_pos_w(self):
        d=self.robot.data
        return d.body_link_pos_w[:,self._body]+quat_apply(d.body_link_quat_w[:,self._body],self._offset)

    @property
    def hand_lin_vel_w(self):
        d=self.robot.data
        offset_w=quat_apply(d.body_link_quat_w[:,self._body],self._offset)
        return d.body_link_lin_vel_w[:,self._body]+torch.linalg.cross(d.body_link_ang_vel_w[:,self._body],offset_w)

    # 【函数总览 UniformPunchCommand.command】property，返回给 actor/critic 观察的[N,5]命令向量；不是关节动作。
    @property
    def command(self) -> torch.Tensor:
        """
        Returns:
            (N, 5) tensor:
            [p_target_b (3), _t_hit (1), hand_id (1)]
        """
        # cat(dim=-1)按列拼成[N,5]，顺序为目标xyz、skill_progress、手选择编号；原docstring的_t_hit非本行实际字段。
        return torch.cat([self._p_target_b, self.skill_progress, self._hand_id], dim=-1)

    # 【函数总览 UniformPunchCommand.skill_progress】property，把计时映射并裁剪为进度数字[N,1]；准确映射看下面公式。
    @property
    def skill_progress(self):
        self._refresh_time_flags()
        # 最终时间输入从回合开始递增，到 1.2s 饱和。旧模型微调时逐步过渡。
        new = (self._elapsed_time / self.cfg.ranges.punch_action_time_range[1]).clamp(0, 1)
        if self._phase_mix >= 1.0:
            return new
        lo, hi = .5, 1.0  # 恢复旧模型时必须沿用它原来看到的编码
        old = ((self._elapsed_time - (lo + hi) / 2) / (hi - lo)).clamp(0, 1)
        return torch.lerp(old, new, self._phase_mix)

    # 【函数总览 UniformPunchCommand.is_punch_action_time】返回当前是否在出拳时间窗的[N]布尔表。
    @property
    def is_punch_action_time(self) -> torch.Tensor:
        """Boolean flag indicating if currently in punch action time window."""
        self._refresh_time_flags()
        return self._is_punch_action_time

    # 【函数总览 UniformPunchCommand.is_expected_hit_time】返回当前是否在期望命中时间窗的[N]布尔表。
    @property
    def is_expected_hit_time(self) -> torch.Tensor:
        """Boolean flag indicating if currently in expected hit time window."""
        self._refresh_time_flags()
        return self._is_expected_hit_time

    # 【函数总览 UniformPunchCommand.is_pre_action】返回当前是否仍在动作前阶段。
    @property
    def is_pre_action(self):
        self._refresh_time_flags()
        return self._is_pre_action

    # 【函数总览 UniformPunchCommand.is_post_action】返回当前是否超过出拳时间窗末尾。
    @property
    def is_post_action(self):
        self._refresh_time_flags()
        return self._is_post_action

    # 【函数总览 UniformPunchCommand.target_pos_b】返回基座系目标[N,3]；更新时机受 update_base_frame_target 控制。
    @property
    def target_pos_b(self) -> torch.Tensor:
        """Target position in base frame."""
        return self._p_target_b
    
    # 【函数总览 UniformPunchCommand.target_pos_w】返回命令采样时确定的世界系目标[N,3]。
    @property
    def target_pos_w(self) -> torch.Tensor:
        """Target position in world frame (for visualization / debug)."""
        return self._p_target_w

    # --------------------------------------------------------------------- #
    # Debug visualization
    # --------------------------------------------------------------------- #

    # 【调试显示】标记对象只负责可视化；目标坐标和命中判断在前面的数值逻辑中完成。
    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
            self.goal_pose_visualizer.set_visibility(True)
            self.current_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)
                self.current_pose_visualizer.set_visibility(False)

    # 【函数总览 UniformPunchCommand._debug_vis_callback】仿真可视化回调：将当前目标/手位姿写到显示标记。
    def _debug_vis_callback(self, event):
        # robot might be de-initialized
        if not self.robot.is_initialized:
            return

        # visualize punch target (position only, no orientation)
        p_w = self.target_pos_w
        # 单位四元数[w,x,y,z]=[1,0,0,0]表示无旋转；目标只展示位置，手标记展示完整位姿。
        q_identity = torch.zeros((self.num_envs, 4), device=self.device)
        q_identity[:, 0] = 1.0

        self.goal_pose_visualizer.visualize(p_w, q_identity)

        # visualize selected hand current pose
        hand_pose_w = self.robot.data.body_link_pose_w[torch.tensor(range(self.num_envs), device=self.device), self.hand_indices]

        self.current_pose_visualizer.visualize(self.hand_pos_w, hand_pose_w[:, 3:7])


# 【类总览 UniformPunchCommandCfg】命令配置；class_type 连接实现类，嵌套配置保存采样范围和命中阈值。
@configclass
class UniformPunchCommandCfg(CommandTermCfg):
    """Uniform punch command generator."""

    # class_type 告诉 CommandManager 实例化哪个实现类；带冒号的是类型提示，等号右侧才是实际值。
    class_type: type = UniformPunchCommand
    # 远大于回合长度的有限间隔：每回合只抽一次；uniform_ 不接受无穷大。
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    asset_name: str = MISSING
    """Robot asset name."""

    hand_names: tuple[str, str] = MISSING
    """(left_hand, right_hand) body names."""
    
    ready_fist_torso: tuple = (0.22258, -0.20124, -0.19904)
    train_course: bool = False
    steps_per_iteration: int = 24
    start_box: tuple = ((0.34,0.46),(-0.18,-0.06),(0.16,0.26))
    camera_hz: int = 30
    camera_sigma_m: float = 0.005
    fist_offset: tuple = (0.167,0.039,0.006)
    use_duel_hand: bool = False
    """Whether using two hand to hit"""
    
    update_base_frame_target: bool = True
    """Express the fixed world target in the robot's current base frame for observations."""

    # 【类总览 UniformPunchCommandCfg.HitCheck】命中检测阈值集合；具体哪些字段生效看实现中的读取。
    @configclass
    class HitCheck:
        # pos_eps/vel_min 被命中函数读取；此实现 time_eps 没有参与 _update_hit_info 的实际条件。
        pos_eps     : float = 0.05
        vel_min     : float = 0.5
        time_eps    : float = 0.15

    # 【类总览 UniformPunchCommandCfg.Ranges】目标位置区间和动作/命中时间窗。
    @configclass
    class Ranges:
        """Sampling ranges in base frame."""

        # 目标坐标按采样时基座参考变换；z 参与加上基座世界位置，不能直接当固定离地高度。
        # 最终球心范围，以初始骨盆为原点。
        pos_x: tuple[float, float] = (0.30, 0.50)
        pos_y: tuple[float, float] = (-0.24, 0.00)
        pos_z: tuple[float, float] = (0.10, 0.32)
        
        # Action execution window (when punch-like motion is allowed)
        punch_action_time_range: tuple[float, float] = (0.0, 1.2)
        
        # Expected hit timing window (for on-time evaluation)
        punch_expected_time_range: tuple[float, float] = (0.3, 1.2)

    hit_check: HitCheck = HitCheck()
    ranges: Ranges = Ranges()

    visualize: bool = True
    """Whether to visualize punch target."""

    goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/punch_target"
    )
    current_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/hand_pose"
    )
