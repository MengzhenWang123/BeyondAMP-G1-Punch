"""Continuous multi-target punch command with WAIT -> ATTACK -> RECOVER -> WAIT state machine."""

from dataclasses import MISSING
import torch

from isaaclab.utils import configclass
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.assets import Articulation
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG

PHASE_WAIT = 0
PHASE_ATTACK = 1
PHASE_RECOVER = 2


class UniformPunchCommand(CommandTerm):
    """Continuous punch target command with explicit WAIT/ATTACK/RECOVER state machine."""

    cfg: "UniformPunchCommandCfg"

    def __init__(self, cfg: "UniformPunchCommandCfg", env):
        if len(cfg.resampling_time_range) != 2:
            raise ValueError("resampling_time_range must contain two values")
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.hand_ids = torch.tensor(
            self.robot.find_bodies(cfg.hand_names, preserve_order=True)[0],
            device=self.device,
            dtype=torch.long,
        )
        assert len(self.hand_ids) == 1
        self._body = int(self.hand_ids[0].item())
        self._offset = torch.tensor(cfg.fist_offset, device=self.device).expand(self.num_envs, 3)

        self._observed = torch.zeros((self.num_envs, 3), device=self.device)
        self._frames = torch.zeros((3, self.num_envs, 3), device=self.device)
        self._slow = torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)
        self._radius = torch.full((self.num_envs,), cfg.hit_check.pos_eps, device=self.device)
        self._frame_step = -1

        # Continuous task statistics: [attack_finished, attack_hit, repeat_approach, recover_completed]
        self._task_counts = torch.zeros(4, device=self.device, dtype=torch.long)
        self._valid_episode = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._episode_counts = torch.zeros(2, device=self.device, dtype=torch.long)
        self._legacy_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._legacy_total = torch.zeros((), device=self.device, dtype=torch.long)
        self._strict_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._strict_total = torch.zeros((), device=self.device, dtype=torch.long)
        self._strict_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # Physics substep accumulators (200 Hz)
        self._sub_hit = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._sub_geom = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._sub_repeat_viol = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self._torso = self.robot.body_names.index("torso_link")
        self._ready_xyz = torch.tensor(cfg.ready_fist_torso, device=self.device)
        # v5.5 Expert Frame-179 boxing guard posture (upper-body 11-DOF weighted mean, zero Gaussian deadzone)
        guard_q = self.robot.data.default_joint_pos[0].clone()
        for jname, jval in (cfg.guard_joint_overrides or {}).items():
            if jname in self.robot.joint_names:
                guard_q[self.robot.joint_names.index(jname)] = jval
        self._guard_joint_pos = guard_q.unsqueeze(0)
        upper_specs = [
            ("waist_yaw_joint", 1.0),
            ("waist_roll_joint", 1.8),
            ("waist_pitch_joint", 1.5),
            ("right_shoulder_pitch_joint", 2.5),
            ("right_shoulder_roll_joint", 2.5),
            ("right_shoulder_yaw_joint", 1.5),
            ("right_elbow_joint", 3.0),
            ("left_shoulder_pitch_joint", 1.8),
            ("left_shoulder_roll_joint", 1.5),
            ("left_shoulder_yaw_joint", 1.0),
            ("left_elbow_joint", 2.0),
        ]
        u_ids, u_w = [], []
        for jname, w in upper_specs:
            if jname in self.robot.joint_names:
                u_ids.append(self.robot.joint_names.index(jname))
                u_w.append(w)
        self._upper_joint_ids = torch.tensor(u_ids, dtype=torch.long, device=self.device)
        u_w_t = torch.tensor(u_w, dtype=torch.float32, device=self.device)
        self._upper_joint_weights = (u_w_t / u_w_t.sum()).unsqueeze(0)
        self._upper_guard_pos = guard_q[self._upper_joint_ids].unsqueeze(0)
        self._neutral_target = torch.tensor(cfg.neutral_target_b, device=self.device)
        self._phase_mix = 1.0
        self._sub_index = 0
        self._collecting = False
        self._sampler_ready = False

        # State machine buffers
        self._phase = torch.full((self.num_envs,), PHASE_WAIT, dtype=torch.long, device=self.device)
        self._phase_start_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._wait_duration = torch.full((self.num_envs,), 1.5, device=self.device)
        self._recover_duration = torch.full((self.num_envs,), 1.5, device=self.device)
        self._init_yaw = torch.zeros(self.num_envs, device=self.device)
        self._has_latched_target = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._left_after_attack = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._task_repeat_flagged = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._manual_schedule = False  # If True, external eval script drives phase transitions

        # Command buffers
        self._p_target_b = torch.zeros((self.num_envs, 3), device=self.device)
        self._p_target_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._hand_id = torch.zeros((self.num_envs, 1), device=self.device)

        self._elapsed_time = torch.zeros((self.num_envs, 1), device=self.device)
        self._recover_elapsed = torch.zeros((self.num_envs, 1), device=self.device)
        self._sampled_at_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._recover_at = torch.full((self.num_envs,), 1.20, device=self.device)

        self.on_time_hit = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.geom_hit = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.success_reward_paid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.repeat_violation = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._is_punch_action_time = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self._is_expected_hit_time = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self._is_pre_action = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self._is_post_action = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

    # --------------------------------------------------------------------- #
    # Task / target activation (no robot reset)
    # --------------------------------------------------------------------- #

    def _sample_target_for_envs(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        ranges, radius = self.course()
        samples = torch.empty((len(env_ids), 3), device=self.device)
        for axis, bounds in enumerate(ranges):
            samples[:, axis].uniform_(*bounds)
        self.trigger_attack(env_ids, samples, radius=radius)

    def trigger_attack(self, env_ids: torch.Tensor, target_b: torch.Tensor, radius: float | None = None):
        """Latch a new target and transition env_ids into PHASE_ATTACK without resetting robot physics."""
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        target_b = torch.as_tensor(target_b, device=self.device, dtype=torch.float32)
        if radius is None:
            radius = self.cfg.hit_check.pos_eps

        self._p_target_b[env_ids] = target_b
        self._radius[env_ids] = radius
        base_pos_w = self.robot.data.root_pos_w[env_ids]
        base_quat_w = self.robot.data.root_quat_w[env_ids]
        self._p_target_w[env_ids] = quat_apply(base_quat_w, target_b) + base_pos_w

        initial = target_b + self._noise(target_b)
        self._frames[:, env_ids] = initial.unsqueeze(0)
        self._observed[env_ids] = initial
        self._slow[env_ids] = torch.rand((len(env_ids), 1), device=self.device) < 0.5

        step = self._env.common_step_counter
        self._phase[env_ids] = PHASE_ATTACK
        self._phase_start_step[env_ids] = step
        self._sampled_at_step[env_ids] = step
        self._elapsed_time[env_ids, 0] = 0.0
        self._recover_elapsed[env_ids, 0] = 0.0
        self._recover_at[env_ids] = self.cfg.ranges.punch_expected_time_range[1]
        self._has_latched_target[env_ids] = True
        self._left_after_attack[env_ids] = False
        self._task_repeat_flagged[env_ids] = False

        self.on_time_hit[env_ids] = False
        self.geom_hit[env_ids] = False
        self.success_reward_paid[env_ids] = False
        self.repeat_violation[env_ids] = False
        self._sub_hit[env_ids] = False
        self._sub_geom[env_ids] = False
        self._sub_repeat_viol[env_ids] = False
        self._strict_seen[env_ids] = False
        self._strict_step[env_ids] = False
        self._legacy_seen[env_ids] = False

    def _enter_recover(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        # Record exact per-task outcome when ATTACK finishes (hit or timeout)
        self._task_counts[0] += len(env_ids)
        self._task_counts[1] += self.success_reward_paid[env_ids].sum()
        step = self._env.common_step_counter
        self._phase[env_ids] = PHASE_RECOVER
        self._phase_start_step[env_ids] = step
        self._recover_elapsed[env_ids, 0] = 0.0
        self._recover_at[env_ids] = self._elapsed_time[env_ids, 0]
        lo, hi = self.cfg.recover_duration_range
        self._recover_duration[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(lo, hi)
        self._left_after_attack[env_ids] = False
        self._sub_repeat_viol[env_ids] = False
        self.repeat_violation[env_ids] = False

    def _enter_wait(self, env_ids: torch.Tensor, clear_target: bool = False):
        if len(env_ids) == 0:
            return
        step = self._env.common_step_counter
        self._phase[env_ids] = PHASE_WAIT
        self._phase_start_step[env_ids] = step
        lo, hi = self.cfg.between_wait_range
        self._wait_duration[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(lo, hi)
        if clear_target:
            self._has_latched_target[env_ids] = False
            self._p_target_b[env_ids] = self._neutral_target
            base_pos_w = self.robot.data.root_pos_w[env_ids]
            base_quat_w = self.robot.data.root_quat_w[env_ids]
            self._p_target_w[env_ids] = quat_apply(base_quat_w, self._neutral_target.expand(len(env_ids), 3)) + base_pos_w
            self._observed[env_ids] = self._neutral_target
            self._frames[:, env_ids] = self._neutral_target.view(1, 1, 3)

    # --------------------------------------------------------------------- #
    # Episode reset resampling
    # --------------------------------------------------------------------- #

    def _resample_command(self, env_ids: torch.Tensor):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        if not self._sampler_ready:
            self._bind_physics_sampler(self._env)
            self._sampler_ready = True

        was_valid = self._valid_episode[env_ids]
        self._episode_counts[0] += was_valid.sum()
        self._episode_counts[1] += (self.success_reward_paid[env_ids] & was_valid).sum()
        self._valid_episode[env_ids] = True

        step = self._env.common_step_counter
        # Reset neutral target first
        self._p_target_b[env_ids] = self._neutral_target
        base_pos_w = self.robot.data.root_pos_w[env_ids]
        base_quat_w = self.robot.data.root_quat_w[env_ids]
        w, x, y, z = base_quat_w[:, 0], base_quat_w[:, 1], base_quat_w[:, 2], base_quat_w[:, 3]
        self._init_yaw[env_ids] = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        self._p_target_w[env_ids] = quat_apply(base_quat_w, self._neutral_target.expand(len(env_ids), 3)) + base_pos_w
        self._observed[env_ids] = self._neutral_target
        self._frames[:, env_ids] = self._neutral_target.view(1, 1, 3)
        self._slow[env_ids] = torch.rand((len(env_ids), 1), device=self.device) < 0.5
        self._radius[env_ids] = self.cfg.hit_check.pos_eps
        self._has_latched_target[env_ids] = False
        self._left_after_attack[env_ids] = False
        self._task_repeat_flagged[env_ids] = False

        self.on_time_hit[env_ids] = False
        self.geom_hit[env_ids] = False
        self.success_reward_paid[env_ids] = False
        self.repeat_violation[env_ids] = False
        self._sub_hit[env_ids] = False
        self._sub_geom[env_ids] = False
        self._sub_repeat_viol[env_ids] = False
        self._elapsed_time[env_ids, 0] = 0.0
        self._recover_elapsed[env_ids, 0] = 0.0
        self._sampled_at_step[env_ids] = step
        self._phase_start_step[env_ids] = step

        if self._manual_schedule:
            self._phase[env_ids] = PHASE_WAIT
            self._wait_duration[env_ids] = 1.0e6
            self._refresh_time_flags()
            return

        # Mix: initial WAIT (e.g. 80%) vs immediate ATTACK (20%)
        start_wait = torch.rand(len(env_ids), device=self.device) < self.cfg.initial_wait_prob
        wait_ids = env_ids[start_wait]
        atk_ids = env_ids[~start_wait]

        if len(wait_ids) > 0:
            self._phase[wait_ids] = PHASE_WAIT
            self._phase_start_step[wait_ids] = step
            lo, hi = self.cfg.initial_wait_range
            self._wait_duration[wait_ids] = torch.empty(len(wait_ids), device=self.device).uniform_(lo, hi)
            # Small fraction stays in pure WAIT for the entire episode to guarantee no false punches
            pure_wait = torch.rand(len(wait_ids), device=self.device) < self.cfg.pure_wait_episode_prob
            self._wait_duration[wait_ids[pure_wait]] = 1.0e6

        if len(atk_ids) > 0:
            self._sample_target_for_envs(atk_ids)

        self._refresh_time_flags()

    # --------------------------------------------------------------------- #
    # Per-control-step state machine update
    # --------------------------------------------------------------------- #

    def _update_command(self):
        self._refresh_time_flags()

        if self.cfg.update_base_frame_target:
            base_pos_w = self.robot.data.root_pos_w
            base_quat_w = self.robot.data.root_quat_w
            rel = quat_apply_inverse(base_quat_w, self._p_target_w - base_pos_w)
            self._p_target_b.copy_(torch.where(self._has_latched_target[:, None], rel, self._neutral_target.expand_as(rel)))

        self._update_hit_info()
        self._advance_camera()

        if self._manual_schedule:
            # In manual evaluation mode, still transition ATTACK -> RECOVER on hit or timeout
            attack_mask = self._phase == PHASE_ATTACK
            attack_timeout = attack_mask & (self._elapsed_time[:, 0] >= self.cfg.ranges.punch_action_time_range[1])
            hit_done = attack_mask & self.success_reward_paid
            to_recover = (hit_done | attack_timeout).nonzero(as_tuple=False).squeeze(-1)
            if len(to_recover) > 0:
                self._enter_recover(to_recover)
            return

        step = self._env.common_step_counter
        dt = self._env.step_dt
        phase_age = (step - self._phase_start_step).float() * dt

        # 1) ATTACK -> RECOVER (immediately after first hit OR attack timeout)
        attack_mask = self._phase == PHASE_ATTACK
        hit_done = attack_mask & self.success_reward_paid
        attack_timeout = attack_mask & (self._elapsed_time[:, 0] >= self.cfg.ranges.punch_action_time_range[1])
        to_recover = (hit_done | attack_timeout).nonzero(as_tuple=False).squeeze(-1)
        if len(to_recover) > 0:
            self._enter_recover(to_recover)

        # 2) RECOVER -> WAIT (after recover_duration; 50% keep old target latched, 50% clear target)
        recover_mask = self._phase == PHASE_RECOVER
        rec_done = (recover_mask & (phase_age >= self._recover_duration)).nonzero(as_tuple=False).squeeze(-1)
        if len(rec_done) > 0:
            self._task_counts[3] += len(rec_done)
            clear_mask = torch.rand(len(rec_done), device=self.device) < 0.5
            self._enter_wait(rec_done[clear_mask], clear_target=True)
            self._enter_wait(rec_done[~clear_mask], clear_target=False)

        # 3) WAIT -> ATTACK (when wait_duration expires, new ball appears)
        wait_mask = self._phase == PHASE_WAIT
        # Recompute phase_age for envs that were already in WAIT before this step
        wait_ready = (wait_mask & (phase_age >= self._wait_duration)).nonzero(as_tuple=False).squeeze(-1)
        if len(wait_ready) > 0:
            self._sample_target_for_envs(wait_ready)

        self._refresh_time_flags()

    def course(self):
        cfg = self.cfg
        full = (cfg.ranges.pos_x, cfg.ranges.pos_y, cfg.ranges.pos_z)
        return full, cfg.hit_check.pos_eps

    def _noise(self, xyz):
        return torch.randn_like(xyz).clamp(-3, 3) * self.cfg.camera_sigma_m

    def _advance_camera(self):
        step = self._env.common_step_counter
        if step == self._frame_step:
            return
        self._frame_step = step
        if step * self.cfg.camera_hz // 50 != (step - 1) * self.cfg.camera_hz // 50:
            noisy = self._p_target_b + self._noise(self._p_target_b)
            # Only feed live target measurements during ATTACK; WAIT/RECOVER use neutral
            obs_xyz = torch.where((self._phase == PHASE_ATTACK)[:, None], noisy, self._neutral_target.expand_as(noisy))
            self._observed.copy_(obs_xyz)
        self._frames[step % 3].copy_(self._observed)

    # --------------------------------------------------------------------- #
    # Observations: 9-dim = [old 5-dim] + [is_wait, is_recover, has_hit, recover_progress]
    # Note: During unhit ATTACK, the 4 extra dims are strictly 0.0 -> zero-init warm start
    # reproduces model_11750.pt exactly on step 0!
    # --------------------------------------------------------------------- #

    def _extra_phase_obs(self) -> torch.Tensor:
        is_wait = (self._phase == PHASE_WAIT).float().unsqueeze(-1)
        is_recover = (self._phase == PHASE_RECOVER).float().unsqueeze(-1)
        has_hit = (self.success_reward_paid & (self._phase != PHASE_WAIT)).float().unsqueeze(-1)
        rec_prog = torch.where(
            self._phase == PHASE_RECOVER,
            (self._recover_elapsed[:, 0] / 1.2).clamp(0.0, 1.0),
            torch.zeros(self.num_envs, device=self.device),
        ).unsqueeze(-1)
        return torch.cat([is_wait, is_recover, has_hit, rec_prog], dim=-1)

    @property
    def actor_command(self) -> torch.Tensor:
        k = self._env.common_step_counter
        xyz = torch.where(self._slow, self._frames[(k - 2) % 3], self._frames[(k - 1) % 3])
        # In WAIT/RECOVER, present neutral target so policy never chases stale coordinates
        xyz = torch.where((self._phase == PHASE_ATTACK)[:, None], xyz, self._neutral_target.expand_as(xyz))
        return torch.cat([xyz, self.skill_progress, self._hand_id, self._extra_phase_obs()], dim=-1)

    @property
    def command(self) -> torch.Tensor:
        xyz = torch.where((self._phase == PHASE_ATTACK)[:, None], self._p_target_b, self._neutral_target.expand_as(self._p_target_b))
        return torch.cat([xyz, self.skill_progress, self._hand_id, self._extra_phase_obs()], dim=-1)

    def _refresh_time_flags(self):
        step = self._env.common_step_counter
        dt = self._env.step_dt
        in_attack = self._phase == PHASE_ATTACK
        in_recover = self._phase == PHASE_RECOVER

        atk_t = (step - self._sampled_at_step).float() * dt
        # In WAIT and RECOVER, present elapsed=1.2 (skill_progress=1.0) so warm-started v4 policy
        # defaults to its stable post-punch standing posture instead of leaning into a frozen wind-up.
        self._elapsed_time[:, 0] = torch.where(in_attack, atk_t, torch.full_like(atk_t, 1.2))

        rec_t = (step - self._phase_start_step).float() * dt
        self._recover_elapsed[:, 0] = torch.where(in_recover, rec_t, torch.zeros_like(rec_t))

        t = self._elapsed_time.squeeze(-1)
        self._is_punch_action_time = in_attack & (self.cfg.ranges.punch_action_time_range[0] <= t) & (t <= self.cfg.ranges.punch_action_time_range[1])
        self._is_expected_hit_time = in_attack & (self.cfg.ranges.punch_expected_time_range[0] <= t) & (t <= self.cfg.ranges.punch_expected_time_range[1])
        self._is_pre_action = in_attack & (t < self.cfg.ranges.punch_action_time_range[0])
        self._is_post_action = in_recover | (self._phase == PHASE_WAIT)

    def _update_metrics(self):
        error_vec = self.hand_pos_w - self.target_pos_w
        self.metrics["punch/hand_pos_error"] = torch.norm(error_vec, dim=-1)
        self.metrics["punch/hand_speed"] = torch.norm(self.hand_lin_vel_w, dim=-1)

    def _bind_physics_sampler(self, env):
        assert env.cfg.decimation == 4 and abs(env.physics_dt - 0.005) < 1e-8
        original_pre = env.recorder_manager.record_pre_step
        original_update = env.scene.update

        def begin_control_step(*args, **kwargs):
            result = original_pre(*args, **kwargs)
            self._sub_index = 0
            self._strict_step.zero_()
            self._sub_hit.zero_()
            self._sub_geom.zero_()
            self._sub_repeat_viol.zero_()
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
        env = self._env
        in_attack = self._phase == PHASE_ATTACK
        ticks = (env.common_step_counter - self._sampled_at_step) * env.cfg.decimation + substep
        lo, hi = self.cfg.ranges.punch_expected_time_range
        inside = in_attack & (ticks >= round(lo / env.physics_dt)) & (ticks <= round(hi / env.physics_dt))

        dist, vel_proj = self._hand_target_kinematics()
        # v5.6: strict forward straight-punch impact (blocks backward pull-through & sideways grazing)
        hand_vel_w = self.hand_lin_vel_w
        hand_spd = hand_vel_w.norm(dim=-1).clamp_min(1e-6)
        cos_align = vel_proj / hand_spd
        root_q = self.robot.data.root_quat_w
        vx_b = quat_apply_inverse(root_q, hand_vel_w)[:, 0]
        hand_x_b = quat_apply_inverse(root_q, self.hand_pos_w - self.robot.data.root_pos_w)[:, 0]
        forward_strike = (vx_b > 0.50) & (cos_align > 0.70) & (hand_x_b <= self._p_target_b[:, 0] + 0.04)
        matches = in_attack & (dist < self._radius) & (vel_proj > self.cfg.hit_check.vel_min) & forward_strike
        self._sub_geom |= matches
        self._sub_hit |= matches & inside

        strict = matches & (ticks >= round(0.5 / env.physics_dt)) & (ticks <= round(1.0 / env.physics_dt))
        self._strict_step |= strict
        self._strict_seen |= strict
        if substep == env.cfg.decimation:
            self._legacy_seen |= strict

        # Repeat-approach detection during RECOVER or latched-target WAIT
        non_attack_latched = (self._phase != PHASE_ATTACK) & self._has_latched_target
        self._left_after_attack |= non_attack_latched & (dist >= 0.10)
        re_approach = non_attack_latched & self._left_after_attack & (dist < 0.08) & (vel_proj > 0.30)
        self._sub_repeat_viol |= re_approach

    def _update_hit_info(self):
        self.geom_hit.copy_(self._sub_geom)
        self.on_time_hit.copy_(self._sub_hit)
        self.repeat_violation.copy_(self._sub_repeat_viol)
        new_rep = self.repeat_violation & ~self._task_repeat_flagged
        if new_rep.any():
            self._task_repeat_flagged |= new_rep
            self._task_counts[2] += new_rep.sum()

    def _hand_target_kinematics(self):
        hand_pos_w = self.hand_pos_w
        hand_vel_w = self.hand_lin_vel_w
        target_pos_w = self.target_pos_w
        dir_vec = target_pos_w - hand_pos_w
        dist = dir_vec.norm(dim=-1)
        dir_unit = dir_vec / dist.unsqueeze(-1).clamp_min(1e-6)
        vel_proj = torch.sum(hand_vel_w * dir_unit, dim=-1)
        return dist, vel_proj

    def _geometry(self):
        dist, vel_proj = self._hand_target_kinematics()
        return (dist < self._radius) & (vel_proj > self.cfg.hit_check.vel_min)

    # --------------------------------------------------------------------- #
    # Properties
    # --------------------------------------------------------------------- #

    @property
    def is_wait(self) -> torch.Tensor:
        return self._phase == PHASE_WAIT

    @property
    def is_attack(self) -> torch.Tensor:
        return self._phase == PHASE_ATTACK

    @property
    def is_recover(self) -> torch.Tensor:
        return self._phase == PHASE_RECOVER

    @property
    def hand_indices(self):
        hand_id = self._hand_id[:, 0].long()
        return self.hand_ids[hand_id]

    @property
    def hand_pos_w(self):
        d = self.robot.data
        return d.body_link_pos_w[:, self._body] + quat_apply(d.body_link_quat_w[:, self._body], self._offset)

    @property
    def hand_lin_vel_w(self):
        d = self.robot.data
        offset_w = quat_apply(d.body_link_quat_w[:, self._body], self._offset)
        return d.body_link_lin_vel_w[:, self._body] + torch.linalg.cross(d.body_link_ang_vel_w[:, self._body], offset_w)

    @property
    def skill_progress(self):
        self._refresh_time_flags()
        prog = (self._elapsed_time / self.cfg.ranges.punch_action_time_range[1]).clamp(0.0, 1.0)
        return prog

    @property
    def is_punch_action_time(self) -> torch.Tensor:
        self._refresh_time_flags()
        return self._is_punch_action_time

    @property
    def is_expected_hit_time(self) -> torch.Tensor:
        self._refresh_time_flags()
        return self._is_expected_hit_time

    @property
    def is_pre_action(self):
        self._refresh_time_flags()
        return self._is_pre_action

    @property
    def is_post_action(self):
        self._refresh_time_flags()
        return self._is_post_action

    @property
    def target_pos_b(self) -> torch.Tensor:
        return self._p_target_b

    @property
    def target_pos_w(self) -> torch.Tensor:
        return self._p_target_w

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

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        p_w = self.target_pos_w
        q_identity = torch.zeros((self.num_envs, 4), device=self.device)
        q_identity[:, 0] = 1.0
        self.goal_pose_visualizer.visualize(p_w, q_identity)
        hand_pose_w = self.robot.data.body_link_pose_w[torch.arange(self.num_envs, device=self.device), self.hand_indices]
        self.current_pose_visualizer.visualize(self.hand_pos_w, hand_pose_w[:, 3:7])


@configclass
class UniformPunchCommandCfg(CommandTermCfg):
    """Continuous punch command generator configuration."""

    class_type: type = UniformPunchCommand
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    asset_name: str = MISSING
    hand_names: tuple[str, ...] = MISSING

    # v5.5 Expert Frame-179 retracted right-back boxing guard fist position relative to torso_link (exact MuJoCo FK)
    ready_fist_torso: tuple = (0.2829, -0.1382, 0.1790)
    guard_joint_overrides: dict = None
    neutral_target_b: tuple = (0.46, -0.09, 0.26)
    train_course: bool = False
    steps_per_iteration: int = 24
    start_box: tuple = ((0.34, 0.46), (-0.18, -0.06), (0.16, 0.26))
    camera_hz: int = 30
    camera_sigma_m: float = 0.005
    fist_offset: tuple = (0.167, 0.039, 0.006)
    use_duel_hand: bool = False
    update_base_frame_target: bool = True

    # Continuous state machine timing parameters
    initial_wait_prob: float = 0.50
    pure_wait_episode_prob: float = 0.10
    initial_wait_range: tuple[float, float] = (0.6, 2.0)
    recover_duration_range: tuple[float, float] = (1.2, 1.8)
    between_wait_range: tuple[float, float] = (1.0, 2.4)

    @configclass
    class HitCheck:
        pos_eps: float = 0.03
        vel_min: float = 0.5
        time_eps: float = 0.15

    @configclass
    class Ranges:
        # v5.7: vision+reach sweet spot (zero Gemini-335 blind zone, invites natural waist-twist extension)
        pos_x: tuple[float, float] = (0.38, 0.54)
        pos_y: tuple[float, float] = (-0.22, 0.04)
        pos_z: tuple[float, float] = (0.16, 0.36)
        punch_action_time_range: tuple[float, float] = (0.0, 1.2)
        punch_expected_time_range: tuple[float, float] = (0.08, 1.2)

    hit_check: HitCheck = HitCheck()
    ranges: Ranges = Ranges()

    visualize: bool = True
    goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/punch_target"
    )
    current_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/hand_pose"
    )
