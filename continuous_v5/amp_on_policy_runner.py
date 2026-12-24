"""AMPOnPolicyRunner for continuous_v5:
- Supports zero-init warm start from 101-dim v4 checkpoints to 105-dim continuous_v5 networks.
- Modulates AMP style reward weight per-environment by state machine phase:
    WAIT (0)    -> amp_lerp = 0.00 (pure standing/stability task reward)
    ATTACK (1)  -> amp_lerp = 0.30 (preserve punch style)
    RECOVER (2) -> amp_lerp = 0.05 (strong recovery & anti-repeat dominance)
- Supports both single-GPU and multi-GPU via amp_sync.
"""

from __future__ import annotations

import os
import statistics
import time
from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import amp_sync
from rsl_rl_amp.algorithms import AMPPPO, PPO, AMPPPOWeighted
from rsl_rl_amp.modules import ActorCritic, ActorCriticRecurrent
from rsl_rl_amp.env import VecEnv
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator
from rsl_rl_amp.utils.utils import Normalizer

if TYPE_CHECKING:
    from beyondAMP.isaaclab.rsl_rl.amp_wrapper import AMPEnvWrapper


class AMPOnPolicyRunner:
    def __init__(self, env: VecEnv, train_cfg, log_dir=None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.amp_data_cfg = train_cfg["amp_data"]
        self.device = device
        self.env: AMPEnvWrapper = env
        amp_sync.configure(self.env.num_envs)

        num_critic_obs = self.env.num_privileged_obs if self.env.num_privileged_obs is not None else self.env.num_obs
        num_actor_obs = self.env.num_obs
        actor_critic_class = eval(self.policy_cfg["class_name"])
        actor_critic: ActorCritic = actor_critic_class(
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            num_actions=self.env.num_actions,
            **self.policy_cfg,
        ).to(self.device)

        amp_data = env.motion_dataset
        amp_obs_dim = env.get_amp_observations().shape[-1]
        amp_normalizer = Normalizer(amp_obs_dim)
        discriminator = AMPDiscriminator(
            amp_obs_dim * 2,
            train_cfg["amp_reward_coef"],
            train_cfg["amp_discr_hidden_dims"],
            device,
            train_cfg["amp_task_reward_lerp"],
        ).to(self.device)

        alg_class = eval(self.alg_cfg["class_name"])
        min_std = (
            torch.tensor(self.cfg["amp_min_normalized_std"], device=self.device)
            * torch.abs(self.env.dof_pos_limits[0, :, 1] - self.env.dof_pos_limits[0, :, 0])
        )
        self.alg: AMPPPO = alg_class(
            actor_critic, discriminator, amp_data, amp_normalizer, device=self.device, min_std=min_std, **self.alg_cfg
        )
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.alg.init_storage(
            self.env.num_envs, self.num_steps_per_env, [num_actor_obs], [self.env.num_privileged_obs], [self.env.num_actions]
        )

        self.log_dir = log_dir if amp_sync.rank == 0 else None
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self.base_checkpoint = None
        self.warm_start_lr = 1e-4
        self.critic_warmup_iters = int(os.environ.get("V5_CRITIC_WARMUP", "30"))
        self._actor_frozen = False
        # Phase-specific AMP weights: [WAIT, ATTACK, RECOVER]
        # v5.6: slightly stronger AMP style during ATTACK (0.30) to encourage human torso-twist straight punch
        self.phase_amp_lerp = torch.tensor([0.00, 0.30, 0.05], device=self.device, dtype=torch.float32)

        _, _ = self.env.reset()

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        amp_obs = self.env.get_amp_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs, amp_obs = obs.to(self.device), critic_obs.to(self.device), amp_obs.to(self.device)
        self.alg.actor_critic.train()
        self.alg.discriminator.train()

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        ampbuffer = deque(maxlen=100)
        discribuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_amp_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_discri_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        ball = self.env.unwrapped.command_manager.get_term("punch_command")
        ball._task_counts.zero_()
        amp_sync.start(self.alg)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            # Critic warmup: freeze actor + std during early warm-start iters so distorted GAE
            # from reward-definition change cannot corrupt the pretrained punch actor.
            should_freeze = (self.base_checkpoint is not None) and ((it - start_iter) < self.critic_warmup_iters)
            if should_freeze != self._actor_frozen:
                for p in self.alg.actor_critic.actor.parameters():
                    p.requires_grad_(not should_freeze)
                self.alg.actor_critic.std.requires_grad_(not should_freeze)
                self._actor_frozen = should_freeze
                target_lr = 5e-4 if should_freeze else self.warm_start_lr
                self.alg.learning_rate = target_lr
                for g in self.alg.optimizer.param_groups:
                    g["lr"] = target_lr
                if amp_sync.rank == 0:
                    state = f"FROZEN (critic warmup, lr={target_lr})" if should_freeze else f"UNFROZEN (joint fine-tune, reset lr={target_lr})"
                    print(f"[V5_WARMUP] it={it} actor+std {state}", flush=True)
            if self._actor_frozen:
                # Prevent adaptive KL scheduler (kl=0 while frozen) from inflating lr
                self.alg.learning_rate = 5e-4
                for g in self.alg.optimizer.param_groups:
                    g["lr"] = 5e-4
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Capture phase before stepping for phase-modulated AMP mixing
                    phase_now = ball._phase.clone()
                    actions = self.alg.act(obs, critic_obs, amp_obs)
                    obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states = self.env.step(
                        actions, not_amp=False
                    )
                    next_amp_obs = self.env.get_amp_observations()
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs = obs.to(self.device)
                    critic_obs = critic_obs.to(self.device)
                    next_amp_obs = next_amp_obs.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)

                    next_amp_obs_with_term = torch.clone(next_amp_obs)
                    next_amp_obs_with_term[reset_env_ids] = terminal_amp_states

                    _, d_logits, amp_rewards = self.alg.discriminator.predict_amp_reward(
                        amp_obs, next_amp_obs_with_term, rewards, normalizer=self.alg.amp_normalizer
                    )
                    # Per-env phase-modulated AMP mixing:
                    # WAIT -> 0.00, ATTACK -> 0.30, RECOVER -> 0.05
                    w_amp = self.phase_amp_lerp[phase_now]
                    lerp_rewards = (1.0 - w_amp) * rewards + w_amp * amp_rewards

                    amp_obs = torch.clone(next_amp_obs)
                    self.alg.process_env_step(lerp_rewards, dones, infos, next_amp_obs_with_term)

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        if "log" in infos:
                            ep_infos.append(infos["log"])
                        cur_reward_sum += rewards
                        cur_amp_sum += amp_rewards
                        cur_discri_sum += d_logits
                        cur_episode_length += 1
                        self.log_loc(cur_reward_sum, dones, rewbuffer)
                        self.log_loc(cur_amp_sum, dones, ampbuffer)
                        self.log_loc(cur_discri_sum, dones, discribuffer)
                        self.log_loc(cur_episode_length, dones, lenbuffer)

                stop = time.time()
                collection_time = stop - start
                start = stop
                self.alg.compute_returns(critic_obs)

            mean_value_loss, mean_surrogate_loss, mean_amp_loss, mean_grad_pen_loss, mean_policy_pred, mean_expert_pred = (
                self.alg.update()
            )
            stop = time.time()
            learn_time = stop - start
            self.completed = it + 1

            if self.log_dir is not None:
                self.log(locals())
                if (it + 1) % 25 == 0 or it == self.current_learning_iteration:
                    tc = ball._task_counts.tolist()
                    hit_rate = 100.0 * tc[1] / max(1, tc[0])
                    rep_rate = 100.0 * tc[2] / max(1, tc[0])
                    print(
                        f"V5_METRICS it={it+1} finished={tc[0]} hit={tc[1]} ({hit_rate:.2f}%) "
                        f"repeat={tc[2]} ({rep_rate:.2f}%) rec_done={tc[3]} "
                        f"coll={collection_time:.3f}s learn={learn_time:.3f}s",
                        flush=True,
                    )
                    if self.writer is not None:
                        self.writer.add_scalar("V5/task_hit_rate", hit_rate, it + 1)
                        self.writer.add_scalar("V5/task_repeat_rate", rep_rate, it + 1)
                    ball._task_counts.zero_()

            if self.log_dir is not None and (it + 1) % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f"model_{it + 1}.pt"))
            ep_infos.clear()

        self.current_learning_iteration = tot_iter
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))
        amp_sync.check(self.alg, "final")

    def log_loc(self, cur_sum, dones, buffer):
        new_ids = (dones > 0).nonzero(as_tuple=False)
        buffer.extend(cur_sum[new_ids][:, 0].cpu().numpy().tolist())
        cur_sum[new_ids] = 0

    def log(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * amp_sync.total_n
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar("Episode/" + key, value, locs["it"])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.std.mean()
        fps = int(self.num_steps_per_env * amp_sync.total_n / max(1e-6, iteration_time))

        self.writer.add_scalar("Loss/value_function", locs["mean_value_loss"], locs["it"])
        self.writer.add_scalar("Loss/surrogate", locs["mean_surrogate_loss"], locs["it"])
        self.writer.add_scalar("Loss/AMP", locs["mean_amp_loss"], locs["it"])
        self.writer.add_scalar("Loss/AMP_grad", locs["mean_grad_pen_loss"], locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_amp_reward", statistics.mean(locs["ampbuffer"]), locs["it"])

        title = f" Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} "
        log_string = (
            f"{'#' * width}\n{title.center(width, ' ')}\n\n"
            f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"
            f"{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"
            f"{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"
            f"{'AMP loss:':>{pad}} {locs['mean_amp_loss']:.4f}\n"
            f"{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"
        )
        if len(locs["rewbuffer"]) > 0:
            log_string += (
                f"{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"
                f"{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"
            )
        log_string += ep_string
        log_string += (
            f"{'-' * width}\n"
            f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
            f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
            f"{'Total time:':>{pad}} {self.tot_time:.2f}s\n"
        )
        print(log_string, flush=True)

    def save(self, path, infos=None):
        torch.save(
            {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "discriminator_state_dict": self.alg.discriminator.state_dict(),
                "amp_normalizer": self.alg.amp_normalizer,
                "iter": max(self.current_learning_iteration, getattr(self, "completed", 0)),
                "version": "continuous_v5",
                "base_checkpoint": self.base_checkpoint,
                "expert_weights": self.alg.amp_data.weights,
                "rescore_ptr": self.alg.rescore_ptr,
                "infos": infos,
            },
            path,
        )

    def load(self, path, load_optimizer=True, warm_start_lr=None):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        src_sd = loaded_dict["model_state_dict"]
        dst_sd = self.alg.actor_critic.state_dict()

        expanded = False
        new_sd = {}
        for k, dst_v in dst_sd.items():
            src_v = src_sd[k]
            if src_v.shape == dst_v.shape:
                new_sd[k] = src_v
            elif (
                k in ("actor.0.weight", "critic.0.weight")
                and src_v.ndim == 2
                and src_v.shape[0] == dst_v.shape[0]
                and src_v.shape[1] < dst_v.shape[1]
            ):
                # Safe zero-init expansion for newly appended phase observation columns
                w = torch.zeros_like(dst_v)
                w[:, : src_v.shape[1]] = src_v
                new_sd[k] = w
                expanded = True
                print(f"[WARM_START] Expanded {k}: {tuple(src_v.shape)} -> {tuple(dst_v.shape)} (zero-init tail)", flush=True)
            else:
                raise RuntimeError(f"Incompatible parameter shape for {k}: {tuple(src_v.shape)} vs {tuple(dst_v.shape)}")

        self.alg.actor_critic.load_state_dict(new_sd, strict=True)
        reset_amp = os.environ.get("V5_RESET_AMP", "0") == "1"
        if reset_amp:
            print("[V5.3_RESET_AMP] Keeping fresh discriminator & amp_normalizer for absolute joint_pos AMP alignment", flush=True)
        else:
            self.alg.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
            self.alg.amp_normalizer = loaded_dict["amp_normalizer"]
            if "expert_weights" in loaded_dict and loaded_dict["expert_weights"].shape == self.alg.amp_data.weights.shape:
                self.alg.amp_data.weights.copy_(loaded_dict["expert_weights"])
            if "rescore_ptr" in loaded_dict:
                self.alg.rescore_ptr = int(loaded_dict["rescore_ptr"])

        if expanded or reset_amp:
            self.base_checkpoint = os.path.basename(path)
            self.current_learning_iteration = 0
            # Fresh Adam optimizer; triggers critic+discriminator warmup (freeze actor+std for V5_CRITIC_WARMUP iters)
            lr = float(warm_start_lr) if warm_start_lr is not None else 1e-4
            self.warm_start_lr = lr
            self.alg.learning_rate = lr
            for g in self.alg.optimizer.param_groups:
                g["lr"] = lr
            self.alg.optimizer.state.clear()
            print(f"[WARM_START] Reset optimizer state, lr={lr}, base={self.base_checkpoint}, reset_amp={reset_amp}", flush=True)
        elif load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            self.current_learning_iteration = int(loaded_dict.get("iter", 0))
            self.alg.learning_rate = float(self.alg.optimizer.param_groups[0]["lr"])
            print(f"[RESUME_V5] iter={self.current_learning_iteration} lr={self.alg.learning_rate}", flush=True)

        return loaded_dict.get("infos")

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
