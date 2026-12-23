# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

# 【中文学习注释｜服务器原文件】
# PPO当轮采样表：Transition暂存一个控制步的N环境记录，RolloutStorage存T步×N环境。
# 例N=2,T=3：3次step得到6条记录；某环境可中途结束回合。构造仅预分配，add_transitions才填实测数据。
# 讲解按代码段组织；新增注释不参与执行。
import torch
import numpy as np

from rsl_rl_amp.utils import split_and_pad_trajectories

# 【类总览 RolloutStorage】固定T步的PPO表和目标计算器。
class RolloutStorage:
    # 【类总览 RolloutStorage.Transition】嵌套类，类似C++ RolloutStorage::Transition。
    class Transition:
        # 【函数总览 RolloutStorage.Transition.__init__】创建空字段，等待act/process_env_step填入。
        def __init__(self):
            # 临时字段初始均None；创建对象有对象本身，不表示已经有观测值。
            self.observations = None
            self.critic_observations = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.hidden_states = None
        
        # 【函数总览 RolloutStorage.Transition.clear】清临时字段，已复制入大表的数字保留。
        def clear(self):
            # 把字段引用重设None；copy_进大表的数字不受影响。
            self.__init__()

    # 【函数总览 RolloutStorage.__init__】按T/N/特征形状预分配表，未采样。
    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape,
                 device='cpu'):

        self.device = device

        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape

        # Core
        # 【预分配】观测[T,N,O]；*obs_shape展开维数，零只是占位。
        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)
        if privileged_obs_shape[0] is not None:
            self.privileged_observations = torch.zeros(num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device)
        else:
            self.privileged_observations = None
        # 奖励/done/价值/log密度为[T,N,1]，动作/μ/σ为[T,N,A]；同一行必须是同次采样。
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # For PPO
        # 旧log密度算新旧动作密度比；旧V限价值变化；旧μ/σ计算整个分布KL。
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        # returns/advantages收集时未算，收满T步后按时间反向计算。
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        # step是下次写的时间槽，不是回合步数或训练轮次。
        self.step = 0

    # 【函数总览 RolloutStorage.add_transitions】复制一个控制步N环境的数据，再推进写指针。
    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        # 【真实入库】copy_复制数字进self.step时间槽；清Transition不删这些数据。
        self.observations[self.step].copy_(transition.observations)
        if self.privileged_observations is not None: self.privileged_observations[self.step].copy_(transition.critic_observations)
        self.actions[self.step].copy_(transition.actions)
        # [N]改形状为[N,1]匹配槽；view负责形状，copy_负责复制。
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        # 先存循环状态再指针+1；前馈版无隐藏状态就跳过。
        self._save_hidden_states(transition.hidden_states)
        self.step += 1

    # 【函数总览 RolloutStorage._save_hidden_states】可选保存RNN逐时刻隐藏状态。
    def _save_hidden_states(self, hidden_states):
        if hidden_states is None or hidden_states==(None, None):
            return
        # make a tuple out of GRU hidden state sto match the LSTM format
        # GRU单状态包成元组，与LSTM双状态统一。
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)

        # initialize if needed 
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device) for i in range(len(hid_a))]
            self.saved_hidden_states_c = [torch.zeros(self.observations.shape[0], *hid_c[i].shape, device=self.device) for i in range(len(hid_c))]
        # copy the states
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])


    # 【函数总览 RolloutStorage.clear】将写指针归零，复用内存。
    def clear(self):
        # clear只归零写指针，不清零整表；下轮必须收满T步覆盖。
        self.step = 0

    # 【函数总览 RolloutStorage.compute_returns】输入末尾V、γ和λ，按done反算GAE/return并标准化actor优势。
    def compute_returns(self, last_values, gamma, lam):
        # 【GAE】从采样片段末尾往前；最后一步用last_values，其他步用表内下一V。
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            # done=1则mask=0，不跨回合传播；超时补偿如有，已在PPO中加进reward。
            next_is_not_terminal = 1.0 - self.dones[step].float()
            # δ=r+γ×mask×下一V-当前V。例r=1,γ=.99,下一V=3,当前V=2，δ=1.97。
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            # GAE广义优势估计：A_t=δ_t+γλmask×A_{t+1}。例下一优势2,λ=.95，A=1.97+.99×.95×2=3.851。
            # 优势表示这条采样动作的后果比原来的价值预期好多少，不是老师的关节动作。
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            # return目标=旧V+未标准化优势；上例2+3.851=5.851。value是当前网络预测，return是奖励和尾部估计做出的学习目标。
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
        # actor用的优势全表标准化；return仍保留奖励量纲，不随优势标准化改变。
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    # 【函数总览 RolloutStorage.get_statistics】统计片段长度和奖励均值，注意其原地改done行为。
    def get_statistics(self):
        # 【引用】done=self.dones未复制，done[-1]=1会修改原表；本统计函数并非纯读取。
        done = self.dones
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()

    # 【函数总览 RolloutStorage.mini_batch_generator】前馈版：摊平、按相同行号分批，重复指定遍数，每批yield11字段。
    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        # 【分批】N=2,T=3得6行，分2批每批3行；任务中的4批/5遍由AMPPPO.update传入。
        batch_size = self.num_envs * self.num_transitions_per_env
        # 整数除法会舍余数；本实现不使用余数行。当前2048×24可被4整除。
        mini_batch_size = batch_size // num_mini_batches
        # randperm在epoch循环外，只生成一次随机顺序；5遍复用顺序，不是每遍重洗牌。
        indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device)

        # flatten合并时间/环境：[T,N,O]→[T*N,O]。N=2时行顺序为(步0,环境0),(步0,环境1),(步1,环境0)...。
        observations = self.observations.flatten(0, 1)
        if self.privileged_observations is not None:
            critic_observations = self.privileged_observations.flatten(0, 1)
        else:
            critic_observations = observations

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        # 同一份PPO表学5遍，每遍4批，共20次优化；不是5个回合或模仿5次老师动作。
        for epoch in range(num_epochs):
            for i in range(num_mini_batches):

                start = i*mini_batch_size
                end = (i+1)*mini_batch_size
                # batch_idx如[4,1,5]，所有字段用同三行索引，避免观测和动作/优势错配。
                batch_idx = indices[start:end]

                obs_batch = observations[batch_idx]
                critic_observations_batch = critic_observations[batch_idx]
                actions_batch = actions[batch_idx]
                # target_values_batch实际是采样时旧V；returns_batch才是critic目标，别只按名字猜。
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_mu_batch = old_mu[batch_idx]
                old_sigma_batch = old_sigma[batch_idx]
                # yield一次交11字段；末两项为前馈隐藏状态占位(None,None)和mask=None。
                # generator是可暂停迭代器，for每次前进才取下一批，不是已装好所有数据的列表。
                yield obs_batch, critic_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, \
                       old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (None, None), None

    # for RNNs only
    # 【函数总览 RolloutStorage.reccurent_mini_batch_generator】原拼写reccurent与调用方一致；RNN版按轨迹提供批次、mask和隐藏状态。
    def reccurent_mini_batch_generator(self, num_mini_batches, num_epochs=8):

        # 【RNN专用】按done切连续轨迹并补零；前馈主线不走此分支。
        padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(self.observations, self.dones)
        if self.privileged_observations is not None: 
            padded_critic_obs_trajectories, _ = split_and_pad_trajectories(self.privileged_observations, self.dones)
        else: 
            padded_critic_obs_trajectories = padded_obs_trajectories

        mini_batch_size = self.num_envs // num_mini_batches
        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start = i*mini_batch_size
                stop = (i+1)*mini_batch_size

                dones = self.dones.squeeze(-1)
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                # 第一步和done后一步是轨迹起点，训练该段需要对应起点隐藏状态。
                last_was_done[0] = True
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size
                
                masks_batch = trajectory_masks[:, first_traj:last_traj]
                obs_batch = padded_obs_trajectories[:, first_traj:last_traj]
                critic_obs_batch = padded_critic_obs_trajectories[:, first_traj:last_traj]

                actions_batch = self.actions[:, start:stop]
                old_mu_batch = self.mu[:, start:stop]
                old_sigma_batch = self.sigma[:, start:stop]
                returns_batch = self.returns[:, start:stop]
                advantages_batch = self.advantages[:, start:stop]
                values_batch = self.values[:, start:stop]
                old_actions_log_prob_batch = self.actions_log_prob[:, start:stop]

                # reshape to [num_envs, time, num layers, hidden dim] (original shape: [time, num_layers, num_envs, hidden_dim])
                # then take only time steps after dones (flattens num envs and time dimensions),
                # take a batch of trajectories and finally reshape back to [num_layers, batch, hidden_dim]
                last_was_done = last_was_done.permute(1, 0)
                # 按轨迹起点挑隐藏状态，排成[层数,轨迹批数,隐藏维数]。
                hid_a_batch = [ saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj].transpose(1, 0).contiguous()
                                for saved_hidden_states in self.saved_hidden_states_a ] 
                hid_c_batch = [ saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj].transpose(1, 0).contiguous()
                                for saved_hidden_states in self.saved_hidden_states_c ]
                # remove the tuple for GRU
                hid_a_batch = hid_a_batch[0] if len(hid_a_batch)==1 else hid_a_batch
                # 【原实现核查】else写hid_a_batch而非hid_c_batch；当前前馈主线不走此处，原代码保留。
                hid_c_batch = hid_c_batch[0] if len(hid_c_batch)==1 else hid_a_batch

                yield obs_batch, critic_obs_batch, actions_batch, values_batch, advantages_batch, returns_batch, \
                       old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (hid_a_batch, hid_c_batch), masks_batch
                
                first_traj = last_traj