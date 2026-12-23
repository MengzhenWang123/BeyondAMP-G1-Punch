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
# 普通PPO对照：和AMPPPO共享策略裁剪/价值/GAE思路，但没有判别器、专家数据和AMP回放池。
# 本文件适合在读完AMPPPO后做减法对照；当前主任务执行的是AMPPPOWeighted。
# 讲解按代码段组织；新增注释不参与执行。
import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl_amp.modules import ActorCritic
from rsl_rl_amp.storage import RolloutStorage

# 【类总览 PPO】普通近端策略优化实现，适合与AMPPPO对照。
class PPO:
    actor_critic: ActorCritic
    # 【函数总览 PPO.__init__】保存网络/超参数，创建Adam和空Transition，storage延后。
    def __init__(self,
                 actor_critic,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 **kwargs
                 ):

        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        # 保存runner已创建的网络引用；to设备后同一套参数交给Adam，不再复制actor/critic。
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        # 先用None占位，init_storage拿到T/N/形状才分配大表；Transition则先创建空字段容器。
        self.storage = None # initialized later
        # optim是torch.optim模块别名；Adam接收参数引用和学习率，构造不执行更新。
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

    # 【函数总览 PPO.init_storage】按并行环境和T分配PPO表；尚未填真实记录。
    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    # 【函数总览 PPO.test_mode】原实现调用test，注意下方接口核查。
    def test_mode(self):
        # 【原实现核查】普通ActorCritic没有test()；标准PyTorch评估模式为eval()。本注释不改源码。
        self.actor_critic.test()
    
    # 【函数总览 PPO.train_mode】设置PyTorch训练模式，不执行反向传播。
    def train_mode(self):
        # train()设置训练模式，和是否求导/何时step分别控制；不会在本行开始学习。
        self.actor_critic.train()

    # 【函数总览 PPO.act】用旧策略采样动作，同时记录旧V/log密度/μ/σ和当前观测。
    def act(self, obs, critic_obs):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        # 采样随机动作并detach，旧值作为固定记录保存；之后update重新前向计算新策略。
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        # 保存动作执行前的观测；下一次环境step返回的是后继观测，两个时刻不能调换。
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions
    
    # 【函数总览 PPO.process_env_step】收后继奖励/done，做超时补偿，入库并清临时记录。
    def process_env_step(self, rewards, dones, infos):
        # clone复制奖励数字；普通赋值会让两个属性引用同一张量，后续+=可能连runner原奖励也改掉。
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            # 时间截断时加γ×已保存的当前V；意图补未观察的后续收益，但此实现不是用真正终止前下一V。
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        # Record the transition
        # 临时一步写入大表后清字段，RNN则按done清记忆。
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
    
    # 【函数总览 PPO.compute_returns】预测末尾V并调用storage计算目标/优势。
    def compute_returns(self, last_critic_obs):
        # 末尾观测预测最后尾部V，交storage反算GAE/return，不更新权重。
        last_values= self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    # 【函数总览 PPO.update】反复取小批，重评旧动作、算PPO损失并更新actor/critic，返回两项均值日志。
    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            # 传入num_mini_batches和num_learning_epochs；生成器按批yield11字段。
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch in generator:


                # 【新策略重评旧动作】act刷新分布，随机抽的新动作被丢弃；下一行对actions_batch旧动作算新log密度。
                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        # KL比较相同观测下的整套新旧Normal分布；比单个动作ratio包含更完整的分布变化信息。
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)

                        # 分布变化太大则减小学习率，太小则增大，再写回Adam每个参数组。
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        
                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate


                # Surrogate loss
                # 【策略损失】ratio=exp(logp新-logp旧)=p新/p旧；是在同观测下比较同一个已执行动作。
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                # 最小化-A×ratio：A>0时倾向提高该动作密度，A<0时倾向降低；A来自采样收益，非专家动作误差。
                surrogate = -torch.squeeze(advantages_batch) * ratio
                # 候选把ratio限到[1-ε,1+ε]；如ε=.2、ratio=1.5则候选1.2。
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                                1.0 + self.clip_param)
                # 取两个负目标较大值，等价于正目标取min；好动作比率过高/坏动作比率过低时不再奖励继续扩大。
                # 例A=2,ratio=1.5：max(-3,-2.4)=-2.4；A=-2,ratio=.5：max(1,1.6)=1.6。
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    # 【价值损失】target_values是旧V；限制新V相对旧V的变化，再和return目标比平方误差取较大者。
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                # 总loss=策略项+价值权重×价值误差-熵权重×熵；负熵鼓励分布不要过早塌缩。
                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

                # Gradient step
                # 【更新四步】清旧梯度→backward算导数→限制参数梯度长度→Adam按梯度和历史统计改权重。
                self.optimizer.zero_grad()
                # backward只填各参数.grad，此时权重尚未更新；step才改权重。
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()

        # 按遍数×小批数平均日志，清PPO写指针；权重已更新，return数值只是交给runner记录。
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss
