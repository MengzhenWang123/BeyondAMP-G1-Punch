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
# 可选带记忆网络，当前G1主配置用前馈ActorCritic。
# RNN根据当前观察和过去隐藏状态产生新状态；例如用历史判断机器人运动趋势。
# 讲解按代码段组织；新增注释不参与执行。
import numpy as np

import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.nn.modules import rnn
from .actor_critic import ActorCritic, get_activation
from rsl_rl_amp.utils import unpad_trajectories

# 【类总览 ActorCriticRecurrent】继承actor/critic和动作分布，前面各加一套循环记忆。
class ActorCriticRecurrent(ActorCritic):
    is_recurrent = True
    # 【函数总览 ActorCriticRecurrent.__init__】创建父类MLP，再创建两套Memory。
    def __init__(self,  num_actor_obs,
                        num_critic_obs,
                        num_actions,
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        rnn_type='lstm',
                        rnn_hidden_size=256,
                        rnn_num_layers=1,
                        init_noise_std=1.0,
                        **kwargs):
        if kwargs:
            print("ActorCriticRecurrent.__init__ got unexpected arguments, which will be ignored: " + str(kwargs.keys()),)

        # 父类MLP输入改成隐藏维数；原始观测先过memory再送actor/critic。
        super().__init__(num_actor_obs=rnn_hidden_size,
                         num_critic_obs=rnn_hidden_size,
                         num_actions=num_actions,
                         actor_hidden_dims=actor_hidden_dims,
                         critic_hidden_dims=critic_hidden_dims,
                         activation=activation,
                         init_noise_std=init_noise_std)

        activation = get_activation(activation)

        # actor和critic各有独立记忆；网络权重和逐环境临时隐藏状态也是不同东西。
        self.memory_a = Memory(num_actor_obs, type=rnn_type, num_layers=rnn_num_layers, hidden_size=rnn_hidden_size)
        self.memory_c = Memory(num_critic_obs, type=rnn_type, num_layers=rnn_num_layers, hidden_size=rnn_hidden_size)

        print(f"Actor RNN: {self.memory_a}")
        print(f"Critic RNN: {self.memory_c}")

    # 【函数总览 ActorCriticRecurrent.reset】done后重置两套记忆。
    def reset(self, dones=None):
        # done环境清记忆，下回合不继承上回合信息。
        self.memory_a.reset(dones)
        self.memory_c.reset(dones)

    # 【函数总览 ActorCriticRecurrent.act】记忆编码后随机抽动作。
    def act(self, observations, masks=None, hidden_states=None):
        # 先做actor记忆编码，再用父类Normal分布抽动作。
        input_a = self.memory_a(observations, masks, hidden_states)
        return super().act(input_a.squeeze(0))

    # 【函数总览 ActorCriticRecurrent.act_inference】记忆编码后输出均值动作。
    def act_inference(self, observations):
        input_a = self.memory_a(observations)
        return super().act_inference(input_a.squeeze(0))

    # 【函数总览 ActorCriticRecurrent.evaluate】critic记忆编码后预测V。
    def evaluate(self, critic_observations, masks=None, hidden_states=None):
        input_c = self.memory_c(critic_observations, masks, hidden_states)
        return super().evaluate(input_c.squeeze(0))
    
    # 【函数总览 ActorCriticRecurrent.get_hidden_states】返回两套当前隐藏状态，供storage保存。
    def get_hidden_states(self):
        return self.memory_a.hidden_states, self.memory_c.hidden_states


# 【类总览 Memory】GRU/LSTM包装器，区分逐步收集与整段训练。
class Memory(torch.nn.Module):
    # 【函数总览 Memory.__init__】创建循环层，临时隐藏状态先为None。
    def __init__(self, input_size, type='lstm', num_layers=1, hidden_size=256):
        super().__init__()
        # RNN
        # type选GRU或LSTM；LSTM状态通常(h,c)，GRU只有h。
        rnn_cls = nn.GRU if type.lower() == 'gru' else nn.LSTM
        self.rnn = rnn_cls(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers)
        self.hidden_states = None
    
    # 【函数总览 Memory.forward】训练用外部初态和mask；采样用上次保存的隐藏状态。
    def forward(self, input, masks=None, hidden_states=None):
        # 【两种模式】masks非None表示训练批，需用保存的起始隐藏状态；否则逐控制步延续self.hidden_states。
        batch_mode = masks is not None
        if batch_mode:
            # batch mode (policy update): need saved hidden states
            if hidden_states is None:
                raise ValueError("Hidden states not passed to memory module during policy update")
            out, _ = self.rnn(input, hidden_states)
            # 移除轨迹补零位置，确保和其他PPO字段对齐。
            out = unpad_trajectories(out, masks)
        else:
            # inference mode (collection): use hidden states of last step
            # 输入[N,O]加时间维成[1,N,O]，同时保存新隐藏状态供下一步用。
            out, self.hidden_states = self.rnn(input.unsqueeze(0), self.hidden_states)
        return out

    # 【函数总览 Memory.reset】将done环境隐藏状态置零，注意具体布局限制。
    def reset(self, dones=None):
        # When the RNN is an LSTM, self.hidden_states_a is a list with hidden_state and cell_state
        # 此循环假定hidden_states已初始化；GRU张量与LSTM元组的遍历布局不同，扩展时需核查。
        for hidden_state in self.hidden_states:
            hidden_state[..., dones, :] = 0.0