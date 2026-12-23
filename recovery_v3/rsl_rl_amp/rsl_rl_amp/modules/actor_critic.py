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
# 策略和价值网络。actor输入观测输出动作均值；critic输入观测输出未来折扣收益估计V。
# MLP=多层感知机，多层Linear与非线性连接；网络对象包括结构、权重数组和可调用方法。
# 讲解按代码段组织；新增注释不参与执行。
import numpy as np

import torch
import torch.nn as nn
# Normal是正态分布类，均值μ和标准差σ描述连续动作分布，不是网络层。
from torch.distributions import Normal
from torch.nn.modules import rnn

# 【类总览 ActorCritic】一对象内装actor、critic、σ和临时分布；AMPPPO引用它时没有复制网络。
class ActorCritic(nn.Module):
    # False表示前馈网络，只看当前观测，不保存跨控制步的RNN记忆。
    is_recurrent = False
    # 【函数总览 ActorCritic.__init__】按维数和隐藏层设置创建初始网络/σ；不执行训练。
    def __init__(self,  num_actor_obs,
                        num_critic_obs,
                        num_actions,
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        fixed_std=False,
                        **kwargs):
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        # 父类nn.Module登记参数机制；后续self上的Linear/Parameter可被parameters()找到。
        super(ActorCritic, self).__init__()

        # 把字符串elu转换为可调用的nn.ELU模块。
        activation = get_activation(activation)

        mlp_input_dim_a = num_actor_obs
        mlp_input_dim_c = num_critic_obs

        # Policy
        # 【actor MLP】隐藏层加激活，最后输出A个均值；A为动作维数，本G1常为29。
        actor_layers = []
        # Linear(O,H)持有权重[H,O]和偏置[H]；输入[B,O]，输出[B,H]；初始权重还没学好。
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        # *展开层列表；self.actor保存刚创建的网络对象，self.actor(obs)才执行前向计算。
        self.actor = nn.Sequential(*actor_layers)

        # Value function
        # 【critic MLP】独立权重的一套网络，最后输出1个V；不是读取未来真实奖励。
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation)
        # V是当前网络预测；训练用storage算的return目标逼近它。
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        # 【动作标准差】每动作维一个σ，描述围绕μ随机选动作的分散程度；区别于观测归一化标准差。
        self.fixed_std = fixed_std
        std = init_noise_std * torch.ones(num_actions)
        # fixed_std=False注册nn.Parameter，Adam可更新σ；True时是普通张量，不进优化器参数列表。
        self.std = torch.tensor(std) if fixed_std else nn.Parameter(std)
        # 先无动作分布；act用当前观测算均值后才创建Normal。
        self.distribution = None
        # disable args validation for speedup
        # 这是给类属性赋值，并非调用set_default_validate_args(False)；原句保留，注释不替源码修正。
        Normal.set_default_validate_args = False
        
        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    # 【函数总览 ActorCritic.init_weights】静态初始化工具，当前构造器未启用。
    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        # 可选正交初始化工具，构造器没有调用它。
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]


    # 【函数总览 ActorCritic.reset】前馈版空操作。
    def reset(self, dones=None):
        # 前馈版没有跨步记忆，reset为空；环境重置由仿真器处理。
        pass

    # 【函数总览 ActorCritic.forward】不实现通用调用，使用专门策略/价值方法。
    def forward(self):
        # 直接actor_critic(...)未实现；项目使用act/evaluate/act_inference区分用途。
        raise NotImplementedError
    
    # 【函数总览 ActorCritic.action_mean】property，取最近动作分布均值，需先刷新分布。
    @property
    def action_mean(self):
        return self.distribution.mean

    # 【函数总览 ActorCritic.action_std】property，取最近动作分布标准差。
    @property
    def action_std(self):
        return self.distribution.stddev
    
    # 【函数总览 ActorCritic.entropy】property，对动作各维熵求和。
    @property
    def entropy(self):
        # 对动作各维熵求和成[B]；总loss里负熵项鼓励保留探索。
        return self.distribution.entropy().sum(dim=-1)

    # 【函数总览 ActorCritic.update_distribution】输入观测，用actor均值和σ建立Normal。
    def update_distribution(self, observations):
        # 【动作分布】actor算均值[B,A]，共用的std[A]广播成[B,A]。
        mean = self.actor(observations)
        std = self.std.to(mean.device)
        # mean*0+std只为匹配形状；不同环境均值不同，当前σ跨环境共用。
        self.distribution = Normal(mean, mean*0. + std)

    # 【函数总览 ActorCritic.act】刷新分布再随机抽动作。
    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        # 按Normal随机抽动作；训练用来探索，而非总输出均值。
        return self.distribution.sample()
    
    # 【函数总览 ActorCritic.get_actions_log_prob】用最近分布计算给定动作的联合log密度；update传入旧时已执行的同一个动作。
    def get_actions_log_prob(self, actions):
        # 【密度公式】p(a)=exp(-(a-μ)^2/(2σ²))/(√(2π)σ)；log_prob给log p。
        # 各关节独立，联合密度相乘，联合log密度相加。连续动作恰好等于某数的概率为0，PPO比较的是密度。
        return self.distribution.log_prob(actions).sum(dim=-1)

    # 【函数总览 ActorCritic.act_inference】返回actor均值动作，用于播放/部署。
    def act_inference(self, observations):
        # 推理直接输出μ，不额外采样探索噪声。
        actions_mean = self.actor(observations)
        return actions_mean

    # 【函数总览 ActorCritic.evaluate】critic预测V，与eval模式不是一回事。
    def evaluate(self, critic_observations, **kwargs):
        # 输入critic观测[B,C]，输出V[B,1]，单位与训练混合累计奖励一致。
        value = self.critic(critic_observations)
        return value


# 【函数总览 get_activation】按名字返回非线性模块。
def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None