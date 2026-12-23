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
# 抽象环境接口，像C++纯虚基类：描述训练器依赖的属性/方法，实际仿真由包装器实现。
# 类型注解只声明预期，不在此分配obs_buf等数组；pass也没有实现物理step。
# 讲解按代码段组织；新增注释不参与执行。
from abc import ABC, abstractmethod
import torch
from typing import Tuple, Union

# minimal interface of the environment
# 【类总览 VecEnv】最小向量环境协议。
class VecEnv(ABC):
    # num_envs=N，num_obs=actor特征数，num_privileged_obs=critic特征数，num_actions=A。
    num_envs: int
    num_obs: int
    num_privileged_obs: int
    num_actions: int
    max_episode_length: int
    privileged_obs_buf: torch.Tensor
    obs_buf: torch.Tensor 
    rew_buf: torch.Tensor
    reset_buf: torch.Tensor
    episode_length_buf: torch.Tensor # current episode duration
    extras: dict
    device: torch.device
    # abstractmethod要求具体子类提供方法；真实返回项数应看实际wrapper版本，不只看此处注解。
    @abstractmethod
    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, Union[torch.Tensor, None], torch.Tensor, torch.Tensor, dict]:
        pass
    # 【函数总览 VecEnv.reset】抽象重置接口，具体参数和返回由子类实现。
    @abstractmethod
    def reset(self, env_ids: Union[list, torch.Tensor]):
        pass
    # 【函数总览 VecEnv.get_observations】抽象actor观测接口。
    @abstractmethod
    def get_observations(self) -> torch.Tensor:
        pass
    # 【函数总览 VecEnv.get_privileged_observations】抽象critic观测接口。
    @abstractmethod
    def get_privileged_observations(self) -> Union[torch.Tensor, None]:
        pass