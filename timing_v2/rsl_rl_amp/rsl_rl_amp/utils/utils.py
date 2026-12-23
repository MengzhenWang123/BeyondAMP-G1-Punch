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
# 轨迹切分、逐列运行统计、AMP归一化及数学工具。
# Normalizer统计值由数据update，不是神经网络参数，不由Adam学习。
# 讲解按代码段组织；新增注释不参与执行。
from typing import Tuple

import torch
import numpy as np

_EPS = np.finfo(float).eps * 4.0


# 【函数总览 split_and_pad_trajectories】按done切段并补零，返回轨迹及有效步mask，供RNN训练。
def split_and_pad_trajectories(tensor, dones):
    """ Splits trajectories at done indices. Then concatenates them and padds with zeros up to the length og the longest trajectory.
    Returns masks corresponding to valid parts of the trajectories
    Example: 
        Input: [ [a1, a2, a3, a4 | a5, a6],
                 [b1, b2 | b3, b4, b5 | b6]
                ]

        Output:[ [a1, a2, a3, a4], | [  [True, True, True, True],
                 [a5, a6, 0, 0],   |    [True, True, False, False],
                 [b1, b2, 0, 0],   |    [True, True, False, False],
                 [b3, b4, b5, 0],  |    [True, True, True, False],
                 [b6, 0, 0, 0]     |    [True, False, False, False],
                ]                  | ]    
            
    Assumes that the inputy has the following dimension order: [time, number of envs, aditional dimensions]
    """
    # clone后才设末行done=1，不改调用者原表，只在片段边界截轨迹。
    dones = dones.clone()
    dones[-1] = 1
    # Permute the buffers to have order (num_envs, num_transitions_per_env, ...), for correct reshaping
    # 先转环境优先再展平，保持每环境轨迹连贯。
    flat_dones = dones.transpose(1, 0).reshape(-1, 1)

    # Get length of trajectory by counting the number of successive not done elements
    done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero()[:, 0]))
    # 相邻终止编号之差得段长；split切段，pad_sequence补零对齐。
    trajectory_lengths = done_indices[1:] - done_indices[:-1]
    trajectory_lengths_list = trajectory_lengths.tolist()
    # Extract the individual trajectories
    trajectories = torch.split(tensor.transpose(1, 0).flatten(0, 1),trajectory_lengths_list)
    padded_trajectories = torch.nn.utils.rnn.pad_sequence(trajectories)


    # True标真实步，False标补零；PPO不应学习补出的记录。
    trajectory_masks = trajectory_lengths > torch.arange(0, tensor.shape[0], device=tensor.device).unsqueeze(1)
    return padded_trajectories, trajectory_masks

# 【函数总览 unpad_trajectories】用mask去掉补零，并恢复配套排列。
def unpad_trajectories(trajectories, masks):
    """ Does the inverse operation of  split_and_pad_trajectories()
    """
    # Need to transpose before and after the masking to have proper reshaping
    return trajectories.transpose(1, 0)[masks.transpose(1, 0)].view(-1, trajectories.shape[0], trajectories.shape[-1]).transpose(1, 0)


# 【类总览 RunningMeanStd】以逐列均值/方差/样本数概括历史数据。
class RunningMeanStd(object):
    # 【函数总览 RunningMeanStd.__init__】初始化统计，epsilon作为极小初始计数。
    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = ()):
        """
        Calulates the running mean and std of a data stream
        https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
        :param epsilon: helps with arithmetic issues
        :param shape: the shape of the data stream's output
        """
        # mean/var为[F]，每特征一组统计；角度和速度各在自己的列，不混单位。
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = epsilon

    # 【函数总览 RunningMeanStd.update】先算新批矩，再合并历史。
    def update(self, arr: np.ndarray) -> None:
        # arr为[B,F]，axis=0跨样本行求统计，保留F列。
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    # 【函数总览 RunningMeanStd.update_from_moments】按样本数合并均值和方差。
    def update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:
        # 按新旧样本数合并统计，不必保留全部历史帧。
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        # 除了批内方差，还补新旧均值不同产生的平方偏差；不能简单平均两批方差。
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / (self.count + batch_count)
        new_var = m_2 / (self.count + batch_count)

        new_count = batch_count + self.count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count


# 【类总览 Normalizer】运行统计加逐列标准化/限幅。
class Normalizer(RunningMeanStd):
    # 【函数总览 Normalizer.__init__】按F初始化统计并保存稳定常数/限幅值。
    def __init__(self, input_dim, epsilon=1e-4, clip_obs=10.0):
        # 初始化每列均值0、方差1，后续update才从真实数字累计。
        super().__init__(shape=input_dim)
        self.epsilon = epsilon
        self.clip_obs = clip_obs

    # 【函数总览 Normalizer.normalize】NumPy标准化，只变换输入。
    def normalize(self, input):
        # z=(x-均值)/√(方差+ε)，再限幅。角度列(0.6-0.5)/0.1=1，速度列(120-100)/20=1；两种1仍占不同列。
        return np.clip(
            (input - self.mean) / np.sqrt(self.var + self.epsilon),
            -self.clip_obs, self.clip_obs)

    # 【函数总览 Normalizer.normalize_torch】PyTorch标准化，输出同形数组。
    def normalize_torch(self, input, device):
        # 统计值转成指定设备的张量，与输入按列广播；此方法只变换，不更新mean/var。
        mean_torch = torch.tensor(
            self.mean, device=device, dtype=torch.float32)
        std_torch = torch.sqrt(torch.tensor(
            self.var + self.epsilon, device=device, dtype=torch.float32))
        return torch.clamp(
            (input - mean_torch) / std_torch, -self.clip_obs, self.clip_obs)

    # 【函数总览 Normalizer.update_normalizer】适配另一套数据接口的统计更新工具，非当前主线。
    def update_normalizer(self, rollouts, expert_loader):
        # 另一套数据接口的辅助路径；当前AMPPPO直接调normalizer.update，不走这里。
        policy_data_generator = rollouts.feed_forward_generator_amp(
            None, mini_batch_size=expert_loader.batch_size)
        expert_data_generator = expert_loader.dataset.feed_forward_generator_amp(
                expert_loader.batch_size)

        for expert_batch, policy_batch in zip(expert_data_generator, policy_data_generator):
            self.update(
                torch.vstack(tuple(policy_batch) + tuple(expert_batch)).cpu().numpy())


# 【类总览 Normalize】向量单位化nn.Module，与Normalizer不同。
class Normalize(torch.nn.Module):
    # 【函数总览 Normalize.__init__】保存PyTorch向量单位化函数。
    def __init__(self):
        super(Normalize, self).__init__()
        # Normalize按向量长度缩放x/||x||，与Normalizer逐列减均值除标准差不同。
        self.normalize = torch.nn.functional.normalize

    # 【函数总览 Normalize.forward】将最后维向量缩为单位长度。
    def forward(self, x):
        x = self.normalize(x, dim=-1)
        return x


# 【函数总览 quaternion_slerp】意图在两个姿态间插值；注意下面的实际公式/原地修改说明。
def quaternion_slerp(q0, q1, fraction, spin=0, shortestpath=True):
    """Batch quaternion spherical linear interpolation."""

    out = torch.zeros_like(q0)

    # 插值0/1直接用端点，旋转重合等边界另作处理。
    zero_mask = torch.isclose(fraction, torch.zeros_like(fraction)).squeeze()
    ones_mask = torch.isclose(fraction, torch.ones_like(fraction)).squeeze()
    out[zero_mask] = q0[zero_mask]
    out[ones_mask] = q1[ones_mask]

    d = torch.sum(q0 * q1, dim=-1, keepdim=True)
    dist_mask = (torch.abs(torch.abs(d) - 1.0) < _EPS).squeeze()
    out[dist_mask] = q0[dist_mask]

    if shortestpath:
        # q与-q表示同旋转，shortestpath选择更短旋转路径。
        d_old = torch.clone(d)
        d = torch.where(d_old < 0, -d, d)
        q1 = torch.where(d_old < 0, -q1, q1)

    angle = torch.acos(d) + spin * torch.pi
    angle_mask = (torch.abs(angle) < _EPS).squeeze()
    out[angle_mask] = q0[angle_mask]

    final_mask = torch.logical_or(zero_mask, ones_mask)
    final_mask = torch.logical_or(final_mask, dist_mask)
    final_mask = torch.logical_or(final_mask, angle_mask)
    final_mask = torch.logical_not(final_mask)

    # 当前实现写1/angle，并对q0/q1原地操作；不可自动当成标准1/sin(angle)且无副作用实现。
    isin = 1.0 / angle
    q0 *= torch.sin((1.0 - fraction) * angle) * isin
    q1 *= torch.sin(fraction * angle) * isin
    q0 += q1
    out[final_mask] = q0[final_mask]
    return out
