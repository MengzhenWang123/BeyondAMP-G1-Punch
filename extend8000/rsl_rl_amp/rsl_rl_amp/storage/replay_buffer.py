# 【中文学习注释｜服务器原文件】
# AMP回放池，跨训练轮次保存机器人前后两帧特征，供判别器和专家对比。
# 不存PPO动作/奖励/旧log密度；容量满后覆盖旧数据。
# 讲解按代码段组织；新增注释不参与执行。
import torch
import numpy as np


# 【类总览 ReplayBuffer】AMP机器人转移的环形表，与PPO当轮表不同。
class ReplayBuffer:
    """Fixed-size buffer to store experience tuples."""

    # 【函数总览 ReplayBuffer.__init__】分配零表并初始化指针/行数，未预装专家或机器人数据。
    def __init__(self, obs_dim, buffer_size, device):
        """Initialize a ReplayBuffer object.
        Arguments:
            buffer_size (int): maximum size of buffer
        """
        # 【三个参数】obs_dim=单帧F，buffer_size=容量C，device=设备；分配两张[C,F]零表。
        # 例F=58,C=100000：每行一帧特征；此时无有效记录，num_samples=0。
        self.states = torch.zeros(buffer_size, obs_dim).to(device)
        self.next_states = torch.zeros(buffer_size, obs_dim).to(device)
        self.buffer_size = buffer_size
        self.device = device

        # step是下次写入行号；num_samples是有效行数，两者不同。
        self.step = 0
        self.num_samples = 0
    
    # 【函数总览 ReplayBuffer.insert】写一批相邻帧，必要时绕回覆盖。
    def insert(self, states, next_states):
        """Add new states to memory."""
        
        # 输入前/后帧均[B,F]；对应行属于同一机器人一个控制步的前后状态。
        num_states = states.shape[0]
        start_idx = self.step
        end_idx = self.step + num_states
        # 【环形】容量5、指针4、写3条：依次写行4、0、1；两张表用相同切片保持配对。
        if end_idx > self.buffer_size:
            self.states[self.step:self.buffer_size] = states[:self.buffer_size - self.step]
            self.next_states[self.step:self.buffer_size] = next_states[:self.buffer_size - self.step]
            self.states[:end_idx - self.buffer_size] = states[self.buffer_size - self.step:]
            self.next_states[:end_idx - self.buffer_size] = next_states[self.buffer_size - self.step:]
        else:
            self.states[start_idx:end_idx] = states
            self.next_states[start_idx:end_idx] = next_states

        # 有效行数不超容量，指针取模绕回；此实现未专门处理单次输入超过容量的情况。
        self.num_samples = min(self.buffer_size, max(end_idx, self.num_samples))
        self.step = (self.step + num_states) % self.buffer_size

    # 【函数总览 ReplayBuffer.feed_forward_generator】按有效行数抽若干批，每次yield前后帧。
    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        for _ in range(num_mini_batch):
            # np.random.choice默认有放回，可重复抽同一行；前后帧必须用相同抽样行号。
            sample_idxs = np.random.choice(self.num_samples, size=mini_batch_size)
            # yield交出一对[B,F]，不是PPO生成器的11字段元组。
            yield (self.states[sample_idxs].to(self.device),
                   self.next_states[sample_idxs].to(self.device))
