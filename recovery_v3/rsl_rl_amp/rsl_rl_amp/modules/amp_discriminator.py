# 【中文学习注释｜服务器原文件】
# 主线AMP判别器：runner创建，AMPPPO持有同一对象引用，并用同一个Adam更新它和actor/critic。
# 先读forward评分，再读predict_amp_reward奖励，最后读compute_grad_pen正则项。
# 讲解按代码段组织；新增注释不参与执行。
import torch
import torch.nn as nn
import torch.utils.data
from torch import autograd

from rsl_rl_amp.utils import utils


# 【类总览 AMPDiscriminator】判别器对“前一帧→后一帧”的运动风格评分；不同于输出关节动作的actor。
class AMPDiscriminator(nn.Module):
    # 【函数总览 AMPDiscriminator.__init__】输入两帧维数、AMP奖励系数、隐藏层列表、设备和混合系数；创建初始网络。
    def __init__(
            self, input_dim, amp_reward_coef, hidden_layer_sizes, device, task_reward_lerp=0.0):
        super(AMPDiscriminator, self).__init__()

        # 【输入尺寸】input_dim=两帧特征数2F；例29关节角+29关节速度，F=58，两帧116维。
        self.device = device
        self.input_dim = input_dim

        self.amp_reward_coef = amp_reward_coef
        amp_layers = []
        curr_in_dim = input_dim
        # 【建立MLP】Linear算Wx+b，ReLU加非线性；Sequential依次连接层列表。
        for hidden_dim in hidden_layer_sizes:
            amp_layers.append(nn.Linear(curr_in_dim, hidden_dim))
            amp_layers.append(nn.ReLU())
            curr_in_dim = hidden_dim
        # trunk是隐藏层，amp_linear是输出层；to(device)来自nn.Module，移动网络参数到CPU/GPU，不开始训练。
        self.trunk = nn.Sequential(*amp_layers).to(device)
        self.amp_linear = nn.Linear(hidden_layer_sizes[-1], 1).to(device)

        # train()仅设置训练模式；真正反向传播和参数更新在AMPPPO.update。
        self.trunk.train()
        self.amp_linear.train()

        self.task_reward_lerp = task_reward_lerp

    # 【函数总览 AMPDiscriminator.forward】nn.Module.__call__最终调用此方法；输入两帧拼接特征，输出原始评分。
    def forward(self, x):
        # 输入[B,2F]经过隐藏层和线性输出得到[B,1]实数分数d；没有sigmoid，d不是0到1概率。
        h = self.trunk(x)
        d = self.amp_linear(h)
        return d

    # 【函数总览 AMPDiscriminator.compute_grad_pen】输入专家前后帧，输出输入梯度惩罚；总loss.backward时它也影响判别器参数。
    def compute_grad_pen(self,
                         expert_state,
                         expert_next_state,
                         lambda_=10):
        # 【梯度惩罚】拼专家两帧，requires_grad允许对输入数字求导；不是修改专家动作。
        expert_data = torch.cat([expert_state, expert_next_state], dim=-1)
        expert_data.requires_grad = True

        disc = self.amp_linear(self.trunk(expert_data))
        ones = torch.ones(disc.size(), device=disc.device)
        # autograd.grad求d对输入特征的偏导；create_graph=True让稍后总loss还能对网络权重求导。
        grad = autograd.grad(
            outputs=disc, inputs=expert_data,
            grad_outputs=ones, create_graph=True,
            retain_graph=True, only_inputs=True)[0]

        # Enforce that the grad norm approaches 0.
        # 惩罚=λ×批平均(||∂D/∂输入||₂²)，目标梯度模长是0；鼓励专家附近的判别曲面平缓，补充+1/-1拟合损失。
        # 此处限制输入敏感度；clip_grad_norm_限制参数梯度大小，两者不同。
        grad_pen = lambda_ * (grad.norm(2, dim=1) - 0).pow(2).mean()
        return grad_pen

    # 【函数总览 AMPDiscriminator.predict_amp_reward】采样时把机器人两帧评分转成AMP奖励，并可混合任务奖励；不在这里训练判别器。
    def predict_amp_reward(
            self, state, next_state, task_reward, normalizer=None):
        # 【采样奖励】no_grad只算数字不建反向图；先eval再train，策略不会通过此奖励反传到判别器。
        with torch.no_grad():
            self.eval()
            if normalizer is not None:
                # 用逐列均值/标准差缩放两帧；每列的特征身份靠固定拼接顺序对应，不靠数值大小猜。
                state = normalizer.normalize_torch(state, self.device)
                next_state = normalizer.normalize_torch(next_state, self.device)

            d = self.amp_linear(self.trunk(torch.cat([state, next_state], dim=-1)))
            # AMP奖励=c×max(0,1-(d-1)^2/4)。例c=0.5：d=1得0.5、d=0得0.375、d=-1得0。
            # 判别器被训练为专家+1/机器人-1，策略被鼓励产生接近专家评分的转移。
            amp_reward = self.amp_reward_coef * torch.clamp(1 - (1/4) * torch.square(d - 1), min=0)
            # 单独保留未混任务的amp_reward，供runner记录风格奖励曲线。
            reward = amp_reward
            if self.task_reward_lerp > 0:
                # 任务奖励[N]加一维成[N,1]，和AMP奖励对齐；避免意外广播成[N,N]。
                reward = self._lerp_reward(reward, task_reward.unsqueeze(-1))
            self.train()
        # 返回三项：混合训练奖励、原始评分、纯AMP奖励；不同于beyondAMP备用版本的两项。
        return reward.squeeze(), d.squeeze(), amp_reward.squeeze()

    # 【函数总览 AMPDiscriminator._lerp_reward】按保存的混合系数线性组合AMP奖励和任务奖励。
    def _lerp_reward(self, disc_r, task_r):
        # 训练奖励=(1-α)×AMP奖励+α×任务奖励；本任务α=0.7，AMP项本身已乘coef=0.5。
        r = (1.0 - self.task_reward_lerp) * disc_r + self.task_reward_lerp * task_r
        return r