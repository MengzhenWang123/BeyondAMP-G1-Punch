"""与 amp_ppo_细致讲解_Python与算法.md 配套的 CPU 学习例子。

逐个预测结果再运行。仅依赖 Python 与 PyTorch，不导入 IsaacLab，
不启动仿真，不修改项目代码或模型。assert 用于核对教学数值。
"""

import math

import torch
from torch.distributions import Normal


def experiment_01_python_objects():
    """对象属性、关键字解包、yield 与 zip。"""
    class Box:
        def __init__(self, value):
            self.value = value

        def add(self, delta):
            self.value += delta

    box = Box(3)
    box.add(2)
    assert box.value == 5

    def receive(gamma=0.9, **kwargs):
        return gamma, kwargs

    gamma, extra = receive(**{"gamma": 0.99, "class_name": "AMPPPO"})
    assert gamma == 0.99 and extra == {"class_name": "AMPPPO"}

    def numbers():
        for i in range(3):
            yield i

    pairs = list(zip(numbers(), ["a", "b"]))
    assert pairs == [(0, "a"), (1, "b")]
    print("01 self/kwargs/yield/zip:", box.value, gamma, extra, pairs)


def experiment_02_shapes_and_broadcasting():
    """两个长度为 2 的标量列表，怎样意外广播成 2×2。"""
    a = torch.ones(2, 1)
    b = torch.tensor([10.0, 20.0])
    wrong_shape = (a + b).shape
    intended_shape = (a + b.unsqueeze(1)).shape
    assert wrong_shape == (2, 2)
    assert intended_shape == (2, 1)
    states = torch.zeros(8, 58)
    transitions = torch.cat([states, states], dim=-1)
    assert transitions.shape == (8, 116)
    assert torch.ones(1, 1).squeeze().ndim == 0
    assert torch.ones(1, 1).squeeze(1).shape == (1,)
    print("02 broadcasting:", list(wrong_shape), "vs", list(intended_shape))
    print("   AMP cat:", list(transitions.shape), "; squeeze B=1 may become scalar")


def experiment_03_detach_and_clone():
    """detach 共享存储；clone 创建新存储；detach 输入仍能训练网络参数。"""
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    detached = x.detach()
    copied = x.clone()
    assert detached.data_ptr() == x.data_ptr()
    assert copied.data_ptr() != x.data_ptr()
    assert not detached.requires_grad and copied.requires_grad

    weight = torch.nn.Parameter(torch.tensor(2.0))
    output = (weight * detached).sum()
    output.backward()
    assert x.grad is None
    assert math.isclose(weight.grad.item(), 3.0)
    print("03 detach input: x.grad=None; weight.grad=", weight.grad.item())


def experiment_04_same_action_density_ratio():
    """对同一个旧动作比较两个分布；只刷新分布不能换掉 PPO 的 action。"""
    old = Normal(torch.tensor([0.0]), torch.tensor([1.0]))
    current_mean = torch.nn.Parameter(torch.tensor([0.5]))
    current = Normal(current_mean, torch.ones(1))
    old_action = torch.tensor([1.0])
    old_logp = old.log_prob(old_action).detach()
    current_logp = current.log_prob(old_action)
    ratio = (current_logp - old_logp).exp()
    # exp(-(1-0.5)^2/2 + (1-0)^2/2) = exp(0.375)
    assert math.isclose(ratio.item(), math.exp(0.375), rel_tol=1e-6)
    current_logp.sum().backward()
    assert math.isclose(current_mean.grad.item(), 0.5)
    print("04 same action ratio:", round(ratio.item(), 6), "; current mean gradient exists")


def experiment_05_ppo_clipping():
    """验证正文正负优势的四种情形，以及 clipping 不直接限制 ratio。"""
    cases = [(1.0, 1.4, -1.2), (1.0, 0.6, -0.6),
             (-1.0, 1.4, 1.4), (-1.0, 0.6, 0.8)]
    for advantage, ratio_value, expected in cases:
        ratio = torch.tensor(ratio_value, requires_grad=True)
        loss = torch.maximum(-advantage * ratio,
                             -advantage * ratio.clamp(0.8, 1.2))
        loss.backward()
        assert math.isclose(loss.item(), expected, abs_tol=1e-6)
        print(f"05 A={advantage:+.0f}, ratio={ratio_value:.1f}: "
              f"loss={loss.item():.3f}, dloss/dratio={ratio.grad.item():.3f}")


def experiment_06_value_and_kl():
    old_value = torch.tensor(2.0)
    current_value = torch.tensor(3.0)
    target_return = torch.tensor(2.5)
    clipped_value = old_value + (current_value - old_value).clamp(-0.2, 0.2)
    value_loss = torch.maximum((current_value - target_return).square(),
                               (clipped_value - target_return).square())
    assert math.isclose(clipped_value.item(), 2.2, abs_tol=1e-6)
    assert math.isclose(value_loss.item(), 0.25)
    old = Normal(torch.tensor(0.0), torch.tensor(1.0))
    current = Normal(torch.tensor(1.0), torch.tensor(1.0))
    theoretical_kl = torch.distributions.kl_divergence(old, current)
    assert math.isclose(theoretical_kl.item(), 0.5)
    print("06 value_clip=2.2, value_loss=0.25, theoretical KL(old||current)=0.5")


def experiment_07_gae_and_timeout():
    """两步无终止 GAE；另对照一条 timeout reward correction。"""
    rewards = [1.0, 1.0]
    values = [0.5, 0.6]
    gamma, lam, last_value = 0.9, 0.8, 0.7
    advantage = 0.0
    returns = [0.0, 0.0]
    for t in reversed(range(2)):
        next_value = last_value if t == 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        advantage = delta + gamma * lam * advantage
        returns[t] = advantage + values[t]
    assert math.isclose(returns[0], 2.2816)
    assert math.isclose(returns[1], 1.63)

    # 当前 AMPPPO 用 act 保存的 value 修正 timeout，不是在这里算 terminal value。
    reward = torch.tensor([1.0, 1.0])
    saved_value = torch.tensor([[2.0], [2.0]])
    timeout = torch.tensor([True, False])
    corrected = reward + 0.99 * (saved_value * timeout.unsqueeze(1)).squeeze(1)
    assert torch.allclose(corrected, torch.tensor([2.98, 1.0]))
    print("07 GAE returns:", returns, "; timeout rewards:", corrected.tolist())


def experiment_08_amp_loss_and_reward():
    expert = torch.tensor([[0.5]])
    policy = torch.tensor([[-0.5]])
    amp_loss = 0.5 * ((expert - 1).square().mean()
                      + (policy + 1).square().mean())
    assert math.isclose(amp_loss.item(), 0.25)
    d = torch.tensor([-1.0, 0.0, 1.0])
    reward = 0.5 * (1 - 0.25 * (d - 1).square()).clamp_min(0)
    assert torch.allclose(reward, torch.tensor([0.0, 0.375, 0.5]))
    print("08 AMP loss:", amp_loss.item(), "; rewards for D=-1,0,1:", reward.tolist())


def experiment_09_input_gradient_penalty():
    """D(x)=w*x：可微的输入梯度能通过 GP 更新 w。"""
    w = torch.nn.Parameter(torch.tensor(2.0))
    x = torch.tensor([3.0], requires_grad=True)
    d = w * x
    input_gradient = torch.autograd.grad(d.sum(), x, create_graph=True)[0]
    penalty = 10.0 * input_gradient.square().mean()
    penalty.backward()
    assert math.isclose(input_gradient.item(), 2.0)
    assert math.isclose(penalty.item(), 40.0)
    assert math.isclose(w.grad.item(), 40.0)
    print("09 GP:", penalty.item(), "; gradient on discriminator w:", w.grad.item())


def experiment_10_loss_graph_and_clipping():
    """loss 求和不产生不存在的网络连接；裁剪只影响传入的参数。"""
    actor = torch.nn.Parameter(torch.tensor(1.0))
    critic = torch.nn.Parameter(torch.tensor(1.0))
    discriminator = torch.nn.Parameter(torch.tensor(1.0))
    ppo_loss = actor.square()
    ppo_loss.backward()
    assert discriminator.grad is None and critic.grad is None
    actor.grad = torch.tensor(3.0)
    critic.grad = torch.tensor(4.0)
    discriminator.grad = torch.tensor(12.0)
    pre_clip_norm = torch.nn.utils.clip_grad_norm_([actor, critic], 1.0)
    assert math.isclose(pre_clip_norm.item(), 5.0)
    assert math.isclose(actor.grad.item(), 0.6, abs_tol=1e-6)
    assert math.isclose(critic.grad.item(), 0.8, abs_tol=1e-6)
    assert discriminator.grad.item() == 12.0
    print("10 actor/critic global grad clip: ~0.6, ~0.8; discriminator stays 12")


def experiment_11_optimizer_step():
    w = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([w], lr=0.1)
    loss = (w - 2.0).square()
    optimizer.zero_grad()
    loss.backward()
    assert w.item() == 0.0 and w.grad.item() == -4.0
    optimizer.step()
    assert math.isclose(w.item(), 0.4, abs_tol=1e-6)
    print("11 after backward w=0; after step w=", w.item())


def experiment_12_raw_vs_normalized_statistics():
    """同一批数据在变换前后有不同统计，不能混用其语义。"""
    raw = torch.tensor([[10.0], [14.0]])
    mean = torch.tensor([10.0])
    std = torch.tensor([2.0])
    normalized = (raw - mean) / std
    assert raw.mean().item() == 12.0
    assert normalized.mean().item() == 1.0
    print("12 raw mean=12, normalized mean=1; normalizer input matters")


if __name__ == "__main__":
    torch.set_default_device("cpu")
    experiments = [experiment_01_python_objects, experiment_02_shapes_and_broadcasting,
                   experiment_03_detach_and_clone, experiment_04_same_action_density_ratio,
                   experiment_05_ppo_clipping, experiment_06_value_and_kl,
                   experiment_07_gae_and_timeout, experiment_08_amp_loss_and_reward,
                   experiment_09_input_gradient_penalty, experiment_10_loss_graph_and_clipping,
                   experiment_11_optimizer_step, experiment_12_raw_vs_normalized_statistics]
    for experiment in experiments:
        experiment()
    print(f"All {len(experiments)} CPU learning experiments completed.")
