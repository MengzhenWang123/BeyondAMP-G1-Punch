# AMPOnPolicyRunner 代码讲解：从创建对象到一轮训练结束

源码入口：`source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py`。

本文按和 `amp_ppo` 讲解相同的方式阅读：每个函数先说明整体目的、调用者、输入和输出；然后把连续代码分成“共同完成一件事”的代码段；最后逐条解释关键语句、Python 语法和数据形状。文中的代码片段是当前源码的教学摘录，定位使用函数名和代码段，不依赖会变化的源码行号。

## 先建立整体地图

`AMPOnPolicyRunner` 是训练总管。它负责安排顺序，但不亲自实现每一种损失：

```text
train.py
  └─ 创建环境 env、读取 train_cfg
       ↓
AMPOnPolicyRunner.__init__
  ├─ 创建 actor/critic
  ├─ 取得专家动作数据集
  ├─ 创建 AMP 特征归一化器
  ├─ 创建 AMP 判别器
  ├─ 创建 AMPPPO 或 AMPPPOWeighted
  └─ 分配 rollout storage
       ↓
AMPOnPolicyRunner.learn
  └─ 每次 iteration（训练迭代）
       ├─ 采集 T 个控制步
       │    ├─ alg.act
       │    ├─ env.step
       │    ├─ 判别器计算 AMP reward
       │    └─ alg.process_env_step
       ├─ alg.compute_returns
       ├─ alg.update
       ├─ log
       └─ 按间隔 save
```

这里必须把几个容易混淆的词固定下来：

| 名称 | 在本项目中的固定含义 |
|---|---|
| 控制步 | 所有并行环境各执行一次 `env.step(actions)`。策略输出一次动作，环境推进一个控制周期。当前物理步长为 0.005 秒、`decimation=4`，所以一个控制步约 0.02 秒。 |
| 回合（episode） | 某一个环境从 `reset` 开始，到它自己的 `done=True` 为止。不同环境的回合可以在不同控制步结束。 |
| rollout / 采样片段 | 本次采样阶段固定收集的 `T` 个控制步。当前每个环境通常收集 24 个控制步；它不要求回合在第 24 步结束。 |
| iteration / 训练迭代 | 一次“采样 T 步 → 算学习目标 → 更新网络 → 记日志/保存”的完整外层循环。 |
| learning epoch / 学习遍 | 对同一份 rollout 数据重新训练一遍；当前配置通常为 5 遍。它不会重新调用环境。 |
| mini-batch / 小批 | 一遍学习中从 rollout 表切出的一部分样本；当前通常每遍 4 批，每批都会计算损失、反向传播和执行一次 Adam 更新。 |

例如 `N=2048` 个并行环境、`T=24`：

```text
本次 rollout 的 PPO transition 数 = N × T = 2048 × 24 = 49152
一次 update 的参数更新次数 = learning_epochs × mini_batches = 5 × 4 = 20
```

这 20 次更新使用的是同一批 49152 条经历的不同小批，不是 20 个回合，也不是 20 个控制步。

## 1. 导入：这些名字来自哪里

```python
from __future__ import annotations

import time
import os
from collections import deque
import statistics
from typing import TYPE_CHECKING

import numpy as np
from torch.utils.tensorboard import SummaryWriter
import torch

from rsl_rl_amp.algorithms import AMPPPO, PPO, AMPPPOWeighted
from rsl_rl_amp.modules import ActorCritic, ActorCriticRecurrent
from rsl_rl_amp.env import VecEnv
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator
from rsl_rl_amp.utils.utils import Normalizer
from beyondAMP.motion.motion_dataset import MotionDataset
```

### 这段代码整体做什么

它只是把后面会使用的名字放进当前文件的命名空间，还没有创建网络，也没有开始仿真。

- `torch`：张量、神经网络、保存模型和无梯度上下文。
- `time`：测量采样和学习耗时。
- `os`：拼接模型保存路径。
- `deque`：保存最近一段时间的已结束回合统计。
- `statistics.mean`：计算日志平均值。
- `SummaryWriter`：把标量写入 TensorBoard。
- `TYPE_CHECKING`：只在静态检查时导入类型，避免运行时强制依赖某个仿真后端。

`rsl_rl_amp.algorithms` 是一个 Python 包，不是一个类。包的 `__init__.py` 会把真正定义在 `ppo.py`、`amp_ppo/amp_ppo.py` 和 `amp_ppo/amp_ppo_weighted.py` 中的类重新导出，所以这里可以简写成：

```python
from rsl_rl_amp.algorithms import AMPPPO
```

而不用写完整路径：

```python
from rsl_rl_amp.algorithms.amp_ppo.amp_ppo import AMPPPO
```

### 类型检查导入

```python
if TYPE_CHECKING:
    from beyondAMP.isaaclab.rsl_rl.amp_wrapper import AMPEnvWrapper
```

`TYPE_CHECKING` 运行时通常是 `False`，因此这段导入主要给编辑器和类型检查工具看。运行时已经通过 `from __future__ import annotations` 推迟解析类型标注，不会因为当前使用另一个后端就立即加载 Isaac Lab 包装器。

## 2. `AMPOnPolicyRunner.__init__`：只准备对象，不开始训练

函数签名是：

```python
def __init__(self, env: VecEnv, train_cfg, log_dir=None, device='cpu'):
```

调用者是 `train.py` 或上层启动代码。传入的东西可以这样理解：

| 参数 | 实际含义 |
|---|---|
| `self` | 当前刚创建的 runner 对象，类似 C++ 的 `this`。 |
| `env` | 已经创建并包装好的并行环境对象。 |
| `train_cfg` | 包含 `policy`、`algorithm`、`amp_data` 等键的配置字典。 |
| `log_dir` | TensorBoard 和模型文件目录。`None` 表示暂时不写部分日志。 |
| `device` | 网络和张量使用的设备，例如 `cuda:0` 或 `cpu`。 |

这个函数完成“搭建实验室”：创建网络、数据集引用、判别器、算法和空存储。它不会调用 `env.step()`，也不会调用 `backward()`。

### 2.1 保存配置和环境引用

```python
self.cfg = train_cfg
self.alg_cfg = train_cfg["algorithm"]
self.policy_cfg = train_cfg["policy"]
self.amp_data_cfg = train_cfg["amp_data"]
self.device = device
self.env: AMPEnvWrapper = env
```

逐句看：

- `self.cfg = train_cfg`：把整个配置字典保存为成员。这里保存的是同一个字典对象的引用，不是把所有内容重新复制一份。
- `self.alg_cfg = train_cfg["algorithm"]`：取出算法超参数，例如学习遍数、小批数、`gamma`、`lam`、`clip_param` 和算法类名。
- `self.policy_cfg = train_cfg["policy"]`：取出 actor/critic 网络配置，例如网络类名、隐藏层尺寸、初始动作标准差。
- `self.amp_data_cfg = train_cfg["amp_data"]`：保存 AMP 专家数据相关设置。
- `self.env: AMPEnvWrapper = env`：冒号是类型标注，告诉编辑器 `self.env` 预期是什么类型；等号才是赋值。这里没有复制仿真环境。

C++ 类比：

```cpp
class Runner {
    Env& env;              // 保存环境对象的引用
    Config& cfg;           // 保存配置引用
};
```

### 2.2 决定 critic 是否使用特权观测

```python
if self.env.num_privileged_obs is not None:
    num_critic_obs = self.env.num_privileged_obs
else:
    num_critic_obs = self.env.num_obs
```

这里的 `num_privileged_obs` 是**特权观测的维数**，不是一整张观测数据表。

- `obs`：actor 使用的普通观测，例如关节状态、姿态和任务目标。
- `privileged_obs`：critic 在仿真训练时可以使用的额外信息，例如接触力、摩擦参数或完整状态。
- `num_critic_obs`：critic 输入向量的长度。

两种情况：

```text
有特权观测：actor 输入维数 O，critic 输入维数 C
无特权观测：actor 和 critic 都使用 O 维普通观测
```

这叫非对称 actor-critic。actor 以后要部署在真实机器人上，所以不能依赖仿真器提供的额外信息；critic 只在训练期间帮助估计 value，可以使用更多信息。

### 2.3 根据配置选择网络类

```python
actor_critic_class = eval(self.policy_cfg["class_name"])
num_actor_obs = self.env.num_obs
```

假设配置里有：

```python
policy_cfg = {
    "class_name": "ActorCritic",
    "actor_hidden_dims": [512, 256, 128],
    "critic_hidden_dims": [512, 256, 128],
    "init_noise_std": 1.0,
}
```

那么：

```python
self.policy_cfg["class_name"]       # 字符串 "ActorCritic"
eval("ActorCritic")                  # 得到 ActorCritic 这个类
```

这里得到的是“类本身”，还没有创建对象。随后调用类才会真正构造网络。

`eval` 可以把字符串解析为当前命名空间中的对象，因此要求配置中的类名必须已经被导入。学习时可以把它理解为：

```text
配置文件写类名字符串
        ↓
eval 找到对应的类
        ↓
调用这个类创建网络对象
```

### 2.4 创建 actor/critic 对象

```python
actor_critic = actor_critic_class(
    num_actor_obs=num_actor_obs,
    num_critic_obs=num_critic_obs,
    num_actions=self.env.num_actions,
    **self.policy_cfg,
).to(self.device)
```

先看 `**self.policy_cfg`。如果字典是：

```python
{"actor_hidden_dims": [512, 256], "critic_hidden_dims": [512, 256]}
```

那么它近似于：

```python
actor_critic_class(
    num_actor_obs=num_actor_obs,
    num_critic_obs=num_critic_obs,
    num_actions=num_actions,
    actor_hidden_dims=[512, 256],
    critic_hidden_dims=[512, 256],
)
```

创建对象后，内部通常有：

```text
actor MLP：普通观测 [N,O] → 动作均值 [N,A]
critic MLP：critic观测 [N,C] → value [N,1]
std：每个动作分量一个可学习标准差 [A]
```

actor 并不是直接输出一个确定动作。它通常先输出正态分布的均值 `mu`，结合 `std` 形成动作分布，再从分布中采样动作：

```text
观测 → actor MLP → mu
mu + std → Normal 分布 → sample() → action
```

critic 则输出一个标量，估计当前状态开始的未来折扣回报：

```text
critic观测 → critic MLP → value
```

最后的 `.to(self.device)` 把网络参数和缓冲区移动到 CPU 或 GPU。它不会开始训练，也不会创建第二个网络。

### 2.5 取得专家数据并确定 AMP 特征维度

```python
amp_data = env.motion_dataset
amp_obs_dim = env.get_amp_observations().shape[-1]
amp_normalizer = Normalizer(amp_obs_dim)
```

逐句看：

- `env.motion_dataset`：环境包装器已经准备好的运动数据集对象。这里保存对象引用，不是在 runner 中再次读取文件。
- `env.get_amp_observations()`：得到当前并行环境的 AMP 特征，形状通常是 `[N, F]`。
- `.shape[-1]`：取最后一维，得到单帧 AMP 特征数 `F`。
- `Normalizer(F)`：为每一个 AMP 特征列保存均值、方差和样本数，后面把不同量纲的特征变到相近尺度。

AMP 特征不是 actor 的完整观测，也不是动作向量。例如可以包括：

```text
相对关节位置：29 个
关节速度：29 个
单帧 AMP 特征 F = 58
```

### 2.6 创建 AMP 判别器

```python
discriminator = AMPDiscriminator(
    amp_obs_dim * 2,
    train_cfg['amp_reward_coef'],
    train_cfg['amp_discr_hidden_dims'],
    device,
    train_cfg['amp_task_reward_lerp'],
).to(self.device)
```

判别器观察的是一条运动转移：

```text
当前帧 state       [N,F]
下一帧 next_state   [N,F]
拼接后             [N,2F]
```

所以 `amp_obs_dim * 2` 表示**输入特征维度变成两倍**，不是把奖励乘以 2，也不是把专家和机器人放在同一个样本里。专家转移和机器人转移会分别送进同一个判别器。

判别器大致做：

```python
amp_input = torch.cat([state, next_state], dim=-1)
logit = discriminator(amp_input)
```

它输出的是一个分数 `logit`，训练时希望：

```text
专家运动 → 接近 +1
机器人运动 → 接近 -1
```

判别器分数随后还会转换成 AMP reward，鼓励机器人产生和专家相似的运动变化。

### 2.7 计算动作标准差的下限

```python
min_std = (
    torch.tensor(self.cfg["amp_min_normalized_std"], device=self.device)
    * torch.abs(
        self.env.dof_pos_limits[0, :, 1]
        - self.env.dof_pos_limits[0, :, 0]
    )
)
```

先解释关节范围：

```text
self.env.dof_pos_limits[0, :, 0]：所有关节的位置下限
self.env.dof_pos_limits[0, :, 1]：所有关节的位置上限
```

两者相减再取绝对值，就是每个关节的可动范围。假设某个关节范围是 `[-1, 2]`：

```text
可动范围 = |2 - (-1)| = 3
amp_min_normalized_std = 0.1
最小 std = 0.1 × 3 = 0.3
```

这只是计算出约束向量。真正把网络的 `std` 抬回下限是在 `AMPPPO.update()` 的 Adam 更新之后：

```python
self.actor_critic.std.data = \
    self.actor_critic.std.data.clamp(min=self.min_std)
```

原因是 Adam 可能把标准差参数更新得过小；过小会导致动作几乎没有探索，甚至让策略分布数值不稳定。

### 2.8 创建算法对象

```python
alg_class = eval(self.alg_cfg["class_name"])

self.alg = alg_class(
    actor_critic,
    discriminator,
    amp_data,
    amp_normalizer,
    device=self.device,
    min_std=min_std,
    **self.alg_cfg,
)
```

这里仍然分两步：

1. 根据配置字符串找到算法类。
2. 调用类，传入已经创建好的 actor/critic、判别器、专家数据和归一化器。

当前配置可能选择 `AMPPPOWeighted`。它继承 `AMPPPO`，所以通常先执行父类的 PPO+AMP 更新，再额外调整专家数据抽样权重：

```text
AMPPPOWeighted
    └─ 继承 AMPPPO
         ├─ actor/critic
         ├─ AMP discriminator
         ├─ PPO rollout storage
         ├─ AMP replay buffer
         └─ Adam optimizer
```

runner 和 algorithm 保存的是同一批对象的引用：

```text
runner.alg.actor_critic is actor_critic  → True
```

不是两套网络，也不是把网络参数复制了一份。

### 2.9 分配 rollout storage

```python
self.alg.init_storage(
    self.env.num_envs,
    self.num_steps_per_env,
    [num_actor_obs],
    [self.env.num_privileged_obs],
    [self.env.num_actions],
)
```

这一步只创建空表，不代表已经存入真实经历。参数依次是：

```text
N：并行环境数
T：每环境采样控制步数
[O]：actor观测形状
[C] 或 [None]：critic观测形状
[A]：动作形状
```

如果 `N=2,T=3,O=4,C=6,A=2`，storage 中的表大致是：

```text
observations          [3, 2, 4]
critic_observations   [3, 2, 6]
actions               [3, 2, 2]
rewards               [3, 2, 1]
dones                 [3, 2, 1]
values                [3, 2, 1]
old_log_prob          [3, 2, 1]
mu / sigma             [3, 2, 2]
returns / advantages  [3, 2, 1]
```

这里第一维是时间位置，第二维是环境编号。每一次 `add_transitions()` 会同时把所有 N 个环境在一个控制步的数据写入一个时间位置。

`transition` 和 `storage` 的区别：

```text
transition：当前一个控制步的临时小票，只保存 N 个环境这一时刻的数据
storage：整个 rollout 的大表，保存 T 个控制步 × N 个环境的数据
```

### 2.10 初始化日志相关成员和环境

```python
self.log_dir = log_dir
self.writer = None
self.tot_timesteps = 0
self.tot_time = 0
self.current_learning_iteration = 0

_, _ = self.env.reset()
```

- `writer=None`：日志写入器还没创建，等 `learn()` 开始时再创建。
- `tot_timesteps`：累计环境样本数；一次并行控制步会增加 N，而不是只增加 1。
- `tot_time`：累计采样和学习耗时。
- `current_learning_iteration`：当前训练迭代编号。
- `_, _ = self.env.reset()`：调用环境 reset；两个下划线只是接收并忽略返回值的普通变量名。

## 3. `learn()`：训练主循环

函数签名：

```python
def learn(self, num_learning_iterations, init_at_random_ep_len=False):
```

它是 runner 最重要的函数。一次外层 iteration 的严格顺序是：

```text
初始观测
  ↓
T 次控制步采样
  ↓
compute_returns（只整理目标）
  ↓
update（真正反向传播和参数更新）
  ↓
log（记录指标）
  ↓
按间隔 save（保存检查点）
```

### 3.1 创建 TensorBoard writer

```python
if self.log_dir is not None and self.writer is None:
    self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
```

两个条件分别表示：

- 有日志目录才需要写日志。
- `writer` 只创建一次，后面多个 iteration 复用同一个对象。

`flush_secs=10` 表示日志缓存大约每 10 秒刷到文件，不是每 10 个 iteration 更新网络。

### 3.2 随机化初始回合长度

```python
if init_at_random_ep_len:
    self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf,
        high=int(self.env.max_episode_length),
    )
```

这里随机的是环境内部记录的“本回合已经走了多少步”，不是随机动作，也不是随机所有机器人姿态。这样做可以让不同并行环境不要同时在同一个时间点达到最大回合长度。

### 3.3 获得三种初始输入

```python
obs = self.env.get_observations()
privileged_obs = self.env.get_privileged_observations()
amp_obs = self.env.get_amp_observations()
critic_obs = privileged_obs if privileged_obs is not None else obs

obs, critic_obs, amp_obs = (
    obs.to(self.device),
    critic_obs.to(self.device),
    amp_obs.to(self.device),
)
```

形状可以记为：

```text
obs        [N,O]：给 actor 的普通观测
critic_obs [N,C]：给 critic 的观测；没有特权观测时就是 obs
amp_obs    [N,F]：当前运动帧的 AMP 特征
```

三元表达式：

```python
A if condition else B
```

等价于：

```python
if condition:
    critic_obs = privileged_obs
else:
    critic_obs = obs
```

`.to(self.device)` 是设备迁移，不是训练。后面网络在 GPU 上时，输入也必须在 GPU 上。

### 3.4 切换训练模式

```python
self.alg.actor_critic.train()
self.alg.discriminator.train()
```

`train()` 是 PyTorch 模式切换。它主要影响 Dropout、BatchNorm 等层；当前网络如果是普通 MLP，可能没有明显差异。

它不会：

```text
计算 loss
计算梯度
修改参数
```

真正更新参数发生在 `AMPPPO.update()` 的：

```python
loss.backward()
self.optimizer.step()
```

### 3.5 创建回合日志容器

```python
ep_infos = []
rewbuffer = deque(maxlen=100)
ampbuffer = deque(maxlen=100)
discribuffer = deque(maxlen=100)
lenbuffer = deque(maxlen=100)

cur_reward_sum = torch.zeros(N, device=self.device)
cur_amp_sum = torch.zeros(N, device=self.device)
cur_discri_sum = torch.zeros(N, device=self.device)
cur_episode_length = torch.zeros(N, device=self.device)
```

为什么既有 `deque` 又有 `cur_*`？

- `cur_reward_sum[i]`：环境 i 当前尚未结束的回合，已经累计了多少奖励。
- `rewbuffer`：已经结束的回合最终奖励，最多保存最近 100 个。

并行环境的回合长度不同，所以不能用一个全局累计数。每个环境都要单独记账。

这些变量只用于日志，不参与 PPO 的损失计算。

### 3.6 计算 iteration 范围

```python
tot_iter = self.current_learning_iteration + num_learning_iterations

for it in range(self.current_learning_iteration, tot_iter):
    ...
```

Python 的 `range(start, end)` 包含 `start`，不包含 `end`。例如：

```python
range(3, 6)  # 3、4、5
```

所以这里总共执行 `num_learning_iterations` 次完整训练迭代。

## 4. `learn()` 的采样阶段：每个控制步发生什么

源码核心结构是：

```python
with torch.inference_mode():
    for i in range(self.num_steps_per_env):
        actions = self.alg.act(obs, critic_obs, amp_obs)
        obs, privileged_obs, rewards, dones, infos, \
        reset_env_ids, terminal_amp_states = self.env.step(
            actions, not_amp=False
        )
        next_amp_obs = self.env.get_amp_observations()
        ...
        lerp_rewards, d_logits, amp_rewards = \\
            self.alg.discriminator.predict_amp_reward(...)
        amp_obs = torch.clone(next_amp_obs)
        self.alg.process_env_step(...)
```

这段循环执行 T 次，但每次循环内部有 N 个并行环境同时推进。因此：

```text
循环一次 = N 个环境各执行一个控制步
循环 T 次 = 每个环境收集 T 个控制步
```

### 4.1 `inference_mode()` 为什么包住采样

```python
with torch.inference_mode():
    ...
```

采样阶段只需要用网络计算动作和值，不需要为这些前向计算建立反向传播图。`inference_mode()` 可以：

- 禁止自动梯度记录。
- 减少显存和计算开销。
- 保证采样阶段不会意外把旧计算图带进 update。

它和 `.eval()` 是两件不同的事：

```text
train()/eval()：改变网络模式
inference_mode()：关闭这一段的梯度记录
```

### 4.2 调用 `alg.act()`

```python
actions = self.alg.act(obs, critic_obs, amp_obs)
```

runner 不在这里自己计算动作，而是把三种输入交给 AMPPPO：

```text
obs        → actor 生成动作
critic_obs → critic 估计当前 value
amp_obs    → 暂存当前 AMP 帧
```

`AMPPPO.act()` 除了返回动作，还会把这些内容放进 `self.transition` 临时对象：

```text
当前 actor 观测
当前 critic 观测
动作
旧 value
旧动作 log probability
旧动作均值 mu
旧动作标准差 sigma
当前 AMP 特征
```

“旧”表示采样动作时的策略信息。之后网络会被更新，PPO 仍需要用这些旧数字和新策略重新计算的数字比较：

[
ratio=rac{\pi_{new}(a_t|s_t)}{\pi_{old}(a_t|s_t)}
]

### 4.3 调用环境 `step()`

```python
obs, privileged_obs, rewards, dones, infos, \
reset_env_ids, terminal_amp_states = self.env.step(
    actions, not_amp=False
)
```

这是一次真正推进仿真的调用。返回值逐个看：

| 返回值 | 含义 |
|---|---|
| `obs` | 下一时刻的普通 actor 观测 `[N,O]`。 |
| `privileged_obs` | 下一时刻的 critic 观测 `[N,C]`，也可能是 `None`。 |
| `rewards` | 环境任务奖励；此时还没有和 AMP reward 混合。 |
| `dones` | 每个环境是否结束回合，例如 `[False, True]`。 |
| `infos` | 时间截断、回合统计等额外字典。 |
| `reset_env_ids` | 本次结束并已经 reset 的环境编号。 |
| `terminal_amp_states` | 给结束环境使用的终止 AMP 状态。 |

注意：`dones=True` 表示某个环境的回合结束，不表示整个并行训练程序停止。其他环境继续执行。

### 4.4 获取下一帧 AMP 特征和下一次 critic 输入

```python
next_amp_obs = self.env.get_amp_observations()
critic_obs = privileged_obs if privileged_obs is not None else obs

obs, critic_obs, next_amp_obs, rewards, dones = (
    obs.to(self.device),
    critic_obs.to(self.device),
    next_amp_obs.to(self.device),
    rewards.to(self.device),
    dones.to(self.device),
)
```

当前控制步对应一条 AMP 转移：

```text
amp_obs      = s_t       当前帧
next_amp_obs = s_(t+1)   动作执行后的帧
```

`critic_obs` 更新为下一状态的 critic 观测，供：

1. 下一次 `alg.act()` 使用。
2. rollout 采满后 `compute_returns(critic_obs)` 估计片段末尾 value。

### 4.5 为什么要复制并替换终止 AMP 状态

```python
next_amp_obs_with_term = torch.clone(next_amp_obs)
next_amp_obs_with_term[reset_env_ids] = terminal_amp_states
```

有些向量环境在发现 done 后会立刻把该环境 reset。于是 `next_amp_obs` 中结束环境那一行可能已经变成新回合的初始帧：

```text
旧回合最后一帧 --动作--> 新回合初始帧
```

这不应该被判别器当作一条正常运动转移。因此 runner：

1. 用 `clone()` 复制下一帧表。
2. 只替换 `reset_env_ids` 对应的环境行。
3. 这张替换后的表只用于本次 AMP reward 和 AMP replay。

而下一次真正使用的 `amp_obs` 仍然是环境当前状态：

```python
amp_obs = torch.clone(next_amp_obs)
```

所以这里同时存在两张“下一帧”：

```text
next_amp_obs_with_term：本次旧回合转移的后继帧
next_amp_obs：环境 reset 后、下一次控制步要使用的当前帧
```

### 4.6 判别器把运动转移变成 AMP reward

```python
lerp_rewards, d_logits, amp_rewards = \\
    self.alg.discriminator.predict_amp_reward(
        amp_obs,
        next_amp_obs_with_term,
        rewards,
        normalizer=self.alg.amp_normalizer,
    )
```

输入：

```text
amp_obs                  [N,F]
next_amp_obs_with_term   [N,F]
task rewards             [N]
```

内部可概括为：

```python
state = normalizer.normalize_torch(state)
next_state = normalizer.normalize_torch(next_state)
amp_input = torch.cat([state, next_state], dim=-1)
d_logits = discriminator(amp_input)
```

判别器分数再转换成 AMP reward。项目的典型形式是：

[
r_{amp}=ccdotmaxleft(0,;1-rac{(d-1)^2}{4}
ight)
]

其中 `c` 是 `amp_reward_coef`，`d` 是判别器输出。

然后把任务奖励和 AMP 奖励混合：

[
r_{train}=(1-alpha)r_{amp}+alpha r_{task}
]

当前示例若 `amp_task_reward_lerp=0.7`：

```text
训练奖励 = 0.3 × AMP奖励 + 0.7 × 任务奖励
```

三个返回值的用途：

```text
lerp_rewards：真正交给 PPO storage 的训练奖励
amp_rewards：用于日志和查看模仿信号
 d_logits：判别器原始分数，用于日志
```

这里的 AMP reward 是一个数字，随后通过 advantage 和 return 影响 actor/critic。判别器自己的参数更新发生在后面的 `AMPPPO.update()`，不是在 `predict_amp_reward()` 这一刻直接更新。

### 4.7 更新 AMP 当前帧并保存这一控制步

```python
amp_obs = torch.clone(next_amp_obs)

self.alg.process_env_step(
    lerp_rewards,
    dones,
    infos,
    next_amp_obs_with_term,
)
```

第一句为下一次循环准备当前 AMP 帧。

第二句把本次环境结果交给算法。`process_env_step()` 之后会做两类存档：

```text
PPO storage：obs、critic_obs、action、混合 reward、done、旧 value、旧 log_prob、旧 mu/std
AMP replay：amp_obs 和 next_amp_obs_with_term 成对保存
```

runner 只负责调用；具体字段怎样复制进 storage 由 `AMPPPO.process_env_step()` 和 `RolloutStorage.add_transitions()` 完成。

### 4.8 只用于日志的逐环境累计

```python
if self.log_dir is not None:
    if 'episode' in infos:
        ep_infos.append(infos['episode'])
    if 'log' in infos:
        ep_infos.append(infos['log'])

    cur_reward_sum += rewards
    cur_amp_sum += amp_rewards
    cur_discri_sum += d_logits
    cur_episode_length += 1

    self.log_loc(cur_reward_sum, dones, rewbuffer)
    self.log_loc(cur_amp_sum, dones, ampbuffer)
    self.log_loc(cur_discri_sum, dones, discribuffer)
    self.log_loc(cur_episode_length, dones, lenbuffer)
```

这里有一个容易忽略的区别：

```text
PPO storage 中保存的是 lerp_rewards（混合训练奖励）
rewbuffer 中累计的是 rewards（环境原始任务奖励）
```

因此 TensorBoard 里的 `Train/mean_reward` 不一定等于 PPO 真正优化的混合奖励。

当某个环境 done 时，`log_loc()` 把该环境的累计值转移到最近回合队列并清零；没有 done 的环境继续跨控制步、甚至跨 iteration 累计。

## 5. 采样结束：`compute_returns()`

采满 T 个控制步后，runner 执行：

```python
stop = time.time()
collection_time = stop - start
start = stop
self.alg.compute_returns(critic_obs)
```

这时 `critic_obs` 是采样片段最后一个状态的 critic 输入。它不一定是回合终点，因为固定的 T 步可能在回合中间结束。

`compute_returns()` 会：

1. 用片段末尾观测调用 critic 得到 `last_values`。
2. 交给 `RolloutStorage.compute_returns()` 倒序计算 GAE。
3. 得到 actor 使用的 advantages 和 critic 使用的 returns。

核心关系：

[
\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)
]

[
A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}
]

[
R_t=A_t+V(s_t)
]

这里：

- `r_t` 是已经存入 storage 的混合训练奖励。
- `d_t` 是 done 掩码，回合终止时切断后续价值传播。
- `A_t` 给 actor 的 PPO 策略损失使用。
- `R_t` 给 critic 的价值损失使用。

这一步仍然在 `torch.inference_mode()` 中，只是在整理固定目标，没有更新网络参数。真正的梯度学习在退出这个上下文后调用 `update()`。

## 6. `update()`：runner 只负责调用

```python
mean_value_loss, mean_surrogate_loss, \\
mean_amp_loss, mean_grad_pen_loss, \\
mean_policy_pred, mean_expert_pred = self.alg.update()
```

这里的多行写法使用反斜杠把一条 Python 语句续到下一行。返回值按位置解包到六个变量：

```text
mean_value_loss：critic 价值损失平均值
mean_surrogate_loss：actor PPO 策略损失平均值
mean_amp_loss：判别器分类损失平均值
mean_grad_pen_loss：判别器输入梯度惩罚平均值
mean_policy_pred：机器人运动转移的平均判别分数
mean_expert_pred：专家运动转移的平均判别分数
```

真正的 update 内部流程是：

```text
生成 PPO / 机器人 AMP / 专家 AMP 三类小批
  ↓
当前网络重新计算旧动作的 log_prob、value、mu、sigma、entropy
  ↓
计算 KL 并按需调整学习率
  ↓
计算 PPO actor loss
  ↓
计算 critic value loss
  ↓
计算判别器分类损失和输入梯度惩罚
  ↓
合成总 loss
  ↓
zero_grad → backward → 梯度裁剪 → optimizer.step
  ↓
限制 std、更新归一化统计、累计日志
```

当前配置通常为 5 遍 × 4 小批，因此一次 `update()` 内通常执行 20 次参数更新。

runner 不自己调用 `loss.backward()`，它把这项工作委托给算法对象。`update()` 返回的六个数只是日志数字，runner 接收它们不会再次更新网络。

## 7. `learn()` 结束一个 iteration：计时、日志和保存

```python
stop = time.time()
learn_time = stop - start

if self.log_dir is not None:
    self.log(locals())

if it % self.save_interval == 0:
    self.save(os.path.join(self.log_dir, f'model_{it}.pt'))

ep_infos.clear()
```

- `learn_time`：从 `compute_returns` 开始到 `update` 结束的时间。
- `locals()`：把 `learn()` 当前局部变量打包成字典，`log()` 可以按名字读取它们。
- `it % save_interval == 0`：训练迭代编号满足间隔时保存，不是每隔若干控制步保存。
- `ep_infos.clear()`：清掉本 iteration 收集的附加回合日志；网络参数、环境状态和最近 100 回合队列不会因此清空。

所有 iteration 完成后：

```python
self.current_learning_iteration += num_learning_iterations
self.save(os.path.join(
    self.log_dir,
    f'model_{self.current_learning_iteration}.pt'
))
```

成员编号在外层循环结束后统一增加。源码中保存检查点里的 `iter` 来自这个成员，因此要注意：循环中途保存时，检查点里的 iteration 计数和当前 `it` 的关系由这段实现决定。

## 8. `log_loc()`：只结算已结束回合

源码核心：

```python
def log_loc(self, cur_sum, dones, buffer):
    new_ids = (dones > 0).nonzero(as_tuple=False)
    buffer.extend(cur_sum[new_ids][:, 0].cpu().numpy().tolist())
    cur_sum[new_ids] = 0
```

用例子看：

```text
dones   = [0, 1, 0]
cur_sum = [10, 7, 4]
```

`(dones > 0)` 变成：

```text
[False, True, False]
```

`nonzero(as_tuple=False)` 找到第二个环境的索引。于是：

```text
buffer 增加 7
cur_sum 变成 [10, 0, 4]
```

逐句理解：

- `new_ids`：本控制步刚结束的环境编号。
- `cur_sum[new_ids]`：取这些环境的累计值。
- `[:, 0]`：把形状从 `[K,1]` 取成 `[K]`。
- `.cpu()`：移到 CPU，因为后面要交给 NumPy/Python。
- `.numpy().tolist()`：转成 Python 列表。
- `buffer.extend(...)`：把这些已结束回合的数值加入队列。
- `cur_sum[new_ids] = 0`：只清零结束环境，其他环境继续累计。

它不负责 reset 环境；环境 reset 已经在 `env.step()` 内部处理。

## 9. `log()`：把训练数字写到 TensorBoard 和终端

### 9.1 更新总步数和速度

```python
self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
self.tot_time += locs['collection_time'] + locs['learn_time']
iteration_time = locs['collection_time'] + locs['learn_time']

mean_std = self.alg.actor_critic.std.mean()
fps = int(
    self.num_steps_per_env * self.env.num_envs
    / (locs['collection_time'] + locs['learn_time'])
)
```

如果 `N=2,T=24`，一次 iteration 增加 48 个环境样本。`fps` 的单位是“每秒处理多少条并行环境 transition”，不是单个机器人真实物理频率。

`mean_std` 只是读取动作噪声标准差的平均值，用于日志；这一行不会更新标准差。

### 9.2 汇总 `ep_infos`

环境可能通过 `infos['episode']` 或 `infos['log']` 返回额外指标，例如：

```python
{'tracking_error': 0.12, 'success': 1.0}
```

runner 会收集所有字典的 key：

```python
all_keys = set()
for ep_info in locs['ep_infos']:
    all_keys.update(ep_info.keys())
```

`set` 用于去重，因为不同回合返回的指标可能不完全相同。

对于每个 key：

```python
infotensor = torch.tensor([], device=self.device)

for ep_info in locs['ep_infos']:
    if key not in ep_info:
        continue
    if not isinstance(ep_info[key], torch.Tensor):
        ep_info[key] = torch.Tensor([ep_info[key]])
    if len(ep_info[key].shape) == 0:
        ep_info[key] = ep_info[key].unsqueeze(0)
    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
```

这段的目的只是把 Python 标量、零维张量和一维张量统一成可以拼接的一维 Tensor。最后：

```python
value = torch.mean(infotensor)
self.writer.add_scalar('Episode/' + key, value, locs['it'])
```

横轴是 iteration 编号，纵轴是当前收集到的该回合指标平均值。

### 9.3 写入损失和性能曲线

```python
self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
self.writer.add_scalar('Loss/AMP', locs['mean_amp_loss'], locs['it'])
self.writer.add_scalar('Loss/AMP_grad', locs['mean_grad_pen_loss'], locs['it'])
self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
```

这些调用只是把已经算出的数字写入日志文件：

```text
曲线名字、纵轴数值、横轴 iteration 编号
```

例如：

```python
writer.add_scalar('Loss/value_function', 0.8, 100)
```

表示在 `Loss/value_function` 曲线上记录点 `(iteration=100, value=0.8)`。

### 9.4 回合队列不为空时写训练统计

```python
if len(locs['rewbuffer']) > 0:
    self.writer.add_scalar(
        'Train/mean_reward',
        statistics.mean(locs['rewbuffer']),
        locs['it'],
    )
```

只有至少有一个回合结束，才有完整的回合奖励可平均。`rewbuffer` 最多保存最近 100 个已结束回合，因此这个均值是“最近 100 个已结束回合的平均”，不是整个训练历史的平均。

同样会记录：

```text
Train/mean_episode_length
Train/mean_amp_reward
Train/mean_discri_logits
```

这里的 `mean_reward` 是原始任务奖励队列；AMP 混合训练奖励已经用于 PPO，但不一定显示在这条曲线上。

### 9.5 终端字符串

`log()` 后面用 f-string 组装终端输出：

```python
log_string = (
    f"Value function loss: {locs['mean_value_loss']:.4f}\n"
    f"Surrogate loss: {locs['mean_surrogate_loss']:.4f}\n"
)
print(log_string)
```

`:.4f` 表示保留四位小数；这些字符串操作和 `print` 都不会参与梯度计算。

## 10. `save()`：保存训练状态

```python
def save(self, path, infos=None):
    torch.save({
        'model_state_dict': self.alg.actor_critic.state_dict(),
        'optimizer_state_dict': self.alg.optimizer.state_dict(),
        'discriminator_state_dict': self.alg.discriminator.state_dict(),
        'amp_normalizer': self.alg.amp_normalizer,
        'iter': self.current_learning_iteration,
        'infos': infos,
    }, path)
```

`state_dict()` 是参数名到张量的字典。例如 actor 和 critic 的权重、偏置会存进去。

保存内容：

| 字段 | 保存内容 | 用途 |
|---|---|---|
| `model_state_dict` | actor/critic 参数 | 恢复策略和值函数 |
| `optimizer_state_dict` | Adam 的学习率、动量、二阶统计等 | 继续原训练状态 |
| `discriminator_state_dict` | 判别器参数 | 恢复 AMP 判别器 |
| `amp_normalizer` | AMP 特征均值、方差、样本数 | 保持归一化尺度一致 |
| `iter` | runner 的迭代计数 | 记录训练进度 |
| `infos` | 调用者提供的附加信息 | 保存额外元数据 |

没有保存完整的 rollout storage、AMP replay buffer 和仿真器全部状态。加载模型后，环境通常会重新 reset，再采集新的 rollout。

## 11. `load()`：把检查点写回已经创建好的对象

```python
def load(self, path, load_optimizer=True):
    loaded_dict = torch.load(
        path,
        map_location=self.device,
        weights_only=False,
    )

    self.alg.actor_critic.load_state_dict(
        loaded_dict['model_state_dict']
    )
    self.alg.discriminator.load_state_dict(
        loaded_dict['discriminator_state_dict']
    )
    self.alg.amp_normalizer = loaded_dict['amp_normalizer']

    if load_optimizer:
        self.alg.optimizer.load_state_dict(
            loaded_dict['optimizer_state_dict']
        )

    return loaded_dict['infos']
```

加载顺序是：

```text
从文件读取字典
  ↓
把 actor/critic 数字写回已有网络
  ↓
把判别器数字写回已有判别器
  ↓
恢复 AMP 归一化器
  ↓
可选地恢复 Adam 历史
```

它不是重新调用 `ActorCritic(...)` 创建一套网络，而是先由 runner 创建结构，再把保存的数字装进去。

`load_optimizer=False` 适合只想测试策略、不想恢复训练时 Adam 历史的情况。

源码中恢复 `current_learning_iteration` 的语句被注释掉，因此当前实现不会自动把 runner 的循环计数改成检查点中的 `iter`。这会影响后续日志编号和保存文件名，但不影响已经加载的网络权重。

## 12. `get_inference_policy()`：取得部署时的策略函数

```python
def get_inference_policy(self, device=None):
    self.alg.actor_critic.eval()
    if device is not None:
        self.alg.actor_critic.to(device)
    return self.alg.actor_critic.act_inference
```

逐句看：

- `eval()`：切换到评估模式，影响 Dropout、BatchNorm 等层；不等于自动关闭梯度。
- `.to(device)`：如果调用者指定设备，就移动网络参数。
- `return self.alg.actor_critic.act_inference`：返回一个方法本身，没有括号，所以这里不会立即执行动作。

调用方以后这样使用：

```python
policy = runner.get_inference_policy(device='cuda:0')

with torch.inference_mode():
    actions = policy(obs)
```

训练和推理的动作区别通常是：

```text
训练：从 Normal(mu, std) 中随机采样，保留探索
推理：直接使用 actor 输出的均值，动作更稳定
```

`eval()` 负责网络模式；`inference_mode()` 或 `no_grad()` 负责关闭梯度，二者职责不同。

## 13. 用 N=2、T=3 的完整例子串起来

假设有两个并行环境，每个 iteration 每环境采 3 个控制步：

```text
控制步 0：环境 A、环境 B 各执行一次动作 → 产生 2 条 transition
控制步 1：环境 A、环境 B 各执行一次动作 → 再产生 2 条 transition
控制步 2：环境 A、环境 B 各执行一次动作 → 再产生 2 条 transition
```

rollout storage 得到 6 条记录：

```text
(time=0, env=A), (time=0, env=B)
(time=1, env=A), (time=1, env=B)
(time=2, env=A), (time=2, env=B)
```

如果环境 A 在控制步 1 结束：

```text
环境 A：旧回合结束，之后自动开始新回合
环境 B：继续原来的回合
```

下一次仍然采集到控制步 2，所以同一个 rollout 可以包含环境 A 的两个回合片段和环境 B 的一个未结束片段。`done` 会在 GAE 计算时阻止优势从旧回合传播到新回合。

采样结束后：

```text
6 条 PPO transition
  ↓
compute_returns 生成 6 个 return 和 advantage
  ↓
update 将 6 条记录打乱并切成小批
  ↓
每个小批重新算 log_prob、value、PPO loss、AMP loss
  ↓
backward + optimizer.step
```

如果配置是 5 遍、2 小批，那么这一小份数据会进行 10 次参数更新；如果配置是 5 遍、4 小批，则进行 20 次参数更新。

## 14. 常见跳转和排错顺序

学习这个文件时，可以按下面顺序跳转：

1. `train.py`：看环境和 runner 是怎样创建的，以及 `learn()` 由谁调用。
2. `algorithms/__init__.py`：看 `AMPPPO`、`PPO` 和 `AMPPPOWeighted` 从哪里重新导出。
3. `ActorCritic`：看 actor 如何产生动作分布，critic 如何输出 value。
4. `AMPDiscriminator.predict_amp_reward()`：看判别器分数怎样转成 AMP reward。
5. `AMPPPO.act()`：看一个控制步暂存哪些旧策略信息。
6. `AMPPPO.process_env_step()`：看混合奖励、done 和 AMP 前后帧怎样入库。
7. `RolloutStorage.compute_returns()`：看奖励怎样变成 GAE、advantage 和 return。
8. `AMPPPO.update()`：看 PPO、critic、判别器损失怎样合成总 loss 并更新参数。
9. `AMPOnPolicyRunner.log()`：最后再看训练数字怎样写入 TensorBoard。

最重要的调用链可以压缩成一句话：

```text
runner 负责组织顺序；环境负责产生观测和奖励；AMPPPO 负责把这些经历变成学习目标和梯度；runner 再负责记录和保存结果。
```
