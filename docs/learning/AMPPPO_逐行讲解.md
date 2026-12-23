# `AMPPPO` 逐行讲解

本文针对用户贴出的 `AMPPPO` 代码进行讲解。代码对应 beyondAMP 项目中的：

```text
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py
```

本文的目标不是只解释“这一行语法是什么”，而是同时回答：

```text
这段代码为什么存在？
谁调用它？
输入从哪里来？
输出交给谁？
它影响 actor、critic 还是 discriminator？
如果想改行为，应该去哪个文件？
```

## 1. 先看整体位置

`AMPPPO` 不是环境，也不是训练入口。它是一个**算法对象（algorithm object）**，由训练总管 `AMPOnPolicyRunner` 创建和调用。

相关文件：

```text
训练入口：
/home/xiaoji/WMZ/beyondAMP/scripts/factoryIsaac/train.py

训练总管：
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py

PPO + AMP 算法：
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py

actor / critic 网络：
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py

AMP 判别器网络和 AMP reward：
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/modules/amp_discriminator.py

PPO rollout buffer：
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py

机器人 AMP replay buffer：
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/storage/replay_buffer.py

专家动作数据：
/home/xiaoji/WMZ/beyondAMP/source/beyondAMP/beyondAMP/motion/motion_dataset.py
```

训练时的调用链是：

```text
train.py
  └─ 创建 AMPOnPolicyRunner
       └─ 创建 AMPPPO
            ├─ act()
            ├─ process_env_step()
            ├─ compute_returns()
            └─ update()
                 ├─ PPO 更新 actor
                 ├─ PPO 更新 critic
                 └─ AMP 更新 discriminator
```

更完整的一个 rollout（采样一段轨迹）过程：

```text
当前 obs
  ↓
AMPPPO.act()
  ↓
actor 生成 action，critic 估计 V(s)
  ↓
IsaacLab env.step(action)
  ↓
得到 task reward、done、next obs
  ↓
AMPOnPolicyRunner 调用 discriminator.predict_amp_reward()
  ↓
得到 AMP reward 和最终 reward
  ↓
AMPPPO.process_env_step()
  ↓
保存 PPO transition 和 AMP transition
  ↓
一段 rollout 结束
  ↓
AMPPPO.compute_returns()
  ↓
计算 return 和 advantage
  ↓
AMPPPO.update()
  ↓
更新 actor、critic、discriminator
```

## 2. 这几个英文名先记住

| 英文 | 中文 | 在代码中的作用 |
|---|---|---|
| `actor` | 策略网络 | 输入观测，输出动作分布 |
| `critic` | 价值网络 | 估计当前状态的价值 `V(s)` |
| `discriminator` | 判别器 | 区分专家动作片段和机器人动作片段 |
| `observation` / `obs` | 观测 | 机器人当前看到的状态 |
| `action` | 动作 | 发送给 IsaacLab 的关节控制量 |
| `reward` | 奖励 | 当前时间步的训练信号 |
| `return` | 回报 | 从当前状态往后的累计奖励目标 |
| `advantage` | 优势 | 当前动作比 critic 预期好多少 |
| `rollout` | 轨迹采样 | 策略与环境交互收集的一段数据 |
| `buffer` | 缓存区 | 暂存 rollout 或 AMP 数据 |
| `transition` | 状态转移 | 一步数据，例如 `s_t, a_t, r_t, s_{t+1}` |
| `mini-batch` | 小批量 | 更新网络时从大 buffer 中取出的小批数据 |
| `loss` | 损失 | 衡量网络当前预测有多差 |
| `optimizer` | 优化器 | 根据梯度修改网络参数 |
| `gradient` | 梯度 | loss 对网络参数的导数 |
| `backward()` | 反向传播 | 计算梯度 |
| `step()` | 参数更新 | 使用梯度修改参数 |
| `detach()` | 脱离计算图 | 当前数据不参与反向传播 |
| `normalizer` | 归一化器 | 对 AMP 观测做均值方差归一化 |
| `timeout` | 超时 | episode 到达最大时长 |
| `bootstrapping` | 自举估计 | 用最后的价值估计补足超时轨迹 |
| `MSE` | 均方误差 | 判别器的损失函数 |
| `KL divergence` | KL 散度 | 衡量新旧策略变化程度 |

## 3. `class AMPPPO`：定义算法对象

源码：

```python
class AMPPPO:
    actor_critic: ActorCritic
```

### 这一行：`class AMPPPO`

```python
class AMPPPO:
```

定义一个名为 `AMPPPO` 的 Python 类。

`AMPPPO` 可以拆成：

```text
AMP + PPO
```

它不是把 AMP 和 PPO 完全分成两个独立训练程序，而是把它们放进同一个算法更新过程：

```text
PPO 部分：
更新 actor 和 critic

AMP 部分：
训练 discriminator，并用 discriminator 产生 AMP reward
```

### 这个类在哪里被创建？

在：

```text
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py
```

`AMPOnPolicyRunner.__init__()` 里大致有：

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

对于普通 AMP 配置，`alg_class` 可能是 `AMPPPO`；对于 G1 Punch 的 weighted 配置，可能是 `AMPPPOWeighted`，它继承自 `AMPPPO`。

创建完成后，对象保存为：

```python
runner.alg
```

后面 runner 会通过它调用：

```python
self.alg.act(...)
self.alg.process_env_step(...)
self.alg.compute_returns(...)
self.alg.update()
```

因此：

```text
AMPOnPolicyRunner：负责训练流程什么时候发生
AMPPPO：负责每个算法步骤具体怎么做
```

### 这一行：类型标注

```python
actor_critic: ActorCritic
```

这是类型标注（type annotation），告诉读代码的人：

```text
AMPPPO 对象中会有一个 actor_critic 属性，
它通常是 ActorCritic 类型。
```

它不会在这里创建网络，也不会执行计算。真正赋值在 `__init__()`：

```python
self.actor_critic = actor_critic
```

## 4. `__init__()`：初始化算法

代码开头：

```python
def __init__(self,
             actor_critic,
             discriminator,
             amp_data,
             amp_normalizer,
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
             amp_replay_buffer_size=100000,
             min_std=None,
             **kwargs
             ):
```

`__init__()` 是初始化函数（constructor，构造函数）。执行：

```python
self.alg = AMPPPO(...)
```

时，它会自动执行。

### 参数逐个解释

#### `self`

```python
self
```

代表刚刚创建的 `AMPPPO` 对象本身。

例如：

```python
alg = AMPPPO(...)
```

那么在 `__init__()` 内部：

```python
self.actor_critic
```

就是：

```python
alg.actor_critic
```

#### `actor_critic`

```python
actor_critic
```

外部创建好的 actor-critic 网络。

来源是 `AMPOnPolicyRunner.__init__()`：

```python
actor_critic = actor_critic_class(
    num_actor_obs=num_actor_obs,
    num_critic_obs=num_critic_obs,
    num_actions=self.env.num_actions,
    **self.policy_cfg,
)
```

它包含：

```text
actor 策略网络
critic 价值网络
动作标准差 std
动作分布 distribution
```

#### `discriminator`

判别器对象，由 runner 创建：

```python
discriminator = AMPDiscriminator(...)
```

它输入：

```text
当前 AMP 状态 state_t
下一帧 AMP 状态 state_t+1
```

输出一个分数，用于：

```text
1. 训练判别器
2. 计算 AMP reward
```

#### `amp_data`

专家动作数据集（expert motion dataset，专家运动数据集）。

例如：

```text
data/demo/punch/punch.npz
```

它可以采样：

```text
专家的 amp_obs_t
专家的 amp_obs_t+1
```

#### `amp_normalizer`

AMP 观测归一化器（normalizer，归一化器）。

它用于把不同量纲的 AMP 观测转换到比较合适的数值范围，例如：

```text
关节角度
关节速度
```

避免其中某一类数值过大，主导判别器训练。

#### `num_learning_epochs`

每收集一轮 rollout 后，同一批 PPO 数据重复训练多少遍。

例如：

```python
num_learning_epochs = 5
```

表示同一轮收集的数据会被重复使用 5 轮。

#### `num_mini_batches`

每一轮 update 把数据拆成几个 mini-batch（小批量）。

例如：

```text
2048 个环境 × 24 步 = 49152 条 transition
num_mini_batches = 4
```

则每个 mini-batch 大约有：

```text
49152 / 4 = 12288 条 transition
```

#### `clip_param`

PPO 的裁剪范围（clipping range）。

通常是：

```python
clip_param = 0.2
```

PPO 会把策略概率比 `ratio` 限制在：

```text
1 - 0.2 <= ratio <= 1 + 0.2
```

也就是：

```text
0.8 <= ratio <= 1.2
```

防止一次 update 让策略变化过大。

#### `gamma`

折扣因子（discount factor）。

越接近 1，越重视较远的未来奖励。

return 中会出现：

```text
reward_t + gamma * reward_t+1 + gamma^2 * reward_t+2 + ...
```

#### `lam`

GAE 的 lambda 参数（Generalized Advantage Estimation，广义优势估计）。

它控制 advantage 估计的平滑程度。

#### `value_loss_coef`

critic loss（价值损失）在总 loss 中的权重。

#### `entropy_coef`

熵奖励系数（entropy coefficient）。

熵越大，策略分布越分散，探索越强。总 loss 中使用：

```text
- entropy_coef * entropy
```

因为优化器是在最小化 loss，减去熵等价于鼓励更大的熵。

#### `learning_rate`

学习率（learning rate），用于 Adam 优化器。

#### `max_grad_norm`

最大梯度范数（maximum gradient norm）。

用于梯度裁剪（gradient clipping），避免梯度过大。

注意：当前代码的梯度裁剪调用只明确传入了 `self.actor_critic.parameters()`，后面会单独说明。

#### `use_clipped_value_loss`

是否对 critic 的 value loss 也使用 PPO 风格的裁剪。

#### `schedule`

学习率调度策略（schedule）。

当前代码只有：

```text
schedule == "adaptive"
```

时才会根据 KL 散度自适应修改学习率。

#### `desired_kl`

期望 KL 散度（desired KL divergence）。

用于判断新旧策略变化是否过大或过小。

#### `device`

计算设备（device）：

```text
cpu
cuda:0
cuda:3
```

#### `amp_replay_buffer_size`

机器人 AMP replay buffer（经验回放缓存）的最大容量。

#### `min_std`

策略动作噪声标准差的最小值。

用于防止训练后期策略噪声完全变成 0，失去探索。

#### `**kwargs`

接收额外参数（keyword arguments，关键字参数）。

这样即使配置中还有 `AMPPPO` 没有显式写出的字段，也可以先接住，不会因为多传参数直接报错。

## 5. 初始化基础训练参数

### 代码

```python
self.device = device

self.desired_kl = desired_kl
self.schedule = schedule
self.learning_rate = learning_rate
self.min_std = min_std
```

### 逐行解释

```python
self.device = device
```

把传入的设备保存到对象中。

后面使用：

```python
torch.ones(..., device=self.device)
self.discriminator.to(self.device)
```

确保新建张量和网络在同一个设备上。

```python
self.desired_kl = desired_kl
```

保存 KL 散度阈值。

```python
self.schedule = schedule
```

保存学习率调度方式。

```python
self.learning_rate = learning_rate
```

保存当前学习率。`update()` 的 KL 调整代码会修改它。

```python
self.min_std = min_std
```

保存动作噪声最小值，后面可能执行：

```python
self.actor_critic.std.data = self.actor_critic.std.data.clamp(
    min=self.min_std
)
```

## 6. 判别器组件初始化

### 代码

```python
# Discriminator components
self.discriminator:AMPDiscriminator = discriminator
self.discriminator.to(self.device)
self.amp_transition = RolloutStorage.Transition()
self.amp_storage = ReplayBuffer(
    discriminator.input_dim // 2, amp_replay_buffer_size, device)
self.amp_data:MotionDataset = amp_data
self.amp_normalizer = amp_normalizer
```

### `# Discriminator components`

注释（comment，注释），说明下面代码初始化判别器相关内容。

### 保存判别器

```python
self.discriminator:AMPDiscriminator = discriminator
```

把 runner 传进来的判别器保存为：

```python
self.discriminator
```

之后 `update()` 中会通过：

```python
self.discriminator(...)
self.discriminator.compute_grad_pen(...)
```

调用它。

### 移动判别器到设备

```python
self.discriminator.to(self.device)
```

把判别器的参数移动到指定设备。

例如 `device="cuda:3"` 时，判别器放在 GPU 3。

### 创建 AMP 临时 transition

```python
self.amp_transition = RolloutStorage.Transition()
```

这里创建一个临时的 `Transition` 对象。

它不是完整的 PPO storage，而是用来暂存当前一步的 AMP 观测：

```text
当前 amp_obs_t
```

在 `act()` 中写入：

```python
self.amp_transition.observations = amp_obs
```

在 `process_env_step()` 中取出，并与下一帧观测配对：

```python
self.amp_storage.insert(
    self.amp_transition.observations,
    amp_obs,
)
```

### 创建机器人 AMP replay buffer

```python
self.amp_storage = ReplayBuffer(
    discriminator.input_dim // 2,
    amp_replay_buffer_size,
    device)
```

这里创建的是机器人自己的 AMP 数据缓存。

为什么输入维度除以 2？

判别器输入是两个状态拼接：

```text
discriminator_input = concat(state_t, state_t+1)
```

如果判别器输入维度是 `2 * amp_obs_dim`，那么：

```python
discriminator.input_dim // 2
```

就是单个 AMP 状态的维度。

`ReplayBuffer` 保存的不是完整环境 transition，而是：

```text
AMP state_t
AMP state_t+1
```

### 保存专家数据集

```python
self.amp_data:MotionDataset = amp_data
```

保存专家动作数据集。

后面 `update()` 使用：

```python
self.amp_data.feed_forward_generator(...)
```

随机采样专家的相邻状态对。

### 保存归一化器

```python
self.amp_normalizer = amp_normalizer
```

后面判别器训练时，对专家数据和机器人数据做归一化。

## 7. PPO 组件初始化

### 代码

```python
# PPO components
self.actor_critic = actor_critic
self.actor_critic.to(self.device)
self.storage = None # initialized later
```

### 保存 actor-critic

```python
self.actor_critic = actor_critic
```

保存外部传入的 actor-critic 网络。

之后这些方法都会调用它：

```python
self.actor_critic.act(...)
self.actor_critic.evaluate(...)
self.actor_critic.get_actions_log_prob(...)
self.actor_critic.action_mean
self.actor_critic.action_std
```

### 移动到设备

```python
self.actor_critic.to(self.device)
```

把 actor 和 critic 移动到 GPU/CPU。

### 先占位 rollout storage

```python
self.storage = None # initialized later
```

此时还不知道：

```text
并行环境数量
每个环境采样多少步
actor observation 形状
critic observation 形状
action 形状
```

所以先设为 `None`。

之后由 runner 调用：

```python
self.alg.init_storage(...)
```

才真正创建 `RolloutStorage`。

## 8. 创建 optimizer：决定谁会被训练

### 代码

```python
# Optimizer for policy and discriminator.
params = [
    {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},
    {'params': self.discriminator.trunk.parameters(),
     'weight_decay': 10e-4, 'name': 'amp_trunk'},
    {'params': self.discriminator.amp_linear.parameters(),
     'weight_decay': 10e-2, 'name': 'amp_head'}]
self.optimizer = optim.Adam(params, lr=learning_rate)
self.transition = RolloutStorage.Transition()
```

### 注释

```python
# Optimizer for policy and discriminator.
```

说明下面的 optimizer 同时用于：

```text
policy（策略，也就是 actor-critic）
discriminator（判别器）
```

### 参数组 1：actor 和 critic

```python
{'params': self.actor_critic.parameters(), 'name': 'actor_critic'}
```

把 actor-critic 的所有参数加入 Adam 优化器。

这里包含：

```text
actor 的 Linear 层参数
critic 的 Linear 层参数
动作标准差 std（如果它是可学习参数）
```

### 参数组 2：判别器 trunk

```python
{'params': self.discriminator.trunk.parameters(),
 'weight_decay': 10e-4,
 'name': 'amp_trunk'}
```

把判别器隐藏层加入 optimizer。

`trunk` 可以理解为判别器的特征提取主体，例如：

```text
Linear → ReLU → Linear → ReLU
```

`weight_decay` 是权重衰减（weight decay），一种正则化方法。

注意 Python 中：

```text
10e-4 = 0.001
```

### 参数组 3：判别器输出头

```python
{'params': self.discriminator.amp_linear.parameters(),
 'weight_decay': 10e-2,
 'name': 'amp_head'}
```

把判别器最后的线性输出层加入 optimizer。

```text
10e-2 = 0.1
```

这比上一组的 weight decay 大很多，是当前代码的具体设置。

### 创建 Adam

```python
self.optimizer = optim.Adam(params, lr=learning_rate)
```

创建 Adam 优化器。

由于 `params` 同时包含：

```text
actor-critic 参数
discriminator trunk 参数
discriminator head 参数
```

所以后面一次：

```python
self.optimizer.step()
```

会同时更新：

```text
actor
critic
discriminator
```

但每个网络受到的 loss 不同：

```text
actor：主要由 PPO surrogate loss 影响
critic：主要由 value loss 影响
discriminator：由 amp_loss 和 grad_pen_loss 影响
```

### 创建 PPO 临时 transition

```python
self.transition = RolloutStorage.Transition()
```

创建 PPO 用的当前步临时数据对象。

`act()` 中写入：

```text
actions
values
actions_log_prob
action_mean
action_sigma
observations
critic_observations
```

`process_env_step()` 中再补入：

```text
rewards
dones
```

最后放进 `self.storage`。

## 9. 保存 PPO 超参数

### 代码

```python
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
```

这些字段会在 `update()` 中直接使用。

```python
self.clip_param = clip_param
```

用于计算 PPO clipped surrogate loss 和 clipped value loss。

```python
self.num_learning_epochs = num_learning_epochs
```

传给 PPO storage generator，决定同一批 rollout 数据重复训练几遍。

```python
self.num_mini_batches = num_mini_batches
```

决定每次 update 拆成多少 mini-batch。

```python
self.value_loss_coef = value_loss_coef
```

总 loss 中 critic value loss 的权重。

```python
self.entropy_coef = entropy_coef
```

总 loss 中 entropy bonus（熵奖励）的权重。

```python
self.gamma = gamma
```

传给 `compute_returns()`，用于折扣未来奖励。

```python
self.lam = lam
```

传给 `compute_returns()`，用于 GAE。

```python
self.max_grad_norm = max_grad_norm
```

传给梯度裁剪函数。

```python
self.use_clipped_value_loss = use_clipped_value_loss
```

决定 critic 是否使用裁剪后的 value loss。

## 10. `init_storage()`：创建 PPO rollout buffer

### 代码

```python
def init_storage(self, num_envs, num_transitions_per_env,
                 actor_obs_shape, critic_obs_shape, action_shape):
    self.storage = RolloutStorage(
        num_envs,
        num_transitions_per_env,
        actor_obs_shape,
        critic_obs_shape,
        action_shape,
        self.device)
```

### 谁调用？

由 `AMPOnPolicyRunner.__init__()` 调用：

```python
self.alg.init_storage(
    self.env.num_envs,
    self.num_steps_per_env,
    [num_actor_obs],
    [self.env.num_privileged_obs],
    [self.env.num_actions],
)
```

### 参数解释

```text
num_envs：
并行环境数量，例如 2048。

num_transitions_per_env：
每个并行环境在一轮 rollout 中采样多少步，例如 24。

actor_obs_shape：
actor 输入观测的形状。

critic_obs_shape：
critic 输入观测的形状。

action_shape：
动作维度，例如 G1 的可控关节数。
```

### 创建后存什么？

`RolloutStorage` 里会有：

```text
observations
privileged_observations
actions
rewards
dones
actions_log_prob
values
returns
advantages
mu
sigma
```

也就是 PPO update 需要的全部 rollout 数据。

## 11. `test_mode()` 和 `train_mode()`

### 代码

```python
def test_mode(self):
    self.actor_critic.test()
```

调用 actor-critic 的测试模式。

```python
def train_mode(self):
    self.actor_critic.train()
```

调用 actor-critic 的训练模式。

### 这里的 `train()` / `test()` 是什么？

它们是 PyTorch 的模式切换：

```text
train mode：训练模式
test/eval mode：测试模式
```

如果网络里有 Dropout 或 BatchNorm，模式会影响行为。

当前 `ActorCritic` 主要是 MLP（多层感知机），没有明显依赖这两个模式的层，但保留这两个函数符合 RSL-RL 的接口。

## 12. `act()`：使用 actor 生成动作并暂存当前步

### 代码

```python
def act(self, obs, critic_obs, amp_obs):
    if self.actor_critic.is_recurrent:
        self.transition.hidden_states = self.actor_critic.get_hidden_states()
    # Compute the actions and values
    aug_obs, aug_critic_obs = obs.detach(), critic_obs.detach()
    self.transition.actions = self.actor_critic.act(aug_obs).detach()
    self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
    self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(
        self.transition.actions).detach()
    self.transition.action_mean = self.actor_critic.action_mean.detach()
    self.transition.action_sigma = self.actor_critic.action_std.detach()
    # need to record obs and critic_obs before env.step()
    self.transition.observations = obs
    self.transition.critic_observations = critic_obs
    self.amp_transition.observations = amp_obs
    return self.transition.actions
```

### 谁调用？

在：

```text
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py
```

的 `learn()` 中：

```python
actions = self.alg.act(obs, critic_obs, amp_obs)
```

然后返回的 `actions` 会交给：

```python
env.step(actions, not_amp=False)
```

### `act()` 的整体作用

这个函数有两个任务：

```text
任务 1：让 actor 根据 obs 生成动作
任务 2：把 PPO update 之后要用的数据暂存在 self.transition
```

注意：

```text
act() 只是在使用当前 actor 参数；
act() 不会更新 actor 参数。
```

参数更新发生在后面的 `update()`。

### 这一行：函数签名

```python
def act(self, obs, critic_obs, amp_obs):
```

三个输入：

```text
obs：
给 actor 的观测。

critic_obs：
给 critic 的观测，可能包含 privileged observation（特权观测）。

amp_obs：
给 AMP 判别器/AMP 数据缓存使用的观测。
```

这三类观测可能维度不同：

```text
actor obs：策略真正能看到的观测
critic obs：训练 critic 时可以看到的更多信息
amp obs：专门描述动作风格的观测
```

### 这段代码：如果是循环网络，保存 hidden state

```python
if self.actor_critic.is_recurrent:
    self.transition.hidden_states = self.actor_critic.get_hidden_states()
```

`is_recurrent` 表示网络是否是 RNN/LSTM/GRU 等循环网络。

如果是循环网络，需要保存：

```text
actor hidden state
critic hidden state
```

后面训练时还要恢复它们。

当前 G1 配置使用普通 MLP，通常：

```python
self.actor_critic.is_recurrent == False
```

因此这段不会执行。

### 这一行：从计算图中分离观测

```python
aug_obs, aug_critic_obs = obs.detach(), critic_obs.detach()
```

`detach()` 的中文可以理解为：

```text
把张量从当前自动求导计算图中分离出来。
```

rollout 采样时不需要对“采样过程”反向传播。

这样可以：

```text
节省显存
避免把很长的环境交互过程连接成一个巨大计算图
```

### 这一行：actor 生成动作

```python
self.transition.actions = self.actor_critic.act(aug_obs).detach()
```

调用 `ActorCritic.act()`。

在：

```text
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py
```

里面大致是：

```python
def act(self, observations, **kwargs):
    self.update_distribution(observations)
    return self.distribution.sample()
```

然后：

```python
def update_distribution(self, observations):
    mean = self.actor(observations)
    std = self.std.to(mean.device)
    self.distribution = Normal(mean, mean * 0. + std)
```

动作生成公式：

```text
mean = actor(obs)
action ~ Normal(mean, std)
```

因此训练期间动作通常是从高斯分布采样的。

`self.transition.actions` 保存这一步的 action，后面交给环境执行。

### 动作维度在哪里决定？

不是 `amp_ppo.py` 决定的。

在 `AMPOnPolicyRunner` 创建 actor-critic 时：

```python
actor_critic = actor_critic_class(
    num_actor_obs=num_actor_obs,
    num_critic_obs=num_critic_obs,
    num_actions=self.env.num_actions,
    **self.policy_cfg,
)
```

这里的：

```python
self.env.num_actions
```

来自 IsaacLab 环境的 action manager。

G1 Punch 的 action 配置在：

```text
/home/xiaoji/WMZ/beyondAMP/source/amp_tasks/amp_tasks/others/amp_env_cfg.py
```

大致是：

```python
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        use_default_offset=True,
    )
```

含义：

```text
joint position action：
每个动作维度对应一个关节位置控制目标。

joint_names=[".*"]：
匹配机器人所有关节。

use_default_offset=True：
action 通常表示相对默认关节位置的控制偏移。
```

G1 任务中动作缩放在：

```text
/home/xiaoji/WMZ/beyondAMP/source/amp_tasks/amp_tasks/others/g1_punch_hit/g1_punch_amp_only_env_cfg.py
```

```python
self.actions.joint_pos.scale = G1_ACTION_SCALE
```

所以可以近似理解为：

```text
目标关节位置
≈ 默认关节位置 + action * G1_ACTION_SCALE
```

具体第 0 维对应哪个 joint，要以运行时的：

```python
env.unwrapped.scene["robot"].data.joint_names
```

为准。`amp_ppo.py` 只负责接收和保存 action，不负责定义关节顺序。

### 这一行：critic 估计 value

```python
self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
```

调用 critic：

```python
value = self.critic(critic_observations)
```

输出：

```text
V(s_t)
```

含义：

```text
critic 认为从当前状态开始，未来大概能获得多少累计奖励。
```

这个值不是当前 reward，也不是 action。

后面会用于：

```text
GAE advantage 计算
value loss 训练 critic
```

### 这一行：保存当前动作的 log probability

```python
self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(
    self.transition.actions).detach()
```

`log probability` 是动作概率的对数。

为什么保存？

PPO update 时要比较：

```text
旧策略产生这个动作的概率
新策略产生这个动作的概率
```

后面会计算：

```python
ratio = exp(new_log_prob - old_log_prob)
```

这里存下来的就是 `old_log_prob`。

### 这一行：保存动作均值

```python
self.transition.action_mean = self.actor_critic.action_mean.detach()
```

`actor_critic.action_mean` 实际来自当前高斯动作分布：

```python
return self.distribution.mean
```

PPO 计算 KL 散度时要用旧策略的动作均值。

### 这一行：保存动作标准差

```python
self.transition.action_sigma = self.actor_critic.action_std.detach()
```

保存当前策略的标准差。

KL 散度和日志记录都可能使用它。

### 这段代码：保存 step 前的观测

```python
self.transition.observations = obs
self.transition.critic_observations = critic_obs
self.amp_transition.observations = amp_obs
```

这里必须保存 `env.step()` 之前的状态：

```text
s_t
```

下一步环境执行后，runner 会得到：

```text
s_t+1
```

于是可以构造：

```text
(s_t, action_t, reward_t, done_t, s_t+1)
```

对于 AMP，还要构造：

```text
(amp_obs_t, amp_obs_t+1)
```

### 返回动作

```python
return self.transition.actions
```

把 actor 生成的动作交给 runner。

runner 接着执行：

```python
env.step(actions, not_amp=False)
```

## 13. `process_env_step()`：接收环境反馈并存储数据

### 代码

```python
def process_env_step(self, rewards, dones, infos, amp_obs):
    self.transition.rewards = rewards.clone()
    self.transition.dones = dones
    # Bootstrapping on time outs
    if 'time_outs' in infos:
        self.transition.rewards += self.gamma * torch.squeeze(
            self.transition.values *
            infos['time_outs'].unsqueeze(1).to(self.device), 1)

    not_done_idxs = (dones == False).nonzero().squeeze()
    self.amp_storage.insert(
        self.amp_transition.observations, amp_obs)

    # Record the transition
    self.storage.add_transitions(self.transition)
    self.transition.clear()
    self.amp_transition.clear()
    self.actor_critic.reset(dones)
```

### 谁调用？

在 runner 中：

```python
self.alg.process_env_step(
    lerp_rewards,
    dones,
    infos,
    next_amp_obs_with_term,
)
```

注意这里传入的 `rewards` 是 `lerp_rewards`，不是一定等于环境最原始的 task reward。

runner 先通过：

```python
discriminator.predict_amp_reward(...)
```

得到：

```text
AMP reward
混合后的最终 reward
```

然后才传给 `process_env_step()`。

### 保存 reward 和 done

```python
self.transition.rewards = rewards.clone()
self.transition.dones = dones
```

把环境反馈补到前面 `act()` 暂存的 transition 中。

此时一个 PPO transition 逐渐完整：

```text
obs_t
critic_obs_t
action_t
value_t
old_log_prob_t
reward_t
done_t
```

### timeout bootstrapping

```python
if 'time_outs' in infos:
```

如果 `infos` 中包含 `time_outs`，说明环境区分了：

```text
因为时间到了结束
因为真正失败而结束
```

### 这一句的数学含义

```python
self.transition.rewards += self.gamma * torch.squeeze(
    self.transition.values *
    infos['time_outs'].unsqueeze(1).to(self.device), 1)
```

如果某个环境只是 timeout（超时），那么当前状态后面并不是“真正终止”，应该用 critic 的估值补一下未来价值：

```text
reward_corrected
=
reward
+
gamma * V(s_t) * timeout_mask
```

如果不是 timeout，`timeout_mask=0`，不加补偿。

为什么要这样？

```text
时间到了，不代表机器人真的失败；
如果把 timeout 当成彻底终止，会低估这条轨迹的价值。
```

### 找未结束环境

```python
not_done_idxs = (dones == False).nonzero().squeeze()
```

这行计算没有结束的环境索引。

但是在你贴出的这份代码里，`not_done_idxs` 后面没有被使用。

所以它目前：

```text
会执行计算；
但不会改变训练结果。
```

它可能是以前版本留下的冗余代码。

### 保存机器人 AMP transition

```python
self.amp_storage.insert(
    self.amp_transition.observations, amp_obs)
```

这里：

```python
self.amp_transition.observations
```

是 `act()` 里保存的：

```text
amp_obs_t
```

这里的 `amp_obs` 是 runner 传进来的下一帧：

```text
amp_obs_t+1
```

所以 `amp_storage` 保存：

```text
(amp_obs_t, amp_obs_t+1)
```

这类数据会作为判别器的 policy sample（机器人样本）。

### 保存 PPO transition

```python
self.storage.add_transitions(self.transition)
```

把当前完整 transition 拷贝进 rollout storage。

之后 `update()` 会从：

```python
self.storage.mini_batch_generator(...)
```

中读取这些数据。

### 清空临时 transition

```python
self.transition.clear()
self.amp_transition.clear()
```

清空当前步临时对象。

注意：

```text
清空的是临时对象；
已经复制进 storage / amp_storage 的数据不会消失。
```

### 重置循环网络状态

```python
self.actor_critic.reset(dones)
```

如果 actor-critic 是 RNN，就把已经 done 的环境对应的 hidden state 重置。

当前 G1 使用 MLP 时，`ActorCritic.reset()` 可能是空实现，但这里保留了统一接口。

## 14. `compute_returns()`：计算 return 和 advantage

### 代码

```python
def compute_returns(self, last_critic_obs):
    aug_last_critic_obs = last_critic_obs.detach()
    last_values = self.actor_critic.evaluate(aug_last_critic_obs).detach()
    self.storage.compute_returns(last_values, self.gamma, self.lam)
```

### 谁调用？

runner 收集完一整轮 rollout 后调用：

```python
self.alg.compute_returns(critic_obs)
```

### 分离最后观测

```python
aug_last_critic_obs = last_critic_obs.detach()
```

取 rollout 最后一刻的 critic observation，并断开梯度。

### 估计最后状态价值

```python
last_values = self.actor_critic.evaluate(aug_last_critic_obs).detach()
```

得到 rollout 末尾状态的：

```text
V(s_{T})
```

最后一个 value 用于 GAE 的 bootstrap（自举估计）。

### 委托给 storage 计算

```python
self.storage.compute_returns(last_values, self.gamma, self.lam)
```

真正公式在：

```text
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py
```

大致为：

```text
delta_t
=
reward_t
+
gamma * (1 - done_t) * V(s_{t+1})
-
V(s_t)

advantage_t
=
delta_t
+
gamma * lambda * (1 - done_t) * advantage_{t+1}

return_t
=
advantage_t
+
V(s_t)
```

因此 `amp_ppo.py` 负责调用，`rollout_storage.py` 负责具体计算。

## 15. `update()`：整个文件最核心的函数

### 整体作用

```python
def update(self):
```

它在一轮 rollout 收集完成、return 已经算完之后被 runner 调用：

```python
self.alg.update()
```

它会同时完成：

```text
PPO actor 更新
PPO critic 更新
AMP discriminator 更新
```

但是要注意：

```text
update() 不是重新与环境交互；
update() 使用已经存好的 buffer 数据训练网络。
```

## 16. `update()` 开头：初始化日志变量

### 代码

```python
mean_value_loss = 0
mean_surrogate_loss = 0
mean_amp_loss = 0
mean_grad_pen_loss = 0
mean_policy_pred = 0
mean_expert_pred = 0
```

这些变量不是网络参数，而是用于累计多个 mini-batch 的统计值。

```text
mean_value_loss：
平均 critic value loss。

mean_surrogate_loss：
平均 PPO actor surrogate loss。

mean_amp_loss：
平均判别器真假分类损失。

mean_grad_pen_loss：
平均梯度惩罚。

mean_policy_pred：
判别器对机器人样本的平均输出。

mean_expert_pred：
判别器对专家样本的平均输出。
```

函数末尾会除以 update 次数，返回给 runner 写 TensorBoard。

## 17. 生成 PPO mini-batch

### 代码

```python
if self.actor_critic.is_recurrent:
    generator = self.storage.reccurent_mini_batch_generator(
        self.num_mini_batches,
        self.num_learning_epochs)
else:
    generator = self.storage.mini_batch_generator(
        self.num_mini_batches,
        self.num_learning_epochs)
```

### 如果是 RNN

```python
self.storage.reccurent_mini_batch_generator(...)
```

需要按完整轨迹、hidden state、mask 组织数据。

### 如果是 MLP

```python
self.storage.mini_batch_generator(...)
```

把 rollout 展平并随机取 mini-batch。

G1 当前通常走 `else` 分支。

### `generator` 返回什么？

每次会返回：

```text
obs_batch
critic_obs_batch
actions_batch
target_values_batch
advantages_batch
returns_batch
old_actions_log_prob_batch
old_mu_batch
old_sigma_batch
hid_states_batch
masks_batch
```

这些分别来自 `RolloutStorage`。

## 18. 生成 AMP policy/expert mini-batch

### 代码

```python
amp_policy_generator = self.amp_storage.feed_forward_generator(
    self.num_learning_epochs * self.num_mini_batches,
    self.storage.num_envs * self.storage.num_transitions_per_env //
        self.num_mini_batches)
```

### `amp_policy_generator`

从机器人 AMP replay buffer 中采样。

第一参数：

```python
self.num_learning_epochs * self.num_mini_batches
```

需要多少个 AMP mini-batch。

第二参数：

```python
self.storage.num_envs * self.storage.num_transitions_per_env //
self.num_mini_batches
```

每个 AMP mini-batch 采样多少个状态转移。

它返回：

```text
机器人 amp_state_t
机器人 amp_state_t+1
```

### 专家数据生成器

```python
amp_expert_generator = self.amp_data.feed_forward_generator(
    self.num_learning_epochs * self.num_mini_batches,
    self.storage.num_envs * self.storage.num_transitions_per_env //
        self.num_mini_batches)
```

从 `MotionDataset` 中采样专家相邻帧。

返回：

```text
专家 amp_state_t
专家 amp_state_t+1
```

## 19. `zip(...)`：同步取三类 batch

### 代码

```python
for sample, sample_amp_policy, sample_amp_expert in zip(
        generator,
        amp_policy_generator,
        amp_expert_generator):
```

每次循环同步取出：

```text
sample：
PPO batch。

sample_amp_policy：
机器人 AMP batch。

sample_amp_expert：
专家 AMP batch。
```

这三个 generator 的长度都被设置为：

```text
num_learning_epochs * num_mini_batches
```

所以每轮同步进行相同次数的 PPO 和判别器更新。

## 20. 解包 PPO batch

### 代码

```python
obs_batch, critic_obs_batch, actions_batch, target_values_batch,
advantages_batch, returns_batch, old_actions_log_prob_batch, \
old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch = sample
```

这行只是把 `sample` 里的 tuple 拆成多个变量。

各变量含义：

```text
obs_batch：
旧 rollout 中 actor 看到的观测。

critic_obs_batch：
旧 rollout 中 critic 看到的观测。

actions_batch：
旧策略实际采样并执行过的动作。

target_values_batch：
旧 critic 记录的 value，PPO value clipping 使用。

advantages_batch：
已经计算并标准化的 advantage。

returns_batch：
critic 的学习目标。

old_actions_log_prob_batch：
旧策略对这些动作的 log probability。

old_mu_batch：
旧策略动作分布均值。

old_sigma_batch：
旧策略动作分布标准差。

hid_states_batch：
RNN hidden state。

masks_batch：
RNN trajectory mask。
```

## 21. 重新计算当前策略分布

### 代码

```python
aug_obs_batch = obs_batch.detach()
self.actor_critic.act(
    aug_obs_batch,
    masks=masks_batch,
    hidden_states=hid_states_batch[0])
```

这里再次调用 `actor_critic.act()`，但目的不是重新采样一个要执行的动作。

目的，是根据当前网络参数重新构造动作分布：

```text
当前 actor 参数
  ↓
当前动作均值 mu_batch
当前动作标准差 sigma_batch
当前 distribution
```

后面调用：

```python
self.actor_critic.get_actions_log_prob(actions_batch)
```

来计算“旧动作在新策略下的概率”。

### 重要区别

在 rollout 阶段：

```python
actor.act(obs)
```

用于：

```text
采样并执行动作
```

在 update 阶段：

```python
actor.act(obs_batch)
```

主要用于：

```text
重新构造当前策略分布，
评估旧动作在当前策略下的 log probability。
```

## 22. 计算新策略 log probability

### 代码

```python
actions_log_prob_batch = self.actor_critic.get_actions_log_prob(
    actions_batch)
```

使用当前策略分布，计算旧 rollout 动作 `actions_batch` 的新 log probability：

```text
new_log_prob = log pi_theta(a_t | s_t)
```

而 buffer 中保存的是：

```text
old_log_prob = log pi_theta_old(a_t | s_t)
```

PPO 正是通过新旧概率比来限制更新幅度。

## 23. 重新计算 critic value

### 代码

```python
aug_critic_obs_batch = critic_obs_batch.detach()
value_batch = self.actor_critic.evaluate(
    aug_critic_obs_batch,
    masks=masks_batch,
    hidden_states=hid_states_batch[1])
```

用当前 critic 参数重新预测：

```text
V_theta(s_t)
```

之后和 `returns_batch` 比较，形成 value loss。

## 24. 保存当前策略分布信息

### 代码

```python
mu_batch = self.actor_critic.action_mean
sigma_batch = self.actor_critic.action_std
entropy_batch = self.actor_critic.entropy
```

### `mu_batch`

当前 actor 的动作均值。

### `sigma_batch`

当前 actor 的动作标准差。

### `entropy_batch`

动作分布熵（entropy）。

高熵表示动作分布更分散，探索性更强。

PPO 总 loss 中使用：

```python
- self.entropy_coef * entropy_batch.mean()
```

因为总 loss 是最小化，减去 entropy 相当于鼓励探索。

## 25. KL 自适应学习率

### 代码

```python
# KL
if self.desired_kl != None and self.schedule == 'adaptive':
    with torch.inference_mode():
        kl = torch.sum(
            torch.log(sigma_batch / old_sigma_batch + 1.e-5)
            + (
                torch.square(old_sigma_batch)
                + torch.square(old_mu_batch - mu_batch)
            ) / (2.0 * torch.square(sigma_batch))
            - 0.5,
            axis=-1)
        kl_mean = torch.mean(kl)
```

### 什么是 KL？

KL divergence（KL 散度）用于衡量两个概率分布有多不一样。

这里比较：

```text
旧策略动作分布
新策略动作分布
```

如果 KL 很大：

```text
新策略变化太大，可能训练不稳定。
```

如果 KL 很小：

```text
策略变化太小，学习可能太慢。
```

### `torch.inference_mode()`

```python
with torch.inference_mode():
```

只计算 KL，不需要梯度，因此关闭 autograd（自动求导）以节省开销。

### KL 公式

代码实现的是两个高斯分布之间的 KL 形式，逐动作维度计算后求和：

```text
KL(old || new)
```

### 根据 KL 调学习率

```python
if kl_mean > self.desired_kl * 2.0:
    self.learning_rate = max(
        1e-5,
        self.learning_rate / 1.5)
```

如果 KL 大于目标值的两倍：

```text
学习率除以 1.5；
但不低于 1e-5。
```

目的：降低更新幅度。

```python
elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
    self.learning_rate = min(
        1e-2,
        self.learning_rate * 1.5)
```

如果 KL 小于目标值的一半且大于 0：

```text
学习率乘以 1.5；
但不高于 1e-2。
```

目的：让学习快一点。

### 把新学习率写回 optimizer

```python
for param_group in self.optimizer.param_groups:
    param_group['lr'] = self.learning_rate
```

Adam 有多个 parameter group（参数组）：

```text
actor_critic
amp_trunk
amp_head
```

这里把三个参数组的学习率都改成同一个新值。

## 26. PPO actor 的 surrogate loss

### 代码

```python
ratio = torch.exp(
    actions_log_prob_batch -
    torch.squeeze(old_actions_log_prob_batch))
```

根据：

```text
log(a) - log(b) = log(a/b)
exp(log(a/b)) = a/b
```

得到：

```text
ratio
=
当前策略对动作的概率
/
旧策略对动作的概率
```

数学形式：

```text
ratio_t =
pi_theta(a_t | s_t)
/
pi_theta_old(a_t | s_t)
```

### 未裁剪 surrogate

```python
surrogate = -torch.squeeze(advantages_batch) * ratio
```

`advantages_batch` 是 advantage：

```text
A_t > 0：
这个动作比预期好，希望增加它的概率。

A_t < 0：
这个动作比预期差，希望降低它的概率。
```

代码前面有负号，是因为 PyTorch optimizer 默认最小化 loss，而 PPO 原目标通常是最大化：

```text
E[ratio * advantage]
```

所以用负号转成最小化问题。

### 裁剪 surrogate

```python
surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
    ratio,
    1.0 - self.clip_param,
    1.0 + self.clip_param)
```

把 `ratio` 限制在：

```text
[1 - clip_param, 1 + clip_param]
```

例如 `clip_param=0.2`：

```text
ratio ∈ [0.8, 1.2]
```

### 取更保守的损失

```python
surrogate_loss = torch.max(
    surrogate,
    surrogate_clipped).mean()
```

这就是 PPO 的 clipped objective。

作用：

```text
让策略学习；
但限制新策略不能偏离旧策略太远。
```

## 27. Critic 的 value loss

### 代码

```python
if self.use_clipped_value_loss:
    value_clipped = target_values_batch + (
        value_batch - target_values_batch
    ).clamp(-self.clip_param, self.clip_param)
    value_losses = (value_batch - returns_batch).pow(2)
    value_losses_clipped = (
        value_clipped - returns_batch
    ).pow(2)
    value_loss = torch.max(
        value_losses,
        value_losses_clipped).mean()
else:
    value_loss = (
        returns_batch - value_batch
    ).pow(2).mean()
```

### `target_values_batch`

这是 rollout 采样时旧 critic 记录的：

```text
V_old(s_t)
```

### `value_batch`

这是当前 critic 重新计算的：

```text
V_new(s_t)
```

### `returns_batch`

这是 `compute_returns()` 计算出来的 critic 学习目标。

### clipped value

```python
value_clipped = target_values_batch + (
    value_batch - target_values_batch
).clamp(-self.clip_param, self.clip_param)
```

把新旧 value 的变化限制在 `clip_param` 范围内。

### 普通 value loss

```python
value_losses = (value_batch - returns_batch).pow(2)
```

希望：

```text
当前 critic 预测 V_new(s)
接近 return
```

### 裁剪后 value loss

```python
value_losses_clipped = (
    value_clipped - returns_batch
).pow(2)
```

对裁剪后的 value 计算误差。

### 取更大值

```python
value_loss = torch.max(
    value_losses,
    value_losses_clipped).mean()
```

和 PPO actor 类似，取更保守的损失，限制 critic 一次更新变化太大。

如果不启用 clipped value loss，就直接：

```python
value_loss = (
    returns_batch - value_batch
).pow(2).mean()
```

## 28. 判别器 loss：数据准备

### 代码

```python
# Discriminator loss.
policy_state, policy_next_state = sample_amp_policy
expert_state, expert_next_state = sample_amp_expert
```

这里拆出两类 AMP 数据。

### policy 数据

```text
policy_state：
机器人自己的 amp_obs_t。

policy_next_state：
机器人自己的 amp_obs_t+1。
```

来源：

```python
self.amp_storage
```

### expert 数据

```text
expert_state：
专家动作数据的 amp_obs_t。

expert_next_state：
专家动作数据的 amp_obs_t+1。
```

来源：

```python
self.amp_data
```

因此判别器不是比较单帧，而是比较动作转移：

```text
state_t → state_t+1
```

## 29. 判别器输入归一化

### 代码

```python
if self.amp_normalizer is not None:
    with torch.no_grad():
        policy_state = self.amp_normalizer.normalize_torch(
            policy_state,
            self.device)
        policy_next_state = self.amp_normalizer.normalize_torch(
            policy_next_state,
            self.device)
        expert_state = self.amp_normalizer.normalize_torch(
            expert_state,
            self.device)
        expert_next_state = self.amp_normalizer.normalize_torch(
            expert_next_state,
            self.device)
```

### 为什么归一化？

AMP observation（AMP 观测）中可能同时有：

```text
关节角度
关节速度
身体位置
身体速度
```

它们的数值范围不同。归一化可以让判别器更容易训练。

### `torch.no_grad()`

归一化过程不需要训练 normalizer 本身，也不希望把它接进判别器的梯度图，所以使用：

```python
with torch.no_grad():
```

## 30. 判别器前向计算

### 代码

```python
policy_d = self.discriminator(
    torch.cat([policy_state, policy_next_state], dim=-1))

expert_d = self.discriminator(
    torch.cat([expert_state, expert_next_state], dim=-1))
```

### 拼接输入

```python
torch.cat([policy_state, policy_next_state], dim=-1)
```

把：

```text
state_t
state_t+1
```

沿最后一个维度拼接：

```text
[state_t, state_t+1]
```

送给判别器。

### policy_d

```python
policy_d = self.discriminator(...)
```

判别器对机器人动作片段的输出。

目标：

```text
接近 -1
```

### expert_d

判别器对专家动作片段的输出。

目标：

```text
接近 +1
```

## 31. 判别器 MSE loss

### 代码

```python
expert_loss = torch.nn.MSELoss()(
    expert_d,
    torch.ones(expert_d.size(), device=self.device))
```

`MSELoss` 是均方误差损失：

```text
expert_loss = mean((expert_d - 1)^2)
```

要求专家动作的判别器输出接近 `+1`。

```python
policy_loss = torch.nn.MSELoss()(
    policy_d,
    -1 * torch.ones(policy_d.size(), device=self.device))
```

要求机器人动作的判别器输出接近 `-1`：

```text
policy_loss = mean((policy_d - (-1))^2)
```

### 合并 AMP loss

```python
amp_loss = 0.5 * (expert_loss + policy_loss)
```

平均专家误差和机器人误差。

这就是判别器的主要训练损失。

注意：

```text
判别器没有 PPO reward；
判别器使用的是 amp_loss。
```

## 32. 判别器梯度惩罚

### 代码

```python
grad_pen_loss = self.discriminator.compute_grad_pen(
    *sample_amp_expert,
    lambda_=10)
```

`compute_grad_pen()` 是 gradient penalty（梯度惩罚）。

它的作用是让判别器的梯度不要过于剧烈，改善训练稳定性。

这里使用的是：

```text
专家 state 和专家 next_state
```

`*sample_amp_expert` 是 Python 的参数展开，相当于：

```python
self.discriminator.compute_grad_pen(
    expert_state,
    expert_next_state,
    lambda_=10)
```

## 33. 合并总 loss

### 代码

```python
loss = (
    surrogate_loss +
    self.value_loss_coef * value_loss -
    self.entropy_coef * entropy_batch.mean() +
    amp_loss +
    grad_pen_loss)
```

这是一次反向传播使用的总损失。

逐项解释：

```text
surrogate_loss：
PPO actor loss。

self.value_loss_coef * value_loss：
critic loss 及其权重。

- self.entropy_coef * entropy：
熵正则，鼓励探索。

amp_loss：
判别器把专家和机器人分开的损失。

grad_pen_loss：
判别器梯度惩罚。
```

从代码角度，这些项被加进了同一个 loss。

但是每项实际对哪些参数有梯度，取决于计算图：

```text
surrogate_loss：
主要更新 actor。

value_loss：
主要更新 critic。

entropy：
影响 actor 的动作分布。

amp_loss / grad_pen_loss：
更新 discriminator。
```

## 34. 反向传播和参数更新

详细推导见：[反向传播：九个参数逐步手算](C:/Users/86133/Documents/ChatGPT/beyound/反向传播_九个参数逐步手算.md)。其中用神经网络图、九个参数的手算梯度和可运行 PyTorch 实验，解释梯度如何沿计算关系传回每个参数。

### 代码

```python
self.optimizer.zero_grad()
```

清理上一个小批次反向传播累积在优化器所管理参数上的梯度。一次 update 内通常包含多个小批次；清梯度不清空权重，也不重置 Adam 的历史统计。

PyTorch 默认梯度会累加，所以每次反向传播前要清零。

```python
loss.backward()
```

反向传播（backpropagation）。

计算：

```text
总 loss 对 actor 参数的梯度
总 loss 对 critic 参数的梯度
总 loss 对 discriminator 参数的梯度
```

```python
nn.utils.clip_grad_norm_(
    self.actor_critic.parameters(),
    self.max_grad_norm)
```

对 actor-critic 参数做梯度范数裁剪。

作用：

```text
如果 actor-critic 梯度过大，就按比例缩小；
防止一次更新造成数值爆炸。
```

注意一个读代码时要留意的细节：

```text
这行传入的是 self.actor_critic.parameters()，
没有把 discriminator.parameters() 传进去。
```

因此按这份代码，梯度裁剪明确作用于 actor-critic；判别器梯度没有通过这行统一裁剪。

```python
self.optimizer.step()
```

使用 Adam 根据梯度真正修改参数。

因为 optimizer 初始化时同时加入了：

```text
actor_critic.parameters()
discriminator.trunk.parameters()
discriminator.amp_linear.parameters()
```

所以一次 `step()` 同时更新 actor、critic、判别器。

## 35. 限制 actor 的动作噪声

### 代码

```python
if not self.actor_critic.fixed_std and self.min_std is not None:
    self.actor_critic.std.data = (
        self.actor_critic.std.data.clamp(min=self.min_std))
```

解释：

```text
fixed_std：
是否固定动作标准差。

min_std：
允许的最小动作噪声。
```

如果标准差是可学习的，并且设置了最小值：

```text
std < min_std
```

就把它强制拉回 `min_std`。

作用：

```text
避免策略过早失去探索能力。
```

## 36. 更新 AMP normalizer

### 代码

```python
if self.amp_normalizer is not None:
    self.amp_normalizer.update(
        policy_state.cpu().numpy())
    self.amp_normalizer.update(
        expert_state.cpu().numpy())
```

作用是用 policy/expert AMP 数据更新归一化统计量。

`cpu().numpy()` 是因为这个 normalizer 的更新接口可能使用 NumPy 数据。

代码的实际执行顺序是：

```text
先调用 normalize_torch()
再调用 normalizer.update()
```

阅读或修改这段时需要特别留意：当前代码更新 normalizer 时使用的是已经经过局部归一化变量的 `policy_state` 和 `expert_state`。这是项目当前实现的具体行为；如果你后续重构 normalizer，应该确认它期望接收原始数据还是归一化后的数据。

## 37. 累加日志指标

### 代码

```python
mean_value_loss += value_loss.item()
mean_surrogate_loss += surrogate_loss.item()
mean_amp_loss += amp_loss.item()
mean_grad_pen_loss += grad_pen_loss.item()
mean_policy_pred += policy_d.mean().item()
mean_expert_pred += expert_d.mean().item()
```

`.item()` 把只有一个数的 PyTorch tensor 转成 Python 数字。

这里不再参与反向传播，只用于统计。

记录：

```text
critic loss
actor PPO loss
判别器 MSE loss
梯度惩罚
判别器对机器人样本的平均输出
判别器对专家样本的平均输出
```

理想上：

```text
mean_expert_pred 应该偏向 +1
mean_policy_pred 应该偏向 -1
```

但这不直接等价于命中成功率。它只说明判别器在区分动作风格。

## 38. 计算平均 loss

### 代码

```python
num_updates = (
    self.num_learning_epochs *
    self.num_mini_batches)

mean_value_loss /= num_updates
mean_surrogate_loss /= num_updates
mean_amp_loss /= num_updates
mean_grad_pen_loss /= num_updates
mean_policy_pred /= num_updates
mean_expert_pred /= num_updates
```

前面每个 mini-batch 都累加了一次，所以这里除以总更新次数，得到平均值。

如果：

```text
num_learning_epochs = 5
num_mini_batches = 4
```

则：

```text
num_updates = 20
```

## 39. 清空 PPO storage

```python
self.storage.clear()
```

清空当前 rollout 的使用位置，让下一轮 rollout 从第 0 步重新写入。

通常 `clear()` 只是把内部 step 指针归零，未必马上释放所有 tensor 的显存。

## 40. 返回 update 结果

### 代码

```python
return (
    mean_value_loss,
    mean_surrogate_loss,
    mean_amp_loss,
    mean_grad_pen_loss,
    mean_policy_pred,
    mean_expert_pred)
```

这些返回值被 `AMPOnPolicyRunner.learn()` 接收：

```python
mean_value_loss, mean_surrogate_loss, \
mean_amp_loss, mean_grad_pen_loss, \
mean_policy_pred, mean_expert_pred = self.alg.update()
```

然后 runner 的 `log()` 会把它们写入：

```text
Loss/value_function
Loss/surrogate
Loss/AMP
Loss/AMP_grad
AMP mean policy pred
AMP mean expert pred
```

## 41. 这份代码中“奖励”到底在哪里？

`amp_ppo.py` 本身**不定义 punch 任务奖励公式**。

任务奖励在：

```text
/home/xiaoji/WMZ/beyondAMP/source/amp_tasks/amp_tasks/others/g1_punch_hit/mdp/rewards.py
```

任务奖励权重在：

```text
/home/xiaoji/WMZ/beyondAMP/source/amp_tasks/amp_tasks/others/g1_punch_hit/g1_punch_amp_only_env_cfg.py
```

例如：

```python
punch_dist_reward = RewTerm(
    punch_mdp.punch_dist_reward,
    params={"command_name": "punch_command"},
    weight=0.3,
)
```

AMP reward 在：

```text
/home/xiaoji/WMZ/beyondAMP/source/rsl_rl_amp/rsl_rl_amp/modules/amp_discriminator.py
```

runner 里调用：

```python
lerp_rewards, d_logits, amp_rewards = (
    self.alg.discriminator.predict_amp_reward(
        amp_obs,
        next_amp_obs_with_term,
        rewards,
        normalizer=self.alg.amp_normalizer)
)
```

最后 `process_env_step()` 接收的是混合后的 `lerp_rewards`。

因此：

```text
amp_ppo.py：
负责用 reward 训练 actor/critic。

rewards.py：
负责定义 punch task reward。

amp_discriminator.py：
负责根据判别器输出计算 AMP reward。

amp_on_policy_runner.py：
负责把任务 reward 和 AMP reward 组织起来，再传给 AMPPPO。
```

## 42. 这份代码中“动作”到底在哪里定义？

`amp_ppo.py` 只保存和使用动作，不定义动作对应哪个关节。

动作维度的来源：

```text
AMPOnPolicyRunner：
num_actions=self.env.num_actions

ActorCritic：
actor 最后一层输出 num_actions

IsaacLab ActionsCfg：
解释每个 action 是什么控制量
```

G1 action 配置：

```text
/home/xiaoji/WMZ/beyondAMP/source/amp_tasks/amp_tasks/others/amp_env_cfg.py
```

```python
joint_pos = mdp.JointPositionActionCfg(
    asset_name="robot",
    joint_names=[".*"],
    use_default_offset=True,
)
```

G1 action scale：

```text
/home/xiaoji/WMZ/beyondAMP/source/amp_tasks/amp_tasks/others/g1_punch_hit/g1_punch_amp_only_env_cfg.py
```

```python
self.actions.joint_pos.scale = G1_ACTION_SCALE
```

想查看实际动作维度和关节顺序，可以在环境创建后打印：

```python
print(env.unwrapped.num_actions)
print(env.unwrapped.scene["robot"].data.joint_names)
```

所以：

```text
action[0]、action[1] 等具体对应哪个关节，
要看 robot asset 的 joint_names 顺序；
不是在 AMPPPO 中写死的。
```

## 43. 一次完整 update 的简化伪代码

把整个 `update()` 压缩成容易记的版本：

```python
# 1. 从 rollout buffer 取 PPO 数据
for ppo_batch in rollout_storage:

    # 2. 用当前 actor 重新计算旧动作的概率
    new_log_prob = actor.log_prob(old_action)

    # 3. 用当前 critic 重新估计 value
    new_value = critic(obs)

    # 4. PPO actor loss
    ratio = exp(new_log_prob - old_log_prob)
    actor_loss = PPO_clip_loss(ratio, advantage)

    # 5. PPO critic loss
    critic_loss = MSE(new_value, return)

    # 6. 取机器人 AMP transition 和专家 AMP transition
    policy_state, policy_next_state = robot_amp_buffer.sample()
    expert_state, expert_next_state = expert_dataset.sample()

    # 7. 判别器分别判断两类动作
    policy_d = discriminator(policy_state, policy_next_state)
    expert_d = discriminator(expert_state, expert_next_state)

    # 8. 判别器希望专家是 +1，机器人是 -1
    disc_loss = MSE(expert_d, +1) + MSE(policy_d, -1)

    # 9. 合并总 loss
    total_loss = (
        actor_loss
        + value_loss_coef * critic_loss
        - entropy_coef * entropy
        + disc_loss
        + grad_penalty
    )

    # 10. 一次反向传播和更新
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
```

## 44. 最后用一句话区分四个函数

```text
act()
：
用当前 actor 生成动作，同时保存 update 所需的旧策略信息。

process_env_step()
：
拿到环境反馈，把 PPO transition 和 AMP transition 存进 buffer。

compute_returns()
：
根据 reward 和 critic value 计算 return、advantage。

update()
：
从 buffer 取数据，计算 PPO loss 和 discriminator loss，更新网络参数。
```

## 45. 最重要的整体理解

```text
AMPPPO 不是单独训练一个判别器再拿来用。

每轮先用 actor 和环境交互；
机器人产生自己的动作片段；
判别器把机器人片段和专家片段进行区分；
判别器输出还会产生 AMP reward；
AMP reward 和 task reward 一起给 PPO；
最后同一个 optimizer 同时更新 actor、critic、discriminator。
```

最核心的数据流：

```text
actor
  └─ obs → action

environment
  └─ action → task reward + next obs

discriminator
  └─ amp_obs_t, amp_obs_t+1 → AMP reward

PPO
  └─ final reward → return / advantage

update
  ├─ PPO loss → actor
  ├─ value loss → critic
  └─ AMP classification loss → discriminator
```

