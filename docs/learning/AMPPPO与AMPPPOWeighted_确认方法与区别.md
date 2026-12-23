# AMPPPO 与 AMPPPOWeighted：确认方法与区别

2026-10-21 已根据服务器实际源码和运行日志核对。本次 G1 出拳短评估创建的算法对象是 **AMPPPOWeighted**；旧正式训练保存的算法配置也为 AMPPPOWeighted。

## 1. 怎么自己确认

### 方法一：看实际运行对象，最直接

本次服务器 `scripts/factoryIsaac/evaluate_punch.py` 已加入：

```python
print(f"[EVAL] algorithm_class={type(runner.alg).__name__}")
```

从里面向外读：

1. `runner.alg`：runner 保存的那个算法对象。
2. `type(runner.alg)`：查询这个对象实际由哪个类创建。
3. `.__name__`：取类的名字字符串。
4. `print(...)`：把名字打印到终端。

实际输出：

```text
[EVAL] algorithm_class=AMPPPOWeighted
```

可以打开 [已有运行日志](./artifacts/environment_audit_20261021/evaluate_320.log)，搜索 `algorithm_class`。服务器终端也可以直接查已有日志，不必为查看这一项重新启动仿真：

```bash
cd /home/xiaoji/WMZ/beyondAMP
grep -n 'algorithm_class' logs/environment_audit_20261021/evaluate_320.log
```

结果 [evaluation_320.json](./artifacts/environment_audit_20261021/evaluation_320.json) 也保存了：

```json
"algorithm_class": "AMPPPOWeighted"
```

### 方法二：查看这次训练保存的配置

模型旁边的 `params/agent.yaml` 包含：

```yaml
algorithm:
  class_name: AMPPPOWeighted
  rescore_interval: 100
```

本地副本：[训练配置 agent.yaml](./artifacts/environment_audit_20261021/training_params/agent.yaml)。这说明旧训练保存的是这套配置。核对当前运行时还要看方法一，因为之后启动可以选择不同配置。

`model_10000.pt` 的名字只表示保存时的轮次，不能从名字看出是哪一个算法类。当前 checkpoint 主要保存网络、优化器、归一化器等状态，没有保存可直接用来判定算法类的 `algorithm_class` 字段。

### 方法三：沿源码看选择过程

服务器工程内：

```text
source/amp_tasks/amp_tasks/others/g1_punch_hit/agents/amp_ppo_cfg.py
    algorithm = AMPPPOWeightedAlgorithmCfg(..., rescore_interval=100)
        ↓
source/beyondAMP/beyondAMP/isaaclab/rsl_rl/configs/amp_cfg.py
    AMPPPOWeightedAlgorithmCfg.class_name = "AMPPPOWeighted"
        ↓
source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py
    alg_class = eval(self.alg_cfg["class_name"])
    self.alg: AMPPPO = alg_class(...)
```

最后两句在当前配置下，可以理解为：

```python
alg_class = AMPPPOWeighted
self.alg = AMPPPOWeighted(...)
```

左边 `self.alg: AMPPPO` 的 `: AMPPPO` 是类型提示，不会把右边创建的子类对象转换成普通 AMPPPO。子类继承父类，因此使用父类类型提示也合理。真正决定创建什么对象的是右边的 `alg_class(...)`。

任务名称里的 `AMPBasic` 也不能用来判断算法类；这个名称与任务/AMP 观测配置有关，算法最终由上述配置和创建过程决定。

## 2. 两者到底有什么区别

先记住：**AMPPPOWeighted = 复用 AMPPPO 的训练过程 + 定期调整专家转移的抽样权重。**

这里的“专家转移”，就是专家动作数据中的一对相邻状态。例如一个时刻的关节角与关节速度，加上下一时刻对应的数据。判别器通过它们学习专家运动的特征。

| 内容 | AMPPPO | 当前 AMPPPOWeighted |
|---|---|---|
| PPO actor、critic 更新 | 在 `AMPPPO.update()` 中实现 | 调用同一个父类实现 |
| 判别器损失和梯度惩罚 | 在 `AMPPPO.update()` 中实现 | 调用同一个父类实现 |
| 专家小批从哪里来 | `self.amp_data.feed_forward_generator()` | 同一接口 |
| 是否主动重评专家数据并调整抽样权重 | 本类没有这一步 | 按 `rescore_interval` 增加这一步 |
| 更新返回的六个日志均值 | 父类计算并返回 | 接收父类结果，最后原样返回 |

普通 AMPPPO 并不强制专家数据必须均匀抽样：它使用传入的数据集。当前包装器使用的 WeightedMotionDataset 默认初始化为均匀权重；Weighted 子类会在训练中主动改变这些权重。

## 3. 为什么读过的 amp_ppo.py 仍然直接有用

服务器文件：

```text
source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo_weighted.py
```

类定义是：

```python
class AMPPPOWeighted(AMPPPO):
```

括号里的 AMPPPO 是父类。子类沿用父类的功能，再补充自己的功能。

它的 `update()` 首先执行：

```python
log_info = super().update()
```

在这里，`super().update()` 调用的就是你已经学习的 `AMPPPO.update()`：取小批、计算 PPO/critic/判别器损失、反向传播、Adam 更新、整理日志。因此你前面学的核心更新过程仍然是实际运行的代码。

之后才增加：

```python
if self.rescore_interval is not None:
    if self.rescore_ptr % self.rescore_interval == 0:
        scores, t, tp1 = self._compute_transition_scores()
        new_weights = self._score_to_weight(scores, self.weight_update_coef)
        self.amp_data.update_weights(new_weights)
        self.rescore_ptr = 0
    self.rescore_ptr += 1

return log_info
```

这段整体是在改变“以后更常抽到哪些专家相邻状态对”。不会在这里修改专家动作文件，也没有在这里再调用一次 Adam 更新网络。

当前 `rescore_interval=100`，计数器从 0 开始：第 1 次训练 `update()` 后就重评，之后第 101、201……次再重评。这里计数的是 runner 组织的整轮训练更新，不是单个机器人控制步、回合或一次小批 Adam 更新。

## 4. 抽样权重怎样变化：一个小例子

### 先讲清楚：判别器到底怎样给分

这里使用同一个已经训练过的 AMP 判别器。它接收专家数据的一对相邻状态，计算一个原始输出 `d`；Weighted 子类再对 `d` 做 sigmoid 得到用于重加权的 `score`。

评分代码位于服务器 `source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo_weighted.py` 的 `_compute_transition_scores()`。下面按三个代码段理解。

**第一段：拿到专家前后两帧，并把特征尺度统一。**

```python
expert_state, expert_next_state = self.amp_data.build_transition(t, tp1)

if self.amp_normalizer is not None:
    expert_state = self.amp_normalizer.normalize_torch(expert_state, self.device)
    expert_next_state = self.amp_normalizer.normalize_torch(expert_next_state, self.device)
```

`t` 和 `tp1` 是两组配对的帧编号。`build_transition()` 按这些编号拿出状态特征。当前任务一帧包含 29 个关节角和 29 个关节速度，共 58 个数字。它们描述“机器人姿态和运动状态”，不是 actor 输出的 29 个动作指令。

归一化按各特征的均值、标准差调整数字尺度，让某些天然数值较大的特征不至于仅因单位和尺度就占优势。这一步读取已有统计量，不在此更新统计量。

**第二段：拼成一次运动变化，送入判别器。**

```python
inp = torch.cat([expert_state, expert_next_state], dim=-1)
d = self.discriminator(inp)
```

`cat(..., dim=-1)` 把同一条样本的两帧沿特征方向拼接。一帧 58 个数，两帧就是 116 个数。若同时评价 B 条专家转移，输入形状为 `[B,116]`。

`self.discriminator(inp)` 会通过 PyTorch 的调用机制执行 `AMPDiscriminator.forward()`。实际代码在 `source/rsl_rl_amp/rsl_rl_amp/modules/amp_discriminator.py`：

```python
def forward(self, x):
    h = self.trunk(x)
    d = self.amp_linear(h)
    return d
```

`trunk` 是隐藏层，当前配置为两层、每层 256 个神经元，Linear 后接 ReLU；`amp_linear` 是最后一个线性层，把 256 个数变成一个数。所以每条样本的计算过程为：

```text
116 个输入数字
  → Linear + ReLU → 256 个数字
  → Linear + ReLU → 256 个数字
  → Linear        → 1 个数字 d
```

Linear 做的是“输入乘网络权重，再加偏置”。单个输出可以写成 `w1*x1 + w2*x2 + ... + b`；这些 `w`、`b` 是训练得到的网络参数。ReLU 则把负数变成 0，正数保留。将这些运算逐层执行，就得到 `d`，没有额外人工为某个动作指定分数。

**网络为什么学会这样打分？**因为你读过的 `AMPPPO.update()` 同时训练这个判别器：

```python
expert_loss = MSE(expert_d, +1)
policy_loss = MSE(policy_d, -1)
```

这里是原代码含义的简写。专家样本的目标输出是 `+1`，机器人采集样本的目标输出是 `-1`，还会结合梯度惩罚。反向传播不断调整网络权重，使两类输入的输出向对应目标靠近。

例如某条专家样本当前输出 `0.2`，它对应的平方误差为 `(0.2-1)^2=0.64`；如果输出变成 `0.9`，这一项变成 `0.01`。优化器就沿降低损失的方向调整网络参数。并非每条专家样本都已被完全拟合，加上共享参数和正则化等因素，不同专家转移仍会有不同输出，因此可以产生不同的抽样权重。

**第三段：把原始输出映射到 0～1。**

```python
score = sigmoid(d).squeeze(-1)
```

`sigmoid(d) = 1 / (1 + exp(-d))`，只把原始实数分数变成有界分数，并保持大小顺序。

| 判别器原始输出 d（教学假设） | sigmoid 后的 score |
|---:|---:|
| -1 | 约 0.269 |
| 0 | 0.500 |
| +1 | 约 0.731 |

注意：训练目标 `d=+1` 对应的 score 约为 0.731，不是 1。`score=0.731` 也不能直接解释成“有 73.1% 的命中成功率”。这里的训练使用 +1/-1 平方误差，不是对任务命中概率进行校准。

`.squeeze(-1)` 只把 `[B,1]` 变成 `[B]`，去掉最后那个长度为 1 的维度，不改变分数数值。

当前这组判别器输入只有关节状态，没有出拳目标位置或命中时间窗字段。高分表示更符合当前判别器学到的专家运动特征，不能直接解释成“打得更准”或“任务一定成功”。本次重评分函数带有 `@torch.no_grad()`，所以只是用当前网络算分数；判别器参数已经在前面的 `super().update()` 中更新。

### 得到 score 后，怎样变成抽样概率

源码过程是：

```text
专家相邻状态对
    → AMP 特征及归一化
    → 判别器评分 d
    → sigmoid(d) 得到 score
    → exp(weight_update_coef × score) 得到新权重
    → 更新数据集权重
    → 后续训练按新概率抽专家小批
```

`score` 落在 0～1 之间，但这里不应直接当成经过校准的“动作正确概率”。默认 `weight_update_coef=1.0`，高评分对应更大的新权重。

假设专家库只有 A、B 两条相邻状态对，初始各有 50% 的抽中概率：

| 数据 | 重评后的 score | `exp(score)` | 默认累加旧权重后的值 | 再归一化后的抽中概率 |
|---|---:|---:|---:|---:|
| A | 0.2 | 约 1.22 | 约 1.72 | 约 39% |
| B | 0.8 | 约 2.23 | 约 2.73 | 约 61% |

这是教学例子，不是本次数据集实际测得的权重。B 以后更常进入判别器的专家训练小批，A 仍然可以被抽到；A、B 原来的动作数据本身没有改变。

为什么表里还加上 0.5？因为当前 `WeightedMotionDataset.update_weights()` 默认执行“旧权重加新权重，再归一化”，不是直接替换。

真正按概率抽取的位置在：

```text
source/beyondAMP/beyondAMP/motion/weighted_motion_dataset.py
```

```python
idx = torch.multinomial(self.weights, batch_size, replacement=True)
```

即按 `self.weights` 抽取专家转移编号；允许一批里重复抽到同一条。这里的权重是专家抽样权重，与 PPO 的新旧策略概率密度比 `ratio`、奖励项的系数是不同概念。

这种机制是否改善你的出拳任务，要通过控制其他条件的对照实验判断，不能仅因名称包含 Weighted 就认为一定更好。

## 5. 今天这一项完成到哪里了

- AI 已完成固定条件短评估、日志和结果保存，并确认当前实际对象为 AMPPPOWeighted。
- 你需要亲自找到日志里的类名，再解释 `super().update()` 为什么会执行已读过的 `amp_ppo.py`。
- 本次短评估只加载策略并选动作，不调用训练 `update()`，因而没有在评估期间执行专家权重重评。运行对象类型已确认；各专家权重实际如何随训练变化，不是这次评估日志所验证的内容。

今天能自己说出这句话即可通过本项验收：

> 当前使用 AMPPPOWeighted。我从实际对象类型的运行输出确认。它先执行 AMPPPO 的 PPO 和 AMP 更新，再定期用判别器评分调整专家数据的抽样概率；评估时只使用策略推理。
