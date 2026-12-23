# DemoPunch 与 PunchHitTask：同样使用 AMP，但训练任务不同

核查日期：2026-10-27。依据 GitHub 的完整 Git 历史、固定提交的源文件，以及本地保存的 10/22 实际训练配置。

**实施进展（10/30 核查）：**服务器出拳配置已设为 `episode_length_s=3.0`，但 10/27 启动的训练在 10/28 00:04 因 Isaac Sim / Carb 线程锁断言中止，只记录了 197/5000 轮，未生成最终模型与评估，因此尚不能判断 3 秒方案的收益。本文对“当前 10 秒任务”的讨论描述此前 10/22 基线。修改与启动证据见[版本说明](C:/Users/86133/Documents/ChatGPT/beyound/artifacts/punch_episode3_20261027/v20261027.md)，实际结束状态见[10/30 结果核查](C:/Users/86133/Documents/ChatGPT/beyound/3秒回合训练结果核查_20261030.md)。

**结论：README 的 `beyondAMP-DemoPunch-G1-BasicAMP` 是旧版出拳风格学习任务；实际运行的 `beyondAMP-PunchHitTask-G1-AMPBasic` 是后来新增的、带目标和时间条件的击打任务。它们不是同一个任务的两个名字。**

旧任务可以理解为：“动作做得像专家出拳，同时遵守关节和接触约束。”新任务则加入：“朝给定位置出拳，并在指定时间段内完成击打。”后一句是任务意图；实际奖励与成功判定还需要区分，下面会解释。

## 1. 为什么 README 和现在的运行命令不一样

完整历史中找到以下证据：

| 时间 / 版本 | 源码发生了什么 |
|---|---|
| 2025-12-31，`6e782082` | 重构前版本，仍明确注册 `beyondAMP-DemoPunch-G1-BasicAMP` |
| 2026-01-06，`ab399981` | 删除旧 `amp/robots/g1/__init__.py`，新增 `others/g1_punch_hit/__init__.py` 和 `PunchHitTask` 注册 |
| 本次核对的上游 HEAD，`cee88cdc` | 保留 PunchHitTask 注册；英文 README 仍推荐旧 DemoPunch 名字和旧目录 |

直接证据：[旧任务注册](https://github.com/Renforce-Dynamics/beyondAMP/blob/6e782082fa04144133484b003b7f5398c3454ade/source/amp_tasks/amp_tasks/amp/robots/g1/__init__.py#L19)、[重构提交](https://github.com/Renforce-Dynamics/beyondAMP/commit/ab39998139bb3d9993cfc015d5030a1149d6707a)、[当前任务注册](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/amp_tasks/amp_tasks/others/g1_punch_hit/__init__.py#L20)。

下面“旧 DemoPunch”特指重构前 `6e782082` 的配置，不表示其所有历史版本都采用完全相同的超参数，也不表示已经确认 README 的 GIF 来自哪个 checkpoint。

当前还留有 `others/g1_punch_amp_only` 目录，但其中的 `__init__.py` 只有导入语句，没有注册 DemoPunch。它的训练参数也已经与历史 DemoPunch 不同，不能拿这个目录的现值替代旧任务的原值。

## 2. 一张表看主要区别

| 对比项 | 旧 DemoPunch BasicAMP | PunchHitTask AMPBasic（实际项目所用任务） |
|---|---|---|
| 核心目标 | 学习出拳运动风格 | 学习带目标、带时间条件的出拳，同时保留 AMP 风格 |
| 指定击打点 | 没有 | 有目标坐标 |
| 出拳时间窗 | 没有 | 有动作窗口与期望命中窗口 |
| actor / critic 输入 | 身体姿态、速度、关节状态、上一动作等 | 在上述输入后再加 5 个命令数值 |
| 5 个新增数值 | 无 | 目标相对基座的 x/y/z、时间进度、用哪只手 |
| 环境奖励 | 动作变化、关节限位、不希望出现的接触，共 3 项惩罚 | 3 项惩罚＋存活奖励＋4 项出拳相关奖励，共 8 项 |
| 回合初始状态 | 数据集就绪后，抽专家动作中的一帧来初始化机器人 | 关闭专家帧重置，随机化根部位置/朝向、关节位置/速度 |
| 最长回合 | 10 秒 | 10 秒 |
| 提前结束 | 根部过低、身体倾斜过大 | 另启用躯干异常接触终止 |
| 输出动作 | 关节位置目标的缩放偏移 | 同样是关节位置目标的缩放偏移 |
| 控制 / 物理时间 | 每 0.02 秒输出一次动作，每 0.005 秒走一个物理步 | 相同 |
| 专家数据配置路径 | `data/demo/punch/punch.npz` | 相同路径 |
| AMP 特征 | 关节相对位置、关节相对速度 | 相同 |
| 此处比较版本的算法配置 | `AMPPPOWeighted` | `AMPPPOWeighted`；10/22 保存配置也确认这一点 |

这里的“随机化关节位置”依据 `reset_joints_by_scale`：对默认关节位置乘随机系数，不能简单说成“全部关节都从完整限位内均匀抽角度”。

旧版本的 `RewardsCfg` 没有 `alive`；它的躯干接触终止项被注释掉。不要把当前公共环境的这些新增项反推到旧任务。

## 3. 代码如何证明“旧任务没有指定目标”

旧任务注册到两个配置类：

```python
"env_cfg_entry_point": flat_env_cfg.G1FlatEnvBasicCfg,
"rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.G1FlatAMPBaiscCfg,
```

第一项决定仿真环境、观测、动作、奖励；第二项决定网络和训练参数。

旧环境的继承链是：

```text
G1FlatEnvBasicCfg
  设置 AMP 特征为关节位置、关节速度
      ↓ 继承
G1FlatEnvCfg
  设置 G1 机器人和动作缩放
      ↓ 继承
AMPEnvCfg
  提供共同观测、3 项惩罚、重置和终止条件
```

旧公共配置的命令类是：

```python
@configclass
class CommandsCfg:
    pass
```

`pass` 表示这里没有定义命令。旧 actor 观测中也没有 `punch_command`，奖励里没有“手到目标的距离”。因此这个任务没有告诉机器人：“必须打到某个指定点。”

它为什么仍会出拳？因为专家数据是出拳动作。AMP 判别器比较专家和机器人相邻两帧的关节特征，并提供风格奖励，训练会鼓励产生与这些动作特征相似的运动。它没有要求机器人按专家视频的每一帧逐时刻照抄。

**教学例子：**机器人朝前做出像专家的拳法，但手最终离你临时画的小球 20 厘米。旧任务没有这颗小球对应的命令和距离奖励，不会因为“没碰到你画的小球”自动扣击打任务分。

源码：[旧环境配置](https://github.com/Renforce-Dynamics/beyondAMP/blob/6e782082fa04144133484b003b7f5398c3454ade/source/amp_tasks/amp_tasks/amp/amp_env_cfg.py#L83)。

## 4. 新任务具体多了什么

新任务环境明确换成自己的四组配置：

```python
observations = G1PunchObservationsCfg()
rewards = G1PunchRewardsCfg()
events = G1PunchEvents()
commands = G1PunchCommands()
```

这四行分别改变：网络看什么、环境怎么打分、回合开始时怎么摆机器人、任务命令怎么生成。

命令进入 actor / critic 的接口是：

```python
punch_command = ObsTerm(
    func=mdp.generated_commands,
    params={"command_name": "punch_command"},
)
```

返回给网络的是 5 个数字：

```python
torch.cat([self._p_target_b, self.skill_progress, self._hand_id], dim=-1)
```

可以把它理解为：`[目标向前多少米, 向侧面多少米, 向上多少米, 时间进度, 手编号]`。时间进度是经过变换和截断的数，不是直接把“还剩多少秒”传进去。手编号在当前只配置右手时固定为 0。

**教学例子：**目标起始于基座前方 0.24 米、右侧 0.18 米、上方 0.24 米。网络输入含有这个目标相对身体的位置；网络输出仍是各关节的动作值。它通过多次试错，学会哪些关节动作更容易接近目标并获得奖励。

新增的四项环境奖励是：

| 名称 | 当前代码实际奖励什么 |
|---|---|
| `punch_dist_reward` | 动作窗口内，手离目标越近越好 |
| `punch_velocity_reward` | 动作窗口内，手朝目标方向运动得越快越好 |
| `punch_on_time_hit_reward` | 期望命中窗口内，手的总速度越大越好；这一项本身不检查是否真正命中 |
| `punch_post_hit_stability_reward` | 动作窗口结束后，基座角速度越小越好；不要求此前已经命中 |

四项在配置中的权重都是 0.3，另有当前公共环境的存活奖励和三项惩罚。AMP 风格奖励由判别器另算，再与环境奖励混合。

所以“增加了击打任务”不意味着已经实现“命中给一次奖金，随后立即换目标”。奖励名字、作者文字意图和实际执行条件需要分别核对。

源码：[新任务环境配置](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/amp_tasks/amp_tasks/others/g1_punch_hit/g1_punch_amp_only_env_cfg.py#L15)、[命令输出](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/amp_tasks/amp_tasks/others/g1_punch_hit/mdp/commands.py#L163)、[实际奖励实现](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/amp_tasks/amp_tasks/others/g1_punch_hit/mdp/rewards.py#L19)。

## 5. 很容易漏掉的两个大变化：奖励权重和初始姿态

### 5.1 旧任务更重视风格，新任务更重视环境任务

混合代码为：

```python
r = (1.0 - self.task_reward_lerp) * disc_r + self.task_reward_lerp * task_r
```

`disc_r` 是已经乘过 `amp_reward_coef` 的 AMP 奖励，`task_r` 是环境给出的奖励。

| 参数 | 旧 DemoPunch 最终生效值 | 当前 PunchHitTask 值 |
|---|---:|---:|
| `amp_task_reward_lerp` | 0.05 | 0.7 |
| `amp_reward_coef` | 1.0 | 0.5 |

旧配置的父类写过 0.3 和 0.5，但具体注册的 `G1FlatAMPBaiscCfg.__post_init__()` 又覆盖成 **0.05 和 1.0**，不能停在父类读值。

为了对比，把未乘 AMP 系数的风格分数记作 S：

```text
旧 DemoPunch：训练奖励 = 0.05 × 旧环境奖励 + 0.95 × S
新 PunchHit：  训练奖励 = 0.70 × 新环境奖励 + 0.15 × S
```

**教学数值：**假设两个判别器都给出 S=0.8，则风格部分对最终奖励的贡献分别是 `0.95×0.8=0.76` 和 `0.15×0.8=0.12`。这个例子只比较系数，不是实测评分。

两者的环境奖励内容和数值尺度不同。因此不能把系数说成“95% 的梯度来自风格”或“70% 的训练时间用于任务”。

源码：[旧任务最终参数](https://github.com/Renforce-Dynamics/beyondAMP/blob/6e782082fa04144133484b003b7f5398c3454ade/source/amp_tasks/amp_tasks/amp/robots/g1/rsl_rl_ppo_cfg.py#L81)、[当前任务参数](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/amp_tasks/amp_tasks/others/g1_punch_hit/agents/amp_ppo_cfg.py#L41)。实际重训证据：[10/22 agent.yaml](C:/Users/86133/Documents/ChatGPT/beyound/artifacts/punch_fresh_20261022/params/agent.yaml:71)。

### 5.2 旧任务会从专家姿态出发，新任务关闭了这项帮助

旧任务启用：

```python
reset_to_ref_motion_dataset = EventTerm(
    func=mdp.reset_to_ref_motion_dataset,
    mode="reset",
    ...
)
```

函数在专家数据集已挂载时抽一帧，把其中的关节位置、速度及锚点状态用于初始化机器人。比如抽到“手已经抬起”的一帧，就从这个状态开始尝试运动。首次没有数据集时，函数有默认状态的回退分支。

新任务则设置：

```python
self.reset_to_ref_motion_dataset = None
```

并使用自己的 `reset_base` 与 `reset_robot_joints`。因此，即使两边训练步数相同，也不代表机器人面对同样的起点、任务难度和奖励。

源码：[旧重置函数](https://github.com/Renforce-Dynamics/beyondAMP/blob/6e782082fa04144133484b003b7f5398c3454ade/source/beyondAMP/beyondAMP/mdp/events.py#L99)、[新重置配置](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/amp_tasks/amp_tasks/others/g1_punch_hit/g1_punch_amp_only_env_cfg.py#L60)。

## 6. 这和你之前问的“10 秒后半段在练什么”有什么关系

**旧 DemoPunch 的 10 秒：**没有 1.1 秒出拳窗口，不存在“1.1 秒之后关闭目标距离奖励”的设计。风格奖励和约束可以贯穿整段回合。

**修复后当前 PunchHitTask 的 10 秒：**一回合一个目标，0～1.1 秒有出拳引导，0.5～1.0 秒有期望命中窗口；之后仍学习存活、基座稳定、关节/接触约束和 AMP 风格。

因此“旧示例也是 10 秒”不能证明“现在单目标只允许前 1.1 秒完成、其余持续到 10 秒”就是合适的任务设计。它们在时间如何参与奖励上不同。

作者的 [HitTask README](https://github.com/Renforce-Dynamics/beyondAMP/blob/cee88cdc0958c417e316f9452f802e25a71bc289/source/amp_tasks/amp_tasks/others/g1_punch_hit/README.md) 确实写了连续击打的意图：成功后不结束回合，而重新生成命令。但当前已检查的实现没有“命中即重新采样”的对应分支，原配置的重采样时间还是空元组；不能把这段文字当成实际已正确执行的行为。

此前修复目标采样和计时后，我们明确选择了“每回合一个目标”。这个选择使评估更清楚，但并非把上游 README 宣称的连续击打行为完全复现了。完整问题与修复边界见[上游回合与计时核查](C:/Users/86133/Documents/ChatGPT/beyound/GitHub上游核查_回合时长与出拳任务_20261027.md)。

### 6.1 目前的 10 秒单目标安排需要调整吗

不能因为修好了目标采样和计时，就把“10 秒一个目标”当成已经验证合理的最终方案。修复证明的是程序按明确规则执行；回合长度是否适合学习按时击打，还需要对照实验。

对于当前“先学会一次按时击打”的目标，建议先验证 **3 秒一个目标**：0～1.1 秒保留现有出拳引导，之后继续运动到 3 秒以观察稳定性，跌倒则按原条件提前结束。命中不会因此自动终止回合，3 秒也不代表已经新增了“成功后必须稳定若干秒”的判据。

3 秒原是候选值，现已按用户授权实施并开始训练。此次与 10/22 基线一样从头训练 4096 环境、5000 轮，在训练采样中改变回合时限；目标范围、奖励等配置保持一致，并安排共同评估条件。仅把旧模型的视频截到 3 秒不构成训练对照。

缩短回合能增加单位仿真时间内重新练习一次命令的机会，但不保证按时命中率提高，也不能代替后续对“窗内手速奖励不检查真正命中”的修正实验。

### 6.2 一回合一个目标，还在随机抽倒计时吗

当前保存的训练配置明确为：

```python
episode_length_s = 10.0
resampling_time_range = (1e9, 1e9)
punch_action_time_range = (0.0, 1.1)
punch_expected_time_range = (0.5, 1.0)
```

这里有三套不同的时间含义：

| 时间 | 管什么 | 当前效果 |
|---|---|---|
| 回合时限 10 秒 | 到时重置机器人并开始新回合 | 存活到 10 秒就 reset，失败可以提前 reset |
| 命令重采样间隔 10 亿秒 | 到时换一个目标命令 | 远大于回合时限，回合内不会因为此计时到期换目标 |
| 新命令开始后的经过时间 | 判断当前处于哪个出拳阶段 | 0.5～1.0 秒为期望命中窗口，超过 1.1 秒进入后段 |

父类仍然调用 `uniform_(*resampling_time_range)`，但上下界相同，得到的是固定值，不是随机的 2～5 秒。因此倒计时机制仍在，回合内定时换目标的效果被关闭了。

回合 reset 时，父类会直接调用 `_resample()`，不必等上述倒计时到期；所以新回合仍会随机生成一个新目标位置，并把该命令的经过时间清零。

**随机目标位置与随机换目标间隔是两件事。**当前有前者，没有实际变化的后者。“一回合一个目标”也不限制只挥拳一次：机器人可以多次挥拳，只是同一目标的命中窗口不会因再次挥拳而重新开始。

证据：[实际 env.yaml](C:/Users/86133/Documents/ChatGPT/beyound/artifacts/punch_fresh_20261022/params/env.yaml:1033)、[父类 reset](C:/Users/86133/Documents/ChatGPT/beyound/artifacts/target_training_audit_20261021/isaaclab_snapshot/managers/command_manager.py:121)、[父类倒计时与重采样](C:/Users/86133/Documents/ChatGPT/beyound/artifacts/target_training_audit_20261021/isaaclab_snapshot/managers/command_manager.py:152)。

### 6.3 一回合多个目标会更好吗

它适合另一层能力：机器人完成一次出拳后，在身体尚未重置的情况下恢复、接收下一个目标，再次出拳。每次换目标不会把机器人摆回初始姿态，因此学习衔接与平衡也更复杂。

如果以后采用 `(2.0, 5.0)` 的重采样间隔，一个教学例子是：

```text
回合 0.0 秒：生成目标 A，抽到 3.2 秒后换目标
             A 的命中窗口：回合时间 0.5～1.0 秒
回合 3.2 秒：生成目标 B，抽到 4.1 秒后换目标
             B 的命中窗口：回合时间 3.7～4.2 秒
回合 7.3 秒：生成目标 C
             C 的命中窗口：回合时间 7.8～8.3 秒
回合 10 秒：达到回合时限，重置机器人
```

每条新命令都重新从零计算自己的出拳时间；回合时钟继续累计。3.2 秒是目标 A 的保持时间，A 的有效命中窗口仍为命令开始后 0.5～1.0 秒，不是整个 3.2 秒都算按时。

多目标比“10 秒只给一次机会”能提供更密集的命令练习，但与“3 秒单目标、及时 reset”相比，不能仅凭命令数量断言哪种学得更好。

如果改成多目标，成功率必须按每条命令统计，命令切换时清理上一条命令的记录；回合最后一个未获得完整命中窗口的命令应单独标为截断。不能沿用“一回合命中过一次就算成功”，否则打中 1 个、漏掉 4 个也可能被记成成功回合。

当前推荐顺序是：先用短单目标回合把按时命中和失败原因研究清楚；有稳定的单次击打能力后，再研究多目标连续击打。两种组织方式都可以合理使用，但对应的训练目标与评估方式不同。

## 7. 对当前项目的实际影响

1. **之前学习的 train、runner、AMPPPO、判别器仍然有用。**两个任务共享同类训练框架；差别集中在任务输入、奖励、重置和训练配置。
2. **当前成果应准确命名为“G1 随机目标出拳任务＋AMP 风格约束”。**不能仅凭能出拳的视频，就说复现了 README 的全部目标，或者证明了按时命中能力。
3. **要比较风格与命中，应该分开看指标。**动作像专家、手到目标的距离、按时命中率、跌倒率回答的是不同问题。
4. **不需要因为这次发现就立即再完整重训。**先把当前任务的成功规则、单目标/多目标安排和回合长度确定，再做一个变量的对照。此前模型仍可作为明确记录配置的基线。
5. 如果专门要复现旧 DemoPunch，应按历史配置建立单独基线，保留它的观测、奖励权重和参考姿态重置。只把命令中的 `--task` 字符串换成旧名字，在当前注册表中不能完成复现。

本次工作只核对源码与配置并整理说明，没有运行新的训练。源码快照、提交号与哈希见[对比证据清单](C:/Users/86133/Documents/ChatGPT/beyound/artifacts/upstream_punch_audit_20261027/task_comparison_manifest.json)。
