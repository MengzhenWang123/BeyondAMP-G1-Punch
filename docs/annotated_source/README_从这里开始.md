# beyondAMP 中文注释源码学习入口

这份学习版已经给你列出的三个主文件添加中文注释。代码来自本地 `beyondamp-source-20261011` 快照，保留项目原来的相对目录结构；本次没有连接或修改服务器上的工程。它是三个主文件的阅读副本，不是一个独立完整的可运行工程，也不能据此确认服务器当前版本与快照一致。

注释的顺序是“文件负责什么 → 函数整体任务 → 一段代码在做什么 → 具体语句的对象、数据和含义”。正文代码和原有注释保留，新增内容全是 `#` 注释。

## 三个文件从哪里开始读

| 文件 | 负责什么 | 推荐起点 |
|---|---|---|
| [train.py](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/scripts/factoryIsaac/train.py) | 启动仿真，加载配置，创建和包装环境，创建 runner，启动 learn | [main，注释版第 140 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/scripts/factoryIsaac/train.py:140) |
| [amp_on_policy_runner.py](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py) | 创建工具，组织采样、目标计算、更新、日志和保存 | [__init__，第 78 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py:78)，再看 [learn，第 200 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py:200) |
| [amp_ppo.py](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py) | 保存经历、算优势和回报目标、算损失并更新网络 | [__init__，第 53 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:53)，再沿下方调用顺序看 |

你已经学到 AMPPPO.update 的末尾，可以直接打开注释版巩固，再回到 runner 看谁调用这些方法。阅读 train 时，先从 main 看训练主线，再回头看前面的命令行和应用启动。

## 顺着一次训练轮次看调用关系

```text
train.py/main
  make_cfgs：取得环境配置和训练配置
  gym.make：创建仿真环境
  prepare_wrapper：包装为训练接口，准备专家运动数据
  func_runner(...)：创建 runner
    runner.__init__：创建 ActorCritic、AMPDiscriminator、Normalizer 和算法
  runner.learn(...)
    每个训练轮次 iteration：
      采样 T 个并行控制步，当前 G1 配置 T=24：
        AMPPPO.act：按当前观测选动作，暂存动作前的信息
        env.step：真正执行动作，取得任务奖励和新状态
        discriminator.predict_amp_reward：计算 AMP 奖励并混合任务奖励
        AMPPPO.process_env_step：补齐并保存这一个控制步的数据
      AMPPPO.compute_returns：计算这份 rollout 的优势与回报目标
      AMPPPO.update：当前 G1 配置通常 5 遍×4 小批=20 次参数更新
      runner.log / save：记录统计，按间隔保存已有参数
```

训练轮次是 runner 外层的一次组织工作。控制步是每个环境执行一次动作。采样片段 rollout 是每个环境采到的 T 步。回合 episode 是单个环境 reset 到 done；它可能在采样片段中途结束，也可能跨多个训练轮次。不要把这些词理解成固定的大小包含关系。

## AMPPPO 函数索引

| 函数 | 注释版跳转 | 看什么 |
|---|---|---|
| `__init__` | [第 53 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:53) | 参数含义、对象引用、两类存储、Adam 管理哪些参数 |
| `init_storage` | [第 178 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:178) | 分配 PPO 表，尚未采到真实数据 |
| `test_mode / train_mode` | [第 186 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:186) | 模式切换与学习的区别；原代码 test 调用的疑点 |
| `act` | [第 201 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:201) | 观测如何变成动作；保存旧 value、对数密度、均值和标准差 |
| `process_env_step` | [第 245 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:245) | 奖励复制、时间截断修正、前后 AMP 帧、临时记录入表 |
| `compute_returns` | [第 287 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:287) | rollout 末尾价值、GAE、critic 目标和优势标准化 |
| `update` | [第 304 行](C:/Users/86133/Documents/ChatGPT/beyound/中文注释源码/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py:304) | 12 个阶段：取批、前向、KL、PPO、critic、判别器、反传、Adam、统计等 |

## 注释里的数据形状怎么读

| 符号 | 意思 | 数字例子 |
|---|---|---|
| `N` | 并行环境数 | 2 个机器人环境同时采样 |
| `T` | 每环境本次采样步数 | 24 个控制步 |
| `O / C` | actor / critic 单帧观测维数 | 每个环境分别接收 O / C 个数字 |
| `A` | 动作向量维数 | 每个动作有 A 个控制数字 |
| `F` | 单帧 AMP 特征维数 | 一帧的关节位置、速度等数字总数 |
| `B` | 当前小批的记录数 | N=2、T=24、4 小批时 B=12 |

例如 `[N,F]` 是一张 N 行、F 列的数字表：一行对应一个环境当前帧，一列对应一种固定特征；`[T,N,F]` 多了控制步维度。判别器拼前后帧后输入 `[B,2F]`，不是把专家与机器人合成一行。

动作标准差 `actor_critic.std` 是可训练参数，控制随机动作分散程度；AMP 归一化器的 `mean/var/count` 是输入特征统计，用统计公式更新。两者都涉及“标准差”一词，但不是同一对象。

