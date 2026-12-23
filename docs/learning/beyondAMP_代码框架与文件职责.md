# beyondAMP 代码框架与文件职责：谁调用谁，为谁服务

这份文档以当前服务器上的 **G1Punch / IsaacLab / AMPBasic** 为完整主线，说明关键文件负责什么、谁调用它、它向哪一部分提供功能，再给其他任务、后端和依赖的导航。它是项目阅读地图，可以与 [amp_ppo 细致讲解](C:/Users/86133/Documents/ChatGPT/beyound/amp_ppo_细致讲解_Python与算法.md) 配合使用。

项目根目录：`/home/xiaoji/WMZ/beyondAMP`。本文路径均相对于这个根目录；除带链接的本地文档/源码快照外，表格中的路径用于在服务器项目内定位。

依据 2026-10-11 只读核对的源码、配置、目录记录与数据元信息。没有启动训练或仿真。本次核对了主线的具体实现，其他任务与第三方组件给出导航，不将“目录存在”当作“主线必然使用”。

## 1. 先把整个项目看成六个配合工作的部分

| 部分 | 主要目录 | 回答的问题 | 向谁提供什么 |
|---|---|---|---|
| 启动入口 | `scripts/factoryIsaac/` | 运行哪个任务，怎样开始训练/播放？ | 创建环境与 runner，启动流程 |
| 任务定义 | `source/amp_tasks/amp_tasks/` | 机器人要做什么，看什么，做得怎样算好/失败？ | 给 IsaacLab 提供任务配置和 MDP 函数 |
| 机器人与场景资产 | `source/robotlib/`、`data/assets/` | 机器人长什么样，关节/执行器如何配置？ | 给环境提供机器人配置与物理资产 |
| AMP 数据与接口 | `source/beyondAMP/beyondAMP/` | 专家动作怎样读，运动特征怎样算，环境怎样接训练器？ | 给 runner/算法提供统一接口、特征与专家 batch |
| 网络与训练算法 | `source/rsl_rl_amp/rsl_rl_amp/` | 怎样选动作、估值、评分、存数据、更新网络？ | 完成策略与判别器训练，提供推理策略 |
| 数据、结果与使用资料 | `data/demo/`、`logs/`、README、使用说明 | 输入示范在哪里，输出模型和日志在哪里？ | 提供实验输入、结果和复现记录 |

这些部分并不是按表格顺序各执行一次。入口创建对象后，环境交互、AMP 奖励和算法更新会在训练循环里反复配合。

## 2. 目录树：把文件先放到正确的位置

下面展示主线关键文件和其他模块入口，不是把所有文件无区别列出来。

```text
beyondAMP/
├─ scripts/
│  ├─ factoryIsaac/
│  │  ├─ train.py                       训练入口
│  │  ├─ play.py                        加载模型并播放
│  │  ├─ evaluate_punch.py              拳击任务定量评估
│  │  └─ argtool.py                     参数/配置/包装器辅助函数
│  ├─ factoryMjlab/train.py             mjlab 后端的训练入口
│  └─ setup_ext.sh                      下载依赖资产、安装本地 Python 包
│
├─ source/
│  ├─ amp_tasks/
│  │  ├─ setup.py                       这个 Python 包的安装描述
│  │  └─ amp_tasks/
│  │     ├─ __init__.py                 导入子包，触发任务注册
│  │     ├─ amp_task_demo_data_cfg.py    各任务示范动作文件的位置
│  │     ├─ others/
│  │     │  ├─ amp_env_cfg.py            通用 AMP 环境配置
│  │     │  ├─ g1_punch_hit/
│  │     │  │  ├─ __init__.py            G1Punch task ID 与配置绑定
│  │     │  │  ├─ g1_punch_amp_only_env_cfg.py
│  │     │  │  │                       拳击任务的环境配置
│  │     │  │  ├─ agents/
│  │     │  │  │  ├─ amp_ppo_cfg.py      此任务的 AMP 训练配置
│  │     │  │  │  ├─ base_ppo_cfg.py     此任务的 PPO 对照配置
│  │     │  │  │  └─ general.py          实验名称等公共配置
│  │     │  │  └─ mdp/
│  │     │  │     ├─ commands.py         目标与时间命令
│  │     │  │     ├─ rewards.py          拳击任务奖励函数
│  │     │  │     └─ terminations.py     候选终止判据
│  │     │  └─ g1_punch_amp_only/         另一个拳击分支，不能与 hit 混淆
│  │     ├─ velocity/                    速度任务及机器人变体
│  │     └─ tracking/                    动作跟踪任务
│  │
│  ├─ beyondAMP/
│  │  └─ beyondAMP/
│  │     ├─ isaaclab/rsl_rl/
│  │     │  ├─ vecenv_wrapper.py         IsaacLab → RL 基础接口转换
│  │     │  ├─ amp_wrapper.py            在基础接口上接入 AMP 与专家数据
│  │     │  ├─ exporter.py               导出推理模型
│  │     │  └─ configs/
│  │     │     ├─ rl_cfg.py              RL 配置类模板
│  │     │     └─ amp_cfg.py             AMP 配置类模板
│  │     ├─ motion/
│  │     │  ├─ motion_dataset.py         专家运动读取、特征与转移构建
│  │     │  ├─ weighted_motion_dataset.py 按转移权重采样专家数据
│  │     │  ├─ motion_transition.py      运动转移数据结构定义
│  │     │  └─ utils/math.py             数据侧的旋转等数学运算
│  │     ├─ obs_groups/
│  │     │  ├─ amp_obs_base.py           基础 AMP 特征分组
│  │     │  ├─ amp_obs_body.py           更多 body 运动特征分组
│  │     │  └─ amp_obs_anchor.py         anchor 特征分组
│  │     ├─ mdp/
│  │     │  ├─ __init__.py               汇总 IsaacLab 与项目 MDP 函数
│  │     │  ├─ observations.py           项目补充的观测计算函数
│  │     │  └─ events.py                 项目补充的 reset/随机化函数
│  │     ├─ modules/amp_discriminator.py  同名另一份判别器实现
│  │     └─ mjlab/                       mjlab 的接口/观测/配置适配
│  │
│  ├─ rsl_rl_amp/
│  │  └─ rsl_rl_amp/
│  │     ├─ runners/
│  │     │  ├─ amp_on_policy_runner.py   AMP 训练总循环
│  │     │  └─ on_policy_runner.py       普通 PPO 的训练流程
│  │     ├─ algorithms/
│  │     │  ├─ ppo.py                   普通 PPO 实现
│  │     │  └─ amp_ppo/
│  │     │     ├─ amp_ppo.py             你正在学的基础 AMP+PPO 算法
│  │     │     └─ amp_ppo_weighted.py     专家重评分/重采样扩展
│  │     ├─ modules/
│  │     │  ├─ actor_critic.py           actor、critic 与动作分布
│  │     │  ├─ actor_critic_recurrent.py  RNN 网络分支
│  │     │  └─ amp_discriminator.py      当前 AMP runner 使用的判别器
│  │     ├─ storage/
│  │     │  ├─ rollout_storage.py        PPO 数据、GAE、mini-batch
│  │     │  └─ replay_buffer.py          机器人 AMP 特征转移缓存
│  │     ├─ env/vec_env.py               算法需要的环境接口约定
│  │     └─ utils/utils.py               AMP normalizer 等通用工具
│  │
│  ├─ robotlib/robotlib/
│  │  ├─ beyondMimic/robots/g1.py        G1 资产、执行器、动作 scale
│  │  └─ robot_keys/g1_29d.py            关键 body 名称与 anchor 名称
│  └─ third_party/                      额外依赖组件
│
├─ data/
│  ├─ demo/punch/punch.npz               当前拳击专家动作
│  └─ assets/                           机器人/场景资源
├─ logs/rsl_rl/g1_punch_hit/             模型、配置、日志、视频等
├─ start_formal_train_2048.sh            服务器正式训练启动脚本
├─ BEYONDAMP_SERVER_USAGE.md             这台服务器的环境与操作说明
├─ README.md / README_cn.md              项目介绍与通用使用说明
└─ docs/                                仓库文档，引用内容需对照当前代码
```

### 为什么目录里出现两层同名包

以 `source/rsl_rl_amp/rsl_rl_amp/` 为例：外层通常是安装项目目录，包含 `setup.py`；内层才是 Python 导入的包目录。

```python
from rsl_rl_amp.algorithms import AMPPPO
```

这个 import 指向安装后的内层包。editable 安装会把 import 关联到源码位置；仍需核对实际模块的 `__file__`，避免读的是一份源码，运行的是另一份安装包。

## 3. 入口文件：把东西组装起来并启动

| 文件 | 具体负责什么 | 谁调用它 | 为谁服务 |
|---|---|---|---|
| `scripts/factoryIsaac/train.py` | 启动 Isaac Sim；加载任务/训练配置；创建环境；包装环境；创建 runner；调用 learn；保存配置 | 用户通过命令行/启动脚本执行 | 整个训练流程 |
| `scripts/factoryIsaac/argtool.py` | CLI 辅助、注册表读取、配置覆盖、实验目录、prepare_wrapper、pickle 保存 | train/play/evaluate 等入口 | 减少入口间重复的配置与组装逻辑 |
| `scripts/factoryIsaac/play.py` | 读取 checkpoint 与配置，创建环境/runner，取得推理策略，执行播放/录制与导出相关流程 | 用户执行 | 观察已训练策略的行为 |
| `scripts/factoryIsaac/evaluate_punch.py` | 加载策略，批量运行 episode，统计运动学命中、提前终止、距离/速度等并写 JSON | 用户执行 | 定量评估拳击表现 |
| `start_formal_train_2048.sh` | 设置服务器环境变量与启动参数，启动 2048 环境正式训练 | 用户执行 shell 脚本 | 启动训练，不是实现 PPO 算法 |
| `BEYONDAMP_SERVER_USAGE.md` | 记录 conda 环境、IsaacLab 启动器、tmux、播放和评估操作 | 人阅读 | 复现这台服务器上的运行方式 |

`train.py` 里 `runner.learn(...)` 是控制权进入训练循环的地方。启动脚本只帮你调用它，不是训练循环本身。

`play.py` 和 `evaluate_punch.py` 都运行策略，但目的不同：前者帮助看动作，后者按照明确定义统计指标。一个成功视频不代表命中率稳定。

## 4. 注册与两类配置：决定“跑哪个任务”和“怎么训练”

### 4.1 任务名称怎样找到代码

主线 task ID：

```text
beyondAMP-PunchHitTask-G1-AMPBasic
```

绑定发生在 `source/amp_tasks/amp_tasks/others/g1_punch_hit/__init__.py`。它通过 `gym.register()` 将名字关联到：

```text
环境执行类：isaaclab.envs:ManagerBasedRLEnv
env_cfg_entry_point：G1FlatEnvCfg
rsl_rl_cfg_entry_point：G1FlatAMPRunnerCfg
```

`source/amp_tasks/amp_tasks/__init__.py` 使用 `import_packages(...)` 导入任务子包，所以入口中的 `import amp_tasks` 虽然看起来没有接收返回值，却会触发这些注册代码。Python import 会执行模块顶层语句，不只是“声明以后可能用这个名字”。

### 4.2 env_cfg 与 agent_cfg 分工

| 配置类别 | 主要文件 | 配置什么 | 被谁消费 |
|---|---|---|---|
| 通用环境配置 | `others/amp_env_cfg.py` | 场景、动作、三类观测、通用奖励、reset/随机化、终止、dt/decimation | IsaacLab 创建和运行环境 |
| 具体拳击环境配置 | `g1_punch_hit/g1_punch_amp_only_env_cfg.py` | 选 G1 机器人、punch command、拳击奖励、观测扩展、具体 reset 覆盖 | 同一个 IsaacLab 环境 |
| 通用 RL 配置模板 | `beyondAMP/.../configs/rl_cfg.py` | actor/critic、PPO、runner 的字段与默认值 | 任务训练配置继承，然后由 runner/algorithm 读取 |
| 通用 AMP 配置模板 | `beyondAMP/.../configs/amp_cfg.py` | AMP runner、判别器、专家数据、AMP/weighted algorithm 配置字段 | 任务 AMP 配置继承 |
| 具体 AMP 训练配置 | `g1_punch_hit/agents/amp_ppo_cfg.py` | 网络层、采样步数、PPO 超参数、专家文件/特征、判别器、奖励混合、重评分周期 | wrapper、runner、algorithm |
| PPO 对照配置 | `g1_punch_hit/agents/base_ppo_cfg.py` | 普通 PPO 网络与训练参数 | PPO 对照分支 |
| 公共实验配置 | `g1_punch_hit/agents/general.py` | 当前的 experiment_name | AMP/PPO 配置与日志路径组装 |
| 示范文件路径 | `amp_task_demo_data_cfg.py` | `file_punch` 等数据位置 | 任务训练配置引用，loader 真正读文件 |

表中缩短的文件路径分别位于上面的目录树中。

### 4.3 配置与实现的区别

例子：`amp_ppo_cfg.py` 设置 `num_learning_epochs=5`、`num_mini_batches=4`；`amp_ppo.py` 读取这些值并执行更新循环。

配置回答“这次选什么、设多少”，实现回答“这些数值如何被使用”。仅看到配置字段存在，不代表每个 runner 都实现了该字段，需追到实际读取位置。

当前 AMPBasic task 名称中的 Basic 描述配置分支，不表示算法一定是基础 `AMPPPO`：目前 `algorithm.class_name` 实际为 `AMPPPOWeighted`。

## 5. 任务环境：定义机器人面对的问题

目录：`source/amp_tasks/amp_tasks/others/g1_punch_hit/`，以及它继承的通用 `others/amp_env_cfg.py`。

### 5.1 环境配置把多个组件接到 IsaacLab managers

```text
G1FlatEnvCfg
├─ scene.robot       → robotlib 的 G1 机器人配置
├─ commands          → mdp/commands.py 的命令类
├─ observations      → IsaacLab/项目的观测函数与 AMP obs group
├─ actions           → IsaacLab 的关节位置 action 配置
├─ rewards           → 通用奖励 + mdp/rewards.py 的拳击奖励
├─ terminations      → 当前继承的超时/失败条件
├─ events            → reset 与随机化函数
└─ sim/decimation    → 物理步、控制步和其他仿真参数
```

配置类负责组合这些组件；真正每步调用它们的是 IsaacLab 的 manager/env 框架。项目主线不是自己写一个完整 `G1PunchEnv.step()` 再手工调用所有函数。

### 5.2 MDP 文件分别服务哪一项

| 文件/组件 | 做什么 | 由谁调用 | 给谁什么结果 |
|---|---|---|---|
| `g1_punch_hit/mdp/commands.py` | 采样拳击目标，维护命令的坐标表示、时窗、进度和运动学命中标志 | command manager；奖励/评估函数读取命令对象 | 给 policy/critic 提供目标信息，给奖励/评估提供状态 |
| `g1_punch_hit/mdp/rewards.py` | 计算目标距离、朝目标手部速度、时窗内速度、动作结束后稳定性等 | reward manager 依据 env cfg 调用 | 给环境提供 task reward 的各项值 |
| `g1_punch_hit/mdp/terminations.py` | 定义候选命中终止函数 `hit_target` | 只有注册成 termination term 才会被执行 | 提供潜在 episode 终止判据 |
| 通用 `amp_env_cfg.py` 的 observation 配置 | 定义 projected gravity、base velocity、relative joint state、last action、AMP 分组 | observation manager | 向 wrapper 提供 policy/critic/amp 观测 |
| 通用 `amp_env_cfg.py` 的 reward 配置 | 定义 alive、action rate、joint limit、undesired contacts 等 | reward manager | 构成通用 task reward |
| 通用 `amp_env_cfg.py` 的 termination 配置 | timeout、torso contact、base height、bad orientation | termination manager | terminated/truncated/done |
| `beyondAMP/mdp/events.py` 与 IsaacLab event 函数 | reset 到状态/动作数据，或随机化物理参数等 | event manager 按 startup/reset/interval 阶段调用 | 改变机器人/环境初始状态或参数 |

**函数存在不等于任务在使用它。** 当前 G1Punch 没把 `mdp/terminations.py` 的 `hit_target` 注册成 termination，仍继承通用的时间/失败终止。当前子类还关闭了基类的专家状态 reset，改为随机 base/joint reset。

commands 不是 action：前者描述“任务要你做什么”，后者是 actor 对关节发出的控制量。目标位置和关节目标位置不能混为同一个向量。

### 5.3 哪部分来自 IsaacLab

主线底层 `ManagerBasedRLEnv` 来自外部 IsaacLab：服务器上位于 `/home/isaac/IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py`。

它消费环境配置，负责 action 处理、物理仿真、奖励/终止、自动 reset、命令与观测计算。具体 control step 里通常会执行多个 physics step；当前配置 `sim.dt=0.005`、`decimation=4`，对应 200 Hz 物理与 50 Hz policy 控制。

因此想理解“机器人每一步究竟怎样运动”，需要连起来看：

```text
actor_critic.py：产生 action 数值
  → amp_env_cfg.py：选择 JointPositionActionCfg
  → G1Punch env cfg：设置每个关节的 action scale
  → robotlib g1.py：提供执行器 stiffness/damping/limits
  → IsaacLab action manager 与仿真器：执行真实的物理步
```

## 6. 机器人文件与动作数据：两个不同的输入来源

| 文件/目录 | 内容 | 服务对象 |
|---|---|---|
| `source/robotlib/robotlib/beyondMimic/robots/g1.py` | G1 资产配置、默认姿态、隐式执行器、刚体设置、`G1_ACTION_SCALE` | 环境创建和 action 配置 |
| `source/robotlib/robotlib/robot_keys/g1_29d.py` | 关键 body 名称列表、anchor 名称（当前为 torso_link） | motion dataset 和选择 body/anchor 的特征配置 |
| `data/assets/` | USD/URDF 等机器人、碰撞、场景或依赖资源 | 仿真器加载物理与可视模型 |
| `data/demo/punch/punch.npz` | 专家运动帧：fps、关节/body 状态等 | MotionDataset/WeightedMotionDataset |

机器人资产决定仿真中“机器人是什么”；专家数据展示“希望运动像什么”。专家动作文件不会替代机器人物理模型，机器人配置也不包含整段拳击示范。

当前专家数据为 50 fps、773 帧，joint_pos/joint_vel 各 `[773,29]`。它提供运动状态，当前 AMP 不需要在这里给 actor 提供逐动作标签做行为克隆。

## 7. wrapper：让环境输出符合训练器的接口

目录：`source/beyondAMP/beyondAMP/isaaclab/rsl_rl/`。

| 文件 | 负责什么 | 谁创建/调用它 | 主要服务谁 |
|---|---|---|---|
| `vecenv_wrapper.py` | 基础环境适配：环境数、动作/观测维度、reset/step、critic 观测、episode 信息等 | AMPEnvWrapper 继承它；普通 RL 路径也可使用其接口 | 让 RL runner 能按约定访问 IsaacLab |
| `amp_wrapper.py` | 增加 AMP 观测访问、motion_dataset 接入、AMP step 返回项、关节限位访问 | argtool.prepare_wrapper 创建；runner 采样时调用 | AMP runner 与算法 |
| `rsl_rl_amp/env/vec_env.py` | 定义 RL 算法期待的环境接口约定 | runner 用其类型/接口来组织代码 | 统一算法访问方式，不是仿真器实现 |

wrapper 就像接口转换器：IsaacLab 原始 step 返回 observation dict、reward、terminated、truncated、extras；训练器想要 policy/critic tensor、合并后的 done 和 AMP 额外信息。wrapper 把这些结构接起来。

```text
IsaacLab 环境
  obs_dict = {policy:..., critic:..., amp:...}
  reward、terminated、truncated、extras
       ↓ AMPEnvWrapper
AMP runner 能使用的 obs/critic/AMP getter 与 step 返回结构
```

当前 wrapper 收到数据集配置时会创建 `WeightedMotionDataset`，保存到 `env.motion_dataset`；runner 随后直接取得这个对象，不会再加载一份独立专家数据。

这里还有 terminal/reset 特征语义需要核查：当前 wrapper 的所谓 terminal AMP state 来自 env.step 返回的 obs，而当前 IsaacLab 返回观测在 reset 后计算。这个问题说明 wrapper 不是只改几个变量名，接口时间语义同样重要。

## 8. AMP 特征文件与专家 loader：必须成对理解

### 8.1 仿真侧：obs_groups 与 mdp.observations

目录：`source/beyondAMP/beyondAMP/obs_groups/`。

| 文件 | 定义什么 | 服务谁 |
|---|---|---|
| `amp_obs_base.py` | AMP 基础配置，Basic 的 joint_pos/joint_vel，Classic 等扩展；可调整 body 选择 | 环境 observation manager；同时给专家配置提供 term 名称列表 |
| `amp_obs_body.py` | body 姿态、位置、线/角速度等 Soft/Hard 特征组合 | 选用相应特征的任务；当前 G1Punch Basic 没有启用这些组合 |
| `amp_obs_anchor.py` | anchor position/orientation/velocity 等组合 | 使用 anchor 特征的任务；当前 Basic 主线不是这套组合 |
| `beyondAMP/mdp/observations.py` | 具体从机器人仿真状态计算 body/anchor 观测的函数 | 上面 obs group 的 ObsTerm；其他任务观测也可调用 |
| `beyondAMP/mdp/__init__.py` | 汇总外部 IsaacLab 与本项目 mdp 函数 | 环境与 obs group 的 `import beyondAMP.mdp as mdp` |

obs group 像一份特征菜单，observation 函数则负责计算菜单中某一道特征。很多 joint/base 观测仍复用 IsaacLab 的实现，不能以为所有观测函数都写在本项目。

### 8.2 专家侧：motion dataset

目录：`source/beyondAMP/beyondAMP/motion/`。

| 文件 | 具体负责什么 | 被谁使用 |
|---|---|---|
| `motion_dataset.py` | 读取 .npz；拼接 motion；按配置选择特征；构建不跨 motion 边界的相邻索引；输出 expert batch | wrapper 创建；算法更新时取 batch；weighted 数据集继承 |
| `weighted_motion_dataset.py` | 为每个专家转移维护采样权重，归一化并通过 multinomial 采样 | wrapper 创建；AMPPPOWeighted 更新权重；AMPPPO 取 batch |
| `motion_transition.py` | 定义含 joint/body 状态对的 dataclass 数据结构 | 提供运动转移描述；当前主要训练 batch 实际由 build_transition 输出两个 tensor，不能把它误当作训练主循环 |
| `motion/utils/math.py` | 数据侧坐标变换等数学工具 | MotionDataset 的特征属性计算 |

当前 loader 用文件 `t` 与 `t+1` 构造转移，记录 fps 但不自动把任意 fps 重采样成控制频率。当前 punch 的 50 fps 与控制 50 Hz 匹配；换数据时需要重新检查。

### 8.3 两条特征链最终必须对齐

```text
仿真机器人状态
  → observation 函数
  → amp_obs_base/body/anchor 配置的特征组合
  → z_policy [B,F]

专家 .npz
  → motion_dataset 读取
  → 按 amp_obs_terms 构建对应特征组合
  → z_expert [B,F]

两者各自拼接 (当前特征, 下一特征)
  → discriminator 比较两类运动转移
```

配置中的 term 名称相同、shape 相同，还不足以证明对齐。还要核对关节/body 排列、单位、相对默认姿态、坐标系和时间间隔。

## 9. RL/AMP 训练模块：流程、网络、算法、存储分工

目录：`source/rsl_rl_amp/rsl_rl_amp/`。

### 9.1 runner：决定什么时候做什么

| 文件 | 负责什么 | 谁调用它 | 服务什么 |
|---|---|---|---|
| `runners/amp_on_policy_runner.py` | 创建网络、判别器、normalizer、算法；组织采样、AMP reward、returns、update、日志、save/load | train.py 创建对象后调用 learn；play/evaluate 使用 load 与 inference policy | 完整 AMP 训练/推理组织 |
| `runners/on_policy_runner.py` | 普通 PPO 的训练组织与模型加载 | 非 AMP runner 配置/普通 PPO 分支 | PPO 对照，不是当前 AMPBasic 的训练主循环 |

runner 像循环调度者，但不是进程调度器。你之前问的 `act → process_env_step → compute_returns → update` 都由它安排，中间还有 env.step 和 reward prediction。

### 9.2 modules：神经网络长什么样

| 文件 | 负责什么 | 谁使用它 |
|---|---|---|
| `modules/actor_critic.py` | actor MLP、critic MLP、Normal 动作分布、log_prob、entropy、推理均值 | runner 创建；算法采样和更新时调用 |
| `modules/actor_critic_recurrent.py` | 带 hidden state 的循环网络版本 | 选择 recurrent policy 的配置；当前 G1Punch MLP 主线未选用 |
| `modules/amp_discriminator.py` | 判别器网络 forward、gradient penalty、AMP reward 和任务 reward 混合 | AMP runner 创建/预测奖励；AMPPPO 训练判别器 |

**同名文件陷阱：**`source/beyondAMP/beyondAMP/modules/amp_discriminator.py` 也存在，但当前 runner 明确导入 `rsl_rl_amp.modules.amp_discriminator`。当前这一条主线应优先读后者；不能默认二者接口和返回值完全一致。

### 9.3 algorithms：损失与更新怎样算

| 文件 | 负责什么 | 谁使用它 |
|---|---|---|
| `algorithms/amp_ppo/amp_ppo.py` | act 暂存信息、环境反馈入 buffer、returns 调用、PPO/AMP loss、反传、optimizer 更新 | runner；weighted 子类复用 |
| `algorithms/amp_ppo/amp_ppo_weighted.py` | 在基础 update 后按周期重评分专家转移、更新采样权重 | 当前 G1Punch agent 配置选择该类 |
| `algorithms/ppo.py` | 普通 PPO 算法 | 普通 PPO runner/对照任务 |

因此三者分工是：runner 负责时序；modules 负责网络前向和相关网络计算；algorithm 负责数据组织、训练目标和参数优化。并不是一个文件包办训练的一切。

### 9.4 storage 与 utils：保存数据、算训练目标

| 文件 | 保存/计算什么 | 服务谁 |
|---|---|---|
| `storage/rollout_storage.py` | 本轮 obs/action/reward/done/value/old log_prob 等；GAE、returns、advantages；PPO mini-batch | AMPPPO/PPO 的 actor/critic 更新 |
| `storage/replay_buffer.py` | 多轮机器人 AMP `(z_t,z_next)`，容量满后环形覆盖，随机 batch | 判别器的 policy 类训练样本 |
| `utils/utils.py` | RunningMeanStd、Normalizer、轨迹/数学等工具 | runner/AMPPPO 的 AMP 特征预处理，以及其他算法工具调用 |

PPO rollout 与 AMP replay 是两种不同用途的存储。专家动作保存在 MotionDataset 中，不是自动塞进 PPO rollout。

### 9.5 启动时：谁创建谁

这一阶段在进入训练循环前执行，通常一次启动只执行一次。创建对象不等于开始更新网络。

```text
train.py
  ├─ make_cfgs()：取得任务名、env_cfg、agent_cfg
  │   └─ 注册文件 __init__.py：把任务名关联到两类配置
  ├─ gym.make(..., cfg=env_cfg)
  │   └─ 创建 IsaacLab ManagerBasedRLEnv
  │       └─ 按 env_cfg 创建机器人、场景和各类 manager
  ├─ prepare_wrapper(..., agent_cfg)
  │   └─ 创建 AMPEnvWrapper，包住上面的环境
  │       └─ 创建 WeightedMotionDataset，读取专家动作
  ├─ 创建 AMPOnPolicyRunner(wrapper, agent_cfg, ...)
  │   ├─ 创建 ActorCritic
  │   ├─ 创建 AMPDiscriminator、AMP Normalizer
  │   └─ 创建 AMPPPOWeighted，保存到 runner.alg
  │       ├─ 接收前面创建的网络、normalizer 和专家 dataset
  │       └─ 创建 optimizer 与 rollout/replay 存储
  └─ runner.learn(...)：开始反复采样和更新
```

`runner.alg.actor_critic` 与 runner 创建的 ActorCritic 是同一个网络对象，不是另外复制了一套网络。算法的 optimizer 保存这些网络参数的引用，调用 `optimizer.step()` 时修改这些参数；下一轮采样便使用更新后的 actor。

### 9.6 训练时：这几个文件怎样一起完成一轮训练

```text
amp_on_policy_runner.py：开始一个 iteration
  │
  ├─ 重复 T=24 个控制步
  │  ├─ amp_ppo.py / act()
  │  │   └─ actor_critic.py：action、value、log_prob
  │  ├─ amp_wrapper.py / step()
  │  │   └─ IsaacLab：机器人执行动作，计算 task reward/done/obs
  │  ├─ amp_discriminator.py / predict_amp_reward()
  │  │   └─ 计算风格奖励并混合 task reward
  │  └─ amp_ppo.py / process_env_step()
  │      ├─ rollout_storage.py：保存 PPO transition
  │      └─ replay_buffer.py：保存 AMP transition
  │
  ├─ amp_ppo.py / compute_returns()
  │   └─ rollout_storage.py：GAE 和 critic target
  │
  ├─ amp_ppo_weighted.py / update()
  │   ├─ 父类 amp_ppo.py / update()
  │   │   ├─ rollout_storage：PPO batch
  │   │   ├─ replay_buffer：policy AMP batch
  │   │   ├─ motion_dataset/weighted dataset：expert batch
  │   │   ├─ actor_critic/discriminator：前向与 loss
  │   │   └─ backward + Adam.step：更新网络
  │   └─ 若到重评分周期：更新专家转移采样权重
  │
  └─ runner：记录日志、按间隔保存 checkpoint
```

24 次 act 是各自对 N 个环境进行批量前向，24 步共取得 `24*N` 条 PPO 数据；一次 update 内当前 5 epochs×4 mini-batches，通常执行 20 次 optimizer.step。episode 的结束并不要求与 iteration 边界重合。

## 10. 可视化：主线中的组件关系

```mermaid
flowchart TD
    T[train.py + argtool.py] --> REG[任务注册 __init__.py]
    REG --> EC[环境配置 env_cfg]
    REG --> AC[训练配置 agent_cfg]
    EC --> ENV[IsaacLab 环境]
    ROB[robotlib + assets] --> ENV
    MDP[commands / rewards / terminations / events] --> ENV
    OBS[obs_groups + observation 函数] --> ENV
    ENV --> W[AMPEnvWrapper]
    DATA[npz + MotionDataset] --> W
    W --> R[AMPOnPolicyRunner]
    AC --> W
    AC --> R
    R --> ALG[AMPPPOWeighted / AMPPPO]
    R --> NET[ActorCritic]
    R --> DISC[AMPDiscriminator]
    ALG --> NET
    ALG --> DISC
    ALG --> BUF[rollout / replay]
    DATA --> ALG
    NET --> ACT[action]
    ACT --> ENV
    W --> AMP[机器人 AMP 特征]
    AMP --> DISC
    DISC --> REW[AMP reward + task reward]
    REW --> BUF
    R --> CK[checkpoint 与日志]
    CK --> PLAY[play / evaluate]
```

箭头表达组件依赖或数据交付；不是要求按从上到下各执行一次。上节的循环图才表达一轮训练的调用时序。

## 11. 播放、评估与模型导出服务哪一步

```text
训练后的 checkpoint
  ├─ play.py
  │   └─ 建环境 → 建 runner → load → inference policy → 环境执行/显示/录制
  ├─ evaluate_punch.py
  │   └─ 建环境 → load → 跑多次任务 → 指标 JSON
  └─ exporter.py（由播放/相关流程调用）
      └─ 把推理策略导出成 JIT/ONNX 等文件
```

`exporter.py` 位于 `source/beyondAMP/beyondAMP/isaaclab/rsl_rl/`。导出网络用于其他推理流程，不等于已经完成硬件部署或 sim-to-real。

`logs/rsl_rl/g1_punch_hit/<run>/` 常包含 `model_*.pt`、TensorBoard 日志、`params/env.yaml`、`params/agent.yaml`、args 与 pickle 快照，以及录制视频等。具体文件随入口参数和运行结果生成。

这里的 checkpoint 保存了 actor/critic、discriminator、optimizer、AMP normalizer 等；精确恢复整个训练状态还需要核对 iteration、replay 和专家采样权重等，不能只凭能 load 就宣布完全等价地续训。

## 12. 其他任务与后端放在哪里

| 分支 | 位置/入口 | 与当前主线关系 | 阅读时要确认 |
|---|---|---|---|
| 另一个拳击分支 | `amp_tasks/others/g1_punch_amp_only/` | 有自己的注册、环境与 agent 配置 | task ID，是否为当前启动的分支 |
| 速度任务 | `amp_tasks/velocity/` | 定义速度命令、机器人/数据变体，复用部分 AMP/RL 组件 | 当前 robot 子目录、env/agent 注册关系 |
| 动作跟踪任务 | `amp_tasks/tracking/` | 有自己的跟踪环境和机器人配置 | 跟踪目标、观测、reward 与 AMP 组合方式 |
| mjlab 后端 | `scripts/factoryMjlab/train.py`、`beyondAMP/mjlab/` | 使用 mjlab 创建仿真环境，通过对应 AMP wrapper 复用 AMPOnPolicyRunner | 入口导入 `amp_tasks_mjlab` 并使用 mjlab registry；不是直接复用 IsaacLab task ID |
| RNN 网络 | `rsl_rl_amp/modules/actor_critic_recurrent.py` | 可替换网络分支 | 配置是否选择该类，以及 buffer/mask/hidden state |
| 其他 algorithm/storage 文件 | `rsl_rl_amp/algorithms/`、`storage/` | 候选或其他实验分支 | 实际 import 和 class_name；主线未选中的不用第一轮展开 |
| 第三方组件 | `source/third_party/beyondMimic`、`sim2simlib` 等 | setup 脚本尝试安装的依赖/扩展 | 具体调用处、实际安装版本与运行流程 |

表中包内部的短路径相对于各自 Python 包根。mjlab 的完整任务包与第三方内部实现本次没有全部展开，不能仅依据安装列表推断它们承担每一步训练。

`scripts/setup_ext.sh` 会检查/克隆 assetslib、robotlib，并尝试 editable 安装 robotlib、rsl_rl_amp、amp_tasks、beyondAMP 与指定第三方目录。`setup.py` 是安装描述，不是 episode 执行逻辑。

## 13. 想理解或修改某件事，先找哪些文件

以下是定位指南，学习阶段先只读追踪；修改时应同时确认相关配置与实现，做单因素实验。

| 你的问题 | 先看这里 | 再追到这里 |
|---|---|---|
| 为什么启动的是这个任务？ | train.py 参数、argtool、任务 __init__.py | env/agent 注册类 |
| 机器人是什么型号、默认姿态怎样？ | G1Punch env cfg 的 scene.robot | robotlib g1.py、实际 USD |
| action 是什么含义？ | 通用 env cfg 的 actions 与任务 scale | IsaacLab action 实现、执行器配置 |
| actor 输入有哪些信息？ | env cfg 的 policy observation | 对应 observation 函数、wrapper、ActorCritic |
| critic 为何输入不同？ | critic observation 配置 | wrapper getter、runner 创建网络的维度 |
| 拳击目标怎样产生？ | mdp/commands.py | command cfg 与 policy 的 punch_command 观测 |
| 为什么这个行为有奖励？ | env cfg 的 reward terms/weights | mdp/rewards.py、通用奖励、IsaacLab reward manager |
| episode 为什么结束？ | env cfg 的 terminations | 各 term 的函数；不能只搜索一个未注册文件 |
| AMP reward 与 task reward 怎么混？ | agent amp 配置 | 实际导入的 amp_discriminator.py、runner 调用 |
| 专家动作从哪个文件来？ | amp_task_demo_data_cfg.py、agent amp_data | motion_dataset.py、文件元信息 |
| AMP 特征顺序是什么？ | obs group、amp_obs_terms | 仿真 observation 函数与 dataset.build_transition |
| 怎样计算 GAE？ | AMPPPO.compute_returns | rollout_storage.compute_returns |
| 哪些网络会被优化？ | AMPPPO 参数组和总 loss | ActorCritic/discriminator 前向与计算图 |
| 专家权重怎样影响训练？ | amp_ppo_weighted.py | weighted_motion_dataset.update_weights/sample_batch |
| 模型为何加载成功却表现不同？ | play/evaluate 的配置来源与 runner.load | 原训练 params、观测/动作定义、normalizer 与 reset |
| 命中率到底意味着什么？ | evaluate_punch.py 的 definition 与统计 | command.geom_hit/on_time_hit 的具体阈值 |

## 14. 初学 Python，怎样用这份地图读项目

你已经在学 `amp_ppo.py`，继续这个进度即可。建议为每个正在看的函数补五句话：

```text
这个函数定义在哪个文件？
谁会调用它，调用发生在训练的哪个阶段？
输入来自哪个对象/文件，shape 与含义是什么？
它计算或修改了什么，输出交给谁？
如果不执行这一步，后续哪部分就无法正确工作？
```

例如 `process_env_step()`：

```text
定义：amp_ppo.py。
调用者：amp_on_policy_runner.learn()，环境执行与 AMP reward 计算后。
输入：runner 传来的混合 reward、done、info 与 next AMP。
作用：补齐 PPO transition，写 PPO rollout 和 AMP replay。
服务：后续 GAE、PPO 更新与判别器训练。
```

先跟踪一个实际任务用到的对象和函数，再展开其他分支。`configclass`、继承、dict 解包、属性、generator 等 Python 写法，结合正在阅读的代码补齐；不需要先把所有第三方库读完才能理解主线。

## 15. 三份学习文档怎样配合

- [代码框架与文件职责](C:/Users/86133/Documents/ChatGPT/beyound/beyondAMP_代码框架与文件职责.md)：不清楚“在哪里、为谁服务”时查。
- [amp_ppo 细致讲解](C:/Users/86133/Documents/ChatGPT/beyound/amp_ppo_细致讲解_Python与算法.md)：不清楚具体语法、tensor 和算法计算时查。
- [完整学习方案](C:/Users/86133/Documents/ChatGPT/beyound/beyondAMP_完整学习方案.md)：安排阶段、实验与验收时查。

这三份文档依据当前已核对版本，今后源码或配置变化时应重新核对实际 import、task registry、配置覆盖与运行时数据。
