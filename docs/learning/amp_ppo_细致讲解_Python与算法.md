# amp_ppo.py 细致讲解：函数总览 → 任务代码段 → 段内逐行分析

本文按源码顺序讲，每个函数先说明它什么时候被调用、整体要完成什么；函数内部再按“连续几行共同完成的一项任务”分段。每个代码段先展示完整代码，说明这一段的目的、输入来源、执行结果及下一段怎样接着用，再拆开讲每一行。遇到重要调用，就跳入被调用函数的实际实现，读完再回来。知识点跟着代码出现，最后串联完整训练过程。

例如 `update()` 不是只总讲一次后就从头逐行读：先看 actor 策略损失代码段，再看 critic 损失代码段，最后看参数更新代码段。先知道一段在解决什么问题，再看其中每一行怎样配合。每段附带的输入/输出说明和数字例子，都围绕这项任务。

内容依据 2026-10-11 读取的服务器源码整理。[打开 amp_ppo.py 原始快照](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py)。本文按函数名和代码段组织；代码若有增删，阅读时以代码段上下文为准。没有修改服务器代码，也没有运行机器人训练。

**先固定本文的时间单位，后面不单独使用含糊的“这一轮”：**

| 术语 | 本文固定含义 |
|---|---|
| 控制步（control step） | 一个环境调用一次 `env.step(actions)`；当前一次控制步内部还包含 4 个底层物理仿真步。 |
| 回合（episode） | 一个环境从 `reset` 开始，到它的 `done=True` 为止；不同并行环境的回合可以在不同控制步结束。 |
| rollout / 采样片段 | runner 在一次 `for i in range(num_steps_per_env)` 中收集的数据；当前每个环境连续采样 24 个控制步，所有环境合计 `num_envs×24` 条 transition。它不要求某个回合正好结束。 |
| iteration / 训练迭代 | runner 外层 `for it` 的一次完整循环：一次 rollout 采样（每环境 24 控制步）→ `compute_returns()` → `update()` → 日志。 |
| learning epoch / 学习遍 | 对同一个 rollout 数据表重新训练一次；当前 5 遍，不重新调用环境。 |
| mini-batch / 小批 | 一遍学习中从 rollout 表切出的一组数据；当前每遍 4 组。 |

因此本文后面写“当前 rollout”，都指“每环境 24 个控制步的采样片段”；写“当前 iteration”，才指“采样、算目标、更新、记日志的完整训练迭代”。

数字例子都用于教学。除明确说明实际配置外，为便于阅读，先假设只有 **2 个环境，每个机器人 3 个关节**。实际 G1 主线为 29 个关节。

你熟悉 C++，因此涉及 Python 对象、成员属性、类型标注和创建对象时，会配 C++ 类比。类比代码只说明对象关系，不是服务器项目的 C++ 实现。后续问答会补到对应源码行旁，避免必须翻聊天才能查到解释。

建议一次读一个“代码段”：先看完整代码和整体作用，再看段内逐行分析，不要求一口气读完整个文件。你已读过一半，可以从第 7 节 `update()` 中的 actor 策略损失段开始，遇到忘记的名字再回查它前面的数据来源。

| 阅读位置 | 源码位置 | 这部分做什么 |
|---|---|---|
| 第 1～2 节 | 导入语句与 `__init__()` 初始化代码段 | 引入工具，准备算法对象和存储 |
| 第 3 节 | rollout 存储与模式切换代码段 | 分配 PPO 存储，训练/测试模式 |
| 第 4 节 | `act()` 代码段 | 选动作并暂存信息 |
| 第 5 节 | `process_env_step()` 代码段 | 动作执行后补齐结果、存档 |
| 第 6 节 | `compute_returns()` 代码段 | 整理 critic 和 actor 的学习目标 |
| 第 7 节前半 | `update()` 取数据、重新预测和调整学习率 | `update()` 内部：取数据，重新预测，调整学习率 |
| 第 7 节中间 | `update()` 的 actor、critic 和 AMP 损失 | `update()` 内部：计算 actor、critic、AMP 损失 |
| 第 7 节后半 | `update()` 的总损失、参数更新和统计 | `update()` 内部：总损失、参数更新、统计和清理 |
| 最后总结 | 整体 | 中文总结、iteration/rollout/episode 例子和实现核查点 |

## 1. 从文件开头开始：这些名字从哪里来

**先看这几行整体在做什么：**开头导入语句把后面要用的 PyTorch 工具导入进来；项目导入语句导入项目自己的网络、存储和数据集类；类定义语句定义 `AMPPPO` 这个算法类以及一个类型提示。它们只是在准备名字和类的结构，还没有创建 actor、critic，也没有与环境交互。

### 代码段：导入 PyTorch：准备运算、网络与优化器工具

**先把这段代码连起来看：**

```python
import torch
import torch.nn as nn
import torch.optim as optim
```

**这段在做什么：**这三行让当前文件能使用 PyTorch 的数字运算、神经网络工具和参数更新工具。导入工具本身不会创建网络或开始训练。

**输入从哪里来：**已经安装的 torch 库。

**执行后得到什么：**torch、nn、optim 三个可以在本文件使用的名字。

**接到哪里：**下一段再导入项目自己的类。

**再逐行拆开：**

**这一行**

```python
import torch
```

`import` 是“导入”。把 PyTorch 这个工具库引入当前文件，后面才能写 `torch.exp()`、`torch.cat()` 等。它支持数字数组运算，也支持神经网络训练。

**这一行**

```python
import torch.nn as nn
```

`torch.nn` 提供神经网络相关工具；`as nn` 给它取一个短名字。后面的 `nn.utils.clip_grad_norm_()` 就是从这里来的。这里还没有创建网络。

**这一行**

```python
import torch.optim as optim
```

`torch.optim` 提供参数更新工具，取别名 `optim`。后面通过 `optim.Adam(...)` 创建优化器。先记住：优化器是修改网络参数的工具。

### 代码段：导入项目类：准备网络、存储与专家数据的定义

**先把这段代码连起来看：**

```python
from rsl_rl_amp.modules import ActorCritic
from rsl_rl_amp.storage import RolloutStorage
from rsl_rl_amp.storage.replay_buffer import ReplayBuffer
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator
from beyondAMP.motion.motion_dataset import MotionDataset
```

**这段在做什么：**这些名字分别负责选动作、保存经历、判断运动像不像示范、提供专家运动数据。这里只引入类的定义，还没有创建它们的对象。

**输入从哪里来：**项目其他 Python 文件中定义的类。

**执行后得到什么：**ActorCritic、RolloutStorage、ReplayBuffer、AMPDiscriminator、MotionDataset。

**接到哪里：**有了这些类名，下面才能定义和初始化 AMPPPO。

**再逐行拆开：**

**这一行**

```python
from rsl_rl_amp.modules import ActorCritic
```

从另一个模块导入 `ActorCritic` 类。这个类里面包含 actor 和 critic 两个网络：actor 选动作，critic 估计后续收益。导入类，不等于创建网络对象。

**这一行**

```python
from rsl_rl_amp.storage import RolloutStorage
```

导入 `RolloutStorage` 类。它负责保存当前 rollout（每环境 24 个控制步）的观测、动作、奖励等经历。后面会跳进去看它究竟存了什么。

**这一行**

```python
from rsl_rl_amp.storage.replay_buffer import ReplayBuffer
```

导入 `ReplayBuffer` 类。这里用它保存机器人运动特征，给运动判别器训练时抽取。

**这一行**

```python
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator
```

导入运动判别器类。注意当前用的是 `rsl_rl_amp/modules/amp_discriminator.py`，项目其他目录还有同名文件。

**这一行**

```python
from beyondAMP.motion.motion_dataset import MotionDataset
```

导入专家运动数据集类。专家数据来自示范文件，不是机器人当前 rollout 自己采出来的数据。

### 代码段：定义 AMPPPO 类，并提示成员的类型

**先把这段代码连起来看：**

```python
class AMPPPO:
    actor_critic: ActorCritic
```

**这段在做什么：**规定算法对象的名字，并标明 actor_critic 成员预期保存 ActorCritic 对象。

**输入从哪里来：**前面导入的 ActorCritic 类。

**执行后得到什么：**AMPPPO 类的外壳和一个类型提示；没有网络数据产生。

**接到哪里：**下面的 __init__ 才准备算法对象内部的成员。

**再逐行拆开：**

**这一行**

```python
class AMPPPO:
```

`class` 是定义类，可以先理解为“规定这类对象有哪些属性和方法”。这里定义的是 AMP 与 PPO 训练的算法对象。

代码名第一次出现，顺便解释：**AMP 全称是 Adversarial Motion Priors，中文可叫“对抗式运动先验”**，是整套运动模仿方法的名称；PPO 是更新策略的算法；`AMPPPO` 是项目中把 PPO 更新与 AMP 判别器训练接起来的类。AMP 方法中会有 AMP 特征、AMP 奖励、判别器等不同组成部分。

**这一行**

```python
    actor_critic: ActorCritic
```

`属性名: 类型` 是类型标注：提醒读者这个属性预期是 `ActorCritic` 对象。这行不会创建网络，也不会调用网络。

**本节小结：**这些行只是导入工具并定义算法类，还没有让机器人动，也没有开始学习。

## 2. __init__：创建算法对象，准备训练工具

**函数总览：**runner 创建 `AMPPPO` 对象时会进入 `__init__`。这一段不执行一次 iteration（rollout、目标计算和参数更新），而是把训练所需的网络、专家数据、归一化器和两种临时/长期存储接进来，创建 Adam 优化器，并把 PPO 超参数保存到对象里。读完这一段，应该能回答“算法对象手里有哪些东西，之后 update 会用哪些东西”。

### 代码段：接收网络对象、数据对象和训练设置

**先把这段代码连起来看：**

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

**这段在做什么：**这是初始化函数的完整参数列表。runner 已经创建了网络等对象，再把对象和训练设置传进来；带默认值的参数在调用者未指定时使用默认值。

**输入从哪里来：**actor/critic、判别器、专家数据集、归一化器，以及学习率等设置。

**执行后得到什么：**函数执行期间可以使用的参数名；参数列表本身不更新网络。

**接到哪里：**下面的赋值把这些参数保存到 self，后续方法才能继续使用。

**再逐行拆开：**

**这一行**

```python
    def __init__(self,
```

`__init__` 是创建对象时执行的初始化方法。runner 创建算法时会进入这里。

`self` 表示“当前这个算法对象”。例如 `self.learning_rate` 是对象保存的一项数据，其他方法以后还能读取它。`self` 是 Python 的对象写法，不是强化学习公式。

教学例子：

```python
class Box:
    def __init__(self, value):
        self.value = value

box = Box(3)
print(box.value)  # 3
```

调用 `Box(3)` 时，Python 创建 `box`，把它作为 `self`，把 3 作为 `value`。

**补充知识：这段参数的类型怎么判断？Python 与 C++ 的区别**

你问“参数后面没有 `int`、`float`，怎么知道类型”，这是读 Python 项目时非常重要的问题。

在 C++ 里通常必须这样写：

```cpp
AMPPPO(
    ActorCritic* actor_critic,
    AMPDiscriminator* discriminator,
    int num_learning_epochs = 1,
    double gamma = 0.998,
    bool use_clipped_value_loss = true
);
```

编译器会根据这些声明检查类型。当前 Python 源码没有把参数类型写在函数签名中：

```python
def __init__(self, actor_critic, gamma=0.998, ...):
```

这是 **Python 的动态类型写法**。Python 运行到函数调用时，才把实际传入的对象绑定到参数名；类型主要通过下面四个来源判断：

1. **默认值**：`gamma=0.998` 暗示通常传浮点数，`num_mini_batches=1` 暗示通常传整数，`schedule="fixed"` 暗示字符串，`min_std=None` 暗示这个参数允许暂时没有值。
2. **调用处**：追到 `AMPOnPolicyRunner` 如何创建算法。`actor_critic` 是那里创建的 ActorCritic 对象，`amp_normalizer` 是那里创建的 Normalizer 对象。
3. **参数在函数体中的用法**：`range(self.num_learning_epochs)` 要求整数；`self.gamma * value` 要能做数值乘法；`min_std` 后面调用 `.clamp(...)`，所以传入时应是 PyTorch tensor 或 None。
4. **被调用对象的类定义和运行时检查**：看 `class ActorCritic(...)`、`class Normalizer(...)`；调试时可打印 `type(x)` 或 `isinstance(x, SomeClass)`。

所以，**只看这段签名，不能知道所有参数的精确运行时类型。**默认值只能提供线索；对象参数必须追调用者。当前项目这段签名的预期/实际类型如下：

| 参数 | 默认值/写法 | 当前主线的预期类型 | 当前调用时的实际情况 | 判断依据 |
|---|---|---|---|---|
| `self` | Python 自动传入 | `AMPPPO` 或子类 `AMPPPOWeighted` 对象 | 当前方法由 AMPPPOWeighted 的 `super()` 进入，self 实际是 AMPPPOWeighted | 方法调用和继承关系 |
| `actor_critic` | 没有默认值 | `ActorCritic`，也允许其子类 | runner 创建的 `ActorCritic` 对象 | runner 的 `actor_critic_class(...)` |
| `discriminator` | 没有默认值 | `AMPDiscriminator` | runner 创建的 AMPDiscriminator 对象 | `AMPDiscriminator(...)` |
| `amp_data` | 没有默认值 | `MotionDataset` 或子类 | `WeightedMotionDataset`，包装器根据配置创建 | `env.motion_dataset` |
| `amp_normalizer` | 没有默认值 | `Normalizer` | `Normalizer(amp_obs_dim)` 对象 | runner 的创建代码 |
| `num_learning_epochs` | `1` | `int` | `5` | 当前配置，且传给 `range()` |
| `num_mini_batches` | `1` | `int` | `4` | 当前配置，且用于整数分批 |
| `clip_param` | `0.2` | `float` | `0.2` | 默认值和配置 |
| `gamma` | `0.998` | `float` | `0.99` | 当前配置，参与张量数值运算 |
| `lam` | `0.95` | `float` | `0.95` | 当前配置，参与 GAE 运算 |
| `value_loss_coef` | `1.0` | `float` | `1.0` | 配置和乘法 |
| `entropy_coef` | `0.0` | `float` | `0.005` | 配置和乘法 |
| `learning_rate` | `1e-3` | `float` | `0.001` | 配置，传给 Adam |
| `max_grad_norm` | `1.0` | `float` | `1.0` | 配置，传给梯度裁剪 |
| `use_clipped_value_loss` | `True` | `bool` | `True` | if 条件 |
| `schedule` | `"fixed"` | `str` | `"adaptive"` | 配置，并与字符串比较 |
| `desired_kl` | `0.01` | `float` 或 `None` | `0.01` | 代码允许 `None`，否则与 KL 比较 |
| `device` | `'cpu'` | 通常是 `str`，也可由 PyTorch 接受 `torch.device` | `"cuda:0"` 或 CPU 字符串 | `.to(device)` |
| `amp_replay_buffer_size` | `100000` | `int` | 默认 `100000` | 创建零表的行数 |
| `min_std` | `None` | `torch.Tensor` 或 `None` | runner 传入每个关节的 tensor | 后面判断 None，再调用 `.clamp` |
| `kwargs` | `**` 收集 | `dict[str, Any]` | 额外配置键值字典 | Python 的 `**kwargs` 规则 |

这里“预期类型”不是 Python 自动保证的合同。例如你可以调用 `AMPPPO(..., num_learning_epochs="five")`，函数可能先成功进入初始化，但后面 `range("five")` 才报错。Python 允许把任何对象传进未标注参数，能否运行由后续操作决定。

对应你熟悉的 C++，可以把当前 Python 签名想成“构造函数参数类型写在项目约定和实现里，而不是全部写在编译器声明里”。如果想给 Python 加提示，可以写成教学版：

```python
def __init__(
    self,
    actor_critic: ActorCritic,
    discriminator: AMPDiscriminator,
    amp_data: MotionDataset,
    amp_normalizer: Normalizer,
    num_learning_epochs: int = 1,
    gamma: float = 0.998,
    min_std: torch.Tensor | None = None,
    **kwargs,
):
    ...
```

这叫 **类型标注（type annotation）**。它主要帮助读者、IDE 和静态检查器，默认仍不会像 C++ 编译器一样自动阻止错误类型。实际源码只给部分成员写了标注，例如 `self.discriminator: AMPDiscriminator`，参数列表本身没有完整标注。

调试时可以临时打印：

```python
print(type(actor_critic))
print(type(amp_data))
print(type(amp_normalizer))
print(type(num_learning_epochs), num_learning_epochs)
print(isinstance(amp_data, MotionDataset))
```

`type(x)` 告诉你对象的实际类；`isinstance(x, ParentClass)` 检查它是否属于某类或其子类。读项目时推荐顺序是：**先看参数默认值，再找调用处，最后看函数体如何使用。**

**这一行**

```python
                 actor_critic,
```

接收已经创建好的 actor/critic 网络对象。这里接收对象，不是再建立另一套网络；它的内部有 actor MLP、critic MLP，以及动作分布的标准差参数。

**这一行**

```python
                 discriminator,
```

接收已经创建好的运动判别器对象。它的内部有 trunk（多层 Linear/ReLU）和 amp_linear 输出层，负责给前后 AMP 特征转移打分。

**这一行**

```python
                 amp_data,
```

接收专家数据集对象，后面从它取出专家运动的前后特征。当前任务实际传入的是 WeightedMotionDataset 对象，里面已有 punch.npz 读出的特征和采样权重。

**这一行**

```python
                 amp_normalizer,
```

接收 AMP 特征的归一化器对象。它不是一层神经网络，而是保存每个特征的 mean、var、count，并提供 normalize_torch()；这些统计量把不同量纲的 AMP 数字变到较适合网络处理的尺度。

**这一行**

```python
                 num_learning_epochs=1,
```

默认把当前 rollout 的 PPO 数据训练 1 遍。`参数=数值` 是默认值，调用时传入别的值会覆盖它；当前任务实际设为 **5 遍**。

**这一行**

```python
                 num_mini_batches=1,
```

默认每遍只分 1 小批；当前实际设为 **4 小批**。小批就是从全部数据中抽出的一部分，后面第 7 节举例。

**这一行**

```python
                 clip_param=0.2,
```

裁剪参数默认 0.2，后面限制 PPO 目标的改善幅度；也用于这份实现的价值裁剪。此时只接收数值，还没有裁剪任何东西。

**这一行**

```python
                 gamma=0.998,
```

折扣因子：越远的未来奖励，通常给越小的权重。默认 0.998，当前任务覆盖为 **0.99**。例如下一步奖励 10，用 gamma=0.99 折回当前是 9.9。

**这一行**

```python
                 lam=0.95,
```

GAE 的参数，后面计算优势时控制后续估计误差向前传播的权重。默认和当前配置都为 0.95；先不必背公式。

**这一行**

```python
                 value_loss_coef=1.0,
```

critic 损失在总损失中的权重。后面算总损失时乘上它。

**这一行**

```python
                 entropy_coef=0.0,
```

熵项的权重。默认 0，当前配置覆盖为 0.005。熵项与动作分布的分散程度有关，用于鼓励探索。

**这一行**

```python
                 learning_rate=1e-3,
```

学习率。`1e-3` 就是 0.001，大致控制每次参数调整的步幅；Adam 还有自己的内部状态。

**这一行**

```python
                 max_grad_norm=1.0,
```

反向传播后，限制 actor/critic 参数梯度合并后的大小，避免梯度过大。它不是动作的最大值。

**这一行**

```python
                 use_clipped_value_loss=True,
```

布尔开关：True 表示启用后面那种带裁剪的 critic 损失。

**这一行**

```python
                 schedule="fixed",
```

默认用固定学习率；当前任务覆盖成 `adaptive`，后面根据策略分布变化调整学习率。

**这一行**

```python
                 desired_kl=0.01,
```

监测策略分布变化的参考数值，后面与 KL 指标比较。

**这一行**

```python
                 device='cpu',
```

默认在 CPU 上运行；runner 可传入 `cuda:0` 等，把训练放到 GPU。

**这一行**

```python
                 amp_replay_buffer_size=100000,
```

AMP replay 最多保存多少条机器人运动转移。容量满后，后面写入的数据会覆盖前面的旧数据。

**这一行**

```python
                 min_std=None,
```

动作分布标准差的下限。None 表示没传入下限；runner 可以传一个每关节的下限向量。

**这一行**

```python
                 **kwargs
```

`**kwargs` 接收没有被前面参数名接住的额外关键字参数，组成字典。例如：

```python
def show(gamma=0.9, **kwargs):
    print(gamma, kwargs)

show(gamma=0.99, class_name="AMPPPO")
# 0.99 {'class_name': 'AMPPPO'}
```

这份基类中没有进一步读取 kwargs，并不表示字典里的每一项都生效了。

**这一行**

```python
                 ):
```

右括号结束参数列表，冒号开始函数体。下方缩进的代码属于初始化方法。你问的“__init__ 的实现在哪”：就在同一文件的初始化函数体。上面是参数列表；右括号和冒号之后，缩进的语句才是实际执行的函数体；不是另外要去找一个同名实现文件。

**补充知识：这些参数到底是谁创建、何时传进来？**

只看 `amp_ppo.py` 的函数签名，确实看不出右边参数里当前到底有什么值。要回答“有没有值、直调几次”，必须跳回调用者 `amp_on_policy_runner.py`。当前主线的大致代码是：

```python
# AMPOnPolicyRunner.__init__ 中，通常一次创建 runner 执行一次
actor_critic = actor_critic_class(
    num_actor_obs=num_actor_obs,
    num_critic_obs=num_critic_obs,
    num_actions=self.env.num_actions,
    **self.policy_cfg,
).to(self.device)

amp_data = env.motion_dataset
amp_obs_dim = env.get_amp_observations().shape[-1]
amp_normalizer = Normalizer(amp_obs_dim)
discriminator = AMPDiscriminator(
    amp_obs_dim * 2,
    train_cfg['amp_reward_coef'],
    train_cfg['amp_discr_hidden_dims'],
    device,
    train_cfg['amp_task_reward_lerp'],
).to(self.device)

alg_class = eval(self.alg_cfg['class_name'])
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

把这段按时间顺序读：

1. 先创建 `actor_critic`；此时网络参数由 PyTorch 初始化，动作标准差由 `init_noise_std=1.0` 初始化。
2. 从 wrapper 取出已经创建好的 `env.motion_dataset`，没有在 `AMPPPO.__init__` 里重新加载 npz。
3. 读取一份 AMP 观测，取最后一维得到单帧特征数 `amp_obs_dim`；当前 Basic 约为 58。
4. 用 `Normalizer(amp_obs_dim)` 创建归一化器。刚创建时它有值：mean 为全 0，var 为全 1，count 为很小的初始 epsilon；它还没有根据真实机器人/专家样本更新过统计。
5. 创建判别器，输入维度是 `58*2=116`，隐藏层当前配置为 `[256,256]`，奖励系数为 `0.5`，任务奖励混合系数为 `0.7`。
6. 从配置字符串得到实际算法类。当前 task 名字含 AMPBasic，但 `class_name` 实际选 `AMPPPOWeighted`；它继承 AMPPPO，进入子类 `__init__` 后通过 `super().__init__` 调用本文件的初始化。
7. 把前面四个**已经有内容的对象**和配置数值传入算法。算法保存它们的引用，之后反复使用。

当前 G1Punch 配置中，`num_steps_per_env=24`、`num_learning_epochs=5`、`num_mini_batches=4`、`gamma=0.99`、`lam=0.95`、`learning_rate=0.001` 等都是具体数值；没有被配置覆盖的 `amp_replay_buffer_size` 使用 `100000` 默认值。

这些对象不是每个控制步创建一次。正常一次程序启动：`train.py` 创建一个环境、一个 wrapper、一个 runner、一个算法对象；runner.learn 内的每个控制步只是调用已有对象的方法。若程序重新启动或重新创建 runner，才会再创建新的一套对象。

**补充知识：actor_critic 对象里面有什么？**

`actor_critic` 不是一个数字，也不是一个函数名，而是 `ActorCritic(...)` 创建出来的一个 PyTorch 网络对象。源文件中的关键结构可以简化成：

```python
class ActorCritic(nn.Module):
    def __init__(self, num_actor_obs, num_critic_obs, num_actions, ...):
        self.actor = nn.Sequential(..., nn.Linear(..., num_actions))
        self.critic = nn.Sequential(..., nn.Linear(..., 1))
        self.std = nn.Parameter(torch.ones(num_actions))

    def act(self, observations): ...
    def evaluate(self, critic_observations): ...
```

可以把它理解成一个“装着三样东西的对象”：

| 内部成员 | 是什么 | 当前用途 |
|---|---|---|
| `actor` | 多层全连接网络 | 观测 → 动作均值 |
| `critic` | 多层全连接网络 | critic 观测 → 一个价值预测 |
| `std` | 29 个可训练标准差参数 | 和 actor 均值一起组成动作正态分布 |

这里的 **MLP** 是 `Multi-Layer Perceptron` 的缩写，中文通常叫“多层感知机”。先不要把它想得复杂：它就是多层 `Linear`（全连接层）和激活函数串起来的数字变换器。

例如一个简化的 MLP：

```python
network = nn.Sequential(
    nn.Linear(4, 8),  # 4 个输入数字 → 8 个中间数字
    nn.ELU(),          # 非线性变换
    nn.Linear(8, 3),   # 8 个中间数字 → 3 个输出数字
)
```

输入一行 `[x1,x2,x3,x4]`，第一层把 4 个数混合成 8 个数，激活函数再变换，第二层变成 3 个输出。网络中的权重和偏置就是训练要修改的参数。

**actor MLP 与 critic MLP 是两套不同的多层网络：**

- actor MLP 输入 policy observation，例如机器人姿态、速度、目标信息，输出每个关节动作分布的均值。它回答：“现在应该给出什么动作？”
- critic MLP 输入 critic observation，输出一个数 `V`。它回答：“从当前情况继续下去，未来大概能得到多少累计奖励？”

它们不是同一个网络分出两个函数，也不是 actor 负责动作、critic 只负责检查动作；当前源代码分别构造 `self.actor = nn.Sequential(...)` 和 `self.critic = nn.Sequential(...)`，参数彼此独立。

当前配置的 actor/critic 隐藏层是 `[512,256,128]`，actor 最后一层输出 `num_actions` 个数字，critic 最后一层输出 1 个数字。`ActorCritic` 还继承 `nn.Module`，所以有 `parameters()`、`to()`、`train()`、`eval()` 等继承方法。

C++ 类比：

```cpp
class ActorCritic {
public:
    Network actor;
    Network critic;
    Vector std;
};
```

`self.actor_critic = actor_critic` 相当于把外部已经创建好的网络对象交给算法保存。这里“没有复制网络”不是说没有任何数据传进来，而是说没有重新分配一套 actor/critic 的权重数组：原对象里的 Linear 层、权重、偏置、std 都仍然只有一份。

Python 变量可以先理解成“指向对象的名字”：

```python
network = ActorCritic(...)       # 创建一套网络和参数
algorithm = AMPPPO(network, ...) # 把同一个对象传入
algorithm.actor_critic = network # 保存同一个对象的引用

print(algorithm.actor_critic is network)  # True
```

如果执行 `algorithm.actor_critic.std.data[0] = 2.0`，通过 `network.std` 也能看到 2.0，因为它们指向同一套参数。若想真的复制一套独立网络，必须显式使用类似 `copy.deepcopy(network)`；本行没有复制。C++ 中用指针或 `shared_ptr` 类比这种关系；若用普通值成员赋值，可能发生拷贝，那不是这里的 Python 行为。

**补充知识：amp_normalizer 对象里面有什么？**

`amp_normalizer = Normalizer(amp_obs_dim)` 创建的是一个普通 Python 对象，它继承 `RunningMeanStd`，不是 actor、critic 或 discriminator。当前单帧特征约 58 维，所以它内部主要是：

```python
class RunningMeanStd:
    self.mean = np.zeros(shape)  # 初始每个特征均值 0
    self.var = np.ones(shape)    # 初始每个特征方差 1
    self.count = epsilon         # 初始样本计数很小

class Normalizer(RunningMeanStd):
    self.epsilon = 1e-4
    self.clip_obs = 10.0
```

因此创建后可以想成：

```text
mean：[0,0,0,...]，长度 58
var ：[1,1,1,...]，长度 58
count：0.0001 左右
```

后面调用：

```python
normalized = amp_normalizer.normalize_torch(amp_state, self.device)
```

它大致做：

```text
(原始特征 - mean) / sqrt(var + epsilon)
```

再把结果限制在 `[-10,10]`。比如某个特征的 mean=10、var=4，原始值 14，则归一化约为 `(14-10)/2=2`。

它的 mean/var 不是一次创建就知道的，而是在训练过程中用样本调用 `update()` 逐渐统计。也就是说：**对象本身创建时有初始值，但真实统计值要靠后续数据更新。**它不保存 AMP 特征本身，也不保存专家动作；它只保存“怎样缩放特征”的统计量。

C++ 可以类比成一个带状态的辅助类：

```cpp
class Normalizer {
public:
    Vector mean;  // 运行中更新
    Vector var;
    double count;

    Vector normalize(const Vector& x) {
        return (x - mean) / sqrt(var + 1e-4);
    }
};
```

算法保存 `self.amp_normalizer = amp_normalizer` 后，runner、算法和判别器训练阶段都可以使用同一个统计对象；不会各自维护三份不同的 mean/var。

### 代码段：保存运行设备、学习率调度和动作随机性设置

**先把这段代码连起来看：**

```python
self.device = device

self.desired_kl = desired_kl
self.schedule = schedule
self.learning_rate = learning_rate
self.min_std = min_std
```

**这段在做什么：**把设备位置、KL 参考值、调度方式、学习率和标准差下限保存成算法对象的成员。这里保存设置，没有执行这些设置对应的训练操作。

**输入从哪里来：**__init__ 的 device、desired_kl、schedule、learning_rate、min_std 参数。

**执行后得到什么：**self.device 等五个成员。

**接到哪里：**设备用于放置网络和存储；KL 与学习率在 update 中读取。

**再逐行拆开：**

**这一行**

```python
        self.device = device
```

把设备名保存到算法对象。后面的方法通过 `self.device` 读取同一个设置。

**这一行**

```python
        self.desired_kl = desired_kl
```

保存刚传入的 KL 参考值。等号右侧是函数参数，左侧是对象属性。

**这一行**

```python
        self.schedule = schedule
```

保存学习率调整方式，当前通常为字符串 `adaptive`。

**这一行**

```python
        self.learning_rate = learning_rate
```

保存学习率数值。后面可能修改它。

**这一行**

```python
        self.min_std = min_std
```

保存动作标准差下限。

### 代码段：准备 AMP 一侧：判别器、运动存储、专家数据和归一化器

**先把这段代码连起来看：**

```python
self.discriminator:AMPDiscriminator = discriminator
self.discriminator.to(self.device)
self.amp_transition = RolloutStorage.Transition()
self.amp_storage = ReplayBuffer(
    discriminator.input_dim // 2, amp_replay_buffer_size, device)
self.amp_data:MotionDataset = amp_data
self.amp_normalizer = amp_normalizer
```

**这段在做什么：**连接 AMP 所需的对象，把判别器放到指定设备，并创建运动帧对的长期存储。amp_transition 暂时保存当前帧；amp_storage 之后保存前后帧对。

**输入从哪里来：**传入的 discriminator、amp_data、amp_normalizer，以及容量和设备设置。

**执行后得到什么：**判别器引用、空的 AMP 临时记录、已分配但还未填真实运动数据的 replay buffer、专家数据与归一化器引用。

**接到哪里：**act 保存前一帧，process_env_step 补后一帧，update 从 replay 和专家数据各抽一批来训练判别器。

**再逐行拆开：**

**这一行**

```python
        self.discriminator:AMPDiscriminator = discriminator
```

这行的作用是：**把调用者传进来的判别器对象，保存为当前算法对象的一个成员属性。**先拆成三部分：

| 部分 | Python 中是什么 | C++ 类比 |
|---|---|---|
| `self.discriminator` | 当前算法对象的成员属性 | `this->discriminator` |
| `: AMPDiscriminator` | 这个属性预期是什么类型的标注 | 声明成员类型时写的类型名，但约束强度不同 |
| `= discriminator` | 把右边参数所指的对象保存到左边成员 | 把传入的指针/共享指针赋给成员 |

左边与右边虽然都叫 discriminator，但位置不同：左边是“算法对象的成员”，右边是“__init__ 的局部参数”。`self` 对应当前 AMPPPO 对象，而不是判别器自身。

最关键的是：**没有重新创建判别器，也没有复制一套网络。**判别器先在 runner 中创建，再作为参数传入；这行让算法以后能通过 self.discriminator 使用它。

C++ 对象关系类比，可以使用 shared_ptr：

```cpp
#include <memory>

class AMPDiscriminator {};  // 教学占位类，不实现网络

class AMPPPO {
public:
    std::shared_ptr<AMPDiscriminator> discriminator;  // 成员

    explicit AMPPPO(std::shared_ptr<AMPDiscriminator> discriminator) {
        this->discriminator = discriminator;        // 保存同一个对象
    }
};

int main() {
    auto d = std::make_shared<AMPDiscriminator>(); // 外部先创建判别器
    AMPPPO alg(d);                               // 传给算法
    // alg.discriminator.get() == d.get()：指向同一个判别器
    return 0;
}
```

shared_ptr 类比的是共享同一个对象，不意味着 Python 的对象管理机制与 C++ 智能指针完全相同。若用普通 C++ 值成员再赋值，通常是复制对象，反而不符合这里的 Python 行为。

**冒号不是创建对象。**创建对象要有类似 AMPDiscriminator(...) 的调用。这行只是带类型标注的赋值；去掉类型标注：

```python
self.discriminator = discriminator
```

对这里的赋值行为没有改变。Python 默认不会像 C++ 编译器那样自动强制检查这份类型标注，更不会因为冒号就创建一个网络。

教学 Python 例子，检验是否同一个对象：

```python
class AMPDiscriminator:
    pass

class AMPPPO:
    def __init__(self, discriminator):
        self.discriminator: AMPDiscriminator = discriminator

d = AMPDiscriminator()
alg = AMPPPO(d)
print(alg.discriminator is d)  # True：同一个对象
```

`is` 检查对象身份。这行不输入运动数据、不调用 forward、不训练，只保存网络对象供后面使用。

**这一行**

```python
        self.discriminator.to(self.device)
```

**有 to 这个方法，它来自父类，不是 AMPDiscriminator 在自己文件里重新定义的。**先去看判别器的类声明：

```python
import torch.nn as nn

class AMPDiscriminator(nn.Module):
    ...
```

括号里的 nn.Module 是父类，AMPDiscriminator 继承它。父类提供 to、train、eval、parameters 等方法，子类没有重新定义时仍能使用。这对应 C++ 的继承，例如下面的教学代码：

```cpp
class Module {
public:
    void to(const char* device) {
        // 教学占位：实际 PyTorch 会迁移网络参数等
    }
};

class AMPDiscriminator : public Module {};

int main() {
    AMPDiscriminator d;
    d.to("cuda:0");  // 使用从父类继承的 public 方法
}
```

因此 Python 不只在 AMPDiscriminator 自己的类体里找方法，还会沿继承关系到父类查找。to 能找到，前面 ActorCritic.test 却找不到，因为标准 nn.Module 没有 test 方法。

回到这一行，拆开读：

```python
self.discriminator.to(self.device)
#    网络对象       方法  传入的设备
```

若 self.device 为 "cuda:0"，把判别器注册的参数和缓冲区递归放到第 0 块 CUDA GPU；若为 "cpu"，则放到 CPU。子网络 trunk 和 amp_linear 也跟着处理。已经在同一设备时通常无需迁移。

对 nn.Module，这个方法作用在原网络对象上并返回它自身，因此这里不必写 self.discriminator = self.discriminator.to(...)。to 也能接收浮点类型转换参数，但本行只传设备。

**这行不进行判别器前向计算或训练，也不会自动把后续所有输入张量搬到同一设备。**它也不是给普通 Python 属性 self.device 重新赋值；那个字符串仍由前面的赋值保存。

**这一行**

```python
        self.amp_transition = RolloutStorage.Transition()
```

创建一份临时记录，先用来放“当前 AMP 特征”。按你问的左边、右边、名字来源拆开看：

| 写法 | 是什么 |
|---|---|
| `RolloutStorage` | 前面 import 引入的类名，当前不是一个已创建的存储实例 |
| `RolloutStorage.Transition` | 定义在 RolloutStorage 类内部的另一个类 |
| `RolloutStorage.Transition()` | 调用这个类，创建一个具体的临时记录对象 |
| `self.amp_transition` | 当前 AMPPPO 对象的成员属性，保存右侧创建的记录 |

因此右侧“没有括号”的版本是类，加上括号后的整段表达式创建并得到对象。左侧成员可以在第一次赋值时建立，不像 C++ 必须提前在类里声明固定成员布局。

可以拆成教学写法：

```python
record = RolloutStorage.Transition()
self.amp_transition = record
```

C++ 中对应的嵌套类型用 `::`，对应成员访问用 `this->`，例如：

```cpp
#include <memory>

class RolloutStorage {
public:
    struct Transition {
        // 暂时为空的观测；这里用空指针示意 Python 的 None
        std::shared_ptr<int> observations = nullptr;
    };
};

class AMPPPO {
public:
    std::shared_ptr<RolloutStorage::Transition> amp_transition;

    AMPPPO() {
        this->amp_transition =
            std::make_shared<RolloutStorage::Transition>();
    }
};
```

这里 int 只用于简化 C++ 对象关系；实际 Python observations 会保存张量，不是单个整数。下面跳到真实 Transition，检查它初始有没有数据。

**跳到 `RolloutStorage.Transition`。** [打开 rollout_storage.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py:39)。

```python
    class Transition:
        def __init__(self):
            self.observations = None
            self.critic_observations = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.hidden_states = None
        
        def clear(self):
            self.__init__()
```

这里每条 `self.xxx = None` 都在准备一个空格子：observations 放观测，actions 放动作，rewards 放奖励，dones 放回合是否结束，values 放旧价值预测，actions_log_prob 放旧动作的对数密度，action_mean/action_sigma 放旧动作分布的均值/标准差，hidden_states 放循环网络记忆。critic_observations 是专门给 critic 的观测。

`None` 是“还没有放数据”，不是数字 0。初始化时动作还没做，所以格子是空的。

`clear()` 调用自己的 `__init__()`，把这些格子重新设为 None。它清的是临时记录，不是清网络参数，也不是让机器人 reset。

**你问“数据从哪里来”：创建这一刻还没有运动数据，随后才填写。**

```python
# 后面 act() 中，这一行：记下动作前特征
self.amp_transition.observations = amp_obs

# 后面 process_env_step() 中，这段代码：存前后特征
self.amp_storage.insert(
    self.amp_transition.observations,  # 动作前
    amp_obs                           # 动作后
)

# 这一行：已经存好，清空临时记录
self.amp_transition.clear()
```

**这段填写、存入、清空流程发生在每个控制步，不是等整回合结束。**临时对象在初始化时创建，训练中重复使用，clear 重置它的字段。一次保存所有并行环境这一控制步的数据。

控制步是一次选动作并执行 `env.step`；iteration（训练迭代）是收集一个 rollout（每环境 24 个控制步）再算目标、更新、记日志；episode（回合）是一个环境从 reset 到 done。这三个词不互相替代。

因此 amp_transition 是当前一步的临时记录，amp_storage 才是存很多条运动转移的缓存。

**这段代码（同一条语句）**

```python
        self.amp_storage = ReplayBuffer(
            discriminator.input_dim // 2, amp_replay_buffer_size, device)
```

创建 AMP replay 数据存储。下一行是传给它的三个参数。你问它与 amp_transition 的区别，先放在一起比较：

先只看这一句的三个实参：

```python
ReplayBuffer(
    discriminator.input_dim // 2,
    amp_replay_buffer_size,
    device,
)
```

它们按照 `ReplayBuffer.__init__(obs_dim, buffer_size, device)` 的顺序传入：

| 实参 | 从哪里来 | 当前含义 | C++ 类比 |
|---|---|---|---|
| `discriminator.input_dim // 2` | 判别器对象的 `input_dim` 属性 | 一帧 AMP 特征有多少个数字，也就是 `obs_dim` | 传给构造函数的 `obs_dim` 整数 |
| `amp_replay_buffer_size` | `AMPPPO.__init__` 的参数，默认 `100000` | 缓存最多保存多少条转移 | 数组容量 `buffer_size` |
| `device` | `AMPPPO.__init__` 的设备参数，例如 `"cuda:0"` | 这些表放 CPU 还是哪块 GPU | 构造函数收到的设备配置字符串 |

**第一个参数为什么除以 2？**判别器输入不是一帧，而是前后两帧拼接：

```text
判别器输入 = [z_t, z_next]
             └─ F ─┘└── F ──┘  → 2F 维
```

所以 `discriminator.input_dim` 是 `2F`，ReplayBuffer 每一行只存一帧，必须传 `F = 2F // 2`。当前 G1 Basic 按配置是：单帧约 58 维，判别器输入 116 维，因此：

```python
116 // 2 == 58
```

这里的 `//` 是 Python 的**整除**，结果取整数。它不是普通除法 `/`；`116 / 2` 得到浮点数 `58.0`，而表的列数必须是整数。

**第二个参数控制容量，不是当前已经有多少数据。**默认 `100000` 表示提前分配最多 100000 行；初始化时 `num_samples=0`，表里还没有有效转移。随着每个控制步调用 `insert`，有效行数增加；超过 100000 后，缓存从开头覆盖较旧的行。

**第三个参数决定存储设备。**如果是 `"cuda:0"`，`torch.zeros(...)` 创建的 states/next_states 在第 0 块 GPU；如果是 `"cpu"`，就在 CPU。后面 insert 的特征也需要在兼容设备上，否则 PyTorch 可能报设备不一致错误。

C++ 只类比构造函数参数位置：

```cpp
class ReplayBuffer {
public:
    ReplayBuffer(int obs_dim, int buffer_size, std::string device);
};

int main() {
    int feature_dim = 58;
    int capacity = 100000;
    ReplayBuffer buffer(feature_dim, capacity, "cuda:0");
}
```

C++ 这里不会自动创建 GPU 张量，只是帮助理解“按顺序给构造函数三个参数”。真正分配张量和设备迁移由 Python/PyTorch 的 ReplayBuffer 实现完成。

| 对象 | 当前 AMP 路径实际存什么 | 能存多久/多少 | 用途 |
|---|---|---|---|
| `self.amp_transition` | 当前控制步、所有并行环境的“动作前 AMP 特征”，实际填在 observations 字段 | 只暂存当前一步，存入正式缓存后清空字段 | 等动作执行完，把前后特征配成一条转移 |
| `self.amp_storage` | 很多条 `(动作前 AMP 特征, 动作后 AMP 特征)` | 可以跨多个 iteration（多个 rollout）保留，满了环形覆盖旧数据 | 判别器更新时随机抽小批 |

Transition 类还定义了 actions、rewards、values 等字段，但当前 amp_transition 只用 observations 存运动特征；那些其他字段仍是 None。另一份 self.transition 才用来填写 PPO 的动作、奖励、价值等。**不能因为容器里定义了某个字段，就认为 AMP 路径已经往里存了对应数据。**

先只看一个教学机器人，只有两个关节。这里的位置数字指相对默认姿态的位置，速度指相对默认速度的速度：

```text
动作前：
  关节位置 [0.1,0.2]，关节速度 [1.0,2.0]
  当前 AMP 特征 z_t = [0.1,0.2,1.0,2.0]

act() 暂存：
  amp_transition.observations = [[0.1,0.2,1.0,2.0]]

环境执行一次动作，得到动作后特征：
  z_next = [0.15,0.25,1.2,1.8]

process_env_step() 把这对特征交给 amp_storage.insert：
  amp_storage.states[某一行]      = [0.1,0.2,1.0,2.0]
  amp_storage.next_states[同一行] = [0.15,0.25,1.2,1.8]

然后 amp_transition.clear()：
  amp_transition.observations 回到 None
  已写入 amp_storage 的这对数据仍然保留
```

下一控制步继续填写同一份临时记录，再写到正式缓存下一行。若并行 N 个环境，临时 observations 是 `[N,F]`，一次 insert 写 N 行。正式 states/next_states 各是 `[容量,F]`，两张表相同行号配对；不是每一行先存一个已经拼接的 2F 向量。

这两个创建语句本身都没有读取机器人运动：Transition 先把字段设成 None，ReplayBuffer 先分配全零的表并把有效样本数设成 0，后面采样时才逐步填入。

C++ 类比中，amp_transition 像准备当前一步的临时结构体，amp_storage 像保存很多条前后运动数据的数组。它们实际是 Python 对象；一个是暂存、配对，一个是长期缓存、供抽样。

这里都不是专家动作数据，也不保存任务奖励。专家转移在 self.amp_data；PPO 的奖励、动作、价值等在另一份 self.storage。

**现在跳到 `ReplayBuffer.__init__` 看实际源码。** 文件：[打开 replay_buffer.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/replay_buffer.py:8)。

```python
    def __init__(self, obs_dim, buffer_size, device):
        """Initialize a ReplayBuffer object.
        Arguments:
            buffer_size (int): maximum size of buffer
        """
        self.states = torch.zeros(buffer_size, obs_dim).to(device)
        self.next_states = torch.zeros(buffer_size, obs_dim).to(device)
        self.buffer_size = buffer_size
        self.device = device

        self.step = 0
        self.num_samples = 0
```

逐句看：

- `torch.zeros(buffer_size, obs_dim)` 先分配一张全零数字表；一行存一条单帧特征。`.to(device)` 把它放到指定设备。
- `self.states` 存当前特征，`self.next_states` 存下一步特征，同一行组成一条运动转移。
- `self.buffer_size`、`self.device` 保存设置。
- `self.step=0` 表示下一条数据从第 0 行开始写，`self.num_samples=0` 表示目前还没有有效样本。

只分配存储还不算已经采到数据，全零空间要等后面的 insert 填入。

**这一行**

```python
        self.amp_data:MotionDataset = amp_data
```

把已经由 runner 准备好的专家数据集对象保存到算法成员 `self.amp_data`。右侧 `amp_data` 此时不是文件名，而是 `env.motion_dataset` 对象；当前实际类型是 WeightedMotionDataset。

它内部已经有从 `punch.npz` 读取出的 joint_pos/joint_vel 等数组、可用的相邻帧索引 `index_t/index_tp1`，以及 weighted 版本的采样权重。算法后面调用 `self.amp_data.feed_forward_generator(...)` 时，才从这个对象抽专家小批。这一行不再次读取 npz，也不把全部专家数据复制到算法对象；保存的是对象引用。

**这一行**

```python
        self.amp_normalizer = amp_normalizer
```

把已经创建好的 `Normalizer` 对象保存到算法成员。这个对象内部有 58 维左右的 mean、var、count 等统计量，并有 `normalize_torch()`、`update()` 方法。

这里的“保存”不是保存一份数值快照，而是让 `self.amp_normalizer` 指向同一个归一化器。后面 update 中调用它把 policy/expert AMP 特征变成相近尺度；后面统计更新也会改变这个对象内部的 mean/var。

### 代码段：准备 PPO 一侧：接入 actor/critic，暂不分配 rollout 表

**先把这段代码连起来看：**

```python
self.actor_critic = actor_critic
self.actor_critic.to(self.device)
self.storage = None # initialized later
```

**这段在做什么：**保存 runner 传来的同一个网络对象并设置设备。self.storage=None 表示尚未分配 PPO 正式存储，绝不是这里已经收集了经历。

**输入从哪里来：**已经创建的 ActorCritic 对象和 self.device。

**执行后得到什么：**self.actor_critic 与 PPO storage 的占位值 None。

**接到哪里：**正式 PPO 表会由 init_storage 根据环境数和采样长度分配。

**再逐行拆开：**

**这一行**

```python
        self.actor_critic = actor_critic
```

把 runner 前面创建好的 `ActorCritic` 网络对象保存为 `self.actor_critic`。这个对象里面包含 `actor` MLP、`critic` MLP 和动作标准差参数 `std`。

“复制过来的是什么”要准确说：**这里没有复制网络权重，而是保存同一个 Python 对象的引用。**如果 runner 中变量名是 `actor_critic`，算法成员名是 `self.actor_critic`，两个名字指向同一个对象；算法的 optimizer 也拿这个对象的 parameters。后面 optimizer.step 修改参数，runner 再调用的就是修改后的同一套网络。

可以用下面的教学代码验证：

```python
network = ActorCritic(...)
algorithm = AMPPPO(network, ...)
print(algorithm.actor_critic is network)  # True
```

如果真的想复制一套独立参数，通常要显式 `copy.deepcopy(network)`；本行没有这样做。

**这一行**

```python
        self.actor_critic.to(self.device)
```

调用 `ActorCritic` 从 `nn.Module` 继承的 `.to(self.device)`，把 actor、critic 和可训练的 std 等参数放到算法设备。这里不是重新创建网络，也不是复制网络。

runner 创建 actor_critic 时其实已经调用过一次 `.to(self.device)`；这一行再次调用通常是为了保证传入算法的网络也在目标设备上。设备相同不会产生第二套参数。

**这一行**

```python
        self.storage = None # initialized later
```

此时先把 `self.storage` 设为 None，表示“PPO 的正式 rollout 存储还没分配”。它不是 amp_storage，也不是一个已经可用的空表。

随后 runner 会调用：

```python
self.alg.init_storage(
    self.env.num_envs,
    self.num_steps_per_env,
    [num_actor_obs],
    [self.env.num_privileged_obs],
    [self.env.num_actions],
)
```

这才创建 `RolloutStorage`，分配 `[时间步,环境数,...]` 的 observations/actions/rewards/values 等表。当前 `num_steps_per_env=24`。所以 AMPPPO 初始化本身只创建 AMP replay，PPO storage 要在初始化之后由 runner 再创建。

**对照理解：PPO storage 和 AMP storage 的区别**

这两个名字都叫“存储”，但服务两套不同的训练目标。

| 对比 | PPO storage：`self.storage` | AMP storage：`self.amp_storage` |
|---|---|---|
| 实际类 | `RolloutStorage` | `ReplayBuffer` |
| 保存内容 | 观测、动作、训练奖励、done、旧 value、旧 log_prob、旧均值/标准差，以及后面计算的 returns/advantages | 机器人运动前后特征 `(z_t, z_next)` |
| 训练对象 | actor 和 critic | AMP discriminator |
| 保存时间 | 当前 rollout 的 24 个控制步；update 后重置写入位置 | 跨多个 iteration（多个 rollout）保留；容量满后环形覆盖旧数据 |
| 保存动作/奖励 | 保存 | 不保存 |
| 保存 AMP 特征 | 不保存 | 保存 |

同一个控制步会分流成两种记录。假设时刻 t 有：

```text
o_t：给 actor 的 policy observation
c_t：给 critic 的 critic observation
z_t：当前 AMP 特征，例如关节相对位置和关节速度
```

`act()` 产生动作和旧策略信息：

```text
a_t：执行的动作
V_t：critic 对当前状态的价值预测
log_prob_old：旧策略对 a_t 的对数密度
mu_old、sigma_old：旧动作分布参数
```

环境执行动作后返回任务奖励、下一 AMP 特征 `z_next` 和 `done`。判别器先用 `(z_t,z_next)` 算 AMP 奖励，再和任务奖励混合成 `r_train`。随后 `process_env_step()` 分别写入：

```python
# PPO 路径：完整的一步经历
self.storage.add_transitions(self.transition)

# AMP 路径：只保存运动前后特征
self.amp_storage.insert(
    self.amp_transition.observations,  # z_t
    amp_obs,                           # z_next
)
```

因此可以把同一个控制步想成两张不同的表：

```text
PPO storage 一行：
  (o_t, c_t, a_t, r_train, done, V_t, log_prob_old, mu_old, sigma_old)

AMP storage 一行：
  (z_t, z_next)
```

PPO storage 回答“当时看到了什么、做了什么、得到什么结果、旧策略如何评价这个动作”；AMP storage 回答“机器人运动从当前特征怎样变化到下一特征”。

形状上，假设 N 个环境、每个 rollout 的 T=24 个控制步、动作 A 维、单帧 AMP 特征 F 维：

```text
PPO observations       [24, N, O]
PPO actions             [24, N, A]
PPO rewards/dones/value [24, N, 1]
PPO returns/advantages  [24, N, 1]  # compute_returns 后才有
AMP states              [capacity, F]
AMP next_states         [capacity, F]
```

PPO storage 是 on-policy 数据：当前 iteration 的 update 结束后，下一次 rollout 重新写，所以只需保留当前 rollout。AMP replay 是判别器的经验缓存：可以保留多个 iteration 采集的机器人运动，随机抽取旧转移。专家转移还来自第三个对象 `self.amp_data`，不属于这两个 storage。

### 代码段：列出可训练参数，并创建 Adam 优化器

**先把这段代码连起来看：**

```python
params = [
    {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},
    {'params': self.discriminator.trunk.parameters(),
     'weight_decay': 10e-4, 'name': 'amp_trunk'},
    {'params': self.discriminator.amp_linear.parameters(),
     'weight_decay': 10e-2, 'name': 'amp_head'}]
self.optimizer = optim.Adam(params, lr=learning_rate)
```

**这段在做什么：**先把 actor/critic、判别器主体、判别器输出层的参数列成三组，再创建负责修改这些参数的 Adam。两组判别器参数还有各自的权重衰减设置。

**输入从哪里来：**三个网络部分的参数以及 learning_rate。

**执行后得到什么：**self.optimizer；它知道要管理哪些参数，此时还没有更新参数。

**接到哪里：**update 中 loss.backward 算梯度，optimizer.step 才使用这个对象改变参数。

**再逐行拆开：**

**这一行**

```python
        params = [
```

开始一个列表，用它告诉 optimizer 要管理哪些参数。

**这一行**

```python
            {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},
```

`actor_critic.parameters()` 返回 actor/critic 的参数，放进一个参数组字典。`name` 是组的标记，不是网络计算。

**这段代码（同一条语句）**

```python
            {'params': self.discriminator.trunk.parameters(),
             'weight_decay': 10e-4, 'name': 'amp_trunk'},
```

把判别器主体 `trunk` 的参数放进第二组；这一组额外设置权重衰减为 `10e-4=0.001`。权重衰减帮助抑制参数过大。

**这段代码（同一条语句）**

```python
            {'params': self.discriminator.amp_linear.parameters(),
             'weight_decay': 10e-2, 'name': 'amp_head'}]
```

把判别器最后的输出层参数放进第三组，权重衰减为 `10e-2=0.1`。右方括号结束整个列表。

**这一行**

```python
        self.optimizer = optim.Adam(params, lr=learning_rate)
```

这行是在**创建一个 Adam 优化器对象**，不是立刻更新网络：

```python
self.optimizer = optim.Adam(params, lr=learning_rate)
```

先追 `optim` 的来源：文件这一行是：

```python
import torch.optim as optim
```

所以 `optim` 是 `torch.optim` 模块的短名字；它不是某个网络变量，也不是一个函数。这个模块里有很多优化器类，例如 `SGD`、`Adam`。因此：

```text
optim.Adam       → torch.optim 模块里的 Adam 类
optim.Adam(...)  → 调用 Adam 类，创建一个具体的 Adam 优化器对象
```

这和前面的对象创建形式相同：

```python
RolloutStorage.Transition()  # 创建临时记录对象
ReplayBuffer(...)             # 创建 replay buffer 对象
optim.Adam(...)               # 创建参数更新器对象
```

**补充知识：`params` 里到底有什么？**

上面这段代码先建立了一个列表：

```python
params = [
    {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},
    {'params': self.discriminator.trunk.parameters(),
     'weight_decay': 10e-4, 'name': 'amp_trunk'},
    {'params': self.discriminator.amp_linear.parameters(),
     'weight_decay': 10e-2, 'name': 'amp_head'},
]
```

这个列表告诉 Adam：“你要管理和更新这三组可训练参数”：

1. `self.actor_critic.parameters()`：ActorCritic 里的 actor、critic 和可训练的动作标准差 `std`。
2. `self.discriminator.trunk.parameters()`：判别器主体 Linear 层的权重和偏置。
3. `self.discriminator.amp_linear.parameters()`：判别器最后输出层的权重和偏置。

`parameters()` 是 `nn.Module` 提供的方法，会返回这个网络中需要训练的 PyTorch `Parameter` 对象。它不是把参数数值复制到 Python 列表里；Adam 会记录这些参数对象，后面根据它们当前的 `.grad` 更新原参数。

每个字典还可以为这一组参数单独设置选项。`weight_decay` 是权重衰减，当前主体组为 `10e-4=0.001`，输出层组为 `10e-2=0.1`；`name` 只是这组的标签，方便识别。

**补充知识：`lr=learning_rate` 是什么？**

`lr` 是 keyword argument（关键字参数），把变量 `learning_rate` 传给 Adam 的 `lr` 参数。当前配置中：

```text
learning_rate = 0.001
```

它控制参数每次跟随梯度调整的步幅。先用最简单的梯度下降理解：

```text
参数新值 = 参数旧值 - 学习率 × 梯度
```

项目实际用 Adam，不是上面这么简单地直接乘一次梯度；Adam 还会保存梯度的一阶、二阶移动统计，根据历史梯度调整每个参数的步幅。但 `lr` 仍然是控制整体步幅的重要尺度，不是实际参数变化量的严格上限。

**补充知识：这行执行时网络有没有更新？**

没有。创建 Adam 只保存：

- 要管理哪些参数；
- 每组参数的设置；
- 学习率；
- 之后 Adam 需要的内部状态。

真正的训练顺序在 `update()` 中：

```python
self.optimizer.zero_grad()  # 清理旧梯度
loss.backward()             # 根据 loss 计算新梯度
self.optimizer.step()       # Adam 此时才修改参数
```

所以 `optim.Adam(...)` 相当于“买来并配置一个自动调参工具”，`step()` 才是“让工具实际拧动网络参数”。

C++ 可以类比成：

```cpp
class AdamOptimizer {
public:
    AdamOptimizer(ParameterGroup groups, double lr);
    void zero_grad();
    void step();
};

AdamOptimizer optimizer(params, 0.001); // 创建工具，尚未改参数
optimizer.zero_grad();
loss.backward();
optimizer.step();                       // 这里才更新参数
```

这只是对象关系类比。真实 Adam 的梯度和参数由 PyTorch 管理，C++ 示例没有实现 Adam 数学细节。

### 代码段：创建 PPO 的一个控制步临时记录

**先把这段代码连起来看：**

```python
self.transition = RolloutStorage.Transition()
```

**这段在做什么：**创建 Transition 对象。对象存在，但它的动作、奖励等字段刚开始是 None，并不是一创建就有真实经历。

**输入从哪里来：**RolloutStorage.Transition 类的定义。

**执行后得到什么：**self.transition：可逐项填写的一步临时记录。

**接到哪里：**act 填动作前的信息，process_env_step 填结果，再整体抄入 storage。

**再逐行拆开：**

**这一行**

```python
        self.transition = RolloutStorage.Transition()
```

再创建一份临时记录，服务 PPO：它会存当前控制步的观测、动作、价值和奖励等。这里要先纠正一个容易混淆的说法：

```python
self.transition = RolloutStorage.Transition()
```

表示 **transition 这个对象已经创建了**，不表示它里面已经有真实数据。刚创建后，里面大致是：

```text
transition.observations       = None
transition.actions            = None
transition.rewards           = None
transition.values             = None
transition.actions_log_prob  = None
...
```

这些字段要等后面的方法逐步填写：

```text
act()：填写观测、动作、旧 value、旧 log_prob、旧 mean/std
环境执行动作
process_env_step()：补填写 reward、done
storage.add_transitions()：把这一控制步复制进正式 PPO storage
transition.clear()：把临时字段重新设为 None
```

`transition` 不是只保存一个环境的一步，而是保存**一个控制步中所有并行环境的一行数据**。如果 N=2048，那么 actions 的形状大致是 `[2048,29]`；它代表 2048 个环境在同一个控制时刻各自执行的动作。下一控制步会复用同一个 transition 对象覆盖这些字段。

`self.amp_transition` 也采用同样的临时对象思想，但它当前只填写 AMP 的动作前特征；`self.transition` 服务 PPO。

### 代码段：保存策略裁剪幅度，以及固定数据的学习次数

**先把这段代码连起来看：**

```python
self.clip_param = clip_param
self.num_learning_epochs = num_learning_epochs
self.num_mini_batches = num_mini_batches
```

**这段在做什么：**clip_param 控制 PPO 损失的裁剪候选项；另外两个成员决定同一份 rollout 数据学几遍、每遍分几小批。当前主线为 5 遍、每遍 4 小批，总共 20 次参数更新。

**输入从哪里来：**clip_param、num_learning_epochs、num_mini_batches 参数。

**执行后得到什么：**三个配置成员；还没有切数据或反向传播。

**接到哪里：**update 创建数据生成器时读取遍数和批数，计算 actor 损失时读取 clip_param。

**再逐行拆开：**

**这一行**

```python
        self.clip_param = clip_param
```

```python
self.clip_param = clip_param
```

执行时，右边的 `clip_param` 是调用 `__init__` 时传入的局部参数（当前通常是浮点数 `0.2`）；左边的 `self.clip_param` 是当前 AMPPPO 对象里的成员。代码把这个数放进对象，但此刻不会裁剪数据。真正使用在 `update()`：`torch.clamp` 为策略比例 `ratio` 生成一个裁剪到 `[1-self.clip_param, 1+self.clip_param]` 的副本，当前就是 `[0.8, 1.2]`；损失还要比较裁剪项与未裁剪项，真实 ratio 不受硬性约束。例如旧策略密度为 `0.10`、当前密度为 `0.13`，真实比例为 `1.3`，裁剪候选比例为 `1.2`；优势为正时选择裁剪候选，优势为负时仍选择未裁剪项，以保留纠正方向。这个同一个参数也用于 critic 的 value clipping。

**这一行**

```python
        self.num_learning_epochs = num_learning_epochs
```

```python
self.num_learning_epochs = num_learning_epochs
```

这里保存一个整数，当前项目传入 `5`。**“学习 5 遍”不是把老师动作看 5 遍，也不是让机器人再和环境交互 5 次。**它的准确意思是：一次 rollout 采样结束后，网络对已经记录下来的同一批数据，重复做 5 轮“前向计算 → 算损失 → 反向传播 → 更新参数”。

如果环境数量为 `N`，每个环境在当前 rollout 采样 `T=24` 个控制步，就有 `N×24` 条 transition。`compute_returns()` 算好 returns 和 advantages 后，`update()` 反复读取这张固定数据表；`5` 表示这张表被完整遍历 5 次。观测、动作、reward 和 old log probability 不重新生成，改变的是 actor、critic 和 discriminator 的参数。

还要区分“老师动作”：专家动作主要作为 `amp_data` 提供给 discriminator，discriminator 学会区分“专家运动特征”和“策略运动特征”；策略在环境中得到 AMP reward 后，通过 PPO 的 surrogate loss 间接被推动到更像专家的运动方式。actor 不是拿专家动作逐关节复制。后面源码的 `range(self.num_learning_epochs)` 正是这层重复训练循环，所以它必须是整数。

**这一行**

```python
        self.num_mini_batches = num_mini_batches
```

```python
self.num_mini_batches = num_mini_batches
```

这里保存另一个整数，当前配置为 `4`。它的意思是：**每一遍 learning epoch 中，不把整张数据表一次性送进网络，而是切成 4 个小组；每个小组单独完成一次前向计算、反向传播和参数更新。**切的是展平后的整个 PPO 数据表，不是每个环境，也不是每个 episode。

为什么切开？第一，省显存：当前 rollout 的全部数据可能有几万条，每条还包含高维观测和动作，整批同时计算中间结果可能放不进 GPU。第二，一次 learning epoch 可以得到多次梯度更新：每组都是完整数据的一个随机子集，算出的梯度方向略有差异，连续更新通常比“一次 learning epoch 只更新一次”更充分。第三，这是 PPO 常见的 mini-batch 优化方式，随机打乱后的小组能减少固定排列带来的影响。代价是每组都会更新参数，后面的组看到的是前面组更新过的新参数。

例：若 `N=2`、`T=24`，共有 `2×24=48` 条 transition；4 个 mini-batch 就是每组 `48÷4=12` 条。每组都会经历一次 `loss.backward()` 和 `optimizer.step()`，所以 `5` 遍、每遍 `4` 组，通常就是一次 `update()` 中 `5×4=20` 次参数更新。源码 `mini_batch_generator()` 里的外层 `for epoch` 和内层 `for i` 就是在做这件事；当前实现随机产生一次索引顺序，5 遍复用这套顺序。

如果 `N=2048`，当前 rollout 是 `2048×24=49152` 条 transition，每组为 `12288` 条，仍然约 20 次 `optimizer.step()`。

### 代码段：保存各损失权重、收益计算参数和梯度限制

**先把这段代码连起来看：**

```python
self.value_loss_coef = value_loss_coef
self.entropy_coef = entropy_coef
self.gamma = gamma
self.lam = lam
self.max_grad_norm = max_grad_norm
self.use_clipped_value_loss = use_clipped_value_loss
```

**这段在做什么：**将 critic 损失权重、探索熵权重、折扣系数、GAE 系数、梯度上限与价值裁剪开关保存下来。不同设置用于不同阶段，不是六行都在训练。

**输入从哪里来：**初始化参数中的六个训练设置。

**执行后得到什么：**对应的 self 成员。

**接到哪里：**gamma/lam 用于计算学习目标，其他设置用于 update 的损失或参数更新。

**再逐行拆开：**

**这一行**

```python
        self.value_loss_coef = value_loss_coef
```

```python
self.value_loss_coef = value_loss_coef
```

保存 critic 损失的权重，默认 `1.0`。`update()` 先用 `returns_batch` 和 critic 预测的 `value_batch` 算 `value_loss`，再放进总损失：`surrogate_loss + self.value_loss_coef * value_loss - ... + amp_loss + grad_pen_loss`。如果 value loss 是 `2.0`，权重为 `1.0` 时贡献 `2.0`；权重为 `0.5` 时贡献 `1.0`。它改变的是 critic 项对总梯度的相对影响，不会修改 returns。

**这一行**

```python
        self.entropy_coef = entropy_coef
```

```python
self.entropy_coef = entropy_coef
```

保存熵正则权重，构造函数默认是 `0.0`，但当前 G1 出拳任务配置传入 `0.005`，会额外鼓励探索。总损失里是 `- self.entropy_coef * entropy_batch.mean()`：因为优化器在最小化 loss，熵越大，被减掉的项越大，模型就更倾向保留随机性；系数为 0 时这项没有影响。

**这一行**

```python
        self.gamma = gamma
```

```python
self.gamma = gamma
```

保存未来奖励折扣因子，当前配置为 `0.99`。它在 `compute_returns()` 中参与 TD 目标和 GAE：两步后的价值大致乘 `0.99²`。它不是把环境每一步 reward 直接乘 `0.99`，而是计算 critic 学习目标时降低未来信息的权重。

**这一行**

```python
        self.lam = lam
```

```python
self.lam = lam
```

保存 GAE 的平滑参数，当前为 `0.95`。`gamma` 控制未来奖励的时间折扣，`lam` 控制 TD 误差向更早时刻累积多远；源码递推是 `advantage = delta + not_done * gamma * lam * advantage`。`lam` 越接近 1，通常参考更长的轨迹、方差更大；越小则更依赖近处信息。

**这一行**

```python
        self.max_grad_norm = max_grad_norm
```

```python
self.max_grad_norm = max_grad_norm
```

保存梯度范数上限，默认 `1.0`。在每个 mini-batch 完成 `loss.backward()` 后，源码调用 `clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)`；如果 actor/critic 梯度整体范数超过 1.0，就按比例缩小梯度再交给 Adam。它裁剪的是梯度，不是参数值、reward 或 observation；当前这行只是保存阈值，真正裁剪在后面的更新步骤发生。

**这一行**

```python
        self.use_clipped_value_loss = use_clipped_value_loss
```

```python
self.use_clipped_value_loss = use_clipped_value_loss
```

保存布尔开关，默认 `True`。在 `update()` 里为 `True` 时，critic 的新预测相对旧 value 的变化也限制在 `±clip_param` 内，并在普通平方误差和裁剪后的平方误差之间取较大者；为 `False` 时直接使用 `(returns_batch - value_batch).pow(2).mean()`。它只控制 critic 分支，不决定 actor 的 policy ratio clipping。

**补充知识：把两个“遍数”放在一起看**

`num_learning_epochs` 和 `num_mini_batches` 要一起读：前者回答“整份 rollout 重复看几遍”，后者回答“每看一遍切成几组”。`5` 和 `4` 的组合就是同一份数据看 5 遍、每遍 4 组，共 20 个 mini-batch 更新；“一遍”不是一次 `optimizer.step()`，而是包含 4 次 step，也不是一次 episode。

**本节小结：**初始化接收网络和专家数据，创建临时记录、AMP replay 和 optimizer，保存设置。两个遍数参数决定一次 rollout 的重复使用方式，其余参数分别控制 PPO 裁剪、critic/熵权重、折扣与 GAE、梯度裁剪及 value-loss 分支。PPO 存储仍要等下一节分配。

## 3. 分配 PPO 存储，检查训练/测试模式

**先看这几行整体在做什么：**`init_storage()` 在采样前按环境数、采样步数和维度分配当前 rollout 的 PPO 数据表；`test_mode()` 和 `train_mode()` 是两个模式切换包装函数。这里没有采样、算损失或更新参数。

### 代码段：按并行环境数和采样长度分配 PPO 空表

**先把这段代码连起来看：**

```python
def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
    self.storage = RolloutStorage(
        num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)
```

**这段在做什么：**init_storage 只有这一段：先创建固定尺寸的 RolloutStorage。比如 2 个环境各采 24 个控制步，要预留 48 条经历的位置；此时里面还没有真实采样结果。

**输入从哪里来：**环境数、每环境采样步数、actor/critic 观测维度、动作维度与设备。

**执行后得到什么：**self.storage：已分配的空 rollout 表。

**接到哪里：**以后每次 process_env_step 调用 add_transitions，才填入一个控制步对应的所有环境数据。

**再逐行拆开：**

**这一行**

```python
    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
```

定义分配 PPO 存储的方法。runner 传入环境数量、每个 rollout 的控制步数，以及观测/动作的形状。

**这段代码（同一条语句）**

```python
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)
```

创建 PPO 存储对象，参数列表续写在下一行。

这行调用发生在训练真正开始采样之前，但它**不是把某条 transition 存进 storage**。它调用 `RolloutStorage.__init__()`，先按已知尺寸分配当前 rollout 要用的张量表，并把所有元素初始化为 0（或 `None`，取决于字段）。此时还没有真实的 observation、action、reward；真实数据要在之后每个控制步由 `add_transitions()` 写进去。

例如：环境数为 2，每个 rollout 24 个控制步，动作长度为 3，动作表就需要 `[24,2,3]` 的空间。可以理解为 24 张表，每张两行，每行三个动作数。

`shape` 是数字数组各方向的大小。`[2,3]` 是两行三列；`tensor` 即“张量”，这里先把它看成可以在 CPU/GPU 上计算的数字数组。

为什么不能只保留一个 `transition`？因为 PPO 更新需要一段时间上的数据：每个环境连续 24 步的观测、动作、奖励、done、旧策略概率和价值预测，才能计算 returns、GAE advantages，并随机切成 mini-batch。一个临时对象只能装“当前这一步”；`storage` 才能把第 0～23 步全部留下来。可以把它想成：

```text
transition：当前正在填写的一张小票
storage：当前 rollout 的 24 个控制步组成的整本账
```

每一步的顺序是：`act()` 填 transition 的观测/动作/旧预测 → 环境 `step()` → `process_env_step()` 补 reward/done → `storage.add_transitions(transition)` 把这一行复制到 storage 的第 `step` 行 → `transition.clear()` 清空临时小票，准备下一步。24 步写满后，storage 才交给 `compute_returns()` 和 `update()`。update 结束时 `storage.clear()` 重置写入位置，下一次 rollout 重新使用这些表。

C++ 类比是先创建固定容量的二维数组，再用一个临时结构填行：

```cpp
RolloutStorage storage(24, 2, 3); // 分配当前 rollout 的表格，不代表已经写入真实 transition
Transition transition;            // 当前一步的临时变量
for (int t = 0; t < 24; ++t) {
    act(transition);
    env.step(transition.action);
    storage.add(t, transition);   // 把当前行复制进整本账
    transition.clear();
}
```

所以“存一步”和“存很多步”不是重复设计：前者让当前动作执行前后可以逐步补齐字段，后者让 PPO 在一次 rollout 采样结束后拥有完整时间片段来计算目标和训练。

**现在跳到 `RolloutStorage.__init__` 看实际源码。** 文件：[打开 rollout_storage.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py:53)。

**被调用函数总览：**这个初始化函数只按尺寸分配表，不收集真实经历。输入为环境数、采样长度、两类观测维度、动作维度和设备；输出为一组可按时间位置填写的张量表及写入指针。

**调用内部子段 A：接收尺寸参数并保存表结构设置（rollout_storage.py 中的实现）**

```python
    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape,
                 device='cpu'):

        self.device = device

        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape

        # Core
```

**这个子段的整体作用：**接收尺寸参数并保存表结构设置。执行结果交给下一子段。

**子段内逐行分析：**

- `def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape,`：num_envs 是并行环境数；num_transitions_per_env 是每环境 rollout 的控制步数。形状参数指定每条记录有多少个观测数和动作数，device 指定 CPU/GPU。函数签名续写在下一行。

- `self.device = device`：保存设备，供下面每张表分配数据时使用。

- `self.obs_shape = obs_shape`：保存 actor 观测形状，例如 [100] 表示每个环境有 100 个观测数。

- `self.privileged_obs_shape = privileged_obs_shape`：保存 critic 专用观测形状。没有专用观测时的约定是首元素为 None。

- `self.actions_shape = actions_shape`：保存动作形状，例如 [29] 表示每个环境输出 29 个动作分量。

**调用内部子段 B：分配观测、奖励、动作与结束标记表（rollout_storage.py 中的实现）**

```python
        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)
        if privileged_obs_shape[0] is not None:
            self.privileged_observations = torch.zeros(num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device)
        else:
            self.privileged_observations = None
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # For PPO
```

**这个子段的整体作用：**分配观测、奖励、动作与结束标记表。执行结果交给下一子段。

**子段内逐行分析：**

- `self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)`：zeros 先用 0 填满预留空间。2 个环境、24 步、100 维观测得到 [24,2,100]；*obs_shape 将形状列表展开成尺寸参数。0 是占位，不是真实观测。

- `if privileged_obs_shape[0] is not None:`：检查是否需要另建 critic 专用观测表。

- `self.privileged_observations = torch.zeros(num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device)`：需要时按相同时间/环境结构分配 critic 观测位置。

- `else:`：没有专用 critic 观测时走这个分支。

- `self.privileged_observations = None`：保存 None；之后生成小批时 critic 复用普通观测。

- `self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)`：每个控制步、每个环境一个奖励，因此形状 [24,2,1]。

- `self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)`：每个位置留动作向量，例如 [24,2,29]。

- `self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()`：每个位置留一个结束标记，并用 byte 存成 0/1 数值。

**调用内部子段 C：分配 PPO 需要的旧预测、策略信息和学习目标表（rollout_storage.py 中的实现）**

```python
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
```

**这个子段的整体作用：**分配 PPO 需要的旧预测、策略信息和学习目标表。执行结果交给下一子段。

**子段内逐行分析：**

- `self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)`：旧动作的总对数密度，每条经历一个数。

- `self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)`：采样时旧 critic 的预测，每条经历一个数。

- `self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)`：预留 critic 学习目标位置；真正目标要在 compute_returns 后才有。

- `self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)`：预留 actor 优势位置；不是现在已经知道哪个动作好。

- `self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)`：旧动作分布的均值向量，维度与动作向量相同。

- `self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)`：旧动作分布的标准差向量，维度同样与动作相同。

**调用内部子段 D：记录容量，并初始化循环记忆和写入位置（rollout_storage.py 中的实现）**

```python
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        self.step = 0
```

**这个子段的整体作用：**记录容量，并初始化循环记忆和写入位置。执行结果交给下一子段。

**子段内逐行分析：**

- `self.num_transitions_per_env = num_transitions_per_env`：保存预留的控制步数，后面用于容量检查和倒序计算目标。

- `self.num_envs = num_envs`：保存环境数，生成小批时据此算样本总数。

- `self.saved_hidden_states_a = None`：actor 循环记忆暂时为空；普通 MLP 不需要。

- `self.saved_hidden_states_c = None`：critic 循环记忆也暂时为空。

- `self.step = 0`：下一次写入第 0 个控制步位置。此刻只是建表，真实记录数量仍为 0。

**结合这几个子段，再看例子与补充说明：**

对应输入逐句看：

- 保存 device、obs_shape、privileged_obs_shape、actions_shape，以便后续使用。
- `self.observations` 分配 `[时间步,环境数,观测长度]` 的表。
- `if privileged_obs_shape[0] is not None`：有单独的 critic 观测就分配一张表，否则用 None 表示不另外存。
- rewards、dones、values、returns、advantages、actions_log_prob 每个环境每步只存一个数，所以最后一维是 1。
- actions、mu、sigma 每个环境每步存一个动作长度的向量。
- `.byte()` 把 done 存成小整数类型，0/1 对应没结束/结束。
- `*obs_shape` 等是拆开形状列表。例如 `*[4]` 在参数里提供一个 4。
- `saved_hidden_states_a/c=None` 为循环网络留位置，当前普通 MLP 不使用。
- `self.step=0`：当前 rollout 从第 0 个控制步的位置开始写。

这里同时准备了学习目标的空表，但 returns/advantages 此时还没有计算。

### 代码段：test_mode：尝试切换评估模式

**先把这段代码连起来看：**

```python
def test_mode(self):
    self.actor_critic.test()
```

**这段在做什么：**这是一个包装函数，想通过调用网络的方法来切换评估状态。但这份源码实际写的是 .test()，当前 ActorCritic 没有此方法，执行这里会出错；标准 PyTorch 接口通常是 .eval()。

**输入从哪里来：**self.actor_critic 网络对象。

**执行后得到什么：**设计意图是切换模式；当前接口不能按这个意图正常执行。

**接到哪里：**切模式与更新参数不同；下面 train_mode 同样只是模式切换。

**再逐行拆开：**

**这一行**

```python
    def test_mode(self):
```

定义名为 `test_mode` 的方法。仅定义不会执行，必须有人调用这个方法；当前源码搜索不到 runner 对它的调用。

把它和 `train_mode()` 放在一起看：它们本来应该是“切换网络模式”的两个小包装函数，不是开始或结束一次 iteration（PPO 训练迭代）。`test_mode()` 的预期语义是进入评估模式，`train_mode()` 的预期语义是回到训练模式。

**这一行**

```python
        self.actor_critic.test()
```

把点号从左到右读：`self` 是 AMPPPO 对象，`self.actor_critic` 是其中保存的 ActorCritic 网络对象，`.test()` 是准备调用这个网络的 test 方法。这个包装函数的设计意图是：runner 进入评估阶段时调用 `alg.test_mode()`，由算法把 actor/critic 切换到测试状态。

**查过当前 `ActorCritic` 源码后，这里并没有 `test()` 方法；它继承的标准 PyTorch `nn.Module` 也不提供这个方法。**因此对当前普通 ActorCritic 真正调用到这行，会报找不到属性的 `AttributeError`。

不能把它讲成“已经正确切换到了测试模式”。PyTorch 标准方法是 `.eval()`；这一行存在接口问题，本文只解释，不修改服务器代码。若真的执行 `alg.test_mode()`，当前会在 `self.actor_critic.test()` 处报 `AttributeError`，因为当前 ActorCritic 没有自定义 `test()`，`nn.Module` 也没有这个标准方法。若项目作者想使用 PyTorch 的评估模式，通常应调用 `self.actor_critic.eval()`；但 `.eval()` 也不会自动跑测试回合、清空 storage 或关闭梯度。

这里也别混淆三件事：

- `.eval()` 设置网络为评估模式，影响 Dropout/BatchNorm 等层的行为，不负责跑完整测试任务。
- `torch.no_grad()` / `inference_mode()` 控制是否建立梯度计算图。
- `act_inference()` 决定这里推理时直接用动作均值，而不是按同样方式随机采样。

当前 actor/critic 是 Linear 与激活函数组成的 MLP，没有 Dropout/BatchNorm，模式切换未必改变它的数值输出；但这不使 `.test()` 成为有效方法。

### 代码段：train_mode：设置网络的训练模式标记

**先把这段代码连起来看：**

```python
def train_mode(self):
    self.actor_critic.train()
```

**这段在做什么：**调用继承自 PyTorch nn.Module 的 train()，递归设置网络及子模块的训练模式标记。这里没有损失、反向传播或参数更新。

**输入从哪里来：**self.actor_critic 网络对象。

**执行后得到什么：**网络的 training 标记设为 True。

**接到哪里：**真正的学习发生在 update 的 backward 和 step。

**再逐行拆开：**

**这一行**

```python
    def train_mode(self):
```

定义切换训练模式的方法。

**这一行**

```python
        self.actor_critic.train()
```

调用网络从 `nn.Module` 继承的 `.train()`，默认把 `actor_critic.training` 设为 `True`，并递归设置 actor、critic 及其子模块的 `training=True`。ActorCritic 自己的文件里没有定义 `train`，是因为它继承了 PyTorch 的父类方法。

这里的“train”是**模式名**，不是“马上训练一次”。这行不会读取 storage，不会采样环境，不会计算 loss，不会执行 `backward()`，也不会执行 `optimizer.step()`。真正的参数训练仍然要等 `update()` 中的前向计算、损失、反向传播和优化器更新。

模式开关主要影响 Dropout、BatchNorm 等层：训练模式下 Dropout 可能随机丢弃神经元，BatchNorm 更新统计量；评估模式下通常关闭这些行为。当前 ActorCritic 主要是 Linear 和激活函数，没有 Dropout/BatchNorm，所以切换 `train()`/`eval()` 通常不会改变数值输出，但仍然表达了当前阶段。

因此，若代码写成 `alg.train_mode()`，实际调用链是：`AMPPPO.train_mode()` → `self.actor_critic.train()` → PyTorch 设置网络模式标志；它只完成模式切换，不等于“执行一次 learning epoch”。

**本节小结：**`init_storage()` 先分配当前 rollout 的空表；每个控制步用 `transition` 临时填写，再复制进 `storage`；`test_mode()` 的设计意图是评估模式，但当前 `.test()` 接口不存在；`train_mode()` 调用 PyTorch 的 `.train()` 只切换模式，不更新参数。

## 4. act：选动作，记录动作前的信息

**函数总览：**runner 每个控制步先调用 `act()`。它用当前观测让 actor 产生动作，用 critic 估计当前价值，并把动作、旧 log probability、旧均值/标准差、观测和 AMP 当前特征暂存在 `transition`；最后只把动作返回给环境。此时 reward 和 done 还不知道。

### 代码段：接收当前观测；循环网络才保存记忆

**先把这段代码连起来看：**

```python
def act(self, obs, critic_obs, amp_obs):
    if self.actor_critic.is_recurrent:
        self.transition.hidden_states = self.actor_critic.get_hidden_states()
```

**这段在做什么：**act 在动作执行前调用。若网络有循环记忆，先记录选动作时的记忆；当前普通 MLP 的 is_recurrent=False，因此跳过这个分支。

**输入从哪里来：**当前 actor 观测 obs、critic 观测 critic_obs、AMP 特征 amp_obs。

**执行后得到什么：**循环网络情况下的 hidden_states；当前 MLP 不生成这项。

**接到哪里：**下面根据当前观测选动作，并计算当前价值。

**再逐行拆开：**

**这一行**

```python
    def act(self, obs, critic_obs, amp_obs):
```

定义选动作的方法，由 runner 在环境执行动作**之前**调用。

三个输入都是当前时刻的信息：`obs` 给 actor 选动作；`critic_obs` 给 critic 估收益；`amp_obs` 给判别器描述运动。目标位置能帮助 actor 决定朝哪里出拳，关节运动则帮助 AMP 判别器比较动作模式，因此三者不需要是同一个向量。

**这一行**

```python
        if self.actor_critic.is_recurrent:
```

检查是否为带记忆的循环网络。当前普通 ActorCritic 在类中设置 `is_recurrent=False`，所以不进这个分支。

**这一行**

```python
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
```

仅在循环网络分支保存当时的 hidden states（网络记忆）。当前 MLP 不执行这行，也没有对应 get_hidden_states 方法；不要把分支里的调用当成无条件发生。

**补充知识：什么是“带记忆的循环网络”**

普通 MLP 每次只把当前观测送入网络，直接得到动作；它没有会从上一步保留下来的内部状态：

```text
obs_t ──> MLP ──> action_t
```

循环网络（Recurrent Neural Network，RNN）会额外维护一个 hidden state，可以把它理解成网络对过去几步信息的压缩摘要：

```text
obs_t + hidden_{t-1} ──> RNN ──> hidden_t ──> action_t
```

常见的循环结构包括 RNN、GRU 和 LSTM。`hidden_t` 不是机器人动作，也不是人工指定的记忆内容，而是网络根据当前观测和上一时刻状态计算出的向量。例如机器人当前只看到腿关节角度，单独看这一帧无法判断腿是在向前摆还是向后摆；循环网络可以从前几帧的角度变化中推断运动方向和动作阶段。

它适合部分可观测任务：摄像头暂时看不到目标、传感器缺少速度、当前一帧无法判断运动趋势时，过去信息能帮助 actor 选动作，也能帮助 critic 估计价值。代价是训练时必须保留时间顺序和初始 hidden state，不能把每条 transition 完全当成互不相关的样本。

因此 PPO storage 为循环网络预留了 `saved_hidden_states_a`（actor 记忆）和 `saved_hidden_states_c`（critic 记忆）。采样时保存每一步开始前的记忆；更新时按轨迹取出，再把对应记忆传回网络。如果回合结束，还要用 `dones` 清零记忆，避免上一个 episode 的信息泄漏到下一个 episode。

当前 beyondAMP 代码使用的是 `nn.Sequential` 组成的普通 MLP：`ActorCritic.is_recurrent = False`，没有 GRU/LSTM，`get_hidden_states()` 分支不会执行，storage 里的循环记忆字段保持 `None`，更新时也走普通的 `mini_batch_generator()`。所以你现在学习的配置实际上是“无记忆策略”；代码保留循环网络分支，是为了兼容其他配置。

### 代码段：用 actor 选动作，用 critic 估计当前价值

**先把这段代码连起来看：**

```python
aug_obs, aug_critic_obs = obs.detach(), critic_obs.detach()
self.transition.actions = self.actor_critic.act(aug_obs).detach()
self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
```

**这段在做什么：**把观测作为固定输入。actor 给出动作分布并随机抽取动作，critic 给出对未来累计收益的预测；两种结果先存到一步临时记录。动作此时还没有送到环境执行。

**输入从哪里来：**当前 obs、critic_obs 与已有网络参数。

**执行后得到什么：**transition.actions 和 transition.values；每个环境一行。

**接到哪里：**下一段要保存这次选动作时的策略分布，供之后与新策略比较。

**再逐行拆开：**

**这一行**

```python
        aug_obs, aug_critic_obs = obs.detach(), critic_obs.detach()
```

一次赋值到两个名字：左边 `aug_obs` 接右边第一个结果，`aug_critic_obs` 接第二个。这里的 `aug` 只是变量名，当前没有额外做数据增强。

`.detach()` 的核心作用是**切断自动求导关系**：后面用这个张量计算 loss 时，梯度不会沿它回到采样时的 actor/critic。它通常与原张量共享底层数据，所以不是“复制一份完全独立的数组”。如果只想切断梯度，使用 `detach()`；如果只想复制数据，使用 `clone()`；如果两个要求都要，通常使用 `clone().detach()`。

**补充知识：`clone()` 和 `detach()` 的区别**

可以用两个问题判断：

| 问题 | `clone()` | `detach()` |
|---|---|---|
| 是否创建新的数据存储 | 是，得到数据副本 | 通常否，共享底层存储 |
| 是否保留自动求导关系 | 保留，梯度仍可回到原张量 | 切断，不再向前传梯度 |

例子：

```python
x = torch.tensor([1.0], requires_grad=True)
y = x.clone()          # y 是新数据，但仍连接计算图
z = x.detach()         # z 通常共享 x 的数据，但不连接计算图
w = x.clone().detach() # 新数据 + 不连接计算图
```

如果执行 `y.sum().backward()`，梯度可以回到 `x`；如果用 `z` 或 `w` 算 loss，梯度不会回到 `x`。另一方面，对 `z` 做原地修改可能影响 `x`，因为它们共享存储；`w` 是独立副本，不会影响 `x`。

C++ 可以粗略类比：`clone()` 像复制一份 `std::vector`；`detach()` 更像得到一个不负责反向传播的视图/引用；`clone().detach()` 像先复制 vector，再把它当成普通数据使用。PyTorch 的 tensor 还带有设备、dtype 和自动求导信息，所以这个类比只帮助理解核心差别。

**补充知识：先理解“张量”是什么**

PyTorch 的 **tensor（张量）** 可以先看成“能放在 CPU/GPU 上、能进行批量数学运算的多维数字数组”。维度数量不固定：

```python
a = torch.tensor(3.0)                 # 0 维：一个数，shape=[]
b = torch.tensor([1.0, 2.0, 3.0])     # 1 维：向量，shape=[3]
c = torch.zeros(2, 3)                 # 2 维：矩阵，shape=[2,3]
d = torch.zeros(24, 2048, 58)        # 3 维：时间×环境×AMP特征
```

张量除了保存数字，还带有一些元信息：`shape`（每个方向多长）、`dtype`（如 `float32`）、`device`（CPU 还是 GPU），以及可选的自动求导信息。PPO 里的 observation、action、reward、value 都通常是 tensor；例如 `[2048, 29]` 的 action tensor 表示 2048 个并行环境、每个环境 29 个动作值。

**补充知识：`detach()` 具体做了什么**

假设：

```python
x = torch.tensor(2.0, requires_grad=True)
y = x * 3
z = y.detach()
loss = z * 4
```

执行后数字仍然是：

```text
x = 2
y = 6
z = 6
loss = 24
```

`detach()` 没有把 `6` 改成别的数，也没有删除 `z` 这个 tensor。它做的是在自动求导关系上“截断”：

```text
原来：x ──乘 3──> y ──乘 4──> loss
现在：x ──乘 3──> y     z ──乘 4──> loss
                              ↑
                         这里不再连回 x
```

如果用 `y` 计算 loss，反向传播会得到 `d(loss)/dx = 12`；如果用 `z` 计算，loss 不再依赖一条可求导的 `x→y` 路径，梯度不会回到 `x`。因此可以把 `detach()` 记成：**保留当前数值，切断从后续 loss 回到之前网络的梯度路径**。

用代码查看时，常见现象是：

```python
y.requires_grad  # True
z.requires_grad  # False
z.grad_fn        # None
```

`detach()` 得到的结果通常与原 tensor 共享底层存储，所以它不是深复制。如果只读没有问题；如果要修改且不影响原 tensor，应使用 `y.clone().detach()`。

**这一行**

```python
        self.transition.actions = self.actor_critic.act(aug_obs).detach()
```

从右往左看执行：把观测交给 ActorCritic.act，得到动作；detach；保存到临时记录的 actions 格子。先跳进去看动作怎样产生。这里的 detach 表达“采样动作作为固定记录”的用法；当前 Normal.sample() 返回的动作本来就不带梯度，runner 采样时也在 inference_mode 中，不能理解为每次都切断了一条原本存在的动作计算图。

**现在跳到 `ActorCritic.act` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:127)。

```python
    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()
```

第一句刷新当前动作分布；第二句从这个分布随机抽一个动作并返回。这里的动作还没有被机器人执行。下面继续跳到 update_distribution。

**现在跳到 `ActorCritic.update_distribution` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:122)。

```python
    def update_distribution(self, observations):
        mean = self.actor(observations)
        std = self.std.to(mean.device)
        self.distribution = Normal(mean, mean*0. + std)
```

逐行解释：

1. `mean = self.actor(observations)`：把观测送进 actor MLP，得到每个关节动作分量的均值。神经网络这次计算叫“前向计算”。
2. `std = self.std.to(mean.device)`：取得动作标准差，确保设备一致。当前可训练 std 是独立参数向量，不是这个 actor 根据观测输出的速度。
3. `Normal(mean, mean*0. + std)`：创建正态分布。`mean*0.` 生成与 mean 同形状的零，再加上 std，让每个环境都有对应标准差。保存为 `self.distribution`。

教学例子：一个动作分量 mean=0.3、std=0.1，可以抽到 0.24，也可以抽到 0.38。mean 表达倾向，std 表达分散程度；正态分布不只允许均值加减一个 std 内的数。

两个环境、三个关节的动作像这样：

```text
[[ 0.24, -0.10, 0.05],   ← 环境 0
 [-0.30,  0.40, 0.10]]   ← 环境 1
shape=[2,3]
```

在当前环境配置里，这些控制量经缩放并加默认关节位置后成为关节位置目标，不是机器人实际已经到达的角度，也不是直接力矩。

**回到 AMPPPO 这一行：**得到的动作保存到 transition.actions，稍后会交给环境。

**这一行**

```python
        self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
```

同样先调用 evaluate，再 detach，再保存旧价值预测。这里是 critic 估计，不是动作执行后的真实奖励。

**现在跳到 `ActorCritic.evaluate` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:138)。

```python
    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value
```

第一句把 critic 观测送入 critic 网络，得到每个环境一个价值预测；第二句把结果返回。

例如输出 `[[2.0],[3.0]]`，shape 为 `[2,1]`。意思是 critic 估计两个环境从当前往后的折扣累计奖励分别为 2 和 3，不是当前一步奖励，也不是成功概率。

回到这一行：把这份采样时的预测存到 transition.values。

### 代码段：记录旧策略：动作对数密度、均值和标准差

**先把这段代码连起来看：**

```python
self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
self.transition.action_mean = self.actor_critic.action_mean.detach()
self.transition.action_sigma = self.actor_critic.action_std.detach()
```

**这段在做什么：**保存采样时的策略证据。旧 log probability 用于之后计算同一个动作的新旧密度比；旧均值和标准差用于比较整个分布的 KL。

**输入从哪里来：**刚选出的动作，以及 actor 刚建立的动作分布。

**执行后得到什么：**transition.actions_log_prob、action_mean、action_sigma。

**接到哪里：**update 会重新计算当前策略的相应数值，旧记录保持为参照。

**再逐行拆开：**

**这一行**

```python
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
```

把刚选出的整个动作向量交给 `get_actions_log_prob`，计算**采样当时的策略**对这个动作的 log probability；`detach()` 后保存到 `transition.actions_log_prob`。

这里的“旧”不是旧动作，也不是旧 reward，而是“动作被采样时的旧策略网络”。这一行保存的是一个固定参照值，等 `update()` 时与当前网络重新算出的 log probability 比较：

```python
ratio = torch.exp(actions_log_prob_batch - old_actions_log_prob_batch)
```

因为 `log(a)-log(b)=log(a/b)`，再 `exp` 后就是：当前策略给这个已经执行过的动作的密度 ÷ 采样时旧策略给它的密度。这个 ratio 是 PPO 判断“当前策略相对旧策略改了多少”的核心。保存时 `detach()` 是为了不让后面的更新梯度回到采样阶段的旧计算图；旧策略记录应当是固定数字。

**现在跳到 `ActorCritic.get_actions_log_prob` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:131)。

```python
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
```

这一行分成两步：

- `self.distribution.log_prob(actions)`：每个动作分量得到一个 log density（对数密度）。
- `.sum(dim=-1)`：沿最后一维，也就是关节动作维度，求和。两个环境、三个动作分量时，从 `[2,3]` 变成 `[2]`。

连续动作的精确某个值的概率不是这里的密度。暂时把它记成“旧策略对已选动作的倾向记录”，第 7 节的 actor 策略损失段比较新旧密度时再用。对数可以让乘积变成求和，也便于数值计算。

**这一行**

```python
        self.transition.action_mean = self.actor_critic.action_mean.detach()
```

读取采样时动作分布的均值，`detach()` 后保存到 `transition.action_mean`。均值不是已经执行的动作：正态分布会围绕均值随机采样，所以 action 可能是 `0.24`，均值可能是 `0.30`。

它的主要用途是后面计算旧分布与当前分布的 KL 散度。更新时当前网络根据同一个旧观测重新得到新均值，再和这里保存的旧均值比较。它不会直接作为专家动作，也不会直接作为 PPO 的 action 输入。这里没有括号，因为 `action_mean` 是 `@property`，访问属性时 Python 会自动执行对应 getter。

**现在跳到 `ActorCritic.action_mean` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:110)。

```python
    @property
    def action_mean(self):
        return self.distribution.mean
```

`@property` 允许写 `对象.action_mean` 时执行这个函数，而不需要写 `对象.action_mean()`。返回的就是当前 Normal 分布的 mean。采样动作可能偏离均值，所以 action_mean 与 actions 不应默认相等。

**这一行**

```python
        self.transition.action_sigma = self.actor_critic.action_std.detach()
```

读取采样时动作分布的标准差，`detach()` 后保存到 `transition.action_sigma`。标准差表示动作分布有多分散，例如均值 `0.30`、标准差 `0.10` 表示动作通常围绕 `0.30` 有一定随机波动；它不是关节速度，也不是动作幅度上限。

保存旧均值和旧标准差，是为了在 `update()` 中构造旧正态分布与当前正态分布的 KL 监测值。KL 较大，说明策略在更新里改变得太多，adaptive learning-rate 分支会降低学习率；KL 很小则可能提高学习率。构造函数默认使用 `fixed`，但当前 G1 出拳任务配置传入 `schedule="adaptive"`，所以会执行 KL 监测与学习率调整。

**现在跳到 `ActorCritic.action_std` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:114)。

```python
    @property
    def action_std(self):
        return self.distribution.stddev
```

同样通过 @property 读取，返回当前分布的标准差。它不是“动作速度”。

**补充知识：三个“旧策略记录”放在一起看**

假设某个环境某一步：

```text
旧均值 old_mu       = 0.30
旧标准差 old_sigma   = 0.10
实际采样动作 action  = 0.24
旧策略 log_prob      ≈ 1.204（这一维动作的 log density）
```

这四个值的关系是：旧均值和旧标准差描述“当时的正态动作分布”，实际 action 是从这个分布抽到的一个结果，old log probability 记录旧分布对这个结果的支持程度。之后网络参数更新了，当前策略可能变成 `new_mu=0.45`、`new_sigma=0.08`，于是：

- `new_log_prob - old_log_prob` 再取 `exp`，得到 PPO 的 `ratio`，决定这个已执行动作的策略权重怎样变化；
- `old_mu/old_sigma` 与 `new_mu/new_sigma` 用来计算 KL，监测整个动作分布改变得是否过大。

所以三者分工不同：

| 保存量 | 记录的是什么 | 后面主要用途 |
|---|---|---|
| `old_actions_log_prob` | 旧策略对实际采样动作的 log probability | PPO 的新旧策略 ratio |
| `old_mu` | 旧策略正态分布的均值 | KL 监测 |
| `old_sigma` | 旧策略正态分布的标准差 | KL 监测 |

它们都必须在采样时保存，因为等 `update()` 中参数已经变化后，再用当前网络重算就无法知道“更新前的参照策略”了。

### 代码段：保存动作前的观测和 AMP 特征，并返回动作

**先把这段代码连起来看：**

```python
self.transition.observations = obs
self.transition.critic_observations = critic_obs
self.amp_transition.observations = amp_obs
return self.transition.actions
```

**这段在做什么：**记下机器人在做这个动作之前看到什么、处于什么运动状态，然后把动作交还 runner。这里保存的是 AMP 前一帧，后一帧要等环境执行动作才能知道。

**输入从哪里来：**obs、critic_obs、amp_obs，以及刚生成的动作。

**执行后得到什么：**两类观测、AMP 临时记录和返回给 runner 的动作。

**接到哪里：**runner 接着调用 env.step；知道奖励和下一状态后，才调用 process_env_step。

**再逐行拆开：**

**这一行**

```python
        self.transition.observations = obs
```

保存动作执行前的 actor 观测。后面学习时要知道“当时看到什么”。

**这一行**

```python
        self.transition.critic_observations = critic_obs
```

保存动作执行前的 critic 观测。critic 更新时仍要用当时的信息。

**这一行**

```python
        self.amp_transition.observations = amp_obs
```

在另一个临时记录里保存当前 AMP 特征：

```python
self.amp_transition.observations = amp_obs
```

这里的 `amp_obs` 是 runner 在本次 `act()` 调用前保存的当前时刻特征。源码这里直接赋值，没有调用 `detach()` 或 `clone()`；它保存对传入张量对象的引用。下一时刻还没有产生，所以先只保存转移的前半部分；等环境执行动作后，runner 才会得到下一 AMP 特征。

**这一行**

```python
        return self.transition.actions
```

把动作返回给 runner。返回的是动作，不是 reward；这次动作还没在环境中做。

**本节小结：**act 选动作，保存旧分布与旧价值、当前观测。reward/done 仍是空的。

然后 runner 调用环境 `step(actions)`，机器人执行动作；runner 再用前后 AMP 特征计算模仿奖励，并与环境任务奖励混合，才进入下一节。当前公式是 `训练奖励=0.3×AMP奖励+0.7×任务奖励`。比如 AMP 奖励 0.4、任务奖励 0.2，得到 0.26。奖励评价行为，后面的损失才规定怎样更新参数，两者不是同一个数。

## 5. process_env_step：补执行结果，分别存档

**函数总览：**环境执行完 `act()` 返回的动作后，runner 才知道 reward、done、超时信息和下一时刻 AMP 特征。`process_env_step()` 把这些结果补进临时记录，分别写入 PPO storage 和 AMP replay buffer，最后清空两个临时记录，为下一控制步准备。

### 代码段：接收执行结果，补上奖励与回合结束标记

**先把这段代码连起来看：**

```python
def process_env_step(self, rewards, dones, infos, amp_obs):
    self.transition.rewards = rewards.clone()
    self.transition.dones = dones
```

**这段在做什么：**process_env_step 在动作执行后调用。把混合后的训练奖励复制到临时记录，再保存哪些环境结束了回合；奖励要复制，因为下一段可能原地修改它。

**输入从哪里来：**runner 传入的 rewards、dones、infos、动作后的 amp_obs。

**执行后得到什么：**transition.rewards 和 transition.dones。

**接到哪里：**接着检查是否有时间上限截断，需要对存储奖励作补偿。

**再逐行拆开：**

**这一行**

```python
    def process_env_step(self, rewards, dones, infos, amp_obs):
```

runner 在动作执行与奖励混合之后调用。`rewards` 是混合后的训练奖励；`dones` 是各环境是否结束；`infos` 是额外信息字典；这里的 `amp_obs` 是下一时刻 AMP 特征。

下一 AMP 特征不是 `process_env_step()` 自己计算的，来源在 runner 的循环里：

```python
actions = self.alg.act(obs, critic_obs, amp_obs)
obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states = self.env.step(actions, not_amp=False)
next_amp_obs = self.env.get_amp_observations()
...
next_amp_obs_with_term = torch.clone(next_amp_obs)
next_amp_obs_with_term[reset_env_ids] = terminal_amp_states
...
self.alg.process_env_step(..., next_amp_obs_with_term)
```

因此一次控制步的两个 AMP 特征是：`act()` 保存的 `amp_obs`（动作执行前，记作 `z_t`）和环境 `step()` 后通过 `get_amp_observations()` 得到的 `next_amp_obs`（动作执行后，记作 `z_{t+1}`）。如果某个环境刚刚 reset，runner 会把对应行替换成 `terminal_amp_states`，再作为这一条转移的终点特征。设计意图是接上复位前的结束状态；但当前 wrapper 获取特征的时机可能已在自动 reset 之后，所以仅凭变量名不能确定拿到了真正的终止帧，见最后的实现核查表。

**这一行**

```python
        self.transition.rewards = rewards.clone()
```

复制奖励，填入临时记录：

```python
self.transition.rewards = rewards.clone()
```

这里主要需要的是 `clone()` 的“新数据副本”作用。后面超时处理会执行类似：

```python
self.transition.rewards += self.gamma * correction
```

如果直接写 `self.transition.rewards = rewards`，两者可能指向同一个 tensor；原地 `+=` 就可能连 runner 手里的 `rewards` 一起改掉。`clone()` 让临时记录拥有独立的数据。

这里通常不需要用 `detach()` 来表达主要意图，因为环境 reward 一般本来就不需要连接 actor 的计算图；这行重点是避免后续原地修改污染输入。若一个张量既需要独立存储、又明确不想保留梯度关系，可以写 `tensor.clone().detach()`。

**补充知识：为什么 C++ 看起来可以直接赋值，Python 却要 `clone()`**

你的 C++ 直觉在“普通对象”情况下是对的：

```cpp
Reward rewards;
transition.rewards = rewards;
```

如果 `Reward` 的拷贝赋值运算符实现了真正的数据拷贝，那么两个对象各自有一份数据。只有写成指针赋值，才明显是两个指针指向同一个对象：

```cpp
transition.rewards = &rewards; // 两个指针指向同一对象
```

但 Python 的这句：

```python
self.transition.rewards = rewards
```

不是“把 rewards 里面的数字复制一份”，而是让对象的两个名字都指向同一个 Tensor 对象：

```text
rewards ─────────┐
                 ├──> 同一个 Tensor 数据 [1.0, 1.0]
self.transition.rewards ─┘
```

这里“同一个 tensor”用中文说就是：**内存里只有一份张量数据，`rewards` 和 `self.transition.rewards` 只是这份数据的两个引用/名字**。可以用 `id()` 粗略观察：

```python
self.transition.rewards = rewards
id(self.transition.rewards) == id(rewards)  # True
```

因此后面这句：

```python
self.transition.rewards += correction
```

是对这份已有 Tensor 做“原地加法”。`+=` 的重点不是重新算出一个新对象，而是直接把结果写回原来的数据；于是 runner 手里的 `rewards` 也会被一起改掉。

`clone()` 才会创建一份新的 Tensor 数据：

```python
self.transition.rewards = rewards.clone()
```

此时关系变成：

```text
rewards ───────────────> Tensor A：[1.0, 1.0]
self.transition.rewards ─> Tensor B：[1.0, 1.0]
```

Tensor A 和 Tensor B 的数字目前相同，但存储是两份；对 B 执行 `+= correction` 不会改 A。

还要注意一个 Python 细节：如果写的是非原地加法：

```python
self.transition.rewards = rewards
self.transition.rewards = self.transition.rewards + correction
```

`+` 通常会创建一个新的 Tensor，再让属性指向新 Tensor，所以原来的 `rewards` 往往不会被改。但当前源码写的是 `+=`，为了明确保证临时记录可以独立修改，使用 `clone()` 更安全。

因此这两种语言可以这样类比：

```text
Python 变量赋值      ≈ 让另一个指针/引用指向同一对象
Python tensor.clone  ≈ 真正复制一份张量数据
C++ 普通对象拷贝赋值 ≈ 取决于拷贝赋值运算符，可能复制数据
C++ 指针/引用赋值    ≈ 多个名字访问同一个对象
```

当前 reward 通常不需要梯度，所以这里用 `clone()` 主要是为了独立数据；如果既要独立数据又要切断自动求导关系，才会写 `rewards.clone().detach()`。

**这一行**

```python
        self.transition.dones = dones
```

保存各环境 done。教学例子 `[False, True]` 表示环境 0 继续，环境 1 的回合结束。

### 代码段：对超时截断的奖励加入价值补偿

**先把这段代码连起来看：**

```python
if 'time_outs' in infos:
    self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)
```

**这段在做什么：**如果 infos 中有 time_outs，就只给被标为超时的环境加上 gamma×已保存 value。含义是为时间上限截断补估计的尾部收益；实际用的是之前保存的当前状态价值，不能说这里准确计算了终止前下一状态的价值。

**输入从哪里来：**已复制的奖励、time_outs 掩码、采样时的 transition.values、gamma。

**执行后得到什么：**修正后的 transition.rewards；输入 rewards 的数据保持独立。

**接到哪里：**奖励补齐后，分别把运动帧对和 PPO 经历写入正式存储。

**再逐行拆开：**

**这一行**

```python
        if 'time_outs' in infos:
```

检查 infos 这个字典里有没有 time_outs 键。如果有，进入下面的超时处理；不要求所有环境都超时。

**这一行**

```python
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)
```

这一行很长，先逐步展开理解。下面是**等价展开的教学代码**，不是另一个源文件：

```python
timeout_mask = infos['time_outs']       # 每环境一个 True/False
timeout_mask = timeout_mask.unsqueeze(1)
timeout_mask = timeout_mask.to(self.device)
correction = self.transition.values * timeout_mask
correction = torch.squeeze(correction, 1)
self.transition.rewards += self.gamma * correction
```

`unsqueeze(1)` 给 `[2]` 加一列维度，变成 `[2,1]`，与 values 形状一致；`squeeze(...,1)` 再去掉这列，把 `[2,1]` 变回 `[2]`。维度编号从 0 开始。

例子：reward 为 `[1,1]`，values 为 `[[2],[3]]`，timeout 为 `[True,False]`，gamma=0.99。修正为 `[1.98,0]`，存入的奖励变为 `[2.98,1]`。

为何补这个数：时间到被截断的任务，可能本来还能继续获得收益，所以用价值预测补尾部，这叫 bootstrapping（用价值估计补后续收益）。但是**当前代码用的是已保存的当前状态价值，未在这里计算真正终止前下一状态的价值**；不能把它描述成准确使用了 terminal next value。

**补充知识：“后续收益”到底是什么**

假设机器人在状态 `s_t` 执行动作 `a_t`：

```text
s_t --执行 a_t--> s_{t+1}
                    得到即时奖励 r_t
```

`reward` 只回答“这一步做得怎么样”。但 PPO 还关心“从现在往后，预计总共还能得到多少奖励”。critic 输出的 `value` 就是这个未来总收益的估计，通常记成 `V(s)`。它不是当前 reward，也不是成功概率。

例如：

```text
当前 reward = 1.0
critic 估计从这个状态往后还能得到的折扣收益 = 2.0
gamma = 0.99
```

如果环境因为真正失败而结束，后面没有收益；但如果只是“仿真时间到了”而被强制截断，机器人本来可能还能继续走、继续完成任务。此时直接把后续收益当成 0 会让 critic 误以为“时间到以后什么都没有”。代码用价值估计补一段尾巴：

```text
补偿 = gamma × value = 0.99 × 2.0 = 1.98
修正后的 reward = 1.0 + 1.98 = 2.98
```

这就是“用价值估计补后续收益”：没有真的再模拟未来 10 步，而是让 critic 用一个数字概括未来。`gamma` 越小，补进来的远期收益权重越小。

**补充知识：这行代码每个张量怎样变化**

假设有两个并行环境：

```text
transition.rewards = [1.0, 1.0]       # 两个环境刚得到的即时奖励
transition.values  = [[2.0], [3.0]]    # 两个环境采样前的 value 预测
time_outs          = [True, False]     # 环境0是时间截断，环境1不是
gamma              = 0.99
```

逐行执行：

```python
timeout_mask = infos['time_outs']
# [True, False]，shape=[2]

timeout_mask = timeout_mask.unsqueeze(1)
# [[True], [False]]，shape=[2,1]

timeout_mask = timeout_mask.to(self.device)
# 把布尔张量放到和 value 相同的 CPU/GPU 设备

correction = self.transition.values * timeout_mask
# [[2.0], [3.0]] × [[1], [0]] = [[2.0], [0.0]]

correction = torch.squeeze(correction, 1)
# [[2.0], [0.0]] → [2.0, 0.0]，shape=[2]

self.transition.rewards += self.gamma * correction
# [1.0,1.0] + 0.99×[2.0,0.0]
# = [2.98, 1.0]
```

布尔值参与乘法时可以理解为：`True=1`、`False=0`。所以只有时间截断的环境 0 获得补偿，环境 1 的 reward 不变。`unsqueeze(1)` 和最后的 `squeeze` 只是为了让 `[2]` 与 value 的 `[2,1]` 对齐，真正表达“是否补偿”的是乘法掩码。

**补充知识：这个补偿怎样进入后面的 return**

`compute_returns()` 之后会从最后一步倒着计算。最核心的一步可以先写成白话：

```text
这一时刻的目标
≈ 这一时刻修正后的 reward
  + gamma × 下一时刻的 value
```

如果下一时刻没有结束，就把下一时刻的 value 作为尚未采样部分的估计；如果是真正终止，就不再接下一段。GAE 还会把每一步的估计误差按 `gamma × lam` 向前传递。于是刚才的 `2.98` 不只是日志里的数字，它会进入 `returns`，再成为 critic 的训练目标，并通过 `advantages` 影响 actor。

要注意当前实现的边界：补偿行使用的是 `self.transition.values`，也就是动作执行前保存的当前状态价值；代码没有在这里重新调用 critic 计算严格的 `V(s_{t+1})`。因此它是项目采用的超时修正近似，理解算法思想时可以把它看成“补未来尾部”，但不能把这行说成精确计算了终止后下一状态价值。

### 代码段：将动作前后两帧 AMP 特征存入 replay buffer

**先把这段代码连起来看：**

```python
not_done_idxs = (dones == False).nonzero().squeeze()
self.amp_storage.insert(
    self.amp_transition.observations, amp_obs)
```

**这段在做什么：**把 act 暂存的动作前特征和这次收到的动作后特征配成一对，写入 AMP replay。这一段 算出的 not_done_idxs 后面未使用，所以不能说它过滤了结束环境。

**输入从哪里来：**amp_transition.observations 与函数参数 amp_obs；这两者分别是前后帧。

**执行后得到什么：**amp_storage 中新增的运动转移。

**接到哪里：**这些帧对之后用于判别器训练；下一段则保存 PPO 需要的完整经历。

**再逐行拆开：**

**这一行**

```python
        not_done_idxs = (dones == False).nonzero().squeeze()
```

`dones==False` 找没结束的环境，nonzero 得到索引，squeeze 去掉大小为 1 的维度。可是这个 not_done_idxs 后面没有使用，所以当前并没有靠这行过滤掉结束转移。

**这段代码（同一条语句）**

```python
        self.amp_storage.insert(
            self.amp_transition.observations, amp_obs)
```

把当前和下一 AMP 特征存入 replay：

```python
self.amp_storage.insert(
    self.amp_transition.observations,  # z_t，act() 时保存
    amp_obs                             # z_{t+1}，runner 传进来的下一特征
)
```

这里的“下一步 AMP”就是 `process_env_step(..., next_amp_obs_with_term)` 的最后一个参数。`process_env_step()` 内部只是把它交给 `ReplayBuffer.insert()`，并没有在这一行重新计算 AMP 特征。保存后，一条 AMP 转移完整变成 `(z_t, z_{t+1})`，供 discriminator 学习。

**现在跳到 `ReplayBuffer.insert` 看实际源码。** 文件：[打开 replay_buffer.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/replay_buffer.py:21)。

**被调用函数总览：**输入为所有并行环境的前后运动特征表；将它们按相同位置成对写入循环缓冲区。写到容量末尾后从开头覆盖旧记录，最后维护有效条数与下次写入位置。

**调用内部子段 A：确定这次要写多少条、写入从哪里开始（replay_buffer.py 中的实现）**

```python
    def insert(self, states, next_states):
        """Add new states to memory."""
        
        num_states = states.shape[0]
        start_idx = self.step
        end_idx = self.step + num_states
```

**这个子段的整体作用：**确定这次要写多少条、写入从哪里开始。执行结果交给下一子段。

**子段内逐行分析：**

- `def insert(self, states, next_states):`：states 是前一帧特征表，next_states 是后一帧特征表；同一行是同一个环境的一次运动转移。

- `num_states = states.shape[0]`：shape[0] 取行数，通常等于并行环境数，不是特征维数。

- `start_idx = self.step`：把当前写入指针保存为起点。

- `end_idx = self.step + num_states`：起点加新增条数，算这批数据理论上的终点。

**调用内部子段 B：成对写入；越过尾部时拆为尾部和开头两段（replay_buffer.py 中的实现）**

```python
        if end_idx > self.buffer_size:
            self.states[self.step:self.buffer_size] = states[:self.buffer_size - self.step]
            self.next_states[self.step:self.buffer_size] = next_states[:self.buffer_size - self.step]
            self.states[:end_idx - self.buffer_size] = states[self.buffer_size - self.step:]
            self.next_states[:end_idx - self.buffer_size] = next_states[self.buffer_size - self.step:]
        else:
            self.states[start_idx:end_idx] = states
            self.next_states[start_idx:end_idx] = next_states
```

**这个子段的整体作用：**成对写入；越过尾部时拆为尾部和开头两段。执行结果交给下一子段。

**子段内逐行分析：**

- `if end_idx > self.buffer_size:`：判断是否跨过缓冲区容量的末尾。

- `self.states[self.step:self.buffer_size] = states[:self.buffer_size - self.step]`：先把放得下的前一帧数据写到缓冲区尾部。

- `self.next_states[self.step:self.buffer_size] = next_states[:self.buffer_size - self.step]`：后一帧数据写到完全相同的位置，保持配对。

- `self.states[:end_idx - self.buffer_size] = states[self.buffer_size - self.step:]`：剩余前一帧数据从开头写，覆盖最早的旧记录。例如容量 10、起点 8、新增 4 条，尾部写 2 条，开头再写 2 条。

- `self.next_states[:end_idx - self.buffer_size] = next_states[self.buffer_size - self.step:]`：剩余后一帧也覆盖开头的相同行。

- `else:`：没有跨过尾部时，不用拆成两段。

- `self.states[start_idx:end_idx] = states`：一次连续写入所有前一帧数据。

- `self.next_states[start_idx:end_idx] = next_states`：相同区间一次写入所有后一帧数据。

**调用内部子段 C：维护有效条数与下一次写入位置（replay_buffer.py 中的实现）**

```python
        self.num_samples = min(self.buffer_size, max(end_idx, self.num_samples))
        self.step = (self.step + num_states) % self.buffer_size
```

**这个子段的整体作用：**维护有效条数与下一次写入位置。执行结果交给下一子段。

**子段内逐行分析：**

- `self.num_samples = min(self.buffer_size, max(end_idx, self.num_samples))`：更新可抽样的有效条数，最多等于容量；缓冲区写满后持续覆盖，而有效条数保持为容量。

- `self.step = (self.step + num_states) % self.buffer_size`：% 是取余。沿容量 10、起点 8、写入 4 条的例子，新指针 (8+4)%10=2，下次从位置 2 写。

**结合这几个子段，再看例子与补充说明：**

按顺序看：

1. `num_states=states.shape[0]`：这次有几个环境，就写入几条转移。
2. start/end 计算写入范围。若 step=4，这次两个环境，则写第 4、5 行。
3. `if end_idx > self.buffer_size`：跨过容量末尾时，先写剩余尾部，再从第 0 行接着写，覆盖最旧数据。
4. else 分支一次写入连续范围。两张表用相同行号保存，保证前后特征配对。
5. num_samples 记录目前最多有多少条有效数据，不超过容量。
6. `%` 是求余数。更新 step，让写入位置到末尾后回到开头。

这是环形缓存。它只保存运动特征，不保存 PPO 的动作概率和奖励。

### 代码段：把完整的 PPO 一步记录写入 rollout 表

**先把这段代码连起来看：**

```python
self.storage.add_transitions(self.transition)
```

**这段在做什么：**把动作前信息和动作后结果组成的 transition 复制到 storage 当前写入位置。一次调用存的是所有并行环境在这一个控制步的经历，不是只有某一个机器人的一行。

**输入从哪里来：**已经填好的 transition：观测、动作、旧 value、旧策略、奖励、done 等。

**执行后得到什么：**storage 对应控制步的数据，写入指针向后移动。

**接到哪里：**正式表有自己的数据副本，因此下面清空临时记录不会丢掉已存经历。

**再逐行拆开：**

**这一行**

```python
        self.storage.add_transitions(self.transition)
```

把已补齐的这一步记录抄进 PPO storage。跳过去看为什么清空临时记录不会丢掉正式数据。

**现在跳到 `RolloutStorage.add_transitions` 看实际源码。** 文件：[打开 rollout_storage.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py:89)。

**被调用函数总览：**输入是一份所有并行环境的一步临时记录；函数把每个字段复制到正式存储的同一个时间位置，并前移写入指针。下面三个子段分别检查容量、复制数据、结束本次写入。

**调用内部子段 A：检查当前 rollout 表是否已经写满（rollout_storage.py 中的实现）**

```python
    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
```

**这个子段的整体作用：**检查当前 rollout 表是否已经写满。执行结果交给下一子段。

**子段内逐行分析：**

- `def add_transitions(self, transition: Transition):`：transition 是 act 和 process_env_step 一起填好的临时对象，不是创建 storage 的尺寸参数。

- `if self.step >= self.num_transitions_per_env:`：step 是下一次要写入的控制步位置；不能达到或超过预留步数。

- `raise AssertionError("Rollout buffer overflow")`：写满还继续写就报错，避免越过当前 rollout 的容量。

**调用内部子段 B：将一步记录的各字段复制到正式表的同一位置（rollout_storage.py 中的实现）**

```python
        self.observations[self.step].copy_(transition.observations)
        if self.privileged_observations is not None: self.privileged_observations[self.step].copy_(transition.critic_observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
```

**这个子段的整体作用：**将一步记录的各字段复制到正式表的同一位置。执行结果交给下一子段。

**子段内逐行分析：**

- `self.observations[self.step].copy_(transition.observations)`：将所有并行环境的 actor 观测写到第 step 个时间位置。copy_ 实际复制数字，不是保存 transition 属性的引用。

- `if self.privileged_observations is not None: self.privileged_observations[self.step].copy_(transition.critic_observations)`：正式表有 critic 专用观测位置时才复制对应观测；这一行包含判断与写入。

- `self.actions[self.step].copy_(transition.actions)`：复制实际执行的动作。

- `self.rewards[self.step].copy_(transition.rewards.view(-1, 1))`：view(-1,1) 把每个环境一个奖励排成一列；-1 自动推算环境行数，再把数据复制进去。

- `self.dones[self.step].copy_(transition.dones.view(-1, 1))`：同样整理并保存每个环境是否结束。

- `self.values[self.step].copy_(transition.values)`：复制采样时 critic 的价值预测。

- `self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))`：复制旧动作对数密度，并排成每个环境一列。

- `self.mu[self.step].copy_(transition.action_mean)`：复制旧动作分布均值。

- `self.sigma[self.step].copy_(transition.action_sigma)`：复制旧动作分布标准差。

**调用内部子段 C：处理循环记忆，并前移写入指针（rollout_storage.py 中的实现）**

```python
        self._save_hidden_states(transition.hidden_states)
        self.step += 1
```

**这个子段的整体作用：**处理循环记忆，并前移写入指针。执行结果交给下一子段。

**子段内逐行分析：**

- `self._save_hidden_states(transition.hidden_states)`：调用存循环记忆的接口；当前 MLP 输入为 None，实际立即返回。

- `self.step += 1`：时间位置只加 1；这一次已经同时存完所有并行环境，而不是对每个环境分别加 1。

**结合这几个子段，再看例子与补充说明：**

逐行解释：

- 前两行检查这当前 rollout 有没有存满；满了还写就报 overflow（溢出）。
- `self.observations[self.step].copy_(...)` 把这一控制步所有环境的观测复制到正式表。
- 有单独 critic 观测，就复制进去。
- actions、values、mu、sigma 各复制到对应表。
- rewards、dones、actions_log_prob 原本可能是 `[2]`，`.view(-1,1)` 整理为两行一列 `[2,1]`；-1 让 PyTorch 自动推算该维大小。
- `copy_` 末尾下划线表示把数据写进已有存储，而不是只保存临时对象的名字。
- `_save_hidden_states(...)` 在当前 MLP 情况收到 None，立即返回；不存循环网络记忆。
- `self.step+=1` 把写入位置向前移一个控制步。两个环境一次一起写，不是每环境单独加一次。

所以正式 storage 已有独立复制的数据。后面把临时记录清空，不会清掉这些数据。

### 代码段：清空临时记录，并按结束标记处理网络记忆

**先把这段代码连起来看：**

```python
self.transition.clear()
self.amp_transition.clear()
self.actor_critic.reset(dones)
```

**这段在做什么：**两个 clear 清的是临时记录的字段。reset(dones) 是网络的记忆接口；当前 MLP 的实现为 pass，不是重置机器人，也不是清空正式存储。

**输入从哪里来：**两个临时 Transition 对象与 dones。

**执行后得到什么：**准备好下一控制步可重新填写的临时记录。

**接到哪里：**runner 继续采样；直到每个环境收集完 24 步，才计算整段学习目标。

**再逐行拆开：**

**这一行**

```python
        self.transition.clear()
```

清空 PPO 临时记录，等下一个 act 重新填写。具体 clear 调用 __init__，把临时字段设回 None，前面已经看过。

**这一行**

```python
        self.amp_transition.clear()
```

清空 AMP 临时记录。已经抄进 AMP replay 的数据仍保留。

**这一行**

```python
        self.actor_critic.reset(dones)
```

调用 actor/critic 的 reset。这个名字容易误解，跳进去看当前版本实际做了什么。

**现在跳到 `ActorCritic.reset` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:104)。

```python
    def reset(self, dones=None):
        pass
```

`pass` 就是什么也不做。当前 MLP 没有要清理的循环记忆，所以调用后没有额外变化。

这不是机器人环境的 reset。真正回合结束时的机器人复位由环境处理，不是这行 pass 做的。循环网络版本才可能用 dones 清记忆。

**本节小结：**补奖励与 done，把 PPO 经历和 AMP 转移分别存好，然后清临时记录。机器人摔倒的一步也会存下来。

## 6. compute_returns：跳进去看学习目标怎样算

**函数总览：**当前 rollout 采样片段结束后（每个并行环境已收集 24 个控制步，合计 `num_envs×24` 条 transition），使用最后一个 critic 观测估计采样片段末尾之后的价值，再交给 `RolloutStorage.compute_returns()` 反向计算 returns 和 GAE advantages。这里结束的是“采样片段”，不是所有环境的 episode；这个阶段只整理学习目标，还没有改变网络参数。

### 代码段：估计采样片段末尾之后还能获得多少收益

**先把这段代码连起来看：**

```python
def compute_returns(self, last_critic_obs):
    aug_last_critic_obs = last_critic_obs.detach()
    last_values = self.actor_critic.evaluate(aug_last_critic_obs).detach()
```

**这段在做什么：**compute_returns 在整个 rollout 采完后调用。将采样片段末尾的 critic 观测送入 critic 得到 last_values。片段结束不代表回合结束，所以还可能有没采到的后续收益。

**输入从哪里来：**last_critic_obs：第 24 个控制步完成后获得的 critic 观测。

**执行后得到什么：**last_values：每个环境一个末尾价值预测。

**接到哪里：**下一段把这个尾部估计交给 storage，让它从后往前计算目标。

**再逐行拆开：**

**这一行**

```python
    def compute_returns(self, last_critic_obs):
```

runner 收集完当前 rollout 的 24 个控制步后调用。输入是采样片段末尾的 critic 观测，不表示某个环境的 episode 一定结束。

**这一行**

```python
        aug_last_critic_obs = last_critic_obs.detach()
```

把末尾观测作为固定输入，不追踪它之前的计算图。

**这一行**

```python
        last_values = self.actor_critic.evaluate(aug_last_critic_obs).detach()
```

调用前面看过的 evaluate，让 critic 估计末尾状态的价值。未结束时，要用它估计尚未采到的尾部收益；不是默认尾部为 0。

### 代码段：委托 storage 计算 returns 和 GAE 优势

**先把这段代码连起来看：**

```python
self.storage.compute_returns(last_values, self.gamma, self.lam)
```

**这段在做什么：**主文件这里只调用另一个方法。storage 利用整段奖励、done、旧价值和尾部价值，反向计算每条经历的 critic 目标与 actor 优势，再标准化优势。

**输入从哪里来：**last_values、gamma、lam，以及 storage 已存的整段经历。r_t

**执行后得到什么：**写入 storage.returns 和 storage.advantages；不修改网络参数。

**接到哪里：**紧接着跳入实际实现分段分析；准备好目标后才调用 update。

**再逐行拆开：**

**这一行**

```python
        self.storage.compute_returns(last_values, self.gamma, self.lam)
```

把尾部价值、折扣因子和 GAE 参数交给 storage，后者会把计算结果写入自己的 `returns/advantages` 表。这个方法自身没有 Python 的 `return` 语句。

先把三个容易混淆的量分开：

```text
value：critic 在动作执行前的预测，V(s_t)，还不知道这次动作最终会带来什么结果
reward：执行动作后环境立刻给出的这一小步奖励，r_t
return：采样结束后根据一串 reward 和 value 算出的回报目标，给 critic 学习用
```

当前 `value` 的来源是前面 `act()` 中的：

```python
self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
```

`evaluate()` 内部把 `critic_obs` 输入 critic MLP，输出每个并行环境一个数。例如：

```text
critic_obs       → critic MLP → value = [[2.0], [3.0]]
```

`2.0` 不是实际已经得到的 reward，而是 critic 的预测：“从这个状态开始，未来折扣累计奖励大约是多少”。它可能预测错，所以 rollout 结束后要用真实采样到的 reward 反过来构造更可靠的 `return` 目标。

如果完整回合已经采样到终点，最直观的 Monte Carlo return 是：

```text
G_t = r_t + gamma*r_{t+1} + gamma²*r_{t+2} + ...
```

如果 rollout 在回合中间就停止（当前 rollout 固定 24 个控制步，但 episode 可能还没结束），后面的 reward 没有采样到，就用最后一个状态的 `last_values` 估计尾部：

```text
G_t ≈ r_t + gamma*r_{t+1} + ... + gamma^k * V(s_{t+k})
```

这就是为什么 `compute_returns(last_values, gamma, lam)` 需要 runner 在采样片段末尾再调用一次 critic。`last_values` 不是新的环境奖励，而是“采样片段之外的未来收益估计”。

当前代码采用 GAE，不是简单直接把每条 return 都写成完整 Monte Carlo 和。它先计算 TD 误差：

```text
delta_t = r_t + gamma*(1-done_t)*V(s_{t+1}) - V(s_t)
```

再从后往前累计优势：

```text
A_t = delta_t + gamma*lam*(1-done_t)*A_{t+1}
```

最后把：

```text
returns_t = A_t + V(s_t)
```

写入 `self.returns`。所以这里的 `returns` 是 critic 的学习目标；`values` 是 critic 在采样时原来的预测。二者不是同一个东西。

**现在跳到 `RolloutStorage.compute_returns` 看实际源码。** 文件：[打开 rollout_storage.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py:124)。

**被调用函数总览：**输入是已存的整段奖励、结束标记、旧价值，以及最后一个状态的价值估计。函数从采样片段末尾往前算，把 critic 的 returns 目标和 actor 的标准化优势写回存储；这里没有反向传播。

**调用内部子段 A：确定倒序顺序，并找到每步的下一状态价值（rollout_storage.py 中的实现）**

```python
    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
```

**这个子段的整体作用：**确定倒序顺序，并找到每步的下一状态价值。执行结果交给下一子段。

**子段内逐行分析：**

- `def compute_returns(self, last_values, gamma, lam):`：接收末尾价值 last_values、折扣系数 gamma 和优势递推系数 lam。self 是这张 rollout 存储表。

- `advantage = 0`：先把采样片段之后的优势递推量设为 0；这不表示 last_values 或未来收益为 0。

- `for step in reversed(range(self.num_transitions_per_env)):`：24 个控制步按索引 23、22、……、0 倒着算，因为当前优势要用到后一步已算出的优势。

- `if step == self.num_transitions_per_env - 1:`：判断当前算的是否为采样片段最后一个控制步。

- `next_values = last_values`：最后一步的下一状态 value 没存在 rollout 的下一行，所以使用函数刚收到的末尾价值。

- `else:`：不是最后一步，就从已存的下一控制步读取价值。

- `next_values = self.values[step + 1]`：step+1 表示后一个控制步。比如正在算索引 5，就取索引 6 当时的 critic 预测。

**调用内部子段 B：用结束标记切断跨回合连接，并计算一步预测误差（rollout_storage.py 中的实现）**

```python
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
```

**这个子段的整体作用：**用结束标记切断跨回合连接，并计算一步预测误差。执行结果交给下一子段。

**子段内逐行分析：**

- `next_is_not_terminal = 1.0 - self.dones[step].float()`：dones 为 0 表示回合未结束，为 1 表示结束。转成小数后做 1-done，得到继续掩码：继续为 1，结束为 0。

- `delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]`：先算“一步真实奖励 + 可继续时的折扣下一价值”，再减去当前旧 value。例：reward=1、下一 value=6、当前 value=5、gamma=0.9 且未结束，delta=1+0.9×6-5=1.4。结束时尾部乘 0。

**调用内部子段 C：把后续误差往前带，生成 critic 学习目标（rollout_storage.py 中的实现）**

```python
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
```

**这个子段的整体作用：**把后续误差往前带，生成 critic 学习目标。执行结果交给下一子段。

**子段内逐行分析：**

- `advantage = delta + next_is_not_terminal * gamma * lam * advantage`：读取右侧已算好的后一步 advantage，乘继续掩码、gamma、lam，再加当前 delta，赋给当前 advantage。例如当前 delta=1.4，后一步 advantage=2，gamma=0.9、lam=0.95，当前为 1.4+0.9×0.95×2=3.11。

- `self.returns[step] = advantage + self.values[step]`：当前未标准化优势加旧 value，得到 critic 目标。沿上例旧 value=5，则 returns=3.11+5=8.11。它是目标，不是 critic 新预测。循环接着去算更早一步。

**调用内部子段 D：循环完成后，整理并标准化 actor 使用的优势（rollout_storage.py 中的实现）**

```python
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)
```

**这个子段的整体作用：**循环完成后，整理并标准化 actor 使用的优势。执行结果交给下一子段。

**子段内逐行分析：**

- `self.advantages = self.returns - self.values`：这里已退出倒序循环，用整张 returns 表减旧 values 表，重新得到所有样本的未标准化优势。

- `self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)`：对整个 rollout 的优势统一减均值、除标准差，1e-8 防止分母为零。returns 不被这一行标准化；actor 用标准化优势，critic 仍用原来的收益目标。

**结合这几个子段，再看例子与补充说明：**

**reward、value、return、advantage 这四个词现在有了代码位置：**reward 是做完一步的评价；value 是 critic 事先估计；return 是整理出的 critic 学习目标；未标准化 advantage 是目标比原估计高多少。

**补充知识：用两步 PPO 数据区分 value 和 return**

假设一个 episode 的最后两步是：

```text
第 0 步：reward r_0 = 1.0，采样时 critic 给 value V(s_0)=2.0
第 1 步：reward r_1 = 2.0，采样时 critic 给 value V(s_1)=1.5，done=True
gamma = 0.99，lam = 0.95
```

`value` 是动作执行前 critic 的预测，所以当时网络只是“猜” `V(s_0)=2.0`；`return` 要等奖励和 done 已经知道后才能整理。对于真正结束的最后一步：

```text
delta_1 = r_1 - V(s_1)
        = 2.0 - 1.5
        = 0.5
A_1 = 0.5
return_1 = A_1 + V(s_1)
         = 0.5 + 1.5
         = 2.0
```

第 0 步还没有结束，先计算：

```text
delta_0 = r_0 + gamma*V(s_1) - V(s_0)
        = 1.0 + 0.99*1.5 - 2.0
        = 0.485

A_0 = delta_0 + gamma*lam*A_1
    = 0.485 + 0.99*0.95*0.5
    ≈ 0.95525

return_0 = A_0 + V(s_0)
         ≈ 0.95525 + 2.0
         ≈ 2.95525
```

如果直接使用完整 Monte Carlo return，第 0 步会是 `1.0 + 0.99×2.0 = 2.98`；GAE 使用 `lam=0.95` 后得到的是一个结合价值估计的平滑目标 `2.95525`。这说明 `return` 不是简单把 `value` 改个名字，而是根据 reward、done、gamma、lam 和下一状态 value 计算出来的训练目标。

critic 的学习方向是：

```text
当前 value 预测：2.0
return 目标：2.95525
```

让新的 critic 预测逐渐靠近 `2.95525`。actor 则使用 `advantage≈0.95525` 判断这一步结果比原来的 value 预测好，进而在 PPO 策略损失中调整动作倾向。

你问“GAE 是啥”，可以再看一个更小的例子：暂时忽略折扣，当前 critic 预测 5，做完动作获得奖励 1，下一状态 critic 预测 6，则当前误差 delta=1+6-5=2。假设后面已算好的优势是 1，给它权重 0.9，当前优势=2+0.9×1=2.9。GAE 就是把这样的计算从后向前做。权重实际由 gamma×lam 控制，done 会切断跨回合递推。它整理学习信号，不直接更新网络。

最容易手算的完整例子：一个环境只收集 3 步，最后一步真正结束，没有超时修正。为便于手算暂设 gamma=1、lam=1，不是实际配置。

| 步 | reward | 保存的 value | return 目标 | 未标准化 advantage |
|---|---|---|---|---|
| 1 | 1 | 2 | 1+2+3=6 | 6-2=4 |
| 2 | 2 | 3 | 2+3=5 | 5-3=2 |
| 3 | 3 | 4 | 3 | 3-4=-1 |

倒着跟代码算：

```text
第 3 步 done=1：delta=3-4=-1，advantage=-1，return=-1+4=3
第 2 步 done=0：delta=2+4-3=3，advantage=3+(-1)=2，return=2+3=5
第 1 步 done=0：delta=1+3-2=2，advantage=2+2=4，return=4+2=6
```

注意第 3 步 reward=3 是正数，优势仍是负数，因为它没有达到原来 value=4 的预期。

实际 gamma=0.99、lam=0.95 时会结合折扣与价值估计，不再只是这些整数相加。优势还会标准化：原优势 `[1,2,3]` 减均值后为 `[-1,0,1]`。所以 PPO 使用的正负号是相对这批平均优势的位置，不能一律当成原始“高于/低于 critic 预期”。critic 的 returns 在标准化之前已经确定，不随这一步一起变。

**本节小结：**这一步只是整理固定学习目标，还没有更新网络。returns 交给 critic loss，标准化后的 advantages 交给 actor loss。

## 7. update：从三路数据到参数更新，完整看一次学习

**函数总览：**一次 `update()` 使用已经采好的 PPO 数据和已算好的学习目标，不再调用环境。当前配置学习 5 遍、每遍 4 小批；每个小批重新预测、计算损失、反向传播并执行一次 Adam 更新，最后返回平均日志指标。

下面按连续代码块阅读：准备累计量与三路生成器 → 取出一个小批 → 当前网络重新预测 → KL 调学习率 → actor 损失 → critic 损失 → AMP 损失 → 总损失 → 参数更新 → 统计和清理。**从“开始小批循环”的代码段起，后面的代码都在循环内执行，直到循环结束代码段才退出循环。**

**先沿流程图读 update：用已经收集好、算好学习目标的数据，反复计算损失并更新 actor、critic 和判别器，最后把平均统计交回 runner。**

调用前，runner 已完成当前 rollout 采样，`compute_returns()` 已经写好 returns 和 advantages。当前 G1 配置学习 5 遍、每遍 4 小批，所以正常一次 `update()` 完成 20 次小批参数更新。

```mermaid
flowchart TD
    A["进入 update<br/>采样经历、returns、advantages 已准备好"]
    B["代码段：准备工作<br/>六项统计清零，建立三路生成器"]
    C{"三路能否各取出下一包数据？"}

    subgraph LOOP["每个小批执行一次：当前正常共 5×4＝20 次"]
        D["代码段：取出三包并解包<br/>PPO 经历、机器人运动帧对、专家运动帧对"]
        E["代码段：当前网络重新预测<br/>旧动作的当前密度、当前 value、分布与熵<br/>adaptive 模式下按 KL 调学习率"]
        F["代码段：计算 PPO 两项损失<br/>actor 策略损失＋critic 价值损失"]
        G["代码段：计算 AMP 两项损失<br/>归一化与判别评分、分类损失＋梯度惩罚"]
        H["代码段：合成总损失<br/>actor＋带权 critic－带权熵＋AMP＋梯度惩罚"]
        I["代码段：准备更新方向<br/>清旧梯度、反向传播、裁剪 actor/critic 梯度"]
        J["这一段：Adam 更新参数<br/>修改 actor、critic 和判别器参数"]
        K["代码段：更新后的整理<br/>按条件限制 std、更新归一化统计<br/>累计这批的损失与评分"]
        D --> E --> F --> G --> H --> I --> J --> K
    end

    L["代码段：小批循环结束<br/>六项累计量除以 20，得到平均指标"]
    M["代码段：结束本次 update<br/>重置 PPO 表写入位置，返回六项指标"]
    A --> B --> C
    C -->|有| D
    K -->|继续取下一小批| C
    C -->|没有| L
    L --> M
```

图中的“还能取下一包吗”由 `for ... in zip(...)` 自动处理，不是源码另写了一个判断函数。三个生成器中任意一个结束，zip 就结束；当前正常配置它们各提供 20 包。

**沿图看一个完整例子：两机器人各采 24 步。**

PPO 表有 `2×24=48` 条经历，每遍分 4 小批，每批 12 条。机器人运动 replay 和专家数据集也各抽 20 包、每包 12 条帧对。注意 PPO 包和 AMP 包来源不同，不要求它们第 0 行是同一个动作。

```text
取第一包 PPO 数据＋第一包机器人运动＋第一包专家运动
    → 计算损失 → Adam 更新一次网络参数 → 累计统计
取第二组三包数据
    → 用刚更新过的网络重新计算 → 再更新一次参数
……
第 4 组完成：PPO 的第 1 遍学习结束
继续第 2、3、4、5 遍
第 20 组完成：退出小批循环 → 平均统计 → 清写入位置 → 返回
```

重复的是“从固定 PPO 记录重新预测、计算损失、修改参数”。在本次 update 的这些小批之间没有新的 `env.step()`；AMP replay 和专家小批则按各自生成器继续抽取。

**图里每个代码段为什么需要它：**

| 位置 | 做什么 | 输入从哪里来 | 输出给谁用 |
|---|---|---|---|
| 对应的代码段 | 清统计，准备三路取数据的方法 | 当前 PPO 表、AMP replay、专家数据集、4 和 5 配置 | 后面的 zip 小批循环 |
| 对应的代码段 | 每路各拿一包，把 PPO 包拆成 11 个字段 | 三个生成器的 yield 结果 | 当前网络预测和各损失计算 |
| 对应的代码段 | 用当前参数重新评价旧经历 | 旧观测、旧动作、当前 actor/critic | 当前动作对数密度、value、均值、标准差、熵 |
| 对应的代码段 | adaptive 时比较新旧分布，调整学习步幅 | 当前/旧均值和标准差、KL 参考值 | optimizer 各参数组的学习率 |
| 对应的代码段 | 计算 actor 的 PPO 损失 | 当前/旧动作密度、标准化优势 | surrogate_loss |
| 对应的代码段 | 计算 critic 的预测误差 | 当前 value、收益目标、旧 value 裁剪参照 | value_loss |
| 对应的代码段 | 判别器学习区分专家与机器人运动 | 两类运动帧对；有归一化器时先归一化 | amp_loss |
| 对应的代码段 | 惩罚判别器过大的输入敏感度 | 原始专家帧对、判别器 | grad_pen_loss |
| 对应的代码段 | 合并学习目标，加入鼓励探索的熵项 | 上述四项损失、熵、配置系数 | 本小批的总 loss |
| 对应的代码段 | 算梯度并真正修改参数 | 总 loss、网络参数、Adam | 更新后的网络参数 |
| 对应的代码段 | 按条件整理标准差与归一化统计，累计日志 | 更新后的 std、这批特征、损失与评分 | 下一批会使用的设置/统计和日志累计量 |
| 对应的代码段 | 求平均、重置 PPO 写入位置、返回 | 全部小批的累计统计 | runner 的六项日志指标 |

**actor、critic、判别器虽然一起更新，但各自学的东西不同。**

- actor：根据优势改变旧动作的选择倾向，策略损失没有直接比较“专家动作减 actor 动作”。AMP 奖励已经在采样阶段进入训练奖励，再影响 returns 和 advantages。
- critic：让当前价值预测接近已经算好的收益目标 returns。
- 判别器：让专家运动评分接近 +1、机器人运动评分接近 -1；梯度惩罚让评分对输入变化更平滑。

它们各自的目标合成一个标量，再共同执行反向传播。当前 actor 与 critic 是两套独立 MLP；损失并不是每一项都对每一个网络产生梯度。

**图里最需要分开的两步：反向传播算方向，Adam 才改参数。**

```python
self.optimizer.zero_grad()  # 清除上一个小批留下的梯度
loss.backward()             # 计算本小批损失对各参数的梯度
nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
self.optimizer.step()       # Adam 使用这些梯度修改网络参数
```

这里的梯度裁剪只传入 actor/critic 参数；判别器参数不在这一条裁剪调用里。对应的代码段 还可能在更新后直接调整 std 的下限，因此“step 才改参数”说的是这四行优化流程中的更新时机。

**回到你前面问的密度：这一段 与 这一段 配合做什么？**

这一段 调用 `actor_critic.act(...)` 刷新当前分布，这个接口同时会抽一个新动作，但返回值没被用于 PPO 密度比。这一段 查询的仍是记录本里实际采样的 `actions_batch`，所以 ratio 比较的是同一旧动作的新旧密度。

**函数返回的六个数字不是新网络本身。**

```text
平均 critic 损失、平均 actor 策略损失、平均 AMP 分类损失、
平均梯度惩罚、平均机器人运动评分、平均专家运动评分
```

网络参数已在各小批的 Adam step 中修改；runner 拿这些数字记日志。最后的 `self.storage.clear()` 只把 PPO 表的写入指针设为 0，下一次 rollout 从头覆盖写入，AMP replay 继续保留历史数据，机器人回合也不因这句而 reset。

接下来进入各任务代码段的逐行讲解，可以把每一段放回图上的对应位置。

### 代码段：进入 update，并把日志累计量清零

**先把这段代码连起来看：**

```python
def update(self):
    mean_value_loss = 0
    mean_surrogate_loss = 0
    mean_amp_loss = 0
    mean_grad_pen_loss = 0
    mean_policy_pred = 0
    mean_expert_pred = 0
```

**这段在做什么：**每次 update 开始，准备六个加总变量。后面的每个小批把损失和判别器分数加进去，最后求平均供日志使用。清零日志数字不会重置网络。

**输入从哪里来：**已经收集好、算好目标的 rollout 和已有网络。

**执行后得到什么：**六个初始为 0 的累计变量。

**接到哪里：**接下来准备三路小批数据，再进入重复的参数更新流程。

**再逐行拆开：**

**这一行**

```python
    def update(self):
```

定义网络更新方法。runner 采完数据、算完学习目标，才调用它。调用一次 update，里面仍有多个小批更新。

**这一行**

```python
        mean_value_loss = 0
```

把记录“critic 损失”的累加变量设为 0。每个小批结束后加上数值，最后取平均，交给日志；这不是网络参数。

**这一行**

```python
        mean_surrogate_loss = 0
```

把记录“actor 的 PPO 策略损失”的累加变量设为 0。每个小批结束后加上数值，最后取平均，交给日志；这不是网络参数。

**这一行**

```python
        mean_amp_loss = 0
```

把记录“AMP 分类损失”的累加变量设为 0。每个小批结束后加上数值，最后取平均，交给日志；这不是网络参数。

**这一行**

```python
        mean_grad_pen_loss = 0
```

把记录“判别器输入梯度惩罚”的累加变量设为 0。每个小批结束后加上数值，最后取平均，交给日志；这不是网络参数。

**这一行**

```python
        mean_policy_pred = 0
```

把记录“判别器对机器人样本的平均评分”的累加变量设为 0。每个小批结束后加上数值，最后取平均，交给日志；这不是网络参数。

**这一行**

```python
        mean_expert_pred = 0
```

把记录“判别器对专家样本的平均评分”的累加变量设为 0。每个小批结束后加上数值，最后取平均，交给日志；这不是网络参数。

### 代码段：建立三路数据生成器：PPO、机器人运动、专家运动

**先把这段代码连起来看：**

```python
if self.actor_critic.is_recurrent:
    generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
else:
    generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

amp_policy_generator = self.amp_storage.feed_forward_generator(
    self.num_learning_epochs * self.num_mini_batches,
    self.storage.num_envs * self.storage.num_transitions_per_env //
        self.num_mini_batches)
amp_expert_generator = self.amp_data.feed_forward_generator(
    self.num_learning_epochs * self.num_mini_batches,
    self.storage.num_envs * self.storage.num_transitions_per_env //
        self.num_mini_batches)
```

**这段在做什么：**PPO 生成器从当前 rollout 取观测、动作及学习目标；另两路分别从机器人 replay 和专家示范取运动帧对。三路各提供 20 批，但不要求同一行对应同一次动作。

**输入从哪里来：**PPO storage、AMP replay、专家 dataset、学习遍数和小批数。

**执行后得到什么：**generator、amp_policy_generator、amp_expert_generator。

**接到哪里：**下一段每次从三路各取一批；判别器数据与 PPO 数据分别服务自己的损失。

**再逐行拆开：**

**这一行**

```python
        if self.actor_critic.is_recurrent:
```

再次检查网络是否带循环记忆。当前 MLP 走 else 分支。

**这一行**

```python
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
```

循环网络使用带轨迹与记忆处理的小批生成器，当前不调用它。源码的方法名实际拼成 reccurent，阅读定位时要照这个拼写找。

**这一行**

```python
        else:
```

else 表示上方条件不成立时执行下面代码。当前主线就在这里。

**这一行**

```python
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
```

从 PPO storage 创建一个小批生成器，指定“分几小批、学习几遍”。先跳进去看数据是怎么拿出来的。

**你问的两个名字，先拆开：4 和 5 是训练配置；generator 是一个可逐次提供小批的生成器对象。**它们不是环境奖励，也不是这里随便生成的数字。

**先追踪 4 和 5 的实际传入路线。**下面依据我们一直阅读的 G1 出拳 AMP 任务源码版本；如果改用别的任务或覆盖配置，值会随配置改变。

**A．任务配置先写好了两个数。**

文件：[amp_ppo_cfg.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/amp_tasks/amp_tasks/others/g1_punch_hit/agents/amp_ppo_cfg.py:26)。在 `G1FlatAMPRunnerCfg` 中，算法配置包含：

```python
# 从 algorithm = AMPPPOWeightedAlgorithmCfg(...) 中摘出的参数
num_learning_epochs=5,
num_mini_batches=4,
```

`5` 表示当前 rollout 的 PPO 数据学习 5 遍；`4` 表示每遍分为 4 个小批。它们由配置作者设定，不是根据某个回合长短临时算出来的。

AMPBasic 任务注册时选中了这份 `G1FlatAMPRunnerCfg`。训练启动后，`train.py` 取得该配置，并在创建 runner 时传入：

```python
runner: AMPOnPolicyRunner = func_runner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
```

这行位于 [factoryIsaac/train.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/scripts/factoryIsaac/train.py:81)。`agent_cfg.to_dict()` 把配置转换成 Python 字典；此 AMP 配置的 `func_runner` 对应 `AMPOnPolicyRunner`。字典内的 algorithm 部分仍带着这两个数字。

**B．runner 取出 algorithm 配置，再展开成初始化参数。**

文件：[amp_on_policy_runner.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py:36)。关键语句分别是：

```python
self.alg_cfg = train_cfg["algorithm"]
alg_class = eval(self.alg_cfg["class_name"])
self.alg: AMPPPO = alg_class(actor_critic, discriminator, amp_data, amp_normalizer, device=self.device, min_std=min_std, **self.alg_cfg)
```

第一句从完整配置里拿出算法部分，所以它的内容包含：

```python
# 只展示与这次问题有关的键；真实字典还有其他设置
{
    "class_name": "AMPPPOWeighted",
    "num_learning_epochs": 5,
    "num_mini_batches": 4,
}
```

第二句确定要创建哪个算法类，这份配置选的是 `AMPPPOWeighted`。

第三句的 `**self.alg_cfg` 不是乘方，而是**把字典展开为按名字传入的参数**。就这两个数而言，等价于把下面两项加进初始化调用：

```python
num_learning_epochs=5,
num_mini_batches=4,
```

`AMPPPOWeighted` 继承 `AMPPPO`，在自己的初始化里使用：

```python
super().__init__(*args, **kwargs)
```

这句位于 [amp_ppo_weighted.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo_weighted.py:49)，把收到的公共算法参数继续交给父类 `AMPPPO.__init__`。所以不是 Weighted 子类把这两个参数丢掉了。

**C．AMPPPO 初始化时把数字保存到对象里。**

回到主文件中的对应代码：

```python
self.num_learning_epochs = num_learning_epochs
self.num_mini_batches = num_mini_batches
```

当调用者已传入 5 和 4 时，执行后就是：

```text
算法对象的 self.num_learning_epochs = 5
算法对象的 self.num_mini_batches = 4
```

函数签名里写的默认值 1，只在调用者没有提供对应参数时使用。现在配置明确提供了，所以使用 5 和 4。

**D．update 取出保存的数字，按位置传入存储方法。**

主文件 这一段：

```python
generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
```

代入保存的成员值，等价于：

```python
generator = self.storage.mini_batch_generator(4, 5)
```

被调用方法的签名是：

```python
def mini_batch_generator(self, num_mini_batches, num_epochs=8):
```

Python 按参数位置对应：

| 调用中提供的值 | 对应的接收参数 | 在函数里表示什么 |
|---|---|---|
| 4，第一个显式参数 | num_mini_batches | 每遍交出 4 个小批 |
| 5，第二个显式参数 | num_epochs | 学习 5 遍 |

调用时不用手动传签名中的 `self`：`self.storage.方法(...)` 会自动把这个 storage 对象作为被调用方法的 self。也要注意，调用行左侧的 self 是 AMPPPO 算法对象；进入存储方法后，那个方法的 self 是 RolloutStorage 对象。

`num_learning_epochs` 到这里换成了局部参数名 `num_epochs`，数字仍然是 5。因为第二个参数已经显式传了 5，所以签名中的默认 8 不会生效。

**把数字的路线连起来：**

```text
任务 algorithm 配置：learning_epochs=5，mini_batches=4
    ↓ train.py 将配置字典交给 runner
runner 用 **self.alg_cfg 展开初始化参数
    ↓ Weighted 子类转交父类
AMPPPO.__init__ 保存两个成员
    ↓ AMPPPO.update 读取它们
RolloutStorage.mini_batch_generator(4, 5)
    ↓
每遍 4 小批，重复 5 遍，共交出 20 个 PPO 小批
```

**再追踪 generator 到底得到什么。**

先看赋值两边：

```python
generator = self.storage.mini_batch_generator(4, 5)
```

左边 `generator` 是 `update()` 里面的局部变量名。这个名字不是 Python 关键字，可以改名，但项目用它表示“数据生成器”。右边这个函数包含 `yield`，因此调用结果是一个**生成器对象**，不是小批元组，也不是全部 20 个小批组成的列表。

可以把生成器对象理解成“记住从哪里继续取数据、下一次要交哪一份的对象”。它关联着 storage 和 4、5 这两个参数。刚调用这行时，还没有执行函数体里的 `batch_size`、`randperm` 等语句；开始迭代时，函数体才运行到第一次 `yield`，交出第一包数据并暂停。

**generator 与从它拿到的 sample，要分清。**

教学示意：

```python
generator = self.storage.mini_batch_generator(4, 5)
sample = next(generator)
```

- 第一句得到生成器对象。
- 第二句请求第一小批，让函数执行到第一处 `yield`，得到一包有 11 个字段的数据。
- 再调用 `next(generator)`，从暂停处继续执行，交出第二小批，不是从函数开头重来。
- 全部 20 个小批交完后，再请求下一批会抛出 `StopIteration`；普通 for 循环会自动据此结束。

这里只是解释执行机制，不是在建议往真实训练循环中额外插入 `next()`；额外取一次会消耗一个小批。

**一包 sample 有什么？**假设 2 个环境各采 24 步，共 48 条经历。每遍分 4 小批，则每包有 `48//4=12` 条经历。实际环境数可以更多，每包条数随之改变。

下面的 `actor_obs_dim`、`critic_obs_dim` 是两类观测向量长度，`action_dim` 是动作向量长度，数字 12 是这个假设下的小批条数。

| sample 里的位置 | update 接收它的名字 | 内容 | 示例形状 |
|---|---|---|---|
| sample[0] | obs_batch | 采样时 actor 观测 | [12, actor_obs_dim] |
| sample[1] | critic_obs_batch | 采样时 critic 观测 | [12, critic_obs_dim] |
| sample[2] | actions_batch | 采样时动作 | [12, action_dim] |
| sample[3] | target_values_batch | 采样时旧 value，供价值裁剪参照 | [12,1] |
| sample[4] | advantages_batch | 已标准化的优势 | [12,1] |
| sample[5] | returns_batch | critic 的收益目标 | [12,1] |
| sample[6] | old_actions_log_prob_batch | 采样时动作的旧对数密度 | [12,1] |
| sample[7] | old_mu_batch | 采样时动作分布均值 | [12, action_dim] |
| sample[8] | old_sigma_batch | 采样时动作分布标准差 | [12, action_dim] |
| sample[9] | hid_states_batch | 当前 MLP 不使用的记忆占位 | (None,None) |
| sample[10] | masks_batch | 当前 MLP 不使用的掩码占位 | None |

**11 个字段是 11 种内容，不是 11 条经历。**同一包中的每张数据表都包含同样的 12 条经历，并且行号对应。例如第 0 行观测、第 0 行动作、第 0 行优势，描述同一条经历。

数据来自 `self.storage` 已存的表。生成器只是选择对应行、打包交出，没有凭空创建新的环境经历，也没有让机器人执行 sample 中的动作。

**真实源码是谁向 generator 要下一包？**

这一段 的循环：

```python
for sample, sample_amp_policy, sample_amp_expert in zip(generator, amp_policy_generator, amp_expert_generator):
```

循环每次通过 `zip` 从三个生成器各取一包：

- 从 `generator` 取 PPO 包，左边的 `sample` 接住，有上述 11 个字段。
- 从 `amp_policy_generator` 取机器人运动帧对，`sample_amp_policy` 接住。
- 从 `amp_expert_generator` 取专家运动帧对，`sample_amp_expert` 接住。

接着 对应的代码段 把 `sample` 元组拆到 11 个名字里；这一段 往后才用当前网络重新预测、算损失、反向传播和更新参数。当前正常配置，这个循环进行 20 次。

现在再读下一段 `mini_batch_generator` 的函数体：4、5 是它拿到的两个配置参数，storage 是原始数据来源，yield 的结果才是 update 每次实际拿到的 PPO 小批。

**现在跳到 `RolloutStorage.mini_batch_generator` 看实际源码。** 文件：[打开 rollout_storage.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py:148)。

**被调用函数总览：**把当前 rollout 的“时间×并行环境”数据摊成样本表，使用同一套行号同时取观测、动作和目标，再按学习遍数依次 yield 小批。输入是整张 PPO 表和批数/遍数，输出是一批批 11 字段元组。

**先不用读函数，想象我们手里已经有一本“机器人经历记录本”。**

这个函数的工作是：把记录本按同一套行号分成小份，每次给 `update()` 一份。它不指挥机器人行动，也不自己更新网络参数。

下面用一个从头到尾一致的小例子，再回到实际代码。**例子使用 2 个环境、每环境 3 个控制步、每遍 3 小批、学习 2 遍**；不是当前 G1 的实际配置。实际配置仍是每环境 24 步、每遍 4 小批、学习 5 遍。

为看清表结构，假设每个观测和动作都只有一个数字。实际观测和动作是更长的向量，但分批方式相同。下面的数字只用于展示数据怎样排列和配对，不是实际机器人数据。

**1．这些数据是怎么来的？为什么要先存起来？**

runner 同时管理两个环境：环境 0 和环境 1 各有一个机器人。

```text
第 0 个控制步：两机器人各执行一次动作 → 得到两条经历 → 存起来
第 1 个控制步：两机器人各执行一次动作 → 再得到两条经历 → 存起来
第 2 个控制步：两机器人各执行一次动作 → 再得到两条经历 → 存起来
```

现在总共 `2×3=6` 条经历。每条经历包括：动作前观测、实际采样动作、旧价值预测、旧动作对数密度等；动作执行后补奖励和结束标记。采样片段收集完，再由 `compute_returns()` 算好收益目标和优势。

先收集整段，是因为收益目标和优势需要利用前后控制步的奖励、结束标记和价值估计。算好目标之后，才进入这次 `update()`；PPO 的小批更新阶段反复使用这份固定记录，不再执行新的环境动作。

**2．为什么原表有“时间×环境”两个维度？**

因为采样时每个控制步都同时处理所有环境。观测表原来长这样：

```python
# 教学数据：不是新增的项目源代码
import torch
observations = torch.tensor([
    [[10.0], [100.0]],   # 时间 0：环境 0 的观测、环境 1 的观测
    [[20.0], [200.0]],   # 时间 1：环境 0 的观测、环境 1 的观测
    [[30.0], [300.0]],   # 时间 2：环境 0 的观测、环境 1 的观测
])
```

形状是 `[3,2,1]`：

- `3`：采了 3 个控制步。
- `2`：每个控制步有 2 个并行环境。
- `1`：这个教学例子的每个观测只有 1 个数字。

例如 `observations[1][0]` 是时间 1、环境 0 的观测 `[20]`。

**3．`flatten(0,1)` 把它怎样变成一张表？为什么要摊平？**

普通 MLP 策略训练时，一条样本只需要“当时的观测和与它配好的动作、目标”。这段更新不需要把 3 个控制步作为一个完整序列输入循环网络，所以可以把时间和环境合成一个样本编号，方便随机选行。前面的 GAE 计算需要保留时间顺序，但到了这里目标已经算好，不能把这里可打乱理解成“强化学习从来不需要时间顺序”。

```python
observations = self.observations.flatten(0, 1)
```

将 `[3,2,1]` 变成 `[6,1]`：

```text
原来：每个时间位置里有两个环境
现在：6 条经历，每条占一行

[[10],
 [100],
 [20],
 [200],
 [30],
 [300]]
```

它保留数字和对应关系，不求平均、不丢观测。`flatten(0,1)` 只合并第 0、1 维；实际观测的最后一维仍然完整。

其他字段也按相同顺序摊平，得到这样一张便于人看的联合表。实际代码中这些字段各自存在不同张量表里，下面放在一起只是为了展示配对关系：

| 摊平后的行号 | 原来的时间/环境 | 观测 | 实际采样动作 | 收益目标 returns |
|---|---|---:|---:|---:|
| 0 | 时间 0，环境 0 | 10 | 0.1 | 11 |
| 1 | 时间 0，环境 1 | 100 | 0.9 | 21 |
| 2 | 时间 1，环境 0 | 20 | 0.2 | 12 |
| 3 | 时间 1，环境 1 | 200 | 0.8 | 22 |
| 4 | 时间 2，环境 0 | 30 | 0.3 | 13 |
| 5 | 时间 2，环境 1 | 300 | 0.7 | 23 |

这一表格展示的是已存的数据。`flatten` 不重新计算收益目标，也不重新选动作。

**4．`batch_size`、`mini_batch_size` 分别是什么？**

```python
batch_size = self.num_envs * self.num_transitions_per_env
mini_batch_size = batch_size // num_mini_batches
```

在这个例子里：

```text
全部数据条数 batch_size = 2×3 = 6
每遍分成 num_mini_batches = 3 份
每份数据条数 mini_batch_size = 6//3 = 2
```

所以“小批”是一份含 2 条经历的数据。它不是一个控制步、不是一个回合，也不是 2 次参数更新；`update()` 用这 2 条经历一起算平均损失，完成一次参数更新。

**5．为什么随机生成行号，而不各字段分别随机？**

源码用 `torch.randperm(...)` 生成随机排列的行号。假设这次得到：

```python
indices = [4, 1, 5, 0, 3, 2]
```

它表示“先拿记录本第 4 行，再拿第 1 行，接着第 5 行……”。不是重新生成机器人观测，也不是已经复制出全部小批。随机混合不同时间和环境的经历，减少总按原来采样顺序组成小批的影响。

注意：代码随机的是**一套共同使用的行号**。不能给观测一套行号、给动作另一套行号，否则经历会配错。

**6．`start`、`end`、`batch_idx` 三行具体拿了什么？**

```python
start = i * mini_batch_size
end = (i + 1) * mini_batch_size
batch_idx = indices[start:end]
```

`i` 是这一遍学习中的小批编号，从 0 开始；每批 2 条。

| 小批编号 i | start | end | 从随机行号表取出的 batch_idx |
|---|---:|---:|---|
| 0 | 0 | 2 | `indices[0:2] → [4,1]` |
| 1 | 2 | 4 | `indices[2:4] → [5,0]` |
| 2 | 4 | 6 | `indices[4:6] → [3,2]` |

Python 切片包括起点、不包括终点。所以 `[0:2]` 取第 0、1 个位置，不取第 2 个位置。

还要分清两个编号：`start=0` 是随机行号表里的位置，取出来的 `4` 才是原始样本表的行号。

**7．第一小批的代码到底得到了什么？**

第一批 `batch_idx=[4,1]`。下面所有字段用同一套行号：

```python
obs_batch = observations[batch_idx]
actions_batch = actions[batch_idx]
returns_batch = returns[batch_idx]
```

得到：

```text
obs_batch     = [[30],  [100]]
actions_batch = [[0.3], [0.9]]
returns_batch = [[13],  [21]]
```

它们不是三个随便抽出来的数组，而是完整配好的两条经历：

```text
第一条：当时看到 30 → 当时采样动作 0.3 → 整理出的收益目标 13
第二条：当时看到 100 → 当时采样动作 0.9 → 整理出的收益目标 21
```

优势、旧 value、旧 log probability、旧均值和旧标准差也都取第 4、1 行。例如 PPO 查询“当前策略对观测 30 下动作 0.3 的密度”时，必须搭配这条经历自己的旧密度和优势。

若把观测 30 配上另一条经历的动作 0.9，训练就会误以为机器人曾在观测 30 下做过 0.9，并拿别人的结果来评价它。**同一套行号，就是为了不拆散一条经历。**

**8．`yield` 是在训练吗？交出去之后是谁训练？**

`yield` 在这里的意思是：“这份小批已经配齐，先交给调用者；等调用者再取下一份时，才继续往下执行。”它不是反向传播，也不是网络参数更新。

源码一次交出的 11 个字段，是一个 Python 元组，可以理解为“一包数据”：

**11 个字段不是 11 条经历。**它表示 11 种内容；这个例子的小批仍只有 2 条经历。比如观测表有 2 行、动作表有 2 行、收益目标表也有 2 行，三张表的第 0 行共同描述同一条经历。

先前的观测和动作使用张量存储，所以支持 `observations[batch_idx]` 这样的多行索引。如果用普通 Python 列表直接写 `列表[[4,1]]`，并不支持这种取法；教学表格画的是数据，真实索引由 PyTorch 张量完成。

| 包里的字段 | 交给 update 后用来做什么 |
|---|---|
| obs_batch | 当前 actor 根据旧观测重新建立动作分布 |
| critic_observations_batch | 当前 critic 重新估计旧观测的价值 |
| actions_batch | 查询旧动作在当前策略下的密度 |
| target_values_batch | 旧 value，作为价值裁剪的参照，不是 critic 的收益目标 |
| advantages_batch | PPO 策略损失的鼓励/抑制信号 |
| returns_batch | critic 真正要拟合的收益目标 |
| old_actions_log_prob_batch | 计算新旧动作密度比的旧参照 |
| old_mu_batch | 与当前均值一起计算 KL |
| old_sigma_batch | 与当前标准差一起计算 KL |
| `(None,None)` | 当前 MLP 不用的 actor/critic 循环记忆位置 |
| `None` | 当前 MLP 不用的序列掩码位置 |

奖励和 done 没有直接放进这包数据，因为前面的 `compute_returns()` 已利用它们算好 returns 和 advantages；这里的 PPO 损失读取的是这些整理后的学习目标。

执行过程是：

```text
生成器交出第一小批（原表第 4、1 行）
    ↓
update 用当前网络重新预测，算损失、反向传播、Adam 更新一次
    ↓
update 再向生成器取数据
    ↓
生成器交出第二小批（原表第 5、0 行）
    ↓
update 再更新一次参数
    ↓
第三小批（原表第 3、2 行）也完成一次更新
```

实际 `update()` 每次还同时取机器人 AMP 和专家 AMP 小批，用于判别器损失；这里先跟踪 PPO 这包数据。

**9．为什么有两层循环？“学习 2 遍”重复的是什么？**

```python
for epoch in range(num_epochs):
    for i in range(num_mini_batches):
```

例子设学习 2 遍，每遍 3 小批：

| 学习遍数 | 依次交出哪些样本行 | update 完成几次参数更新 |
|---|---|---:|
| 第 1 遍 | `[4,1]` → `[5,0]` → `[3,2]` | 3 次 |
| 第 2 遍 | `[4,1]` → `[5,0]` → `[3,2]` | 再 3 次 |

合计 `2×3=6` 次参数更新。没有采出额外的 6 条环境数据；还是原来的 6 条经历。第 2 遍的网络参数已经经历第 1 遍更新，所以它会用新的参数重新计算密度、value 和损失。

本实现的 `randperm` 在两层循环之前，只生成一次随机行号，因此每遍复用这个顺序。不能把它说成“每遍又打乱一次”。

**10．为什么分小批、重复学习？必须这样吗？**

先说分小批：真实项目同时运行很多环境，一份 rollout 可能有大量经历。每次只处理其中一部分，能降低一次前向/反向传播的内存需求，并让训练分成多个梯度更新步骤。技术上也可以把全部数据作为一批；小批数量是配置选择，不是 PPO 只能以某个固定数量运行。

再说重复学习：仿真采样已经付出了时间成本，同一份经历可以让网络再学习几次，提高数据利用率。每次网络参数变化后，损失会重新计算，不是重复相加上次算出的损失。

也不能无止境重复：这些动作终究由采样时的旧策略产生，当前策略越改越远，旧数据越难继续支持稳定训练。PPO 的密度比、裁剪、KL 监测与有限学习遍数，围绕这个问题配合工作。

**现在回到实际函数的四个子段：**A 算尺寸和随机行号；B 把时间/环境摊成样本行；C 决定这次拿哪些行；D 让所有字段使用同一组行号，打包交给 update。下面每行里的变量，都可以在这个 6 条经历的例子中找到。

**调用内部子段 A：算总条数、小批条数，并准备随机行号（rollout_storage.py 中的实现）**

```python
    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device)
```

**这个子段的整体作用：**算总条数、小批条数，并准备随机行号。执行结果交给下一子段。

**子段内逐行分析：**

- `def mini_batch_generator(self, num_mini_batches, num_epochs=8):`：接收每遍分几小批和学习几遍；调用处传入实际配置，不能把默认 8 当作当前 5 遍。

- `batch_size = self.num_envs * self.num_transitions_per_env`：总条数=环境数×每环境采样步数。例如 2×24=48。

- `mini_batch_size = batch_size // num_mini_batches`：48 条分成 4 小批，每批 12 条；// 是整除，除不尽的剩余条数当前不会用于这些小批。

- `indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device)`：产生随机排列的行号。这行在 epoch 循环外，所以本次生成器的各遍复用这一套排列，不是每遍重新打乱。

**调用内部子段 B：把所有字段从时间/环境表摊成样本表（rollout_storage.py 中的实现）**

```python
        observations = self.observations.flatten(0, 1)
        if self.privileged_observations is not None:
            critic_observations = self.privileged_observations.flatten(0, 1)
        else:
            critic_observations = observations

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)
```

**这个子段的整体作用：**把所有字段从时间/环境表摊成样本表。执行结果交给下一子段。

**子段内逐行分析：**

- `observations = self.observations.flatten(0, 1)`：flatten(0,1) 合并前两维。例如 [24,2,观测维数] 变成 [48,观测维数]。

- `if self.privileged_observations is not None:`：若有 critic 专用观测就用它，否则 critic 复用 actor 观测。

- `critic_observations = self.privileged_observations.flatten(0, 1)`：专用 critic 观测也按同样顺序摊平，保持样本对齐。

- `else:`：专用 critic 观测不存在时走这个分支。

- `critic_observations = observations`：让 critic_observations 引用已摊平的普通观测。

- `actions = self.actions.flatten(0, 1)`：动作也摊平为同样 48 行；第 k 行与观测第 k 行是一条经历。

- `values = self.values.flatten(0, 1)`：摊平采样时旧 critic 预测，用于价值裁剪参照。

- `returns = self.returns.flatten(0, 1)`：摊平 compute_returns 已生成的 critic 学习目标。

- `old_actions_log_prob = self.actions_log_prob.flatten(0, 1)`：摊平采样时旧动作的对数密度，供 PPO ratio 的分母使用。

- `advantages = self.advantages.flatten(0, 1)`：摊平已经标准化的优势，供 actor 策略损失使用。

- `old_mu = self.mu.flatten(0, 1)`：摊平旧动作分布均值。

- `old_sigma = self.sigma.flatten(0, 1)`：摊平旧动作分布标准差；与旧均值一起供 KL 比较使用。

**调用内部子段 C：按遍数与小批编号，确定这次取哪些行（rollout_storage.py 中的实现）**

```python
        for epoch in range(num_epochs):
            for i in range(num_mini_batches):

                start = i*mini_batch_size
                end = (i+1)*mini_batch_size
                batch_idx = indices[start:end]
```

**这个子段的整体作用：**按遍数与小批编号，确定这次取哪些行。执行结果交给下一子段。

**子段内逐行分析：**

- `for epoch in range(num_epochs):`：外层重复读取同一份数据 num_epochs 次，当前为 5 次，不采新的环境经历。

- `for i in range(num_mini_batches):`：每遍内层取 num_mini_batches 批，当前为 4 批，总共 yield 20 次。

- `start = i*mini_batch_size`：这批在随机行号表中的起点。每批 12 条时，i=1 的 start=12。

- `end = (i+1)*mini_batch_size`：终点不包含在切片内。沿上例 end=24，取第 12～23 个随机行号。

- `batch_idx = indices[start:end]`：取得这批真实样本行号；它们不一定是连续的原始表行号。

**调用内部子段 D：所有字段使用同一组行号，然后交出一个小批（rollout_storage.py 中的实现）**

```python
                obs_batch = observations[batch_idx]
                critic_observations_batch = critic_observations[batch_idx]
                actions_batch = actions[batch_idx]
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_mu_batch = old_mu[batch_idx]
                old_sigma_batch = old_sigma[batch_idx]
                yield obs_batch, critic_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, \
                       old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (None, None), None
```

**这个子段的整体作用：**所有字段使用同一组行号，然后交出一个小批。执行结果交给下一子段。

**子段内逐行分析：**

- `obs_batch = observations[batch_idx]`：从观测表取 batch_idx 指定的样本。

- `critic_observations_batch = critic_observations[batch_idx]`：critic 观测取相同行号。

- `actions_batch = actions[batch_idx]`：取相同样本实际执行过的动作。

- `target_values_batch = values[batch_idx]`：名字含 target，但这里取的是旧 value，不是 returns 学习目标。

- `returns_batch = returns[batch_idx]`：这里才是 critic 真正要拟合的收益目标。

- `old_actions_log_prob_batch = old_actions_log_prob[batch_idx]`：取这些旧动作在采样时策略中的对数密度。

- `advantages_batch = advantages[batch_idx]`：取对应的标准化优势。

- `old_mu_batch = old_mu[batch_idx]`：取对应的旧策略均值。

- `old_sigma_batch = old_sigma[batch_idx]`：取对应的旧策略标准差。

- `yield obs_batch, critic_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, \`：把这 11 个字段组成元组交给 update，暂停执行；下一次迭代才继续生成下一批。末尾 (None,None) 和 None 是当前 MLP 不用的记忆和掩码位置。

**结合这几个子段，再看例子与补充说明：**

这时引出两个词：**epoch 是学习一遍，mini-batch 是一次用于更新的一小批数据**。两个环境 24 步有 48 条，4 小批×5 遍=20 次更新；这些更新期间没有额外去环境采 20 段动作。

generator（生成器）不像一次把全部结果装好给你。教学例子：

```python
def numbers():
    yield 10
    yield 20

g = numbers()
print(next(g))  # 10
print(next(g))  # 20
```

含 yield 的函数被调用时得到生成器；迭代到某次 yield，才把这一份结果交出来。当前配置通常能整除；无法整除时，这个 storage 会舍弃余下的几条。

**这段代码（同一条语句）**

```python
        amp_policy_generator = self.amp_storage.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env //
                self.num_mini_batches)
```

为机器人 AMP 特征创建生成器。这一行指定取几批，这段代码指定每批取几条。

当前取 `5×4=20` 批，每批 `2×24//4=12` 条。数据从 AMP replay 抽，可能来自多轮机器人运动，不要求与当前 PPO 12 条经历逐行对应。

这里只训练判别器，不表示 PPO actor 也拿多轮旧动作做更新。

**现在跳到 `ReplayBuffer.feed_forward_generator` 看实际源码。** 文件：[打开 replay_buffer.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/replay_buffer.py:39)。

```python
    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        for _ in range(num_mini_batch):
            sample_idxs = np.random.choice(self.num_samples, size=mini_batch_size)
            yield (self.states[sample_idxs].to(self.device),
                   self.next_states[sample_idxs].to(self.device))
```

第一行循环规定次数；`np.random.choice(...)` 从已存有效行随机抽取索引，默认可重复抽；yield 返回这批当前特征和这批下一特征。两张表使用同一个 sample_idxs，运动前后就不会配错。

`for _ in ...` 中的下划线表示这次不需要用到循环编号。

**这段代码（同一条语句）**

```python
        amp_expert_generator = self.amp_data.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env //
                self.num_mini_batches)
```

为专家 AMP 特征创建生成器，同样取 20 批，每批 12 条。

**现在跳到 `MotionDataset.feed_forward_generator` 看实际源码。** 文件：[打开 motion_dataset.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/beyondAMP/beyondAMP/motion/motion_dataset.py:294)。

```python
    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        for idx in range(0, num_mini_batch):
            t, tp1 = self.sample_batch(mini_batch_size)
            res_t, res_tp1 = self.build_transition(t, tp1)
            yield res_t, res_tp1
```

每次生成专家小批时先用 `sample_batch` 抽专家帧对索引，再用 build_transition 整理出对应特征，最后 yield 两张特征表。

当前对象是 WeightedMotionDataset，继承这段方法，但覆盖了 sample_batch，所以实际会用子类的带权采样。这就是“同一个调用，按对象的实际类型执行对应方法”。

**现在跳到 `WeightedMotionDataset.sample_batch` 看实际源码。** 文件：[打开 weighted_motion_dataset.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/beyondAMP/beyondAMP/motion/weighted_motion_dataset.py:77)。

```python
    def sample_batch(self, batch_size: int, replacement = True):
        idx = torch.multinomial(self.weights, batch_size, replacement=replacement)
        t   = self.index_t[idx]
        tp1 = self.index_tp1[idx]
        return t, tp1
```

`torch.multinomial` 按 self.weights 抽转移行号，replacement=True 允许重复。然后从预先建好的 index_t/index_tp1 取成对帧号并返回。

例子：三条转移权重 `[0.6,0.3,0.1]`，第一条被抽中的机会更高；不是每次都只选最大权重的那条。

**现在跳到 `MotionDataset.build_transition` 看实际源码。** 文件：[打开 motion_dataset.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/beyondAMP/beyondAMP/motion/motion_dataset.py:300)。

```python
    def build_transition(self, t, tp1):
        res_t, res_tp1 = [], []
        for term in self.observation_terms:
            _t, _tp1 = getattr(self, term)[t], getattr(self, term)[tp1]
            res_t.append(_t); res_tp1.append(_tp1)
        res_t, res_tp1 = torch.cat(res_t, dim=-1), torch.cat(res_tp1, dim=-1)
        return res_t, res_tp1
```

逐行看：

- 先建立两个空列表，分别放当前与下一帧的特征。
- 遍历 observation_terms，即配置选出的特征名。
- `getattr(self, term)` 通过名字取属性。比如 term 为字符串 "joint_pos" 时，意思近似于 self.joint_pos。
- 用 t/tp1 取选中帧，把各类特征追加到两个列表。
- `torch.cat(...,dim=-1)` 沿最后一个维度接起来。三个关节位置与三个关节速度各 3 个数，合成 6 个数。
- 返回前后两张特征表，不是专家动作控制标签。

仿真与专家两侧的关节排列、坐标/相对姿态定义、单位、时间间隔需要一致。形状都为 6 维不自动证明内容一致。

### 代码段：开始小批循环，并拆开 PPO 小批的 11 个字段

**先把这段代码连起来看：**

```python
for sample, sample_amp_policy, sample_amp_expert in zip(generator, amp_policy_generator, amp_expert_generator):

        obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch = sample
```

**这段在做什么：**zip 每次各取一批 PPO、机器人运动和专家运动数据。把 PPO 那批拆成观测、旧动作、旧预测、优势、收益目标、旧策略等变量，供接下来的网络计算使用。

**输入从哪里来：**三路生成器这次交出的三个结果。

**执行后得到什么：**sample_amp_policy、sample_amp_expert 和 11 个 PPO 字段；每次循环处理一个小批。

**接到哪里：**从下面重新预测到累计日志，都是这个小批循环的内部工作；当前主线共做 20 次。

**再逐行拆开：**

**这一行**

```python
        for sample, sample_amp_policy, sample_amp_expert in zip(generator, amp_policy_generator, amp_expert_generator):
```

`zip` 每次从三个生成器各取一个结果：PPO 小批、机器人 AMP 小批、专家 AMP 小批。左边三个名字分别接收它们。

教学例子：

```python
for number, letter in zip([1, 2], ['a', 'b']):
    print(number, letter)
# 1 a
# 2 b
```

zip 到最短输入结束就停止。这里正常三个生成器各给 20 批，所以循环做 20 次；同一循环里的三类数据分别服务不同损失，不要求第 1 条都对应同一个动作。

**这段代码（同一条语句）**

```python
                obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
                    old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch = sample
```

把 PPO 的 sample 元组拆到 11 个名字里。反斜杠 `\` 表示这一句续到下一行。按名字逐个理解：

- obs_batch / critic_obs_batch：采样时的两类观测。
- actions_batch：采样时实际执行过的动作。
- target_values_batch：采样时旧 critic 预测，用于价值裁剪的参照。
- advantages_batch：第 6 节算好并标准化的优势。
- returns_batch：第 6 节给 critic 算好的学习目标。
- old_actions_log_prob_batch：采样时旧动作的对数密度。
- old_mu_batch / old_sigma_batch：采样时旧分布的均值和标准差。
- hid_states_batch / masks_batch：循环网络记忆与掩码，当前 MLP 是 `(None,None)` 与 None。

**名字陷阱：target_values_batch 不是真正的训练目标，returns_batch 才是。**这是按生成器实际输出核对的，不是凭名字猜的。

**这部分串起来：**准备三路小批，循环每次各取一份。PPO 用当前 rollout 的经历，判别器用机器人 replay 和专家 dataset。

### 代码段：用当前网络重新评价旧数据：动作密度、价值和分布

**先把这段代码连起来看：**

```python
aug_obs_batch = obs_batch.detach()
self.actor_critic.act(aug_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
aug_critic_obs_batch = critic_obs_batch.detach()
value_batch = self.actor_critic.evaluate(aug_critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
mu_batch = self.actor_critic.action_mean
sigma_batch = self.actor_critic.action_std
entropy_batch = self.actor_critic.entropy
```

**这段在做什么：**把旧观测再送进当前网络。actor 重新建立当前动作分布，计算它对旧动作的对数密度；critic 重新预测 value；再读取当前均值、标准差和熵。这次保留网络参数的梯度关系。

**输入从哪里来：**采样时存下的观测和实际动作，以及当前网络参数。

**执行后得到什么：**当前动作 log probability、value、mu、sigma、entropy。

**接到哪里：**当前分布与旧分布用于 KL 监测；当前动作密度和 value 用于 PPO/critic 损失。

**再逐行拆开：**

**这一行**

```python
                aug_obs_batch = obs_batch.detach()
```

把取出的旧观测作为固定数据。输入 detach，不会阻止接下来网络参数建立新的梯度计算图。

**这一行**

```python
                self.actor_critic.act(aug_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
```

调用前面看过的 ActorCritic.act，刷新当前分布。这里没有接收它返回的新随机动作，下一行要查询的是**过去执行的旧动作**。

比如过去实际动作是 0.24，这次随机采到 0.38，训练仍评价旧动作 0.24。否则分子和分母比较了不同动作，就不是 PPO 需要的比值。

masks/hidden_states 为循环网络传入附加信息；当前 MLP 的 act 通过 **kwargs 接收但不使用这些参数。

**这一行**

```python
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
```

查询当前分布对旧 actions_batch 的 log density。它与采样时 old log_prob 的差别，后面形成 PPO ratio。这次没有 detach，因为要靠它更新 actor。

**这一行**

```python
                aug_critic_obs_batch = critic_obs_batch.detach()
```

把旧 critic 观测作为固定输入。

**这一行**

```python
                value_batch = self.actor_critic.evaluate(aug_critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
```

调用前面看过的 evaluate，得到当前 critic 对旧观测的预测。它保留网络参数计算图，稍后 value loss 才能更新 critic。

**这一行**

```python
                mu_batch = self.actor_critic.action_mean
```

读取当前动作分布均值。前面已经跳到 action_mean 的 @property，看过它就是返回 distribution.mean。

**这一行**

```python
                sigma_batch = self.actor_critic.action_std
```

读取当前标准差，同样来自当前 distribution。它可能已经因前几小批的更新而不同于 old_sigma。

**这一行**

```python
                entropy_batch = self.actor_critic.entropy
```

读取当前分布的熵。先跳进去，再解释熵是什么。

**现在跳到 `ActorCritic.entropy` 看实际源码。** 文件：[打开 actor_critic.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/actor_critic.py:118)。

```python
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)
```

每个动作分量的正态分布算一个熵，再沿最后一维加起来，每条经历得到一个值。

在这里，可以先把熵理解成动作分布的分散程度。同样均值 0.3，std=0.01 时动作很集中，std=0.2 时尝试范围更分散。熵项用于鼓励探索，不是要求机器人身体抖动。这里是连续分布的微分熵，它不一定为正。

当前独立高斯的熵依赖 std，不依赖 mean；因此这一项主要训练可学习 std。

### 代码段：计算新旧动作分布的 KL，衡量策略变化程度

**先把这段代码连起来看：**

```python
if self.desired_kl != None and self.schedule == 'adaptive':
    with torch.inference_mode():
        kl = torch.sum(
            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
        kl_mean = torch.mean(kl)
```

**这段在做什么：**adaptive 模式下，比较同一观测对应的新旧高斯分布，先沿动作分量求和，再对小批求平均。这里用 KL 作为监测量，不把它加进 loss。

**输入从哪里来：**当前与旧均值、标准差；desired_kl 与 schedule 设置。

**执行后得到什么：**kl_mean：小批的平均分布差异。

**接到哪里：**下一段据此调整学习率，不是评价机器人这次动作好不好。

**补充知识：对应的代码段 整体做什么：用 KL 监测动作分布，按需调学习率**

KL 全称是 Kullback–Leibler divergence，中文叫 **KL 散度**。这里用它衡量：给定同一个观测，当前策略的动作分布相对采样时的旧策略变了多少。

先记住：actor 输出动作分布的均值，而不是每次都执行这个均值；标准差决定动作随机采样的分散程度。因此比较新旧策略，需要同时比较均值和标准差。

比如只控制一个关节，新旧标准差都为 `0.10`：

| 旧均值 | 当前均值 | 理论 KL | 含义 |
|---|---|---|---|
| 0.30 | 0.30 | 0 | 分布相同 |
| 0.30 | 0.31 | 0.005 | 分布中心只移动一点 |
| 0.30 | 0.40 | 0.5 | 分布中心移动较多 |

这组例子用的是理论高斯 KL；源码加了数值稳定项，实际结果会有微小差别。在标准差相同的一维例子中，KL 等于 `(新均值-旧均值)² / (2*标准差²)`。标准差很小时，同样的均值移动意味着更剧烈的分布变化；即使均值不变，标准差改变也会影响 KL。

“KL 变化”更准确的说法是**新旧策略的 KL 差异**：代码没有把本次 KL 减去上次 KL，也不比较 reward 或直接比较网络参数。PPO ratio 比较同一条已采样动作的新旧密度；KL 比较整个动作分布，二者关注点不同。

为什么要监测？同一份 rollout 会重复更新多次，后面使用的数据仍来自旧策略。如果当前策略突然变得很远，这些旧数据就更难用于稳定更新。这里将 KL 当作调整学习步幅的参考，而不是“动作好坏评分”；越小不代表任务完成得越好，策略也需要适度改变才能进步。

这一段只在 `schedule='adaptive'` 时运行。若 `desired_kl=0.01`，平均 KL 大于 `0.02` 就降低学习率；在 `0` 与 `0.005` 之间就提高学习率；其他情况保持不变。这只调整后续更新的学习率，不撤销已执行的参数更新，也不直接停止训练。下面再逐行看实现。

**再逐行拆开：**

**这一行**

```python
                if self.desired_kl != None and self.schedule == 'adaptive':
```

只有 desired_kl 不为 None，且 schedule 等于字符串 adaptive，才根据策略变化调整学习率。and 表示两个条件都要成立。

**这一行**

```python
                    with torch.inference_mode():
```

在这个缩进块里不构建用于反向传播的计算图。KL 在这里是监测值，不加入损失；离开这个块后，后面的 loss 仍能计算梯度。

**这段代码（同一条语句）**

```python
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
```

开始计算旧分布到当前分布的 KL。下一行是多维独立高斯的公式，axis=-1 对所有动作分量求和。

先知道这个量回答的是“当前动作分布相对采样时变了多少”，不是奖励，也不是某个关节的动作值。

公式分三部分：log 比较新旧标准差；平方项比较旧方差与新旧均值差；最后减 0.5。1.e-5 即 0.00001，是数值稳定项。

例子：单个动作分量旧均值 0、std=1，当前均值 1、std=1，理论 KL=0.5。新旧完全一样时接近 0。多个分量变化会加起来。

**这一行**

```python
                        kl_mean = torch.mean(kl)
```

对这一小批的 KL 求平均，得到一个策略变化监测值。

### 代码段：根据 KL 调整学习率，并写入优化器

**先把这段代码连起来看：**

```python
if kl_mean > self.desired_kl * 2.0:
    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
    self.learning_rate = min(1e-2, self.learning_rate * 1.5)

for param_group in self.optimizer.param_groups:
    param_group['lr'] = self.learning_rate
```

**这段在做什么：**变化太大就减小学习率，变化很小且大于零就增大学习率，然后把结果写到 Adam 的每个参数组。只改 self.learning_rate 不会自动改 optimizer。

**输入从哪里来：**kl_mean、KL 参考值、当前学习率与优化器参数组。

**执行后得到什么：**self.learning_rate 和各参数组真正使用的 lr。

**接到哪里：**下面开始计算损失；这些参数组会在 optimizer.step 时使用新学习率。

**再逐行拆开：**

**这一行**

```python
                        if kl_mean > self.desired_kl * 2.0:
```

检查平均 KL 是否大于参考值的 2 倍。当前参考 0.01，对应阈值 0.02。

**这一行**

```python
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
```

变化过大时，学习率除以 1.5，并用 max 保证不低于 0.00001。比如 0.001 变成约 0.000667。

**这一行**

```python
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
```

否则再检查变化是否大于 0、且小于参考值一半。当前对应 0～0.005 之间。

**这一行**

```python
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
```

变化很小时，学习率乘以 1.5，并用 min 保证不超过 0.01。比如 0.001 变成 0.0015。其他情况不变。

**这一行**

```python
                        for param_group in self.optimizer.param_groups:
```

逐个取出 optimizer 管理的参数组。它们是前面 actor/critic、判别器主体、判别器输出层三组。

**这一行**

```python
                            param_group['lr'] = self.learning_rate
```

把每组的 lr 字段设为刚算出的学习率。只改 self.learning_rate 变量不会自动修改 optimizer，所以必须这一步。它也改变判别器学习率，不只改变 actor。

**这部分串起来：**旧数据保持不变，当前网络重新预测并保留梯度；KL 只监测分布变化并调学习率，没有直接取消 update。

### 代码段：计算 actor 的 PPO 策略损失

**先把这段代码连起来看：**

```python
ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
surrogate = -torch.squeeze(advantages_batch) * ratio
surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                1.0 + self.clip_param)
surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
```

**这段在做什么：**这五行合起来只完成一项任务：让已执行动作的策略密度按优势方向调整，同时用裁剪候选项限制过度改善目标。先算新旧密度比 ratio，再算未裁剪与裁剪两种损失，逐条取较大者，最后求小批平均。

**输入从哪里来：**当前动作对数密度、采样时旧动作对数密度、固定的标准化优势、clip_param（当前 0.2）。

**执行后得到什么：**surrogate_loss：一个可反向传播的 actor 损失数值；尚未更新 actor 参数。

**接到哪里：**随后计算 critic 与判别器损失；这些损失最后相加，再一起反向传播。

**先说这一段到底在训练什么：**训练 actor 在看到类似观测时，更容易选到值得鼓励的动作，更少选到应该抑制的动作。它计算的是“调整动作选择倾向”的策略损失。先理解这个目的，再看 ratio、负号和裁剪怎样一起完成它。

下面依次回答三个问题：为什么除以旧密度；为什么用 `-A*ratio` 当损失；为什么要同时保留裁剪项和未裁剪项。

**第一步：actor 没有一个“必须输出这个动作”的标准答案。**

读 critic 损失时，可以把它理解为“预测 2，目标 3，平方差为 1”。actor 的 PPO 策略损失有不同的输入：机器人实际尝试了某个动作，我们知道它后来的表现，但通常没有人给出这个观测下唯一正确的动作向量。

因此，不能仅凭这条经历写“actor 动作减正确动作，再平方”。这里用优势判断这条已尝试动作值得鼓励还是抑制，再调整 actor 对它的选择倾向。

先用未标准化的优势理解：原来 critic 估计未来收益为 5，根据后来采到的奖励整理出回报目标为 7，则优势为 `7-5=+2`。正数表示结果高于原估计；若目标为 3，则优势为 `3-5=-2`，表示低于原估计。

**回到实际代码时，`advantages_batch` 已经在整个 rollout 上减均值、除标准差。**下面的 `A=+2`、`A=-2` 可直接视为传给损失的教学数字；源码中的正负是标准化后的学习信号，不能把它严格解释成原始回报目标与旧 value 的大小关系。

**先补上你问的“动作密度是什么，代码怎么得到它”。**

为了先看懂，假设只有一个机器人、只控制一个关节。这个控制步的动作是一个实数，比如 `0.20`。这里只是在动作数值空间讨论，不能直接把 0.20 认作实际关节角；环境之后还会按配置缩放并加默认位置。

训练时，actor 并不是每次都只执行同一个输出值。当前项目先用 actor 输出动作的**均值**，再结合**标准差**创建正态分布，最后从分布中随机抽出动作。

```text
当前机器人观测
    ↓ 送入 actor MLP
动作均值，例如 0.30
    + 动作标准差，例如 0.10
    ↓ 创建正态分布
随机抽出一个动作，例如 0.20
```

均值 0.30 表示动作分布围绕 0.30；标准差 0.10 控制分散程度。同样观测下，动作可能为 0.20，也可能为 0.33，不保证等于均值。当前实现的标准差来自独立的参数向量 `self.std`，不是 actor 每次根据观测额外输出的数。

**密度是这个分布在指定动作位置的“高度”。**正态分布画出来是一条钟形曲线，水平位置是动作值，竖直高度是密度。曲线下一个动作范围的面积才是落入那个范围的概率。

例如均值 0.30、标准差 0.10 时：

| 查询的动作数值 | 对应密度，近似值 | 含义 |
|---|---|---|
| 0.30 | 3.99 | 均值处密度最高 |
| 0.20 | 2.42 | 距均值一个标准差，仍有一定选择倾向 |
| 0.10 | 0.54 | 距均值两个标准差，附近动作较少被抽到 |

动作 0.20 的密度为 2.42，**不是选中它的概率为 242%**。如果问“动作落在 0.195 到 0.205 这个很窄的范围里的概率”，可以近似用：

```text
范围宽度 = 0.205 - 0.195 = 0.01
范围概率 ≈ 中间位置的密度 × 范围宽度
         ≈ 2.42 × 0.01
         ≈ 0.0242，即约 2.42%
```

范围较宽时，要算曲线下面积，不能随便拿中间的密度乘宽度。连续动作精确命中一个指定实数的概率为 0，但一个范围的概率可以大于 0，分布在该位置的密度也可以大于 1。

**接着跳到 ActorCritic 的实际代码：**

```python
def update_distribution(self, observations):
    mean = self.actor(observations)
    std = self.std.to(mean.device)
    self.distribution = Normal(mean, mean*0. + std)

def act(self, observations, **kwargs):
    self.update_distribution(observations)
    return self.distribution.sample()

def get_actions_log_prob(self, actions):
    return self.distribution.log_prob(actions).sum(dim=-1)
```

这三个函数按两项任务读：

**任务 A：建立分布并抽动作。**

- `mean = self.actor(observations)`：观测输入 actor 网络，得到各关节动作的均值。
- `std = self.std.to(mean.device)`：取出各动作分量的标准差，放到与均值相同的计算设备。
- `Normal(mean, mean*0. + std)`：用 PyTorch 的 `Normal` 类创建正态分布对象。它不是第四个神经网络，而是提供采样、密度计算等方法的分布对象。`mean*0. + std` 将标准差扩展为与均值相同的环境/动作形状。
- `self.update_distribution(observations)`：`act` 先建立当前观测对应的分布。
- `self.distribution.sample()`：从分布随机抽出动作向量并返回。

**任务 B：查询指定旧动作的对数密度。**

- `self.distribution.log_prob(actions)`：把传入的动作数值代入正态分布公式，得到各动作分量的**密度的自然对数**。虽然接口名叫 log_prob，对连续正态分布，它返回的是对数密度。
- `.sum(dim=-1)`：把同一个机器人的所有关节动作分量的对数密度相加，得到整个动作向量的联合对数密度。这里按动作分量独立的高斯建模，所以联合密度是各分量密度相乘，对数后就是相加。

例如一批有 12 条经历、每个动作 29 维，`log_prob(actions)` 得到 `[12,29]`，再沿最后一维求和得到 `[12]`：每条经历的整个动作向量对应一个对数密度。

**这个数是怎样算出来的，不需要背，但要知道数据来源。**

对于一个动作分量，正态分布的密度是：

```text
密度 = 1 / (标准差×sqrt(2π))
       × exp(-0.5×((动作-均值)/标准差)²)
```

代入均值 0.30、标准差 0.10、动作 0.20：

```text
动作离均值多远，按标准差衡量：
(0.20-0.30)/0.10 = -1

密度 = [1/(0.10×sqrt(2π))] × exp(-0.5×(-1)²)
     ≈ 3.99 × 0.6065
     ≈ 2.42

对数密度 = log(2.42) ≈ 0.884
```

PyTorch 的 `log_prob` 直接计算稳定的对数形式；上面先算密度再取 log 只是帮助理解。

**旧密度、新密度分别从哪里来？**

```text
采样时：旧网络 + 当时观测 → 旧分布
        抽出动作 → 用旧分布查询这个动作 → 保存旧对数密度

更新时：当前网络 + 同一个旧观测 → 当前分布
        取出同一个旧动作 → 用当前分布查询它 → 得到当前对数密度
```

举例：旧均值为 0.30、标准差为 0.10，曾执行动作 0.20，旧密度约 2.42。更新后均值变为 0.20，标准差暂时不变，再查询动作 0.20，当前密度约 3.99。

```text
ratio = 3.99 / 2.42 ≈ 1.65
```

这表示当前分布把更多密度放到了已执行动作 0.20 附近。机器人没有为了这次查询重新执行动作；只是把旧动作数值代入两个分布。

源码存的是对数密度，所以实际写：

```text
exp(当前对数密度 - 旧对数密度)
= exp(1.384 - 0.884)
≈ 1.65
```

**第二步：为什么比较同一观测下的同一个动作？**

一条记录里的数据已经配好：机器人看到观测 `s`，执行了动作 `a`，随后得到奖励并算出这条记录的优势 `A`。现在训练就是在评价这条已经发生的行为。

因此，新策略与旧策略必须都回答同一个问题：“看到这个 `s` 时，选中这个 `a` 的倾向有多强？”

如果分子查询动作 `a`，分母查询另一个动作 `b`，两者的比值就无法说明动作 `a` 的倾向改变了多少；如果观测不同，也混入了机器人所处情况不同的影响。

对连续关节动作，“恰好等于某个实数”的概率为零，所以源码查询**概率密度**。可以先把它理解为：在该动作附近一个很小的范围内，策略有多倾向选到动作。比较同一个动作、同一个小范围，新旧密度比就是附近选择概率比的极限。密度本身不是成功率，也不必小于 1。

**第三步：为什么一定要除以旧密度，而不直接用新密度？**

因为手里的动作是**旧策略采来的**。旧策略偏好什么，采样数据里就更常出现什么。训练期间没有每个小批都按新策略重新去仿真采一遍，所以需要修正旧数据的抽样偏好。

先看一个离散动作教学例子，暂时只有“向左”和“向右”两个动作。项目真实关节动作是连续的，这个例子只用来解释概率比的由来。

固定同一个观测，假设两种动作的优势已知：

| 动作 | 旧策略选择概率 | 假设的新策略选择概率 | 固定优势 A |
|---|---|---|---|
| 向左 | 20% | 30% | +2 |
| 向右 | 80% | 70% | -0.5 |

如果按新策略的选择比例计算平均优势，会得到：

```text
新策略加权后的平均优势
= 0.30×2 + 0.70×(-0.5)
= 0.25
```

但是我们手里只有按旧策略产生的数据。为方便手算，假设它正好是 10 条：向左 2 条、向右 8 条。真实随机采样不保证恰好这个数量。

直接对这份旧数据的优势取平均：

```text
[2×2 + 8×(-0.5)] / 10 = 0
```

这个结果还是旧策略的抽样比例，体现不出新策略已把向左机会提高到 30%。因此给每条旧数据乘一个修正权重：

```text
向左的权重 = 新概率 / 旧概率 = 0.30/0.20 = 1.5
向右的权重 = 新概率 / 旧概率 = 0.70/0.80 = 0.875
```

重新计算加权平均：

```text
[2×1.5×2 + 8×0.875×(-0.5)] / 10
= (6 - 3.5) / 10
= 0.25
```

它与新策略概率加权的结果一致。向左的数据在旧样本里偏少，所以放大它的权重；向右的数据在旧样本里偏多，所以减小它的权重。这种**用旧策略样本估计新策略加权结果**的做法叫重要性采样。

也可以直接看一项的抵消关系：

```text
旧策略下这个动作出现的比例 × ratio × 优势
= 旧概率 × (新概率/旧概率) × 优势
= 新概率 × 优势
```

所以 ratio 不只是“描述策略改变多少”的数字；它还承担修正旧动作样本权重的作用。连续动作把概率换成密度，使用相同的比值。

这里固定观测、固定优势，构造的是 PPO 的**替代训练目标**。它不是直接测得新策略跑完整个任务的真实收益，也没有精确修正新策略可能访问到不同状态的问题，所以不能理解为“只要这个数好看，任务收益一定按这个数增长”。

**第四步：为什么损失写成 `-A*ratio`？到底在算什么？**

上一段希望提高“新策略加权后的平均优势”。用旧动作样本实现，就希望提高 `mean(A*ratio)`。

但 PyTorch 优化器是沿着**减小损失**的方向修改参数。因此把希望变大的目标加负号，变成希望减小的损失：

```text
希望变大：A×ratio
转为希望变小：L = -A×ratio
```

这不是随手给两个数字相乘。`A` 提供鼓励还是抑制的方向与权重；`ratio` 用当前策略的密度，让目标与当前 actor 参数产生关系。采样记录里的 `A` 和旧密度保持固定，训练改变的是当前密度。

以单条正优势样本为例，旧密度固定为 0.20，`A=+2`：

| 当前密度 | ratio=当前/旧 | 单条未裁剪损失 `-2×ratio` |
|---|---|---|
| 0.16 | 0.8 | -1.6 |
| 0.20 | 1.0 | -2.0 |
| 0.22 | 1.1 | -2.2 |

损失从 -2.0 到 -2.2 是**变小**，因为 -2.2 比 -2.0 更小。因此这项损失给出的方向是：提高当前策略对这个动作的密度。

再看负优势 `A=-2`：

| 当前密度 | ratio | 单条未裁剪损失 `-(-2)×ratio` |
|---|---|---|
| 0.20 | 1.0 | 2.0 |
| 0.18 | 0.9 | 1.8 |
| 0.16 | 0.8 | 1.6 |

降低这个动作的密度，损失就下降。因此负优势样本给出抑制该动作倾向的方向。

损失可以是负数；不是每个损失都要像平方误差那样追求接近零。这里关心的是参数往哪个方向变化能降低目标。`loss.backward()` 自动计算这个变化方向对应的梯度，`optimizer.step()` 再据此改参数。

**刚开始更新，ratio=1，会不会没法学习？**不会。数值等于 1，不等于它对参数的导数为 0。旧密度是固定分母，当前密度会随参数变化；即使初始新旧密度相同，梯度仍然可以推动当前密度改变。同理，标准化优势平均为 0，也不代表各条样本对网络参数的梯度相加一定为 0。

**第五步：裁剪先裁谁，怎样裁？**

**先把具体公式写全。**设 `r` 就是 `ratio`，`ε`（读作 epsilon）就是 `clip_param`，当前配置为 0.2。`A` 是这条样本传给策略损失的优势。

裁剪函数的意思是“低了用下限，高了用上限，中间保持原值”：

```text
clip(r, 1-ε, 1+ε) =
    1-ε，若 r < 1-ε
    r，  若 1-ε ≤ r ≤ 1+ε
    1+ε，若 r > 1+ε

同一个公式也可以写成：
clip(r, 1-ε, 1+ε) = min(max(r, 1-ε), 1+ε)
```

代入 ε=0.2，`clip(r,0.8,1.2)`：先用 `max(r,0.8)` 防止小于 0.8，再用 `min(结果,1.2)` 防止大于 1.2。注意这一项里的 min/max 是实现夹住数字；后面选两个损失的 max 是另一步。

**PPO 的单条样本最终损失为：**

```text
r = 当前策略对旧动作的密度 / 采样时保存的旧密度
L = max(-A×r, -A×clip(r, 1-ε, 1+ε))

小批策略损失 = 小批内所有样本的 L 的平均值
```

用数学记号写，同一条公式是：

\[
L_i=\max\left(-A_i r_i,\;-A_i\operatorname{clip}(r_i,1-\epsilon,1+\epsilon)\right).
\]

下标 `i` 只是“第 i 条样本”。论文常写要**最大化**的目标 `min(A×r, A×clip(r,...))`；源码把整个目标加负号，交给优化器**最小化**，于是 min 变为 max。

这份源码的 `clip_param=0.2`，所以先为 ratio 生成一个裁剪候选值：

```python
clipped_ratio = torch.clamp(ratio, 0.8, 1.2)
```

| 真实 ratio | 裁剪候选值 |
|---|---|
| 0.7 | 0.8：低于下限，取下限 |
| 1.1 | 1.1：在区间内，保留 |
| 1.5 | 1.2：高于上限，取上限 |

0.8 和 1.2 是**相对于采样时旧策略的动作密度倍数**。它们不表示关节角、动作幅度或任务成功率。整个当前 rollout 的 20 次小批更新，都相对于采样时保存的旧密度，而不是每次相对于前一个小批。

接着算两个损失，逐条选较大者：

```python
ordinary_loss = -A * ratio
clipped_loss = -A * clipped_ratio
sample_loss = torch.maximum(ordinary_loss, clipped_loss)
```

**正优势动作：提高倾向到一定程度后，这条样本不再提供继续提高的收益。**

假设 `A=+2`、真实 ratio=1.5：

```text
普通候选 = -2×1.5 = -3.0
裁剪候选 = -2×1.2 = -2.4
取较大者 = -2.4
```

如果真实 ratio 再变成 1.8：普通候选是 -3.6，裁剪候选仍为 -2.4，最后仍取 -2.4。因而单看这一条策略损失，继续提高密度不能再降低损失，这个裁剪分支对 ratio 的梯度为 0。

**负优势动作：降低倾向到一定程度后，同样停止奖励继续降低。**

假设 `A=-2`、真实 ratio=0.7：

```text
普通候选 = -(-2)×0.7 = 1.4
裁剪候选 = -(-2)×0.8 = 1.6
取较大者 = 1.6
```

ratio 再降到 0.5，普通候选为 1.0，但最后仍取 1.6，所以这条样本不再推动它继续下降。

**第六步：为什么不只用裁剪候选，还要取 max？**

因为“沿优势建议的方向改太多”和“朝相反方向改错了”要区别对待。后者仍要保留纠正信号。

例如 `A=+2`，本应鼓励该动作，真实 ratio 却降到 0.7：

```text
普通候选 = -2×0.7 = -1.4
裁剪候选 = -2×0.8 = -1.6
取较大者 = -1.4，即仍使用普通候选
```

普通候选仍随 ratio 变化，因此保留提高这个动作密度的学习方向。若只用裁剪候选，0.7 和 0.6 都被替换成 0.8，就可能在改错方向时也失去梯度。

| 优势方向 | 当前变化 | 最终效果 |
|---|---|---|
| A>0 | ratio>1.2：鼓励方向已经改变较多 | 停止这条样本继续提高 ratio 的目标改善 |
| A<0 | ratio<0.8：抑制方向已经改变较多 | 停止这条样本继续降低 ratio 的目标改善 |
| A>0 | ratio<0.8：反而抑制了应鼓励的动作 | 保留普通候选，继续纠正 |
| A<0 | ratio>1.2：反而鼓励了应抑制的动作 | 保留普通候选，继续纠正 |

**为什么最后 `.mean()`？**每条样本都有自己的最终损失，小批更新需要一个合并目标。例如三条最终损失为 `[-2.2,-2.4,1.6]`，平均得到 `(-2.2-2.4+1.6)/3=-1.0`。网络参数同时影响多条样本，反向传播合并它们的梯度，不能保证每条样本都独立按表格变化。

**把“裁剪候选”和“最终选择”放在一张表里检查：**

| 优势 A | 真实 r | clip 后候选 r | 普通损失 -A×r | 裁剪损失 -A×clip(r) | 最终取 max |
|---|---|---|---|---|---|
| +2 | 1.1 | 1.1 | -2.2 | -2.2 | -2.2 |
| +2 | 1.5 | 1.2 | -3.0 | -2.4 | -2.4：停止继续鼓励增加 |
| -2 | 0.7 | 0.8 | 1.4 | 1.6 | 1.6：停止继续鼓励减少 |
| +2 | 0.7 | 0.8 | -1.4 | -1.6 | -1.4：仍保留纠正方向 |
| -2 | 1.5 | 1.2 | 3.0 | 2.4 | 3.0：仍保留纠正方向 |

因此还可以把最终单条损失简写成下面的分段公式（与上面的 max 公式完全等价）：

```text
A > 0：L = -A × min(r, 1.2)   # 只在超过上界时封住目标改善
A < 0：L = -A × max(r, 0.8)   # 只在低于下界时封住目标改善
A = 0：L = 0
```

**这不是所有越界情况都停止学习。**正优势只封住过度增加，负优势只封住过度减少；朝相反方向变化时仍保留纠正信号。严格越过对应边界后，这条样本的策略损失分支对 r 的导数为 0；这不代表整个 actor 的所有梯度都是 0。

**最后回到源码：**`ratio` 是修正旧动作样本权重的密度比；`surrogate` 给出未裁剪的策略损失；`surrogate_clipped` 提供裁剪候选；`torch.max(...).mean()` 选择更保守的每条损失并合并小批。现在再逐行看这段代码，就能把每个名字接回它承担的任务。

裁剪只改变这项损失的计算，没有直接把真实 ratio 写回区间，也没有直接改变机器人动作。其他样本、熵项以及共享参数的更新仍可能让某条 ratio 超过区间，因此 20% 不是严格的策略变化保证。

**再逐行拆开：**

**这一行**

```python
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
```

这一行先把旧 log probability 的形状从 `[B,1]` 压成 `[B]`，再计算：

```python
ratio = torch.exp(actions_log_prob_batch - old_actions_log_prob_batch)
```

先不要把它看成复杂公式，只看一条 transition。采样时，旧策略在观测 `obs` 下随机抽出了动作 `a`，并记录：

```text
旧策略认为这个动作的密度 = 0.20
```

更新时网络参数可能已经变了。把**同一个 obs 和同一个旧动作 a** 再交给当前策略，得到：

```text
当前策略认为这个动作的密度 = 0.30
```

于是：

```text
ratio = 当前密度 / 旧密度
      = 0.30 / 0.20
      = 1.5
```

这表示：相对于采样时，当前策略对这个已经执行过的动作的支持程度变成了原来的 1.5 倍。它不是说动作的概率等于 1.5，也不是说成功率 150%；连续动作使用的是概率密度，ratio 是两个密度的比值。

代码没有直接写 `0.30 / 0.20`，而是保存并相减 log probability：

```text
log(0.30) - log(0.20) = log(0.30 / 0.20)
exp(上式) = 0.30 / 0.20 = 1.5
```

使用 log 的原因是多个动作维度的联合密度本来是各维密度相乘，log 后变成相加，更稳定；`get_actions_log_prob()` 已经把各动作维度的 log density 求和了。

为什么必须比较**同一个动作**？这一条数据只告诉我们：机器人当时在 `obs` 下执行了 `a`，后来得到的 reward 和 advantage 如何。如果更新时另随机一个动作，就无法判断“这次已经发生的行为在新策略下被提高还是降低了倾向”。因此损失重新评价旧动作，不把另一个新动作放进这个比值。当前 update 调用 act 刷新分布时也抽了新动作，但返回值没有用于这个比较。

ratio 的作用是给 PPO 一个“策略变化修正系数”：

- `ratio > 1`：当前策略更倾向这个旧动作；
- `ratio < 1`：当前策略更不倾向这个旧动作；
- `ratio = 1`：新旧策略对这个动作的密度相同。

它还要和 advantage 一起看：用于策略训练的 advantage 为正时，PPO 倾向提高该动作的密度；为负时倾向降低。此处优势已在整个 rollout 上标准化，正负表示相对该批优势均值的位置，不能严格等同于原始 return-value 的正负。ratio 告诉算法“当前已经提高/降低了多少”，advantage 告诉算法“这个动作值得鼓励还是抑制”。

例如：

```text
情况 A：ratio=1.5，advantage=+2   → 好动作已被明显提高，继续提高会被 PPO 裁剪
情况 B：ratio=0.7，advantage=-2   → 差动作已被明显降低，继续降低也会受到限制
情况 C：ratio=1.0，advantage=+2   → 好动作还没改变，存在提高它的方向
```

PPO 后面会额外生成裁剪到 `[0.8, 1.2]` 的 ratio 副本（当前 `clip_param=0.2`），用于构造更保守的损失；真实 ratio 仍可能超出这个区间。旧策略不需要另存一整套网络，因为采样时保存的 old log probability 就足够计算这个比值；当前网络则在 update 时重新计算 new log probability。

形状为什么要对齐：`[B]` 与 `[B,1]` 相减可能广播成 `[B,B]`，不是按样本一一对应。`squeeze` 让每个 batch 样本只得到一个 ratio；小批只有 1 条时也要注意 squeeze 的维度行为。

**这一行**

```python
                surrogate = -torch.squeeze(advantages_batch) * ratio
```

把标准化后的优势乘 ratio，再加负号，形成未裁剪的策略损失。

优势为正时，提高该动作的密度会让这个负损失更小，optimizer 就有这个改善方向；优势为负时方向相反。这里的优势已经标准化，正负是相对这批数据平均优势的位置。

surrogate 可以叫“替代目标”，这里就是用已有经历构造的策略训练目标，不是机器人另一个奖励项。

**这段代码（同一条语句）**

```python
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                                1.0 + self.clip_param)
```

torch.clamp 把用于这条替代目标计算的 ratio 截到 `[1-0.2,1+0.2]=[0.8,1.2]`，再同样乘优势和负号。下一行续写上界参数。

**这一行**

```python
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
```

每条样本取“未裁剪损失”和“裁剪损失”中较大者，再对所有样本求平均。

例如优势 A=2，ratio=1.3：

```text
未裁剪损失 = -2×1.3 = -2.6
裁剪损失   = -2×1.2 = -2.4
取较大者   = -2.4
```

loss 是要最小化的，所以选 -2.4 限制了这条样本因过度提高动作密度得到的目标改善。若 A=-1、ratio=0.6，则未裁剪 0.6、裁剪 0.8，取 0.8，限制过度降低这条动作密度的目标改善。

这是常见 PPO 最大化式中 min 改成最小化损失后的 max：`-min(x,y)=max(-x,-y)`。它没有把 actor 输出动作截成 0.8～1.2，也不能保证所有真实 ratio 永远在这个区间。

### 代码段：计算 critic 损失：让价值预测接近收益目标

**先把这段代码连起来看：**

```python
if self.use_clipped_value_loss:
    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                    self.clip_param)
    value_losses = (value_batch - returns_batch).pow(2)
    value_losses_clipped = (value_clipped - returns_batch).pow(2)
    value_loss = torch.max(value_losses, value_losses_clipped).mean()
else:
    value_loss = (returns_batch - value_batch).pow(2).mean()
```

**这段在做什么：**用当前 value 与 returns 目标的差计算平方误差。如果启用价值裁剪，同时计算以旧 value 为参照的裁剪候选预测误差，再取较大者；否则只使用普通均方误差。

**输入从哪里来：**当前 value_batch、采样时旧 target_values_batch、收益目标 returns_batch、裁剪开关和幅度。

**执行后得到什么：**value_loss：critic 的一个平均误差数值。

**接到哪里：**actor 与 critic 两项损失已经准备好，下面准备 AMP 判别器损失。

**再逐行拆开：**

**这一行**

```python
                if self.use_clipped_value_loss:
```

检查前面保存的开关，当前配置为 True，使用价值裁剪分支。

**这段代码（同一条语句）**

```python
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
```

以旧价值 target_values_batch 为参照，把当前预测与旧预测的差截在 ±clip_param 以内，再加回旧预测。

先定义名字：V旧 是采样时 critic 的预测（target_values_batch）；V新 是当前 critic 的预测（value_batch）；R 是根据奖励和末尾价值整理出的学习目标（returns_batch）。虽然名字里有 target，target_values_batch 在这里是旧预测，不是学习目标 R。

```text
预测变化量 = V新 - V旧
裁剪变化量 = clip(预测变化量, -0.2, +0.2)
V裁剪 = V旧 + 裁剪变化量

单条价值损失 = max((V新-R)², (V裁剪-R)²)
小批价值损失 = 所有单条价值损失的平均值
```

例如旧预测=2，当前预测=3：差为 1，截成 0.2，V裁剪=2.2。若当前预测=1，差为 -1，截成 -0.2，V裁剪=1.8；若当前预测=2.1，差为 0.1，保持原值，V裁剪=2.1。

这里的 0.2 是价值数值的绝对差，不是相对旧价值变化 20%。这里只产生用于损失计算的候选预测，没有直接把 critic 输出改成 2.2。

再看为什么要取 max。假设 V旧=2、R=5、V新=3：

```text
普通误差 = (3-5)² = 4
裁剪误差 = (2.2-5)² = 7.84
最终损失 = max(4,7.84) = 7.84
```

当前预测从 2 朝目标 5 移动是正确方向；但越过 2.2 后，只看这一条价值损失，继续往目标靠近的一段范围内不再获得更低的损失。若预测改错方向、普通误差变得更大，max 会保留那个更大的误差，因此裁剪不能简单理解为“所有误差都截小”。

**这一行**

```python
                    value_losses = (value_batch - returns_batch).pow(2)
```

计算当前预测与学习目标的平方误差。比如当前预测 3、returns 目标 2.5，误差 `(3-2.5)²=0.25`。pow(2) 就是逐个平方。

**这一行**

```python
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
```

计算裁剪预测与同一个目标的平方误差。沿上例，`(2.2-2.5)²=0.09`。

**这一行**

```python
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
```

每条样本取两个误差中的较大者，再取平均。上例取 0.25。它限制靠一次大幅偏离旧价值而改善目标的方式。

**这一行**

```python
                else:
```

若开关是 False，就改走普通平方误差分支。

**这一行**

```python
                    value_loss = (returns_batch - value_batch).pow(2).mean()
```

普通 critic 损失就是预测与目标的平方差，再取平均。目标为 5，预测为 2，损失 9；预测更接近到 4，损失变为 1。

returns 作为固定学习目标；value_batch 保留当前 critic 参数的计算图，梯度可以更新 critic。当前 actor 与 critic 是不同 MLP，不能默认共享主体参数。

**这部分串起来：**actor loss 学“动作倾向怎样调整”；critic loss 学“后续收益怎样估得更准”。它们使用不同的输出与目标。

### 代码段：拆开两类运动帧对，并统一归一化尺度

**先把这段代码连起来看：**

```python
policy_state, policy_next_state = sample_amp_policy
expert_state, expert_next_state = sample_amp_expert
if self.amp_normalizer is not None:
    with torch.no_grad():
        policy_state = self.amp_normalizer.normalize_torch(policy_state, self.device)
        policy_next_state = self.amp_normalizer.normalize_torch(policy_next_state, self.device)
        expert_state = self.amp_normalizer.normalize_torch(expert_state, self.device)
        expert_next_state = self.amp_normalizer.normalize_torch(expert_next_state, self.device)
```

**这段在做什么：**分别取出机器人和专家的前后帧。若存在归一化器，用同一组统计量把四张特征表变换到一致的数值尺度；这一段只是处理输入。

**输入从哪里来：**sample_amp_policy、sample_amp_expert 与 amp_normalizer。

**执行后得到什么：**机器人前/后特征、专家前/后特征；有归一化器时变量被归一化结果替换。

**接到哪里：**下一段将每对前后帧拼接后送入判别器。

**再逐行拆开：**

**这一行**

```python
                policy_state, policy_next_state = sample_amp_policy
```

这里不是把一张特征表从中间切开，而是给一个元组里原本分开存放的两张表分别起名字。之前“拆成两张表”的表述容易误解，准确说是“解包”：

```python
# replay 的生成器本来就返回这两个对象组成的元组：
sample_amp_policy = (当前特征表, 下一特征表)

# 源码这行等价于：
policy_state = sample_amp_policy[0]
policy_next_state = sample_amp_policy[1]
```

`policy_state` 是这批运动记录的当前帧；`policy_next_state` 是同一批记录对应的下一帧。赋值只是取出两个对象并给它们名字，没有复制、切割或删除特征维度。ReplayBuffer.feed_forward_generator 用同一组 sample_idxs 索引 states 和 next_states，保证两张表同一行属于同一条运动记录。

教学例子：假设一帧只有 3 个特征，小批有 2 条记录。这里数字仅用于说明数据排列，不代表项目实际单位或维数：

```text
policy_state（当前帧）       policy_next_state（下一帧）
[[1, 2, 3],                 [[4, 5, 6],
 [7, 8, 9]]                  [10,11,12]]

每张表的形状都是 [2,3]：2 条记录，每条记录 3 个特征。
第 0 条运动记录：从 [1,2,3] 到 [4,5,6]
第 1 条运动记录：从 [7,8,9] 到 [10,11,12]
```

为什么暂时分开？ReplayBuffer 分别保存当前帧和下一帧；后面同一个归一化器也是按“一帧有几个特征”配置的，所以分别处理两帧，再把它们组合给判别器。

**这一行**

```python
                expert_state, expert_next_state = sample_amp_expert
```

把专家 AMP 小批同样拆成前后特征。专家来源不同，但应有一致的特征含义与顺序。

**这一行**

```python
                if self.amp_normalizer is not None:
```

有归一化器才做下面的预处理；None 时跳过。

**这一行**

```python
                    with torch.no_grad():
```

特征预处理不建梯度图。只包住后面四条归一化，判别器前向在这个缩进块之外，仍能训练。

**这一行**

```python
                        policy_state = self.amp_normalizer.normalize_torch(policy_state, self.device)
```

把机器人当前特征归一化，并让 policy_state 这个局部名字指向新结果。跳进去看具体算什么。

**现在跳到 `Normalizer.normalize_torch` 看实际源码。** 文件：[打开 utils.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/utils/utils.py:125)。

```python
    def normalize_torch(self, input, device):
        mean_torch = torch.tensor(
            self.mean, device=device, dtype=torch.float32)
        std_torch = torch.sqrt(torch.tensor(
            self.var + self.epsilon, device=device, dtype=torch.float32))
        return torch.clamp(
            (input - mean_torch) / std_torch, -self.clip_obs, self.clip_obs)
```

逐句看：

- 把保存的 NumPy mean 转成训练设备上的浮点张量。
- 把 var 加一个很小的 epsilon 后开平方，得到标准差，避免除零。
- `input-mean` 减去每个特征的平均值，再除对应标准差。
- 最后 clamp 到 ±clip_obs，当前默认 ±10，抑制极端数值。

举例：某个特征 mean=10、std 约为 2，这次值 14，归一化后约为 2，表示高出平均值两个标准差。这里不是把所有数变成 0～1。

专家与机器人用同一个参照，但归一化不能修复关节排错、单位不同等问题。

赋值覆盖局部名字，不会自动替换原 tuple 内的张量。这个区别会影响下面的梯度惩罚与统计更新。

**这一行**

```python
                        policy_next_state = self.amp_normalizer.normalize_torch(policy_next_state, self.device)
```

用同一个归一化器处理机器人下一特征。

**这一行**

```python
                        expert_state = self.amp_normalizer.normalize_torch(expert_state, self.device)
```

用同一个归一化器处理专家当前特征。

**这一行**

```python
                        expert_next_state = self.amp_normalizer.normalize_torch(expert_next_state, self.device)
```

用同一个归一化器处理专家下一特征。

### 代码段：拼接前后特征，并让判别器给两类运动打分

**先把这段代码连起来看：**

```python
policy_d = self.discriminator(torch.cat([policy_state, policy_next_state], dim=-1))
expert_d = self.discriminator(torch.cat([expert_state, expert_next_state], dim=-1))
```

**这段在做什么：**torch.cat 在特征维度把前后两帧接起来，同一个判别器分别给机器人和专家运动评分。例如单帧 6 维，拼接后是 12 维，不是把样本数量翻倍。

**输入从哪里来：**上一段的四张特征表和同一套判别器参数。

**执行后得到什么：**policy_d、expert_d：每条运动转移对应一个评分。

**接到哪里：**下一段用专家目标 +1、机器人目标 -1 构造评分误差。

**先回答你这次的三个问题：判别器是一个给运动帧对打分的神经网络；`self.discriminator` 是算法对象保存的判别器对象；它的参数确实在这个 `update()` 中更新。**下面把网络、对象、数据和更新位置接起来。

**1．判别器网络是什么？它接收什么，输出什么？**

AMP 中的判别器叫 `AMPDiscriminator`。当前实现是 MLP：若干全连接层与 ReLU，加上最后一个输出层。它看一对动作前后的运动特征，学习区分这对特征来自专家示范还是当前机器人策略。

```text
前一帧 AMP 特征 + 后一帧 AMP 特征
    ↓ 拼接成一个向量
判别器 MLP
    ↓
一个运动转移评分 d
```

它输入的是运动特征，例如关节位置、关节速度等；不是原始摄像头图片，也不是直接把 actor 的动作向量送进去。本文这条配置主线使用的具体特征由 AMP 观测配置决定。

先用一个很小的教学例子：一个机器人有 3 个关节，用 3 个位置数和 3 个速度数构成一帧 6 维特征。两帧拼起来得到 12 维输入。若小批有 12 条运动转移，输入形状为 `[12,12]`，输出形状为 `[12,1]`：每条运动转移一个评分。

**这里的“两帧”是一个控制步前后的状态，不是一个完整回合。**单看一帧，很难反映机器人怎样运动；看前后帧，可以提供姿态变化和运动衔接的信息。

当前 G1 配置的判别器隐藏层尺寸是 `[256,256]`，因此结构为：

```text
两帧拼接特征
    → Linear(输入维数, 256) → ReLU
    → Linear(256, 256) → ReLU
    → Linear(256, 1)
    → 评分 d
```

Linear 层里有可学习的权重和偏置。训练改变的是这些参数，所以判别器不只是一个固定的打分公式。

**2．评分有什么意义？**

**判别器的训练目标，是尽量分清专家运动和机器人运动吗？**对，这是判别器自己的分类目标；但整个 AMP 训练还要让机器人运动越来越接近专家。

这里要区分“动作指令”和“运动结果”。actor 的动作是发给环境的控制数值；判别器收到的是前后两帧 AMP 特征，反映执行控制后机器人怎样运动。日常说“分辨专家动作与机器人动作”可以，但精确说是分辨两类运动转移。

当前判别器分类损失使用以下标签：

- 专家运动转移：评分目标 `+1`。
- 机器人策略运动转移：评分目标 `-1`。

例如专家样本当前得分为 0.4，离目标 +1 的平方误差是 `(0.4-1)²=0.36`；机器人样本当前得分为 -0.2，离目标 -1 的平方误差是 `(-0.2-(-1))²=0.64`。

对应的分类损失为：

```text
专家误差 = 专家小批中 (专家评分 - 1)² 的平均值
机器人误差 = 机器人小批中 (机器人评分 + 1)² 的平均值
amp_loss = 0.5 × (专家误差 + 机器人误差)
```

最小化这个损失，就是让专家评分靠近 +1、机器人评分靠近 -1；实际判别器训练还加入梯度惩罚，并在优化器中设置权重衰减。

注意这个标签表示数据来源。不能据此说“所有机器人动作都错了”或者“判别器直接识别任务是否成功”。评分也不是动作概率或成功率；最后是普通 Linear 输出，没有将它限制为 0～1。

判别器在 AMP 中还有一个用途：采样阶段用评分计算模仿奖励。当前公式将较接近 +1 的评分转换为较高的 AMP 奖励，再与任务奖励混合。混合奖励影响 actor 的优势，actor 再由 PPO 损失学习。

```text
机器人运动 → 判别器评分 → AMP 奖励
    → 与任务奖励混合 → 计算优势 → PPO 更新 actor
```

所以判别器不替 actor 选动作；它学习给运动转移评分，并通过奖励给策略提供模仿信号。

**双方的学习方向不同：**判别器努力找出两类运动的区别；actor 通过 AMP 奖励与 PPO 更新，让自己产生的运动更像专家，同时追求任务奖励。例如，机器人起初挥拳时身体晃动明显，专家挥拳更稳定；如果这些差异体现在 AMP 特征里，判别器可能学会利用它们分类。机器人随后若学得更稳定，就会更难被区分。

因此不能把“判别器始终接近 100% 分辨正确”当作整个项目的最终目标。机器人运动越接近专家，两类特征越难区分，这是可能的正常现象。理想情况下，如果两类输入分布完全相同、训练采样权重相同，这份 +1/-1 平方误差目标的最优评分是 0：同样的输入无法仅凭特征判断来源，只能在两个目标之间折中。不是要求模仿成功后的机器人样本全部获得 +1。

反过来，判别器分不清也可能因为它还没学好、训练失衡或特征不够有效。因此还要结合机器人实际运动、任务表现和训练统计判断，不能单看分类准确率。

**3．`self.discriminator` 是什么？`self.` 应该怎样读？**

在 `AMPPPO.update(self)` 内：

```text
self                     当前这个 AMPPPO 算法对象
self.actor_critic        算法成员里保存的 actor/critic 对象
self.discriminator       算法成员里保存的判别器对象
self.optimizer           算法成员里保存的 Adam 优化器对象
```

这里的 `self` 可类比 C++ 的 `this`，`self.discriminator` 可类比 `this->discriminator`。点号表示从这个对象取某个属性或方法。

判别器对象不是在 update 每次重新创建的。runner 初始化时先创建：

```python
discriminator = AMPDiscriminator(
    amp_obs_dim * 2,
    train_cfg['amp_reward_coef'],
    train_cfg['amp_discr_hidden_dims'], device,
    train_cfg['amp_task_reward_lerp']).to(self.device)
```

然后把这个对象作为参数传给算法初始化。主文件 这一段 保存：

```python
self.discriminator:AMPDiscriminator = discriminator
```

从左到右看：

- `self.discriminator`：当前算法对象的成员名，后面的 update 通过它访问网络。
- `:AMPDiscriminator`：类型提示，说明这个成员预期是判别器对象；它不执行一次网络计算。
- `= discriminator`：让这个成员引用 runner 传进来的同一个判别器对象，不重新创建或复制一套网络。

对象关系为：

```text
AMPPPO 算法对象
    actor_critic ──→ ActorCritic 网络对象：actor、critic、std
    discriminator ──→ AMPDiscriminator 网络对象：trunk、amp_linear
    optimizer ──→ 管理上述参数的 Adam 对象
```

算法对象负责组织训练，这几种对象各自负责不同工作。

**4．为什么 `self.discriminator(...)` 像调用函数？**

主文件 这一段：

```python
policy_d = self.discriminator(torch.cat([policy_state, policy_next_state], dim=-1))
```

先做括号里：拼接机器人前后两帧特征；再调用判别器，得到评分。

`AMPDiscriminator` 继承 PyTorch 的 `nn.Module`，支持 `网络对象(输入)` 的写法。PyTorch 的调用机制会进入该对象的 `forward()`：

```python
def forward(self, x):
    h = self.trunk(x)
    d = self.amp_linear(h)
    return d
```

在这个 `forward()` 里，**self 已经是判别器对象自己**，不是调用它的 AMPPPO 算法对象。self 的含义始终是“当前正在执行这个方法的对象”，不会在所有文件里固定指同一个对象。

- `self.trunk(x)`：判别器主体的隐藏层处理输入。
- `self.amp_linear(h)`：最后的全连接层把隐藏向量变成一个评分。
- `return d`：评分交回 AMPPPO，赋给 `policy_d`。

若用 C++ 类比，`self.discriminator(x)` 的效果近似于 `this->discriminator->forward(x)`；PyTorch 的实际对象调用还会处理框架的调用钩子。

**5．判别器确实在 update 里更新：沿三处证据看。**

**第一处：初始化优化器时，把判别器参数交给 Adam。**主文件中的对应代码：

```python
params = [
    {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},
    {'params': self.discriminator.trunk.parameters(),
     'weight_decay': 10e-4, 'name': 'amp_trunk'},
    {'params': self.discriminator.amp_linear.parameters(),
     'weight_decay': 10e-2, 'name': 'amp_head'}]
self.optimizer = optim.Adam(params, lr=learning_rate)
```

Adam 管理三组参数：actor/critic 组、判别器 trunk 组、判别器最后输出层组。这里不是只把 actor 交给 Adam。

**第二处：总 loss 包含判别器的学习目标。**主文件中的对应代码：

```python
loss = (
    surrogate_loss +
    self.value_loss_coef * value_loss -
    self.entropy_coef * entropy_batch.mean() +
    amp_loss + grad_pen_loss)
```

`amp_loss` 根据专家与机器人评分计算，而评分来自判别器参数；`grad_pen_loss` 也依赖判别器。因此总损失与判别器参数有可求导的关系。

**第三处：执行反向传播和 Adam 参数更新。**

```python
loss.backward()
self.optimizer.step()
```

反向传播计算连接到损失的网络参数梯度，Adam 再修改它所管理的参数，包括判别器主体和输出层。当前正常配置，每个小批都走一次，所以一次 update 内正常进行 20 次共同优化步骤。

**三个网络一起走同一优化步骤，各自的损失方向仍有区别：**actor 主要接策略损失和熵项；critic 接价值损失；判别器接 AMP 分类损失与梯度惩罚。奖励在采样时作为固定数据传入 PPO，这里没有通过判别器评分直接反向传播到 actor 的动作。

**6．前面的 `no_grad()` 会不会导致判别器没法更新？**

当前 `with torch.no_grad():` 只包住四条 AMP 特征归一化。判别器前向评分在这个缩进块之外，所以后面的评分和分类损失仍然保留判别器参数的梯度关系。

把输入作为固定数据，不妨碍训练网络权重。例如“固定输入 x，改变权重 w，会改变输出 w×x”，仍可计算输出对 w 的梯度。

另外，`clip_grad_norm_(self.actor_critic.parameters(), ...)` 只裁剪 actor/critic 的梯度。它没有裁剪判别器，但判别器仍由同一个 optimizer.step 更新；“没有裁剪它”与“没有更新它”是两回事。

现在再读 代码段：先让判别器给两类运动评分，再用 +1/-1 目标计算误差，这些误差最终通过总损失和 Adam 改变判别器参数。

**再逐行拆开：**

**这一行**

```python
                policy_d = self.discriminator(torch.cat([policy_state, policy_next_state], dim=-1))
```

先 torch.cat 把机器人前后特征沿最后一维拼接，再交给判别器。`[12,6]+[12,6]` 在 dim=-1 拼接，得到 `[12,12]`；不是增加样本数到 `[24,6]`。

接着 这一段 的“两条记录、每帧三个特征”例子，假设先跳过归一化以专注看排列：

```python
pair = torch.cat([policy_state, policy_next_state], dim=-1)
```

```text
pair = [[1,2,3, 4,5,6],
        [7,8,9, 10,11,12]]

形状：[2,3] 和 [2,3] → [2,6]
仍是 2 条运动记录，每条有“当前 3 个数 + 下一帧 3 个数”。
```

这是横着连接每条记录的特征，不是求和、求平均或相减。`dim=-1` 表示最后一个维度；对于这个二维表，就是列方向。实际代码拼的是归一化之后的数，排列方式相同。

为什么这样拼？判别器的一次输入需要同时包含前后两帧，才能依据这些特征学习运动变化。只给当前帧，它就看不到对应下一帧；如果沿 dim=0 竖着叠成 [4,3]，前后帧会变成四条独立输入，也没有作为一对同时进入网络。横着拼接则保留了每条记录的前后对应关系。

拼接本身没有计算“运动好不好”，也没有自动算出两帧的差；它只是把信息排列成判别器需要的输入格式，后面的网络才学习怎样利用这些数评分。判别器初始化时 input_dim 是单帧维数的两倍，正是为了接收这个前后帧向量。

`self.discriminator(...)` 虽没写 forward，PyTorch 网络的调用机制会进入它的 forward 方法。

**现在跳到 `AMPDiscriminator.forward` 看实际源码。** 文件：[打开 amp_discriminator.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/amp_discriminator.py:32)。

```python
    def forward(self, x):
        h = self.trunk(x)
        d = self.amp_linear(h)
        return d
```

第一句把输入送进 trunk（判别器主体），第二句送进 amp_linear（最后输出层），第三句返回评分。每条前后运动转移输出一个数，shape `[B,1]`。

trunk 是 Linear+ReLU 层组合，输出层为 Linear，没有 sigmoid。所以分数可以为负，也可以超过 1，不是 0～1 的命中概率。

**这一行**

```python
                expert_d = self.discriminator(torch.cat([expert_state, expert_next_state], dim=-1))
```

把专家前后特征同样拼接，交给同一套判别器参数评分。

### 代码段：用专家 +1、机器人 -1 的目标计算 AMP 分类损失

**先把这段代码连起来看：**

```python
expert_loss = torch.nn.MSELoss()(
    expert_d, torch.ones(expert_d.size(), device=self.device))
policy_loss = torch.nn.MSELoss()(
    policy_d, -1 * torch.ones(policy_d.size(), device=self.device))
amp_loss = 0.5 * (expert_loss + policy_loss)
```

**这段在做什么：**分别计算专家评分离 +1 有多远、机器人评分离 -1 有多远，再平均两类均方误差。这是在训练判别器区分运动来源。

**输入从哪里来：**expert_d 与 policy_d。

**执行后得到什么：**expert_loss、policy_loss 以及两者的平均 amp_loss。

**接到哪里：**下一段再加上平滑判别器的梯度惩罚。

**再逐行拆开：**

**这段代码（同一条语句）**

```python
                expert_loss = torch.nn.MSELoss()(
                    expert_d, torch.ones(expert_d.size(), device=self.device))
```

先创建 MSELoss 对象，再调用它比较专家评分与全 1 的目标表。等价教学展开：

```python
mse = torch.nn.MSELoss()
target = torch.ones(expert_d.size(), device=self.device)
expert_loss = mse(expert_d, target)
```

ones 创建全 1 数组，size 用专家评分的形状。专家被评为 0.4 时，单条平方误差 `(0.4-1)²=0.36`。

**这段代码（同一条语句）**

```python
                policy_loss = torch.nn.MSELoss()(
                    policy_d, -1 * torch.ones(policy_d.size(), device=self.device))
```

机器人样本目标是全 -1，所以 ones 前乘 -1。被评为 -0.2 时，单条误差 `(-0.2-(-1))²=0.64`。

**这一行**

```python
                amp_loss = 0.5 * (expert_loss + policy_loss)
```

平均两类分类损失。上面一对单条例子得到 `0.5×(0.36+0.64)=0.5`。

**为什么把机器人标 -1？**这是判别器学习区分数据来源的监督标签，不是要求 actor 变差。actor 通过混合奖励学习让运动更像专家；分类损失在这里训练判别器。

当前 AMP 奖励在 runner 调用的 predict_amp_reward 中产生，公式是：

```text
AMP 奖励 = 0.5 × max(0, 1-0.25×(评分-1)²)
```

评分 -1 时奖励 0，评分 0 时奖励 0.375，评分 1 时奖励 0.5。它以专家目标 +1 为中心，评分远超过 +1 时也下降，不是无条件越大越好。AMP 分类损失与 AMP 奖励是不同计算。

### 代码段：计算判别器对专家输入的梯度惩罚

**先把这段代码连起来看：**

```python
grad_pen_loss = self.discriminator.compute_grad_pen(
    *sample_amp_expert, lambda_=10)
```

**这段在做什么：**调用判别器方法，让评分不要对输入的一点变化过分敏感。这里计算的是评分对输入特征的导数，后面 total loss.backward 则计算损失对网络参数的导数。

**输入从哪里来：**sample_amp_expert 原始前后特征与惩罚权重 10。

**执行后得到什么：**grad_pen_loss：梯度惩罚损失。

**接到哪里：**注意源码这里用原始专家 tuple，而分类用归一化后的局部变量；随后把各损失相加。

**已经有判别器分类损失，为什么还需要梯度惩罚？**分类损失检查“这些训练样本的评分是否接近标签”；输入梯度惩罚检查“在专家样本所在的位置，输入稍微变化，评分会不会变化过猛”。两者约束不同。

**先用一个数字例子看分类损失管不到什么。**为了教学，把完整前后帧向量简化成一个数字 x，某条专家样本的 x=1，评分目标为 +1。假设有两个评分函数：

```text
判别器甲：D甲(x) = 1 + 100×(x-1)
判别器乙：D乙(x) = 1 +   1×(x-1)
```

在这条专家样本 x=1 上，两个都输出 1，分类误差都是 `(1-1)²=0`。分类损失仅凭这条样本无法区分它们。但输入只增加 0.01：

```text
D甲(1.01) = 2       # 输入增加 0.01，评分增加 1
D乙(1.01) = 1.01    # 输入增加 0.01，评分增加 0.01
```

甲对这个特征更敏感。这里不是说所有不同运动都应获得相同评分，而是同样的训练点评分，可以对应完全不同的局部变化率；只把训练点拟合对，不等于附近的评分也合理。例子只比较这一条专家样本，完整训练仍要兼顾机器人样本的分类误差。

**“对输入的梯度”就是这种变化率。**在一个输入数字的例子里，它就是斜率：甲为 100，乙为 1。真实输入有很多特征，梯度则是一列数：第一个特征稍变时评分怎么变，第二个特征稍变时评分怎么变，依次类推。求导时把网络参数暂时视为固定，考察评分随输入的变化。

例如 `D(x₁,x₂)=2×x₁+3×x₂`，输入梯度为 `[2,3]`；平方长度为 `2²+3²=13`。这和“损失对网络权重的梯度”是不同对象。

**当前源码实际计算的公式：**D 表示判别器评分函数，x 表示一条专家前后帧拼接输入，λ 表示惩罚权重，这里是 10。

```text
每条专家样本的惩罚
    = λ × [(评分对第 1 个输入特征的变化率)²
           + (评分对第 2 个输入特征的变化率)² + ……]

grad_pen_loss = 所有专家样本惩罚的平均值
判别器相关损失 = amp_loss + grad_pen_loss
```

数学写法为 `L_GP = λ × mean(||∇x D(x)||₂²)`。∇x D(x) 表示评分对输入的梯度；平方范数就是上面各个变化率平方相加。代码里的 `-0` 说明目标是让这个范数靠近 0，而不是某些其他算法中“让范数靠近 1”的惩罚。

对甲乙例子，甲的惩罚为 `10×100²=100000`，乙为 `10×1²=10`。因此，即使这条专家样本的分类误差相同，这一项也会偏向更不敏感的评分函数。惩罚希望斜率更小，分类又要求区分两类样本，最终优化的是两者折中；惩罚过强也可能使判别能力变差。

**它为什么与 AMP 有关？**判别器评分还会转换为机器人训练的 AMP 奖励。如果某些输入特征轻微改变就导致评分剧烈变化，奖励可能变得不稳定；抑制这种局部敏感度有助于提供更平稳的学习信号。这是正则化目的，不保证全局评分平滑或一定训练成功。

**这一项最后改的仍然是判别器权重，没有修改专家数据。**先计算评分对输入的梯度，再把它的平方作为损失；`create_graph=True` 保留这一步的求导关系，后面的 `loss.backward()` 才能继续计算这项惩罚对网络参数的梯度，Adam 再更新参数。

**源码范围也要说清：**这一项只在抽到的专家输入上计算，没有在这里对机器人输入或所有可能运动做同样检查。而且本实现传入原始专家特征，分类分支使用归一化后的特征；因此两项的输入尺度并不相同，不能断言已直接约束同一归一化位置附近的分类评分。特征尺度会影响输入梯度的大小，实际效果需要结合训练检查。

**不要与梯度裁剪混淆：**这里把“评分对输入的变化率”写进损失，以训练判别器；这一段 则在反向传播后缩放 actor/critic 的参数梯度，以控制优化步骤中的梯度大小。

**再逐行拆开：**

**这段代码（同一条语句）**

```python
                grad_pen_loss = self.discriminator.compute_grad_pen(
                    *sample_amp_expert, lambda_=10)
```

调用判别器的梯度惩罚。`*sample_amp_expert` 是把两个元素拆为两个位置参数，不是乘法。等价于传 sample_amp_expert[0] 和 sample_amp_expert[1]。lambda_=10 是惩罚系数，名字末尾下划线是因为 lambda 在 Python 中是关键字。

注意这里传的是原始 sample_amp_expert tuple，不是刚被局部名字覆盖后的归一化 expert_state。

**现在跳到 `AMPDiscriminator.compute_grad_pen` 看实际源码。** 文件：[打开 amp_discriminator.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/modules/amp_discriminator.py:37)。

**被调用函数总览：**把专家前后特征拼成输入，计算判别器评分对输入的梯度，再惩罚过大的梯度范数。输入是专家帧对和权重 lambda_，输出是可训练判别器参数的梯度惩罚标量。

**调用内部子段 A：拼接专家输入，并允许对输入求导（amp_discriminator.py 中的实现）**

```python
    def compute_grad_pen(self,
                         expert_state,
                         expert_next_state,
                         lambda_=10):
        expert_data = torch.cat([expert_state, expert_next_state], dim=-1)
        expert_data.requires_grad = True
```

**这个子段的整体作用：**拼接专家输入，并允许对输入求导。执行结果交给下一子段。

**子段内逐行分析：**

- `def compute_grad_pen(self,`：函数签名接收 expert_state、expert_next_state 与惩罚系数 lambda_；后面三行是参数列表的续行。

- `expert_data = torch.cat([expert_state, expert_next_state], dim=-1)`：沿特征维度拼接前后帧。例如两张 [12,6] 表合成一张 [12,12] 表。

- `expert_data.requires_grad = True`：让自动求导系统追踪评分对这张输入表的依赖，才能计算输入稍变时评分怎样变。

**调用内部子段 B：计算评分，并求评分对输入的导数（amp_discriminator.py 中的实现）**

```python
        disc = self.amp_linear(self.trunk(expert_data))
        ones = torch.ones(disc.size(), device=disc.device)
        grad = autograd.grad(
            outputs=disc, inputs=expert_data,
            grad_outputs=ones, create_graph=True,
            retain_graph=True, only_inputs=True)[0]

        # Enforce that the grad norm approaches 0.
```

**这个子段的整体作用：**计算评分，并求评分对输入的导数。执行结果交给下一子段。

**子段内逐行分析：**

- `disc = self.amp_linear(self.trunk(expert_data))`：把拼好的专家输入送入判别器主体和最后输出层，每条转移得到一个评分。

- `ones = torch.ones(disc.size(), device=disc.device)`：创建与评分同形状的全 1 表，用于下面的梯度计算；它不是专家 +1 分类标签在这里又算一次损失。

- `grad = autograd.grad(`：autograd.grad 求 outputs=disc 对 inputs=expert_data 的导数，后面三行继续传参数。[0] 从返回元组取这个输入的梯度。

- `outputs=disc, inputs=expert_data,`：明确谁对谁求导：评分对输入，不是这一步就计算 loss 对参数的梯度。

- `grad_outputs=ones, create_graph=True,`：给每条评分系数 1；create_graph=True 保留“梯度怎样依赖判别器参数”的关系，使后面还能用惩罚训练判别器。

- `retain_graph=True, only_inputs=True)[0]`：保留求导所需计算图，only_inputs=True 指定输入侧导数；这也是同一条 autograd.grad 调用的续行。

**调用内部子段 C：将输入敏感度变成一个惩罚数值（amp_discriminator.py 中的实现）**

```python
        grad_pen = lambda_ * (grad.norm(2, dim=1) - 0).pow(2).mean()
        return grad_pen
```

**这个子段的整体作用：**将输入敏感度变成一个惩罚数值。执行结果交给下一子段。

**子段内逐行分析：**

- `grad_pen = lambda_ * (grad.norm(2, dim=1) - 0).pow(2).mean()`：norm(2,dim=1) 算每条输入梯度向量的长度；与 0 的差再平方，最后求平均并乘 lambda_。例如一个输入梯度为 [3,4]，长度为 5，平方为 25，权重 10 时贡献 250。

- `return grad_pen`：把惩罚交回 AMPPPO，加入总损失；之后 loss.backward 会继续算这个惩罚对判别器参数的梯度。

**结合这几个子段，再看例子与补充说明：**

按行解释：

1. 把专家前后特征接成一个输入 expert_data。
2. `requires_grad=True`：这次不仅关心网络参数，还要计算输出对输入特征的变化率。
3. 用主体和输出层得到 disc 评分。
4. 建立与评分同形状的全 1 表，供 autograd.grad 计算输出求和对输入的梯度。
5. outputs 指评分、inputs 指特征；create_graph=True 让求出来的输入梯度还能被继续求导，后面这项损失才能训练判别器参数。
6. `[0]` 取返回的第一个输入梯度结果。
7. 对每条样本输入梯度求二范数，再平方、平均、乘 lambda_，得到惩罚值。

白话：运动特征稍微变化，评分不应过分敏感。这个实现惩罚输入梯度范数，使它趋近 0；不是其他方法里范数趋近 1 的公式。

最简单的数学例子：D(x)=w×x，输入变化率就是 w，惩罚为 10×w²。把它加进损失会抑制过大的敏感度。

这里与稍后的 clip_grad_norm 不同：本项对**输入梯度**加损失，稍后是限制**网络参数梯度**的大小。

当前分类用归一化输入、这里用原始输入，尺度是否一致是实际实现核查点，不能描述为已经统一用了归一化专家特征。

**这部分串起来：**判别器同时看两类运动转移，学习专家靠近 +1、机器人靠近 -1，并受到敏感度约束。actor 的模仿方向由奖励进入 PPO。

### 代码段：合成小批总损失

**先把这段代码连起来看：**

```python
loss = (
    surrogate_loss +
    self.value_loss_coef * value_loss -
    self.entropy_coef * entropy_batch.mean() +
    amp_loss + grad_pen_loss)
```

**这段在做什么：**将 actor 损失、带权 critic 损失、鼓励探索的负熵项、判别器分类损失与梯度惩罚合成一个标量。多个项同时出现，不意味着每个项都更新每个网络。

**输入从哪里来：**surrogate_loss、value_loss、entropy_batch、amp_loss、grad_pen_loss 和对应系数。

**执行后得到什么：**loss：本小批用于反向传播的总损失。

**接到哪里：**下一段才根据这个 loss 计算梯度并实际改变参数。

**再逐行拆开：**

**这段代码（同一条语句）**

```python
                loss = (
                    surrogate_loss +
                    self.value_loss_coef * value_loss -
                    self.entropy_coef * entropy_batch.mean() +
                    amp_loss + grad_pen_loss)
```

开始构造本小批的总损失，下面四行属于同一条赋值。

现在按里面各项看：

- 这一行加 actor 的 PPO 损失。
- 这一行加 critic 损失×权重，末尾减号连接下一行的熵项。
- 这一行减熵×权重，再加下一项。最小化总损失时，这个负号使较大熵有改善目标的方向。
- 这一行加判别器分类损失与输入梯度惩罚。

虽然相加后只 backward 一次，不是每项都更新所有网络：PPO 与熵连接 actor/可训练 std，value loss 连接 critic，分类与梯度惩罚连接判别器。没有共享计算路径，就不会凭相加建立参数联系。

AMP 影响 actor 的链是：机器人运动 → 判别器评分 → AMP 奖励 → 混合奖励 → 优势 → PPO actor 损失。不是把分类损失直接反传穿过仿真器到 actor。

**`loss.backward()` 和 `self.optimizer.step()`：一次小批参数更新怎样完成？**

多参数网络的完整推导见：[反向传播：九个参数逐步手算](C:/Users/86133/Documents/ChatGPT/beyound/反向传播_九个参数逐步手算.md)。配套图与可运行脚本展示两个输入、两个隐藏神经元和一个输出，逐层算出九个参数各自的梯度，核对 backward 不改参数、step 才更新参数。下面的单参数例子用于补充理解 API，不能把它理解为真实网络只有一个 w。

这里的一次更新指 update() 内处理一个小批并执行一次 step，不是机器人走一个控制步，也不是完成一个回合。当前配置通常每次 update 有 5 个学习遍数、每遍 4 个小批，共 20 次参数更新。

```mermaid
flowchart TD
    A["取出一个小批：观测、旧动作、学习目标、AMP 帧对"] --> B["当前网络前向计算：动作密度、value、判别器评分"]
    B --> C["计算并相加得到总 loss<br/>PyTorch 记录计算过程与参数的联系"]
    C --> D["optimizer.zero_grad()<br/>清理所管理参数的旧梯度，参数值不变"]
    D --> E["loss.backward()<br/>沿计算关系反向求导，将梯度累加到各参数 .grad<br/>参数值仍不变"]
    E --> F["clip_grad_norm_(actor_critic.parameters(), ...)<br/>必要时缩小 actor/critic 参数梯度<br/>此调用不裁剪判别器梯度"]
    F --> G["optimizer.step()<br/>Adam 读取各参数 .grad 和历史统计<br/>更新权重、偏置、可训练 std 等参数"]
    G --> H["下一个小批用更新后的参数重新前向计算"]
```

**第一部分：backward 算的是什么梯度，存在什么地方？**

参数是网络里真正要学习的数字，例如 Linear 的权重矩阵 W、偏置 b，以及当前可训练的动作标准差。一个参数对象可以包含很多数字；每个数字都有自己的梯度。

对其中一个参数数字 w，梯度记为 `g = ∂loss/∂w`。读作“损失对参数 w 的变化率”：只让 w 改变一点，其他参数暂时固定，损失大约改变多少。

```text
损失变化 ≈ 梯度 × 参数变化
```

在简单梯度下降中，g>0 时稍微减小 w 有助于降低损失，g<0 时稍微增大 w 有助于降低损失。这个判断是局部的，实际 Adam 还结合历史梯度。

教学例子只保留一个可训练参数，不启用梯度裁剪或权重衰减：

```python
w = torch.nn.Parameter(torch.tensor(0.0))
loss = (w - 2).pow(2)
loss.backward()
```

逐步手算：

```text
当前 w = 0
误差 e = w-2 = -2
损失 L = e² = 4

损失对误差的变化率：∂L/∂e = 2e = -4
误差对参数的变化率：∂e/∂w = 1
相乘得到：∂L/∂w = (-4)×1 = -4
```

这就是链式法则：沿“参数 → 中间计算 → 损失”的联系，把各段变化率接起来。神经网络有很多层，PyTorch 按前向时记录的计算图自动执行同样的反向求导，多条路径的贡献还会相加。它不需要靠反复试着修改参数去猜梯度，也没有在这里重跑仿真。

执行完 backward：`w.item()` 仍为 0，而 `w.grad.item()` 为 -4。梯度与参数的形状一致，例如权重矩阵是 [256,128]，它的 .grad 也是 [256,128]，对应每一个权重数字。

注意 backward 默认会累加已有 .grad，所以本项目每个小批先 zero_grad。zero_grad 清的是梯度，不是把网络权重置零。未连接到 loss 的参数不会因为调用 backward 就自动得到梯度。

**第二部分：step 怎样用梯度修改参数？先看简单 SGD。**

```text
参数新值 = 参数旧值 - 学习率 × 梯度
```

沿上例，若学习率为 0.1：`w新 = 0 - 0.1×(-4) = 0.4`。重新计算损失得到 `(0.4-2)²=2.56`，比之前的 4 小。前面的 loss 对象本身仍是旧前向算出的 4；要评估新参数，需要重新前向计算。

这只是 SGD 教学公式。项目创建的是 optim.Adam，不能拿 0.4 当作本项目 Adam 的更新结果。

**第三部分：项目的 Adam 具体怎样更新？**

Adam 不只使用本次梯度，还为每个参数数字保存两项历史统计：m 是梯度的指数移动平均，v 是梯度平方的指数移动平均。m 汇总近期方向，v 汇总近期梯度大小，用于调整不同参数的更新尺度。

下面针对一个参数数字写公式；权重矩阵里的每个数字都按元素应用这些运算。t 表示这个参数已执行的 Adam 更新次数，m、v 初始为 0。α 是学习率，β₁、β₂ 是历史保留系数，本项目没有在构造 Adam 时覆盖它们，通常默认分别为 0.9 和 0.999；ε 是避免除零的小数，默认 1e-8。

先确定 Adam 使用的梯度 g。本项目 actor/critic 组使用前面裁剪后的 .grad；判别器组没有经过该裁剪，并配置了 Adam 的权重衰减。普通 Adam 的耦合权重衰减先作 `g = .grad + weight_decay×w旧`，再进入下面的统计。以下公式用 g 表示这一步处理后的梯度。

```text
1. 更新梯度历史：
   m_t = 0.9×m_(t-1) + 0.1×g

2. 更新梯度平方历史：
   v_t = 0.999×v_(t-1) + 0.001×g²

3. 修正零初始化带来的偏差：
   m_hat = m_t / (1 - 0.9^t)
   v_hat = v_t / (1 - 0.999^t)

4. 修改参数：
   w新 = w旧 - α×m_hat / (sqrt(v_hat) + ε)
```

`hat` 表示经过修正的统计值，不是另一个网络。平方统计不能直接视作“方差”；平方根项也不能解释成把所有参数更新量限制在一个严格范围。

**用相同的 w=0、g=-4、学习率 α=0.1 手算第一次 Adam 更新。**仍是假设无梯度裁剪、无权重衰减：

```text
t=1，历史 m₀=v₀=0
m₁ = 0.9×0 + 0.1×(-4) = -0.4
v₁ = 0.999×0 + 0.001×16 = 0.016

m_hat = -0.4/(1-0.9) = -4
v_hat = 0.016/(1-0.999) = 16

w新 = 0 - 0.1×(-4)/(sqrt(16)+1e-8)
    ≈ 0.1
```

同样的初始参数和梯度，SGD 给出约 0.4，Adam 给出约 0.1，因为更新规则不同。学习率 0.1 仅为教学手算；项目主线初始学习率为 0.001，adaptive 调度还可能在每个小批按 KL 修改学习率。后续 Adam 会继续利用已有 m、v，不会每个小批都重置为 0。

**step 更新谁，为什么不用再把网络作为参数传给它？**

初始化 optim.Adam(params, ...) 时，已经把 actor/critic、判别器主体、判别器输出层三组参数对象交给它。优化器保存的是原参数对象的引用，step 读取这些对象当前的 .grad，并原地修改同一套网络参数。它不重新创建网络，不会重新计算 loss，也不会自己重新运行 backward。参数若没有梯度（.grad 为 None），普通 Adam 会跳过该参数。

本项目总损失相加后 backward 一次：策略损失和熵项主要给 actor/可训练 std 提供梯度，价值损失给 critic 提供梯度，AMP 分类与输入梯度惩罚给判别器提供梯度。输入梯度惩罚内部先计算评分对输入的梯度；因为保留了求导图，外层 backward 才能继续计算这项惩罚对判别器参数的梯度。

**一条参数的完整过程：**前向时用当前 w 算评分或预测 → 算 loss → backward 把 ∂loss/∂w 写进 w.grad → 必要的梯度裁剪 → Adam 用梯度和历史统计算出 w新 → 下个小批使用 w新。一次更新通常沿降低当前训练目标的方向尝试，但不能保证每次 step 后重新计算的损失都更小，更不能保证实际任务收益每次都增加。

### 代码段：清旧梯度 → 反向传播 → 裁剪梯度 → Adam 更新参数

**先把这段代码连起来看：**

```python
self.optimizer.zero_grad()
loss.backward()
nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
self.optimizer.step()
```

**这段在做什么：**这四行是一整次参数更新：先清上次留下的梯度，再算当前损失对参数的梯度，限制 actor/critic 的梯度范数，最后由 Adam 修改管理的参数。每个小批执行一次。

**输入从哪里来：**刚得到的 loss、可训练网络参数、optimizer 与 max_grad_norm。

**执行后得到什么：**新的网络参数；只有最后的 optimizer.step 才真正执行参数更新。

**接到哪里：**参数更新后还要限制动作标准差下限，并累计这个小批的统计。

**再逐行拆开：**

**这一行**

```python
                self.optimizer.zero_grad()
```

清理 optimizer 所管理参数上的上一次梯度。PyTorch 梯度默认会累积，当前 rollout 的每个小批单独更新，所以先清掉。

**这一行**

```python
                loss.backward()
```

根据当前 loss 的计算图，计算每个连接到它的参数的梯度，写到 `.grad`。这时参数还没因 optimizer 改变。

梯度先理解为“参数改变一点，损失往哪个方向、变多少”。有了这个信息，下一步才知道怎样调整参数。

**这一行**

```python
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
```

限制 actor/critic 参数合在一起的梯度范数，超过 max_grad_norm 才统一缩小。它发生在 backward 已经算出梯度之后、Adam 修改参数之前。

这里的梯度，就是各参数 `.grad` 中保存的“该参数变化一点会怎样影响损失”的数字。把传入的全部参数的梯度展开为一长列，记为 g₁、g₂……；G 是这一长列的总长度（L2 范数），M 是 max_grad_norm，当前配置为 1.0：

```text
G = sqrt(g₁² + g₂² + ……)
缩放倍数 c = min(1, M/G)       # G=0 时保持不变
裁剪后的每个梯度 = 原梯度 × c
```

PyTorch 为避免分母为零，实际使用带很小稳定项的缩放系数 `min(1, M/(G+1e-6))`。

教学例子：假设只有两个梯度数字，分别为 3 和 4，M=1：

```text
总长度 G = sqrt(3²+4²) = 5
缩放倍数约为 1/5 = 0.2
新梯度约为 [3×0.2, 4×0.2] = [0.6, 0.8]
新总长度约为 sqrt(0.6²+0.8²) = 1
```

因此不是把每个数字都截成 ±1（那会得到 [1,1]），而是一起按比例缩小，保留梯度方向。若 G 本来小于 1，梯度基本保持原值。

`self.actor_critic.parameters()` 只传入 actor、critic 和其中可训练的动作标准差等参数；这里没有传判别器参数。判别器在后面的 optimizer.step() 中仍会更新，但没有经过这一次梯度范数裁剪。判别器的梯度惩罚是另一项损失，也不是这一步裁剪。

这一步限制的是梯度总长度。项目用 Adam，参数实际移动量还取决于学习率和 Adam 内部统计，因此不能说参数变化也被严格限制在 1 以内。

**这一行**

```python
                self.optimizer.step()
```

Adam 根据刚算出的梯度和它保存的内部状态，实际更新管理的参数。这时才完成一次参数学习。

用简单 SGD 教学例子看 backward 与 step 的区别，项目实际是 Adam：

```python
import torch
w = torch.nn.Parameter(torch.tensor(0.0))
opt = torch.optim.SGD([w], lr=0.1)
loss = (w - 2).pow(2)
opt.zero_grad()
loss.backward()
print(w.item(), w.grad.item())  # 0.0, -4.0：算出梯度，还没改 w
opt.step()
print(w.item())                # 约 0.4：现在参数改变了
```

SGD 手算 w_new=0-0.1×(-4)=0.4。Adam 的数值还取决于内部状态，不能直接照搬这个结果。

### 代码段：必要时把动作标准差抬到指定下限

**先把这段代码连起来看：**

```python
if not self.actor_critic.fixed_std and self.min_std is not None:
    self.actor_critic.std.data = self.actor_critic.std.data.clamp(min=self.min_std)
```

**这段在做什么：**只有标准差可训练且配置了 min_std 才执行。把低于下限的分量抬高，避免随机动作分布过早收缩得太窄。

**输入从哪里来：**actor_critic.std、fixed_std 标志与 min_std。

**执行后得到什么：**符合配置下限的标准差参数。

**接到哪里：**接下来更新归一化统计与日志数字；不是再重新执行环境动作。

**再逐行拆开：**

**这一行**

```python
                if not self.actor_critic.fixed_std and self.min_std is not None:
```

只有标准差可训练，且传入 min_std，才执行下面的下限限制。not 表示取反，and 要求两条件都满足。

**动作标准差是什么？**训练时每个动作分量从正态分布抽取，可以写成 `动作 = 均值 + 标准差×标准正态随机数`。均值 μ 由 actor MLP 根据当前观测输出；标准差 σ 控制动作围绕均值有多分散，不是本次动作的大小，也不是从这一批已执行动作中临时计算的统计标准差。

例如同一个观测下，动作均值为 0.5：σ=0.1 时约 68% 的抽样落在 [0.4,0.6]；σ=0.01 时约 68% 落在 [0.49,0.51]。这些区间用于说明分散程度，不是动作的硬边界。标准差变小会减少探索变化；设置下限可以避免分布过早变得过于集中。

**标准差在哪创建，为什么会被优化器更新？**另一个文件 modules/actor_critic.py 这段代码：

```python
std = init_noise_std * torch.ones(num_actions)
self.std = torch.tensor(std) if fixed_std else nn.Parameter(std)
```

fixed_std=False 时，nn.Parameter 把 std 注册为网络的可训练参数。它是一条“每个动作分量一个标准差”的向量，例如 29 维动作对应 [29]，在当前实现中所有观测使用同一套可学习标准差；actor MLP 每次根据观测输出的是均值。

amp_ppo.py 这一行把 self.actor_critic.parameters() 交给优化器，其中包括这个 std 参数；这一行创建 Adam。这一行 act 用当前均值和 std 建立动作分布；这一行计算旧动作在这个分布下的对数密度，这一行取分布熵。密度和熵都依赖标准差，所以策略损失、熵项能为 std 提供学习信号。

**真正更新发生在哪一行？**

```text
这一段：loss.backward()          计算 std 的参数梯度，保存在 std.grad
这一段：clip_grad_norm_(...)     必要时缩小这组参数的梯度，包括 std.grad
这一段：self.optimizer.step()    Adam 真正修改 std 参数，也修改其他网络参数
这一段：std.data = ...clamp(...) 再把低于下限的 std 分量抬到下限
```

这一行 sigma_batch = self.actor_critic.action_std 只是读取当前分布的标准差，没有更新参数；act()/update_distribution() 也只是使用现有 std 创建分布，不是训练 std。标准差可能被 Adam 增大，也可能被减小，方向取决于梯度与历史统计。

fixed_std=True 时，创建的是普通张量而不是这个可训练参数，因此 std 不参加上述 Adam 学习，这里的下限分支也跳过。min_std=None 时，也跳过下限处理。

**这一行**

```python
                    self.actor_critic.std.data = self.actor_critic.std.data.clamp(min=self.min_std)
```

把 std 小于下限的分量抬到下限，并通过 .data 直接改参数数值。这帮助防止动作分布过早变得过于集中，不是关节速度下限。

**为什么在参数更新之后做？**Adam 的更新规则没有自动遵守 min_std；如果先设置下限，再执行 step，step 仍可能立即把标准差改到下限以下。因此先得到学习后的候选参数，再限制最终参数：

```text
σ候选 = Adam 根据梯度和历史统计更新出来的标准差
σ最终[j] = max(σ候选[j], min_std[j])
```

j 表示第几个动作分量。当前 min_std 是 runner 传来的逐分量下限向量；下面的 0.1 仅是教学数字，不是宣称所有分量在本项目中都配置为 0.1。

```text
更新前：σ=0.12
Adam 更新后：σ=0.08
指定下限：0.10
这一段 执行后：σ=0.10
```

如果只在更新前裁一次，0.12 本来就高于下限，保持 0.12；随后 Adam 改成 0.08，结果仍低于下限。更新后再裁才会保留下限内的最终结果。

举向量例子：候选 std=[0.03,0.20]，对应下限=[0.10,0.05]，clamp 后为 [0.10,0.20]。它不是把所有标准差都固定在下限，高于下限的分量保留。

这行是直接约束参数值，没有作为额外损失参加刚才的 backward，也不会重置 Adam 保存的历史统计。下一次 act()/update_distribution() 会用修正后的 self.std 重新建立分布；同一个小批前面已算出的损失不会因此自动重算。该操作位于小批循环里，所以每个小批的 step 后都会检查一次，而不是每个机器人控制步都更新 std。

**这部分串起来：**清旧梯度 → 算新梯度 → 限制过大参数梯度 → step 改参数。这些发生在每个小批，不是在每个控制步。

### 代码段：更新 AMP 归一化器的统计量

**先把这段代码连起来看：**

```python
if self.amp_normalizer is not None:
    self.amp_normalizer.update(policy_state.cpu().numpy())
    self.amp_normalizer.update(expert_state.cpu().numpy())
```

**这段在做什么：**把机器人和专家当前特征转成 CPU NumPy 数组，更新均值、方差和样本数。它通过统计公式更新，不通过 Adam。当前变量已被归一化结果覆盖，是需要核查的数据尺度问题。

**输入从哪里来：**policy_state、expert_state 与归一化器。

**执行后得到什么：**归一化器新的 mean、var、count。

**接到哪里：**这些统计影响后续归一化；下一段记录刚完成的小批损失。

**再逐行拆开：**

**这一行**

```python
                if self.amp_normalizer is not None:
```

有归一化器才更新它的统计。它不是用 loss.backward 来训练的神经网络。

**先回答“更新 AMP 归一化器的统计量干什么”：**归一化需要知道各个特征通常处于什么数值范围。机器人策略不断变化，见到的运动特征也会变化；更新统计就是把这次抽到的数据纳入统计，供后续特征转换使用。

归一化器保存的是逐特征的 mean（均值）、var（方差），以及 count（累计统计的样本数）。例如一帧有 F 个特征，mean 和 var 都有 F 个数字，count 为一个累计计数，不是整帧只使用同一个均值和方差。

**“特征”是什么，是关节动作吗？**这里的特征就是用来描述机器人运动状态的数字，例如某个关节现在处于什么角度、正在多快地转动。一帧运动用一组数字描述，这组数字组成“特征向量”；向量中每个数字占一个特征维度。

先区分动作指令与运动状态：actor 输出动作，让环境生成控制目标；仿真执行控制后，得到实际关节位置和速度，再从实际状态构造 AMP 特征。比如希望某关节到达某个角度，实际关节受惯性、接触和控制器影响，不一定马上到达目标，因此动作指令与实际位置不能混为一谈。

**当前 G1 出拳任务具体用了什么特征？**配置主线是 G1PunchObservationsCfg 继承 ObservationsCfg，继承的 amp 组是 AMPObsBaiscCfg。文件 source/beyondAMP/beyondAMP/obs_groups/amp_obs_base.py 定义：

```python
class AMPObsBaiscCfg(AMPObsBaseCfg):
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)

AMPObsBaiscTerms = ["joint_pos", "joint_vel"]
```

joint_pos_rel 使用相对默认姿态的关节位置，即“当前关节位置减默认关节位置”；joint_vel_rel 使用“当前关节速度减默认关节速度”。这两个函数来自 Isaac Lab 的观测工具；本地源码版本包含调用配置，不包含它们的完整依赖实现。对转动关节，位置通常用弧度 rad，速度用 rad/s；默认速度一般为 0，实际数值以机器人配置为准。

所以当前 AMP 单帧排列为“所有选中关节的位置特征，然后所有选中关节的速度特征”。它不包含该任务 policy 观测中的全部内容，例如上一动作、出拳目标等没有因为存在于 policy 观测中就自动成为这组 AMP 特征。其他 AMP 配置可以增加身体位置、方向、躯干速度等，不能把 basic 组的组成当成所有 AMP 任务的统一定义。

**怎样区别每种特征？靠固定的列位置。**为了教学，假设机器人只选了膝关节、肘关节两个转动关节，关节顺序为 [膝,肘]。这不是宣称 G1 实际的前两个关节就是膝与肘。

```text
joint_pos = [膝的位置特征, 肘的位置特征]
joint_vel = [膝的速度特征, 肘的速度特征]

拼成一帧：
x = [膝的位置特征, 肘的位置特征, 膝的速度特征, 肘的速度特征]
列号     0               1               2               3
```

例如 x=[0.6,0.2,1.2,-0.4]：0.6 为膝关节相对默认位置的差，0.2 为肘的位置差，1.2 为膝的速度差，-0.4 为肘的速度差。负号表示相对于该坐标定义的反方向，不表示运动好坏。

只有数值数组时，它不会自带“膝角度”这样的标签；语义由配置项、选中关节顺序和拼接顺序共同确定。归一化器也不会猜 0.6 是位置、120 是速度，它只知道第几列对应第几份统计；人要通过配置和关节名称表核对含义。专家数据与机器人数据必须采用相同的列顺序和物理定义，不能只保证维数相同。

**对应均值、标准差也是按列排列：**

```text
x    = [0.6, 0.2, 1.2, -0.4]
mean = [0.5, 0.1, 1.0, -0.5]
std  = [0.1, 0.2, 0.2,  0.1]
```

| 列号 | 该列是什么 | 当前值 | 该列均值 | 该列标准差 | 转换结果 |
|---|---|---|---|---|---|
| 0 | 膝关节位置差 | 0.6 | 0.5 | 0.1 | 1 |
| 1 | 肘关节位置差 | 0.2 | 0.1 | 0.2 | 0.5 |
| 2 | 膝关节速度差 | 1.2 | 1.0 | 0.2 | 1 |
| 3 | 肘关节速度差 | -0.4 | -0.5 | 0.1 | 1 |

按列计算 z[j]=(x[j]-mean[j])/std[j]，得到 z=[1,0.5,1,1]。第 0、2 列都变成 1，也没有被混成同一个特征：第 0 列仍是膝的位置信息，第 2 列仍是膝的速度信息，只是都高于各自均值一个标准差。判别器的第一层对不同输入列有不同权重，所以能分别使用它们，并学习它们之间的关系。

一批三帧时，可以想成三行四列：每行是一帧，每列始终是一种固定特征。源码 np.mean(arr,axis=0) 是“向下对每列求平均”，不是把四种物理量混在一起求一个平均。比如第一列三个值为 [0.4,0.6,0.8]，得到该列均值 0.6；速度列也各自向下统计，互不混用。

之前示例的“特征 1 为 0.6、特征 2 为 120”只是在说明不同数字尺度，并没有指定它们在 G1 里实际对应哪两个关节，也不是本次训练真实统计。这里用具体含义的四列表替代抽象称呼，帮助理解。

若 basic 配置实际使用 29 个关节，则单帧维数为 29+29=58；判别器再把当前帧和下一帧拼成 116 维。前后帧拼接只增加时间信息，不会丢掉每列的含义。确切关节数、名称和顺序应由运行环境选中的关节列表核对；这里不把教学的膝肘顺序当成实际 G1 顺序。

```text
平均值 mean：该特征通常围绕哪个数
方差 var：该特征通常分散到什么程度
标准差 std = sqrt(var)：与特征具有相同量纲的分散程度
样本数 count：合并新旧统计时，各自占多大权重
```

**先看统计量怎样被使用。**normalize_torch 做的核心运算为：

```text
归一化特征 = (原特征 - 该特征的均值) / sqrt(该特征的方差 + 很小的数)
```

然后限制在 [-10,10]，抑制极端值。这不是变成 0～1，也不是改变机器人实际关节状态，而是转换送给判别器的数据。

教学例子假设两种特征单位不同，暂时忽略稳定小数和裁剪：

| 特征 | 当前值 | 已统计均值 | 已统计标准差 | 归一化值 |
|---|---|---|---|---|
| 特征 1 | 0.6 | 0.5 | 0.1 | (0.6-0.5)/0.1 = 1 |
| 特征 2 | 120 | 100 | 20 | (120-100)/20 = 1 |

它们原始数字差别很大，转换后都表示“高于各自平均水平一个标准差”。这有助于减少不同输入尺度给网络优化造成的困难，但不保证所有特征同样重要；判别器仍然通过学习参数判断哪些特征更有用。

**再看为什么要 update，不能一直使用旧统计？**归一化器刚创建时 mean=0、var=1，还没有实际运动数据的统计。后续不断把机器人、专家的小批纳入统计，可以让参照逐渐反映被处理的数据。当前实现累计合并历史数据，不是直接用最后一个小批替换全部统计，也不是只统计最近几个小批。

用一个特征手算正常的累计统计，忽略初始化 epsilon：

```text
之前数据：[0,2]
count=2，mean=1，var=1

新数据：[4,6]
这一批 count=2，mean=5，var=1

合并后等价于统计 [0,2,4,6]：
count=4
mean=(0+2+4+6)/4=3
var=((0-3)²+(2-3)²+(4-3)²+(6-3)²)/4=5
std=sqrt(5)≈2.236
```

注意合并方差不是简单平均两个 1；还要考虑两批均值不同带来的分散程度。源码 update_from_moments 正是在合并这些统计，不需要把全部历史样本继续存进归一化器。

同一个新输入 6，按旧统计转换得到 `(6-1)/1=5`；按更新后的统计转换约为 `(6-3)/2.236=1.34`。这里说明“参照改变，后续转换也改变”，没有修改输入 6 本身。对应累计均值公式是 `新均值=(旧样本数×旧均值+本批样本数×本批均值)/(旧样本数+本批样本数)`。

**不要和刚才的动作标准差混在一起：**

| 对象 | 是什么 | 怎样变化 | 用来干什么 |
|---|---|---|---|
| actor_critic.std | 可学习的动作分布标准差参数 | 梯度、Adam 更新，再设下限 | 控制动作采样的分散程度 |
| amp_normalizer.var/mean/count | 输入特征的累计统计 | 从小批数字计算并合并 | 转换判别器输入尺度 |

归一化器没有通过 AMP 分类损失学习这些统计，没有这里的 Adam 参数更新；它调用的是普通统计公式。

**对应本项目具体位置：**这一段 用 policy_state 更新统计，这一段 用 expert_state 更新同一个归一化器。这里都只传当前帧，下一帧没有在这两行中再次统计；前后帧在归一化时仍共用同一套统计。两行位于小批循环内，在该小批的 optimizer.step() 之后，所以更新后的统计供下一小批和后续采样中的归一化使用，不会自动重算本小批已经完成的评分与损失。count 数的是被纳入统计的样本次数，replay 反复抽到同一记录也会重复计入。

**这份源码还有一个需要明确的实现细节：**这一段、这一段 已把 policy_state、expert_state 覆盖为归一化结果；这一段、这一段 又用这两个变量更新统计。因此实际累计的是“经过旧统计归一化的数字”，而不是直接累计原始 AMP 特征。这与常规的“原始特征更新统计，再用统计归一化原始特征”流程不一致。上面的原始数据例子用于解释统计更新的通常目的，不能当作这两行实际收到的输入；应核查这个数据尺度问题后再判断实际归一化效果。

**这一行**

```python
                    self.amp_normalizer.update(policy_state.cpu().numpy())
```

把机器人当前特征移到 CPU，再转 NumPy 数组，交给归一化器更新统计。注意 policy_state 在前面已被归一化结果覆盖，这里传的已不是原始特征，是当前实现的核查点。

**现在跳到 `RunningMeanStd.update` 看实际源码。** 文件：[打开 utils.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/utils/utils.py:91)。

```python
    def update(self, arr: np.ndarray) -> None:
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)
```

Normalizer 继承这个 update。按行看：

- np.mean(arr,axis=0)：沿样本方向求平均，为每个特征得到均值。
- np.var(...,axis=0)：为每个特征得到方差。
- arr.shape[0]：这次有多少条样本。
- update_from_moments：把新批统计与历史统计合并，不是直接丢掉历史。

cpu/numpy 是数据表示与设备的转换；不能把任意需要梯度的张量直接转 numpy。这里特征预处理没有要求参数梯度。

**现在跳到 `RunningMeanStd.update_from_moments` 看实际源码。** 文件：[打开 utils.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/utils/utils.py:97)。

**被调用函数总览：**根据新一批的均值、方差和条数，合并历史统计；不使用神经网络梯度。输出是归一化器新的 mean、var、count。

**调用内部子段 A：算新旧均值差与总样本数（utils.py 中的实现）**

```python
    def update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
```

**这个子段的整体作用：**算新旧均值差与总样本数。执行结果交给下一子段。

**子段内逐行分析：**

- `def update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:`：接收新批的 batch_mean、batch_var、batch_count，历史统计保存在 self 中。

- `delta = batch_mean - self.mean`：每个特征的新批均值减历史均值，得到均值移动量。

- `tot_count = self.count + batch_count`：旧样本数加新样本数，得到总数。

**调用内部子段 B：按样本数合并均值与方差（utils.py 中的实现）**

```python
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / (self.count + batch_count)
        new_var = m_2 / (self.count + batch_count)

        new_count = batch_count + self.count
```

**这个子段的整体作用：**按样本数合并均值与方差。执行结果交给下一子段。

**子段内逐行分析：**

- `new_mean = self.mean + delta * batch_count / tot_count`：按新批占总样本数的比例移动均值。例如旧均值 2 有 10 条、新均值 4 有 10 条，新均值为 2+(4-2)×10/20=3。

- `m_a = self.var * self.count`：历史方差乘历史条数，转换为历史偏差平方的累计量。

- `m_b = batch_var * batch_count`：新批方差乘新批条数，转换为新批的对应累计量。

- `m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / (self.count + batch_count)`：相加两批累计量，再补上两批均值不同带来的偏差；不能只直接平均方差。

- `new_var = m_2 / (self.count + batch_count)`：合并累计量除总条数，得到新方差。

- `new_count = batch_count + self.count`：记录合并后的样本条数。

**调用内部子段 C：保存合并结果，供下次归一化使用（utils.py 中的实现）**

```python
        self.mean = new_mean
        self.var = new_var
        self.count = new_count
```

**这个子段的整体作用：**保存合并结果，供下次归一化使用。执行结果交给下一子段。

**子段内逐行分析：**

- `self.mean = new_mean`：把新均值保存回对象。

- `self.var = new_var`：把新方差保存回对象。

- `self.count = new_count`：把新样本数保存回对象。下一批更新时，这三个值就是历史统计。

**结合这几个子段，再看例子与补充说明：**

顺着变量看：delta 是新批均值减历史均值；tot_count 是总样本数；new_mean 是按两批样本数加权后的均值。m_a/m_b 分别是历史和新批的方差累计量，m_2 再补上均值差引起的变化，new_var 得到合并方差。最后三条赋值保存新的均值、方差和计数。

举例：历史两条为 `[0,2]`，均值 1；新来两条为 `[4,6]`，均值 5。合并四条的均值是 3，不是只改成新批均值 5。实现还有很小的初始化 count，因此数值只是接近这个教学结果。

回到这一行：更新了统计，网络参数没有因此执行一次 optimizer 更新。

**这一行**

```python
                    self.amp_normalizer.update(expert_state.cpu().numpy())
```

同样用专家当前特征更新统计。它也已经在前面局部归一化，所以统计的数据尺度需要核查。不要把这两行解释成确定使用了原始运动特征。

### 代码段：累计当前小批的损失与判别器分数

**先把这段代码连起来看：**

```python
mean_value_loss += value_loss.item()
mean_surrogate_loss += surrogate_loss.item()
mean_amp_loss += amp_loss.item()
mean_grad_pen_loss += grad_pen_loss.item()
mean_policy_pred += policy_d.mean().item()
mean_expert_pred += expert_d.mean().item()
```

**这段在做什么：**将损失和评分转换成普通数字，加到六个日志累计量。日志记录这个小批更新时得到的数值，不会把 .item() 的数字再用于反向传播。

**输入从哪里来：**当前小批的四种损失与两类判别器评分。

**执行后得到什么：**增加后的六个累计量。

**接到哪里：**然后循环取下一小批；全部小批完成后才执行下面的平均与清理。

**再逐行拆开：**

**这一行**

```python
                mean_value_loss += value_loss.item()
```

把本小批 critic 损失加到日志累加器。`.item()` 取出 Python 数字，后面只做统计，不参与梯度更新。

**这一行**

```python
                mean_surrogate_loss += surrogate_loss.item()
```

把本小批 PPO 策略损失加到日志累加器。`.item()` 取出 Python 数字，后面只做统计，不参与梯度更新。

**这一行**

```python
                mean_amp_loss += amp_loss.item()
```

把本小批 AMP 分类损失加到日志累加器。`.item()` 取出 Python 数字，后面只做统计，不参与梯度更新。

**这一行**

```python
                mean_grad_pen_loss += grad_pen_loss.item()
```

把本小批输入梯度惩罚加到日志累加器。`.item()` 取出 Python 数字，后面只做统计，不参与梯度更新。

**这一行**

```python
                mean_policy_pred += policy_d.mean().item()
```

把本小批机器人评分均值加到日志累加器。`.item()` 取出 Python 数字，后面只做统计，不参与梯度更新。先 .mean() 求这一小批平均，再 .item() 取数。

**这一行**

```python
                mean_expert_pred += expert_d.mean().item()
```

把本小批专家评分均值加到日志累加器。`.item()` 取出 Python 数字，后面只做统计，不参与梯度更新。先 .mean() 求这一小批平均，再 .item() 取数。

### 代码段：退出小批循环，计算六个日志平均值

**先把这段代码连起来看：**

```python
num_updates = self.num_learning_epochs * self.num_mini_batches
mean_value_loss /= num_updates
mean_surrogate_loss /= num_updates
mean_amp_loss /= num_updates
mean_grad_pen_loss /= num_updates
mean_policy_pred /= num_updates
mean_expert_pred /= num_updates
```

**这段在做什么：**缩进回到循环外。用学习遍数×每遍小批数作为分母，将累计数字变成平均值；当前正常为 5×4=20 次更新。

**输入从哪里来：**六个累计量以及 num_learning_epochs、num_mini_batches。

**执行后得到什么：**六个平均日志数值。

**接到哪里：**这些数字交给 runner 显示；下面先让 PPO storage 可以重新写入下一段数据。

**再逐行拆开：**

**这一行**

```python
        num_updates = self.num_learning_epochs * self.num_mini_batches
```

小批循环结束，计算更新次数=学习遍数×每遍小批数，当前通常为 5×4=20。

**这一行**

```python
        mean_value_loss /= num_updates
```

用累加值除以更新次数，得到整次 update 的平均critic 损失。`/=` 相当于把除法结果再赋回这个变量。

**这一行**

```python
        mean_surrogate_loss /= num_updates
```

用累加值除以更新次数，得到整次 update 的平均PPO 策略损失。`/=` 相当于把除法结果再赋回这个变量。

**这一行**

```python
        mean_amp_loss /= num_updates
```

用累加值除以更新次数，得到整次 update 的平均AMP 分类损失。`/=` 相当于把除法结果再赋回这个变量。

**这一行**

```python
        mean_grad_pen_loss /= num_updates
```

用累加值除以更新次数，得到整次 update 的平均梯度惩罚。`/=` 相当于把除法结果再赋回这个变量。

**这一行**

```python
        mean_policy_pred /= num_updates
```

用累加值除以更新次数，得到整次 update 的平均机器人评分。`/=` 相当于把除法结果再赋回这个变量。

**这一行**

```python
        mean_expert_pred /= num_updates
```

用累加值除以更新次数，得到整次 update 的平均专家评分。`/=` 相当于把除法结果再赋回这个变量。

### 代码段：重置 PPO 写入位置，并返回日志指标

**先把这段代码连起来看：**

```python
self.storage.clear()

return mean_value_loss, mean_surrogate_loss, mean_amp_loss, mean_grad_pen_loss, mean_policy_pred, mean_expert_pred
```

**这段在做什么：**storage.clear 实际只把写入指针设为 0，没有清掉机器人回合，也没有把所有表格元素改成零。随后返回六个平均指标。

**输入从哪里来：**PPO storage 和六个平均数值。

**执行后得到什么：**可从头覆盖写入的 PPO 表，以及交给 runner 的六项指标元组。

**接到哪里：**这次 update 结束。runner 记日志后开始下一次训练迭代；AMP replay 继续保留历史运动。

**再逐行拆开：**

**这一行**

```python
        self.storage.clear()
```

清理 PPO storage。跳过去确认 clear 是清了什么，别仅凭名字猜。

**现在跳到 `RolloutStorage.clear` 看实际源码。** 文件：[打开 rollout_storage.py](C:/Users/86133/.codex/tmp/beyondamp-source-20261011/source/rsl_rl_amp/rsl_rl_amp/storage/rollout_storage.py:121)。

```python
    def clear(self):
        self.step = 0
```

只有 `self.step=0`：重置写入位置，下一次 rollout 会从开头覆盖旧数据。不是逐项把所有数组擦成 0。

这里也没有清 AMP replay，没有清网络参数，没有环境 reset。**清存储与结束机器人回合是不同操作。**

**这一行**

```python
        return mean_value_loss, mean_surrogate_loss, mean_amp_loss, mean_grad_pen_loss, mean_policy_pred, mean_expert_pred
```

把六个平均日志数值作为一个元组返回给 runner。实际网络参数早在各小批的 optimizer.step 中修改，不是通过这六个数字返回的。

**返回值是谁接收，用来干什么？**跳到 runners/amp_on_policy_runner.py 这段代码：runner 在 learn() 中调用 self.alg.update()，按顺序接收这六个数。等价教学写法如下，只把原来的续行改为括号：

```python
(
    mean_value_loss,
    mean_surrogate_loss,
    mean_amp_loss,
    mean_grad_pen_loss,
    mean_policy_pred,
    mean_expert_pred,
) = self.alg.update()
```

Python 中 `return a,b,c` 会把几个结果组成元组；左边多个名字按位置接收。不是返回一个结果后再继续执行 update，也不要求调用者名字必须与函数内部相同，但这里使用了相同名字方便阅读。

假设返回 `(0.8,-0.02,0.3,0.1,-0.6,0.7)`，那么 runner 的 mean_value_loss 接到 0.8，mean_surrogate_loss 接到 -0.02，最后的 mean_expert_pred 接到 0.7。数字仅为教学例子，没有代表当前实际训练表现。

**六个数分别是什么，在这份 runner 中去哪了？**

| 返回变量 | 中文含义 | 写入 TensorBoard 的曲线名 | 终端显示 |
|---|---|---|---|
| mean_value_loss | critic 价值损失的平均值 | Loss/value_function | Value function loss |
| mean_surrogate_loss | actor 的 PPO 策略损失平均值 | Loss/surrogate | Surrogate loss |
| mean_amp_loss | 判别器分类损失平均值 | Loss/AMP | AMP loss |
| mean_grad_pen_loss | 判别器输入梯度惩罚平均值 | Loss/AMP_grad | AMP grad pen loss |
| mean_policy_pred | 判别器对机器人运动的平均评分 | 此返回指标没有单独 add_scalar | AMP mean policy pred |
| mean_expert_pred | 判别器对专家运动的平均评分 | 此返回指标没有单独 add_scalar | AMP mean expert pred |

前四个是损失，后两个是判别器原始评分，不是损失、分类准确率或成功率。这里的 mean 是本次 update 中各小批统计的平均，当前通常有 20 次小批更新；它不是训练开始至今全部数据的平均。评分与损失来自各小批参数更新前的前向计算，因此也是学习过程中不同参数时刻的汇总，不是统一用最终参数重新评估的一份报告。

**从接收返回值到写日志，再追两步。**runner 这段代码：

```python
if self.log_dir is not None:
    self.log(locals())
```

locals() 返回当前 learn() 函数局部变量的字典，其中有刚接到的六个数、当前训练轮次编号 it、采样耗时等。self.log 收到这个字典，参数名字叫 locs；所以 `locs['mean_value_loss']` 就是刚返回的那个平均价值损失。

log() 这一行：

```python
self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
```

三个参数依次是“曲线名字、纵轴数值、横轴训练轮次编号”。例如 it=100、mean_value_loss=0.8，就在这条曲线上记录点 (100,0.8)。writer 是 SummaryWriter，创建于 learn()；它把这些数写入日志文件，TensorBoard 可以读取文件显示曲线。其余三项损失在 对应的代码段 用同样方式记录。

终端输出由 log() 构造字符串，最后 这一段 执行 print(log_string)。有已结束回合的奖励记录（rewbuffer 非空）时，对应的代码段 显示六项；rewbuffer 为空时走另一个分支，对应的代码段 只显示其中的价值损失和策略损失。四项 TensorBoard 损失记录位于这个分支之前，只要正常执行 log 就会写入。

runner 还有 Train/mean_discri_logits 曲线，但它来自采样阶段累计的机器人判别器评分，不是这里返回的 mean_policy_pred；不能把两个统计说成同一个来源。

**它们会继续参与训练吗？**在当前代码里，这六个返回值供日志记录和观察，没有被拿去再次 backward、修改学习率或计算下一次动作。学习率的 adaptive 调整用 update() 内当前小批的 KL，而不是返回的这六个平均数。模型保存也另行读取网络 state_dict() 和优化器状态，不是把这六个返回数作为模型参数保存。

前面 `.item()` 已把这些统计取成普通数字，不能靠返回的 mean_value_loss 再把梯度传回网络。下一次仿真使用更新后的网络，是因为 step 已修改原网络对象，runner 和算法继续持有这些对象，不需要通过 return 把网络传出来。

**当前配置的 AMPPPOWeighted 也要接上。**子类 update() 先执行 `log_info = super().update()`，这里 log_info 就是六个数的元组；随后在设定间隔到达时重新给专家运动评分并更新采样权重，最后 `return log_info` 原样交给 runner。重新评分使用判别器另行前向计算出的逐条评分，不是用返回的 mean_expert_pred 平均数给所有专家样本设权重。

这样读调用关系：AMPPPO.update 计算并更新参数，同时汇总指标 → 子类原样转交指标 → runner 按顺序接收 → log 写入曲线和终端。

**本节小结：**记录指标，重置 PPO 存储写入位置，交回 runner。这次 update 完成了。

## 8. 读完代码，再把整个过程总结起来

**先看整份 `amp_ppo.py` 的主线：**初始化阶段接入网络和数据；每个控制步先 `act()` 暂存动作前信息，再由 `process_env_step()` 补奖励并保存；一次 rollout 采样结束后 `compute_returns()` 计算学习目标；`update()` 从三类数据源取小批，计算 actor、critic 和 discriminator 损失，执行参数更新；最后清理存储并把统计交回 runner。下面的表格把这些阶段、数据和调用关系重新串起来。

### 8.1 创建对象与执行训练，是两个阶段

启动时：

```text
train.py 创建环境和 wrapper
  → wrapper 读取专家数据
  → runner 创建 ActorCritic、判别器、归一化器
  → runner 创建算法对象，进入本文件的 __init__
  → runner 调用 init_storage，分配 PPO 表格
  → runner.learn 开始循环
```

网络传给算法后仍是同一个对象，optimizer.step 改了参数，下一次 rollout 的 act 就使用这套更新后的参数。

训练时，每个 iteration（训练迭代）是：

```text
重复 24 个控制步：
  act                     选动作、记动作前信息
  环境 step               机器人执行动作，返回任务奖励与新观测
  判别器预测 AMP 奖励     按前后运动特征给模仿评价，混合奖励
  process_env_step        补齐记录，写 PPO storage 与 AMP replay

然后：
  compute_returns         整理 critic 回报目标与 actor 优势
  update                  分 4 小批学 5 遍，通常更新参数 20 次
  runner                  记录日志，按间隔保存模型
```

这些调用由 runner 安排，不是 act 自动调用另外三个方法。每次 act 一起处理所有并行环境；2 个环境时调用 24 次，共得到 48 条经历，不是 Python 调用 48 次 act。

实际 task 配置选择 **AMPPPOWeighted**。其 update 首先执行父类 `super().update()`，就是本文读完的基础更新，然后按周期给专家转移重新评分、调整采样权重。继续读本文件的进度仍直接适用。

### 8.2 iteration、rollout、episode：不要排成大小关系

| 英文 | 中文名 | 在这里指什么 |
|---|---|---|
| iteration | 训练迭代 | 一次 rollout 采样（每环境 24 控制步）+ 算目标 + 更新 + 记日志 |
| rollout | 采样片段 | 这个 rollout 每个环境收集的 24 个控制步 |
| episode | 回合 | 一个环境从 reset 到 done 的任务尝试 |

只看一个环境，以下长度是教学假设：

```text
回合长 72 步：
  第 1 轮采 1～24 步 → 学习
  第 2 轮采 25～48 步 → 学习
  第 3 轮采 49～72 步 → 学习
  一个回合跨三轮训练

每回合长 8 步：
  一个 rollout 采样片段 = 回合 1 的 8 步 + 回合 2 的 8 步 + 回合 3 的 8 步
  中间各有 done/reset，凑满 24 步再学习

第一个回合长 30 步：
  第 1 轮 = 回合 1 的前 24 步
  第 2 轮 = 回合 1 剩余 6 步 + 回合 2 前 18 步
```

**采样满 24 步就去学习；回合遇到 done 才结束并 reset。**两个边界可以不同。没有 done 时，一次 iteration 更新后机器人继续当前 episode；即使策略参数变了，也不会仅因此开始新回合。

这里“步”是一次选动作并调用 env.step 的控制步。当前一个控制步包含 4 个物理仿真步，24 控制步不是 24 个底层物理步。

### 8.3 四类数据与三个网络，最后对应一次

| 数据 | 谁产生 | 谁使用 |
|---|---|---|
| 观测 | 环境整理机器人和目标信息 | actor/critic |
| 动作 | actor 的动作分布采样 | 环境执行；PPO 更新查询旧动作密度 |
| 奖励、回报、优势 | 环境/判别器给奖励，storage 算目标 | critic 学收益，actor 学动作倾向 |
| AMP 前后特征 | 仿真观测与专家数据分别构建 | 判别器评分和训练 |

actor 负责选动作；critic 负责估计从现在往后的折扣累计奖励；判别器负责学习区分两类运动转移。AMPPPO 是组织它们的数据与更新的算法对象，不是第四个网络。

### 8.4 实际代码有疑点时，别把名字当成执行事实

| 实现位置 | 已从代码确认的事实 |
|---|---|
| test_mode | 调用 .test()，当前 ActorCritic 没有此方法 |
| ActorCritic.reset | 当前 MLP 实现只有 pass，不重置机器人 |
| not_done_idxs | 计算了但后续没用，未靠它过滤 AMP 终止转移 |
| timeout 修正 | 使用已保存的当前 value，不是这里新评估的终止前下一状态 value |
| AMP terminal 特征 | wrapper 从环境返回观测取；当前 IsaacLab 在自动 reset 后计算返回观测，需核查末状态语义 |
| AMP 归一化统计 | 当前把已归一化局部变量再次交去更新统计 |
| 输入梯度惩罚 | 使用原始专家 tuple，分类使用归一化输入 |
| 专家/仿真特征对齐 | 仿真使用相对默认姿态的关节位置，专家数据生成约定还需核对 |

这些来自静态源码核对，没有通过训练实验判断其具体影响。先读懂它实际做了什么，再考虑修复或实验。

### 8.5 用三个小问题检查是否真的读懂

1. 为什么 act 时不能把奖励写好？因为环境还没执行这个动作，结果未知。
2. backward 之后、step 之前，网络参数已经更新了吗？没有，刚得到梯度，参数还没因 optimizer 改变。
3. clear PPO storage 会让机器人回到起点吗？不会，它重置的是数据写入位置；机器人回合边界由 done/reset 决定。

卡在哪一行就回到那一行，先说清右侧调用得到什么，再看左侧把结果保存到哪里，不必一次背完所有名词。

配套资料：[代码框架与文件职责](C:/Users/86133/Documents/ChatGPT/beyound/beyondAMP_代码框架与文件职责.md)、[完整学习方案](C:/Users/86133/Documents/ChatGPT/beyound/beyondAMP_完整学习方案.md)、[CPU 小实验](C:/Users/86133/Documents/ChatGPT/beyound/amp_ppo_学习小实验.py)。

