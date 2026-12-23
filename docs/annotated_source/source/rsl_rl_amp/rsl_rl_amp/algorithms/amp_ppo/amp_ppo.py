# 中文注释学习版：算法更新 AMPPPO
# 原始相对路径：source/rsl_rl_amp/rsl_rl_amp/algorithms/amp_ppo/amp_ppo.py
# 上游runner按顺序调用act → env.step → process_env_step，采满T步后compute_returns → update。
# 本文件仅添加中文#注释，不改算法；更长的推导见工作区amp_ppo_细致讲解_Python与算法.md。
# 轮次=一次完整采样与更新；控制步=环境执行一次动作；回合=单环境reset到done；学习遍数=同份PPO数据重复训练次数。
# 来源：本地 beyondamp-source-20261011 快照；这是三个主文件的学习副本，不是完整可运行工程。

# 导入PyTorch，torch.tensor/zeros等表示张量：可以在CPU或GPU计算的多维数字数组。
import torch
# nn是torch.nn的短名字，提供网络层与梯度裁剪等工具。
import torch.nn as nn
# optim是torch.optim模块的别名；optim.Adam创建参数更新器，创建时不会立刻训练。
import torch.optim as optim

# ActorCritic类封装actor、critic和可训练动作标准差。对象已由runner创建，这里接收并使用。
from rsl_rl_amp.modules import ActorCritic
# RolloutStorage保存当前rollout的PPO数据；内部Transition类是临时记录容器。
from rsl_rl_amp.storage import RolloutStorage
# ReplayBuffer保存较长期的机器人AMP前后帧对，随机抽样训练判别器。
from rsl_rl_amp.storage.replay_buffer import ReplayBuffer
# AMPDiscriminator是运动判别器网络类，输入两帧特征，输出一个原始评分。
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator
# MotionDataset保存专家示范并提供小批生成器；不是当前机器人PPO数据。
from beyondAMP.motion.motion_dataset import MotionDataset

# 【文件职责】AMPPPO实现“用PPO更新actor/critic，同时训练AMP判别器”。
# runner负责控制采样/更新顺序；本类负责保存经历、计算目标、构造损失并修改网络。
# 记号：N并行环境数，T每环境rollout步数，O/C观测维数，A动作维数，F单帧AMP维数，B小批样本数。
# AMP=Adversarial Motion Priors（对抗式运动先验），不是仅指某一种特征。
class AMPPPO:
    # 类属性类型标注；它不会创建ActorCritic对象。真正保存对象的赋值在__init__中。
    actor_critic: ActorCritic
    # 【函数总览 __init__：准备算法对象】只配置工具和成员，不采样、不反向传播。
    # self可类比C++的this。actor_critic/discriminator/amp_data/amp_normalizer都是runner传来的已创建对象。
    # 无类型标注的参数要结合默认值、调用处和用途判断类型；默认值可被配置覆盖。
    # 参数num_learning_epochs：一份rollout数据重复学习几遍；num_mini_batches：每遍切成几小批。
    # 当前G1示例5遍×4批=20次参数更新，不是执行专家动作5遍，也不是5个仿真回合。
    # clip_param是PPO策略比值与价值变化裁剪系数；gamma是未来奖励折扣；lam是GAE递推系数。
    # value_loss_coef/entropy_coef是损失权重；learning_rate是Adam学习率；max_grad_norm是参数梯度长度上限。
    # use_clipped_value_loss控制价值裁剪；schedule/desired_kl控制学习率调度；device是训练设备。
    # amp_replay_buffer_size是AMP replay容量；min_std为动作标准差逐分量下限或None；**kwargs收集额外关键字参数。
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

        # 保存设备值，例如"cuda:0"。成员赋值是准备设置，不启动GPU训练步骤。
        self.device = device

        # 期望KL大小，adaptive调度时用来比较新旧策略变化；不是直接加入总loss的系数。
        self.desired_kl = desired_kl
        # 保存学习率调度方式，例如fixed或adaptive。
        self.schedule = schedule
        # 保存初始学习率；实际更新要到optimizer.step。
        self.learning_rate = learning_rate
        # 保存动作标准差下限张量引用；std与AMP归一化器的统计标准差是两种不同对象。
        self.min_std = min_std

        # Discriminator components
        # 【段落1：接入判别器工具】冒号后AMPDiscriminator只是类型提示，可省略；=保存传入对象的引用。
        # 没有复制一套网络，runner和算法访问的是同一个判别器对象。
        self.discriminator:AMPDiscriminator = discriminator
        # .to方法来自PyTorch nn.Module，将参数/缓冲移到设备；不是执行forward或训练。
        self.discriminator.to(self.device)
        # 创建AMP临时记录对象；初始各字段为None，不是已经有数据。后面act只填其当前AMP帧。
        self.amp_transition = RolloutStorage.Transition()
        # 创建机器人AMP replay：三个参数依次为单帧维数F、容量、设备。
        # 判别器input_dim=2F，所以整除2恢复F；replay内部分别存states和next_states两张[容量,F]表。
        # 这里只分配空间；真实运动要到process_env_step的insert才写入。
        self.amp_storage = ReplayBuffer(
            discriminator.input_dim // 2, amp_replay_buffer_size, device)
        # 保存专家数据集对象引用；:MotionDataset是类型提示，实际可为其子类WeightedMotionDataset。
        self.amp_data:MotionDataset = amp_data
        # 保存归一化器引用：记录逐特征mean/var/count，以统一判别器输入数值尺度；不是复制统计。
        self.amp_normalizer = amp_normalizer

        # PPO components
        # 【段落2：接入actor/critic】保存传入的网络对象引用，包括actor MLP、critic MLP及std参数。
        self.actor_critic = actor_critic
        # 迁移参数到训练设备；迁移本身不会减小损失或完成学习。
        self.actor_critic.to(self.device)
        # PPO storage尚未分配，先用None占位；runner稍后调用init_storage。与已创建但字段为空的Transition不同。
        self.storage = None # initialized later

        # Optimizer for policy and discriminator.
        # 【段落3：给Adam登记可更新参数】这是三个字典组成的列表，不是三个新网络。
        # 第1组actor_critic.parameters()包含actor/critic和可训练std；第2组判别器trunk；第3组判别器输出层。
        # parameters()返回原网络Parameter对象，不复制其数值。name是标签；后两组weight_decay为0.001和0.1。
        # Adam权重衰减与输入梯度惩罚是不同的正则化方式。
        params = [
            {'params': self.actor_critic.parameters(), 'name': 'actor_critic'},
            {'params': self.discriminator.trunk.parameters(),
             'weight_decay': 10e-4, 'name': 'amp_trunk'},
            {'params': self.discriminator.amp_linear.parameters(),
             'weight_decay': 10e-2, 'name': 'amp_head'}]
        # 创建Adam并保存为成员；lr=learning_rate为关键字传参。Adam保存参数引用和之后用到的历史统计，尚未step。
        self.optimizer = optim.Adam(params, lr=learning_rate)
        # 创建PPO临时Transition；记录一个控制步中所有N个环境的数据，不是只存一个环境。
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        # 【段落4：保存超参数】策略比值候选裁剪为[1-clip,1+clip]；价值裁剪使用绝对预测差±clip。
        self.clip_param = clip_param
        # 每次update重复遍历当前PPO rollout数据的遍数；仿真无需为每遍重新采样。
        self.num_learning_epochs = num_learning_epochs
        # 每遍PPO数据切成多少小批；每小批各执行一次backward与Adam step。
        self.num_mini_batches = num_mini_batches
        # critic价值损失在总loss中的权重。
        self.value_loss_coef = value_loss_coef
        # 熵项权重；总loss中带负号，使优化器有鼓励动作分布保持随机性的方向。
        self.entropy_coef = entropy_coef
        # 折扣gamma：未来第k步奖励乘gamma^k；不是学习率。当前配置可覆盖签名默认值。
        self.gamma = gamma
        # GAE的lambda系数，调节如何组合多步价值误差信号；不要与Python lambda匿名函数混淆。
        self.lam = lam
        # actor/critic参数梯度总L2长度上限；后面裁剪不包含判别器参数。
        self.max_grad_norm = max_grad_norm
        # 保存critic是否采用裁剪价值损失的布尔开关。
        self.use_clipped_value_loss = use_clipped_value_loss

    # 【函数总览 init_storage】runner创建算法后调用；按N、T和各类维数创建整张PPO表，尚无真实采样记录。
    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        # 典型表形状：obs[T,N,O]、actions[T,N,A]、rewards/values/returns/advantages[T,N,1]。下一跳storage/rollout_storage.py。
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    # 【函数总览 test_mode】意图切换评估模式；但下行test不是标准nn.Module接口，需结合实现核查。
    def test_mode(self):
        # 【原源码核查点】当前普通ActorCritic没有定义test()，标准接口是eval()；保留原代码，不把此调用解释成有效测试。
        self.actor_critic.test()
    
    # 【函数总览 train_mode】只切换模式，不计算损失、梯度或更新参数。
    def train_mode(self):
        # .train继承自nn.Module，设置training标志并递归影响Dropout/BatchNorm等层；纯MLP未必有模式相关层。
        self.actor_critic.train()

    # 【函数总览 act：动作执行前】输入obs[N,O]、critic_obs[N,C]、amp_obs[N,F]，返回actions[N,A]。
    # 按旧参数选动作、估value并保存旧策略信息；这个控制步还没得到环境奖励，需等process_env_step补齐。
    def act(self, obs, critic_obs, amp_obs):
        # 循环网络才有跨控制步记忆；普通MLP跳过。
        if self.actor_critic.is_recurrent:
            # 保存执行本步前的隐藏状态，供训练循环网络时恢复相应序列起点。
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        # detach返回不跟踪这条输入求导历史的张量，通常共享数据存储；不等于clone的独立数据副本。
        aug_obs, aug_critic_obs = obs.detach(), critic_obs.detach()
        # actor根据观测输出均值、结合std建Normal分布后抽样动作；detach保存固定采样结果。此时不改actor参数。
        self.transition.actions = self.actor_critic.act(aug_obs).detach()
        # critic预测本步状态后续折扣收益value[N,1]，保存为固定旧预测，后面算优势和价值裁剪。
        self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
        # 查询刚才实际抽到的动作在旧分布中的联合对数密度[N]，保存固定分母信息，供PPO ratio使用。
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        # 保存旧分布均值[N,A]用于KL比较，不是再生成动作。
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        # 保存旧分布std[N,A]；它是分布尺度，不是单次动作向量。
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        # 保存执行动作前的actor观测引用；原代码这里未clone或detach，不能说自动复制了观测。
        self.transition.observations = obs
        # 保存执行动作前的critic观测引用。
        self.transition.critic_observations = critic_obs
        # 保存当前AMP帧引用；下一帧尚未到来，原代码这里没有detach。
        self.amp_transition.observations = amp_obs
        # 把已抽到的动作交回runner，runner随后调用env.step才真正让机器人执行。
        return self.transition.actions
    
    # 【函数总览 process_env_step：动作执行后】rewards是runner已混合的训练奖励[N]，dones为结束标记[N]，infos为附加字典。
    # 这里amp_obs指动作执行后的下一帧[N,F]；不是act传入的当前帧。
    # 补齐PPO记录、写入两种存储、清空临时字段，再处理循环网络记忆。
    def process_env_step(self, rewards, dones, infos, amp_obs):
        # clone创建独立奖励数据，避免下面+=超时修正时连runner的原奖励也一起改；普通Python赋值通常共享对象。
        self.transition.rewards = rewards.clone()
        # 保存各环境是否结束，例如[False,True]；环境0继续，环境1本回合结束。
        self.transition.dones = dones
        # Bootstrapping on time outs
        # 存在时间截断标记才修正；时间上限不一定意味着任务真正终止且后续收益为零。
        if 'time_outs' in infos:
            # 超时标记[N]先unsqueeze(1)成[N,1]，与已存values逐环境相乘，squeeze回[N]再乘gamma加到奖励。
            # 例如reward=[1,1]、values=[[2],[3]]、timeout=[True,False]、gamma=.99，修正后[2.98,1]。
            # 这是用价值预测补后续收益（bootstrap）的实现；此处用的是已存当前value，不是重新估计真正终止前下一状态value。
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        # 找出未结束环境索引，但该局部变量后面未使用；不能说下面insert已经按它过滤了done数据。
        not_done_idxs = (dones == False).nonzero().squeeze()
        # 把act暂存的当前AMP帧与传入的下一AMP帧按行配对写入replay；同一行必须属于同一环境同一控制步。
        self.amp_storage.insert(
            self.amp_transition.observations, amp_obs)

        # Record the transition
        # 把已填好的一个并行控制步复制到PPO storage当前时间行；写指针加1，累计到T步。
        self.storage.add_transitions(self.transition)
        # 清空临时Transition各字段（设回None），不清掉storage中已经复制的数据。
        self.transition.clear()
        # 清空AMP临时字段；较长期replay中已写入的前后帧仍保留。
        self.amp_transition.clear()
        # 循环网络在done环境清记忆；普通ActorCritic.reset实现不处理物理状态，实际环境reset不是这行完成的。
        self.actor_critic.reset(dones)
    
    # 【函数总览 compute_returns】N个环境各采满T个控制步后调用；T步是采样片段，不要求回合结束。
    # 用rollout末尾价值补尾部，倒序算每条记录的优势A和critic回报目标R，不更新网络参数。
    def compute_returns(self, last_critic_obs):
        # 断开末尾critic输入的求导历史；这里要算固定目标，不是训练末尾输入。
        aug_last_critic_obs = last_critic_obs.detach()
        # 用critic估计rollout之后的value[N,1]，detach使其作为固定数字使用。
        last_values = self.actor_critic.evaluate(aug_last_critic_obs).detach()
        # 下一跳RolloutStorage.compute_returns：delta_t=r_t+gamma*未结束标记*V_(t+1)-V_t；
        # GAE_t=delta_t+gamma*lambda*未结束标记*GAE_(t+1)；R_t=GAE_t+V_t。
        # storage之后对advantages在整个rollout上减均值除标准差，所以传入策略损失的正负是标准化后的信号。
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    # 【函数总览 update：学习当前数据】输入来自本对象的PPO表、机器人AMP replay和专家dataset。
    # 每个小批：当前网络前向 → PPO/价值/判别器损失 → backward → 梯度裁剪 → Adam step → std下限/归一化统计/日志。
    # 常见配置5遍×4批=20次小批更新；返回六个普通日志数字，网络参数已在step中原地改变。
    def update(self):
        # 【阶段1：初始化本次update统计】累计critic损失；mean这个名字此时还是累加器，末尾才除更新次数。
        mean_value_loss = 0
        # 累计actor策略损失。
        mean_surrogate_loss = 0
        # 累计AMP判别器分类损失。
        mean_amp_loss = 0
        # 累计判别器输入梯度惩罚。
        mean_grad_pen_loss = 0
        # 累计判别器对机器人小批的评分均值。
        mean_policy_pred = 0
        # 累计判别器对专家小批的评分均值。
        mean_expert_pred = 0
        # 选择与网络类型匹配的PPO生成器；生成器不是数据表，而是每次产出下一小批的对象。
        if self.actor_critic.is_recurrent:
            # 循环网络需按序列处理隐藏状态和mask；此处reccurent是源码实际方法名，与RolloutStorage中的定义一致。
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            # 普通MLP生成器把[T,N,...]展平成[T*N,...]并按相同行号同步取obs/action/目标等，分批重复epochs遍。
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # 机器人AMP生成器：第1参数是产出批次数epochs*mini_batches；第2参数是每批大小B=N*T//mini_batches。
        # 例如N=2、T=24、4批，则B=12；5遍共20批。AMP记录从replay随机抽，不要求与PPO小批来自相同控制步。
        amp_policy_generator = self.amp_storage.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env //
                self.num_mini_batches)
        # 专家AMP生成器使用相同产出次数和B；每批返回当前帧表[B,F]、下一帧表[B,F]。
        amp_expert_generator = self.amp_data.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env //
                self.num_mini_batches)
        # 【阶段2：小批循环】zip每次同时取PPO、机器人AMP、专家AMP各一批；某个生成器先耗尽时zip结束。
        for sample, sample_amp_policy, sample_amp_expert in zip(generator, amp_policy_generator, amp_expert_generator):

                # 解包PPO小批的11个字段；所有行是一致的经历索引，不可分别打乱。
                # obs[B,O]、critic_obs[B,C]、actions[B,A]、target_values[B,1]是旧V，不是真正目标；advantages/returns[B,1]。
                # old_actions_log_prob[B,1]、old_mu/old_sigma[B,A]，另有循环网络记忆与mask（MLP可为None）。
                # 本语句用反斜杠跨两行，下面续行中不能随意插入独立注释。
                obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
                    old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch = sample
                # 把旧观测当固定输入；名字aug不代表这里做了数据增强，实际只是detach。
                aug_obs_batch = obs_batch.detach()
                # 【阶段3：用当前参数重新评价旧数据】act内部先重建当前动作分布，同时抽了一个新动作但此处返回值被丢弃。
                # 关键是取得同一旧观测下的当前分布；后面查询的是旧actions_batch，不把新抽动作交给仿真。
                self.actor_critic.act(aug_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                # 用当前分布查询采样时已执行的同一个旧动作，得到当前对数密度[B]；保留对参数的求导关系。
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                # critic同样使用固定旧观测作为训练输入。
                aug_critic_obs_batch = critic_obs_batch.detach()
                # 当前critic预测value[B,1]，保留计算图，后面与returns目标算误差。
                value_batch = self.actor_critic.evaluate(aug_critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                # 读取当前分布均值[B,A]，用于KL；不是直接修改均值参数。
                mu_batch = self.actor_critic.action_mean
                # 读取当前分布标准差[B,A]，用于KL；真正std更新在后面的optimizer.step。
                sigma_batch = self.actor_critic.action_std
                # 每个状态下动作分布熵[B]：各动作分量熵相加。较大熵表示分布更分散。
                entropy_batch = self.actor_critic.entropy

                # KL
                # 【阶段4：可选KL调学习率】仅desired_kl非None且schedule="adaptive"才进入。
                if self.desired_kl != None and self.schedule == 'adaptive':
                    # KL在这里仅作为调度统计，无需建立用于backward的求导图。
                    with torch.inference_mode():
                        # 计算对角高斯旧分布到新分布的KL，先逐动作分量算，再沿动作维度求和得到[B]。
                        # KL衡量整个分布变化，不只是已执行动作那一个点的密度比；理想KL非负，数值稳定项会影响近似结果。
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        # 对小批各条记录的KL取平均。
                        kl_mean = torch.mean(kl)

                        # 变化超过目标的两倍，认为当前步幅偏大。
                        if kl_mean > self.desired_kl * 2.0:
                            # 学习率除1.5，并用max保证不低于1e-5。
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        # 变化低于目标一半且为正时，允许适当增大学习率。
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            # 学习率乘1.5，并用min保证不超过1e-2。
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        # 遍历Adam的三个参数组；本实现把同样的新学习率也写给判别器组。
                        for param_group in self.optimizer.param_groups:
                            # 实际修改优化器参数组的lr；只改self.learning_rate字段而不写此处，Adam不会自动读取新的成员值。
                            param_group['lr'] = self.learning_rate


                # Surrogate loss
                # 【阶段5：actor策略损失】ratio=exp(当前log密度-旧log密度)=当前密度/旧密度。
                # 比较同一观测、同一个旧动作；squeeze将[B,1]去掉单例维成[B]，避免广播成[B,B]。
                # 旧密度是采样时固定基准，当前密度随本次及之前小批更新变化；不是相邻两个小批的密度比。
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                # 未裁剪单条损失=-A*ratio。正A时提高ratio可降低损失；负A时降低ratio可降低损失。损失允许为负。
                surrogate = -torch.squeeze(advantages_batch) * ratio
                # 生成裁剪候选：clip=.2时将ratio候选限制在[.8,1.2]，再乘-A；没有把真实动作或真实ratio直接写回该区间。
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                                1.0 + self.clip_param)
                # 逐条取两个损失的较大者，再小批平均；对应最大化形式min(A*r,A*clip(r))加负号。
                # A=2,r=1.5：普通-3，候选-2.4，选-2.4；A=-2,r=.7：普通1.4，候选1.6，选1.6。
                # 只封住沿优势建议方向改变过多的目标改善；改错方向仍有纠正梯度，真实ratio可以越界。
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                # 【阶段6：critic价值损失】True使用相对旧V的裁剪候选；False使用普通平方误差。
                if self.use_clipped_value_loss:
                    # V裁=V旧+clip(V新-V旧,-clip,+clip)。target_values_batch为旧V，returns_batch才是目标R。
                    # 例如V旧=2、V新=3、clip=.2，V裁=2.2；这里0.2是绝对value差，不是20%。
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    # 普通误差=(V新-R)^2，逐条计算；.pow(2)表示平方。
                    value_losses = (value_batch - returns_batch).pow(2)
                    # 裁剪候选误差=(V裁-R)^2，目标R与上行相同。
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    # 逐条选两个误差较大者并平均；没有直接把critic输出参数改成裁剪候选值。
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    # 未开启裁剪时，直接均值平方误差mean((R-V新)^2)训练critic；R是固定目标。
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                # Discriminator loss.
                # 【阶段7：判别器分类】元组解包：取出本来就分开存的两张[B,F]表，不是把每条F维特征切半。
                # policy_state是当前帧，policy_next_state是对应下一帧；两张表同行必须属于同一运动记录。
                policy_state, policy_next_state = sample_amp_policy
                # 同样取出专家的前后帧；专家与机器人应有相同的特征含义、顺序、单位定义。
                expert_state, expert_next_state = sample_amp_expert
                # 归一化器存在时，用同一套逐特征统计处理两类数据，不能各自另建一套统计后直接比较。
                if self.amp_normalizer is not None:
                    # 只让输入预处理不建求导图；下面判别器前向在这个缩进块外，因此网络仍可训练。
                    with torch.no_grad():
                        # 逐列算(x-mean)/sqrt(var+epsilon)，再限制在±10；赋值把局部名字覆盖为归一化结果，不改元组中原张量引用。
                        policy_state = self.amp_normalizer.normalize_torch(policy_state, self.device)
                        # 对机器人下一帧用同一套F维统计；先分别处理两帧，再拼成2F维。
                        policy_next_state = self.amp_normalizer.normalize_torch(policy_next_state, self.device)
                        # 对专家当前帧用同一归一化器；不因其是专家就改特征排序。
                        expert_state = self.amp_normalizer.normalize_torch(expert_state, self.device)
                        # 对专家下一帧使用同一套统计。
                        expert_next_state = self.amp_normalizer.normalize_torch(expert_next_state, self.device)
                # 横向拼接当前和下一帧：[B,F]+[B,F]→[B,2F]，不是相加，也不是竖着增加样本数。
                # 判别器输入一条完整运动转移，输出policy_d[B,1]。网络对象(输入)会经nn.Module调用机制进入forward。
                # 例如[1,2,3]和[4,5,6]变[1,2,3,4,5,6]；列位置保留各特征语义。
                policy_d = self.discriminator(torch.cat([policy_state, policy_next_state], dim=-1))
                # 专家同样拼前后帧，交给同一判别器参数，得到expert_d[B,1]。评分不是概率，可小于0或大于1。
                expert_d = self.discriminator(torch.cat([expert_state, expert_next_state], dim=-1))
                # 专家分类目标+1，损失为mean((expert_d-1)^2)；ones创建与评分相同形状的全1目标。
                expert_loss = torch.nn.MSELoss()(
                    expert_d, torch.ones(expert_d.size(), device=self.device))
                # 机器人分类目标-1，损失为mean((policy_d+1)^2)。标签指数据来源，不等于机器人每个动作都错误。
                policy_loss = torch.nn.MSELoss()(
                    policy_d, -1 * torch.ones(policy_d.size(), device=self.device))
                # 两类误差各占一半，得到判别器分类损失；actor通过AMP奖励间接学习像专家的运动，不直接复制专家动作指令。
                amp_loss = 0.5 * (expert_loss + policy_loss)
                # 【阶段8：判别器输入梯度惩罚】*sample_amp_expert把元组展开为前后两帧参数，不是乘法。
                # 下一跳AMPDiscriminator.compute_grad_pen：λ*mean(||评分对专家输入的梯度||²)，λ=10，目标范数靠近0。
                # 分类损失约束训练点评分，惩罚限制专家点附近的局部敏感度；例如D(x)=w*x时惩罚10*w²。
                # create_graph=True使这项输入梯度惩罚还能向判别器参数求导；不是把专家特征当作待学习参数。
                # 【原源码核查点】这里展开原始元组，实际用原始专家特征；分类分支用归一化特征，二者输入尺度并不相同。
                grad_pen_loss = self.discriminator.compute_grad_pen(
                    *sample_amp_expert, lambda_=10)

                # Compute total loss.
                # 【阶段9：合并目标】总loss=策略损失+价值权重*价值损失-熵权重*平均熵+AMP分类损失+梯度惩罚。
                # 相加不代表所有项更新所有网络：actor/std连策略与熵，critic连价值，判别器连分类与惩罚。
                # AMP影响actor的链条是“运动→判别器评分→采样奖励→优势→PPO”，没有在这里穿过仿真器反传分类损失给actor。
                loss = (
                    surrogate_loss +
                    self.value_loss_coef * value_loss -
                    self.entropy_coef * entropy_batch.mean() +
                    amp_loss + grad_pen_loss)

                # Gradient step
                # 【阶段10：真正学习】清理优化器管理参数的上次.grad；梯度默认累加，清梯度不等于清权重。
                self.optimizer.zero_grad()
                # 沿loss计算图反向求导，把∂loss/∂参数累加到各参数.grad；此时参数值还未被优化器修改。
                # 例如L=(w-2)^2,w=0，梯度为-4，backward后w仍是0，w.grad=-4。不是重新执行机器人动作。
                loss.backward()
                # 仅缩小actor/critic（含可训练std）的过大参数梯度总L2长度；不包含判别器，也不是每个数字各自截到±1。
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                # Adam读取各参数.grad和历史m/v后原地更新参数，包括actor、critic、可训练std和判别器。
                # 简化无衰减公式：m=β1*m+(1-β1)*g，v=β2*v+(1-β2)*g²；偏差修正后θ←θ-lr*mhat/(sqrt(vhat)+ε)。
                # 判别器组还先结合配置的普通Adam权重衰减；优化器保存原参数引用，不用return新网络才能生效。
                self.optimizer.step()

                # std可学习且设置下限时才约束；fixed_std=True或min_std=None则跳过。
                if not self.actor_critic.fixed_std and self.min_std is not None:
                    # Adam更新可能把std压到下限以下，因此更新后再逐分量max(std,min_std)。如.12→Adam .08→下限.1；此直接赋值不重置Adam历史。
                    self.actor_critic.std.data = self.actor_critic.std.data.clamp(min=self.min_std)

                # 【阶段11：更新输入统计】归一化器用算术累计mean/var/count，不通过backward和Adam学习。
                if self.amp_normalizer is not None:
                    # 将机器人当前帧转CPU与NumPy后纳入统计；之后的小批会使用新统计，本批损失不会自动重算。
                    # 【原源码核查点】policy_state前面已被归一化结果覆盖；实际用归一化数字更新统计，不是常规原始特征统计。
                    self.amp_normalizer.update(policy_state.cpu().numpy())
                    # 专家当前帧也纳入同一个统计，存在同样的已归一化输入尺度问题；这两行没有再统计next_state。
                    self.amp_normalizer.update(expert_state.cpu().numpy())

                # 【阶段12：累计日志】.item()取出Python普通数字，不保留计算图；此统计不再用于backward。
                mean_value_loss += value_loss.item()
                # 累计actor策略损失普通数字。
                mean_surrogate_loss += surrogate_loss.item()
                # 累计判别器分类损失普通数字。
                mean_amp_loss += amp_loss.item()
                # 累计判别器输入梯度惩罚普通数字。
                mean_grad_pen_loss += grad_pen_loss.item()
                # 先对机器人小批评分求均值，再取普通数累计；不是准确率或成功率。
                mean_policy_pred += policy_d.mean().item()
                # 同样累计专家评分均值；与机器人评分用于观察区分情况，不能单看间隔就判断整个策略好坏。
                mean_expert_pred += expert_d.mean().item()

        # 退出小批循环，按预期更新次数epochs*mini_batches求日志平均；当前常见为5*4=20。
        num_updates = self.num_learning_epochs * self.num_mini_batches
        # critic累计损失除次数，得到本次update的小批平均。
        mean_value_loss /= num_updates
        # actor累计损失除次数。
        mean_surrogate_loss /= num_updates
        # AMP分类累计损失除次数。
        mean_amp_loss /= num_updates
        # 梯度惩罚累计值除次数。
        mean_grad_pen_loss /= num_updates
        # 机器人评分累计均值除次数；这是各小批前向时评分的平均，不是统一用最终网络重评所有样本。
        mean_policy_pred /= num_updates
        # 专家评分同样除次数。
        mean_expert_pred /= num_updates
        # RolloutStorage.clear只把写指针step重置0，下一rollout覆盖；不清网络、AMP replay或物理环境。
        self.storage.clear()

        # 【交回runner】Python将六个数打包为元组，runner.learn按顺序接收，再交log记录曲线/终端。
        # 前四个是损失，后两个是评分；TensorBoard写前四项，后两项在完整终端分支显示。
        # 这些数不用于再次更新参数或adaptive调学习率。模型已由step更新；保存时另读state_dict。
        # AMPPPOWeighted子类先接收此元组为log_info，另行重评专家采样权重后再原样返回。
        return mean_value_loss, mean_surrogate_loss, mean_amp_loss, mean_grad_pen_loss, mean_policy_pred, mean_expert_pred
