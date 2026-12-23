# 【中文学习注释｜服务器原文件】
# 训练组织器：创建网络、算法和存储；每个训练轮次先收集 T 个控制步，再算学习目标，最后更新网络。
# T=24、N=2048 时，PPO 表有 49152 条记录；回合结束由每个环境自己的 done 决定，和 24 步不等长。
# 主线算法由配置 class_name 决定，当前 G1 Punch AMPBasic 使用 AMPPPOWeighted（继承 AMPPPO）。
# 讲解按代码段组织；新增注释不参与执行。
# 推迟解析类型标注，便于在 TYPE_CHECKING 分支中只为编辑器导入类型；不影响张量数值计算。
from __future__ import annotations

# time.time() 用于测量采样和学习耗时。
import time
# os.path.join 用于拼接日志和模型文件路径。
import os
# deque 是双端队列；maxlen=100 表示只保留最近 100 条已结束回合的统计。
from collections import deque
# statistics.mean 对 Python 数值序列求平均，用于日志。
import statistics
# TYPE_CHECKING 运行时通常为 False，静态类型检查工具视其为 True。
from typing import TYPE_CHECKING

# 导入 NumPy；本 runner 当前未直接使用 np，算法内部的 replay 抽样会用到 NumPy。
import numpy as np
# SummaryWriter 把标量指标写为 TensorBoard 日志，供之后画训练曲线。
from torch.utils.tensorboard import SummaryWriter
# 导入 PyTorch：这里用它创建累计张量、控制求导模式、保存模型。
import torch

# 将算法类放进本模块名字空间，下面可从配置字符串 class_name 查找类。当前 G1 主线是 AMPPPOWeighted。
from rsl_rl_amp.algorithms import AMPPPO, PPO, AMPPPOWeighted
# ActorCritic 为普通 MLP；ActorCriticRecurrent 带循环网络记忆，配置决定选哪种。
from rsl_rl_amp.modules import ActorCritic, ActorCriticRecurrent
# VecEnv 表示并行环境接口；类型提示本身不创建环境。
from rsl_rl_amp.env import VecEnv
# 判别器类负责给前后 AMP 帧对评分；其 predict_amp_reward 负责评分转奖励。
from rsl_rl_amp.modules.amp_discriminator import AMPDiscriminator
# Normalizer 保存各特征 mean/var/count，执行数值尺度转换；它不是神经网络。
from rsl_rl_amp.utils.utils import Normalizer

# 专家运动数据集类型；实际数据集对象已经由环境包装器准备好。
from beyondAMP.motion.motion_dataset import MotionDataset

# 只为类型检查导入 Isaac Lab 包装器，避免运行其他后端时仅因标注而强依赖 Isaac Lab。
if TYPE_CHECKING:
    # Backend-agnostic: the IsaacLab and mjlab wrappers expose the same
    # contract (num_obs, dof_pos_limits, motion_dataset, AMP step shape).
    # Importing only for type hints avoids requiring IsaacLab when running
    # the mjlab backend.
    # 导入包装器类型名供 self.env 的类型提示使用，具体实现见 beyondAMP/isaaclab/rsl_rl/amp_wrapper.py。
    from beyondAMP.isaaclab.rsl_rl.amp_wrapper import AMPEnvWrapper

# 【文件职责】runner 是训练的组织者：创建网络与算法，安排“采样→目标计算→参数更新→日志/保存”。
# 它不直接实现 PPO 损失；下一跳是 algorithms/amp_ppo/amp_ppo.py。
# 统一记号：N=并行环境数，T=每环境采样步数，O=actor观测维数，C=critic观测维数，A=动作维数，F=单帧AMP特征维数。
class AMPOnPolicyRunner:

    # 【函数总览 __init__】输入包装后的 env、训练字典 train_cfg、日志目录、网络设备。
    # 创建 ActorCritic、Normalizer、AMPDiscriminator、算法对象，并分配 PPO 存储；这里只是准备，还没开始 learn 循环。
    # self 可类比 C++ 的 this；self.xxx 是当前 runner 对象的成员。
    def __init__(self,
                 env: VecEnv,
                 train_cfg,
                 log_dir=None,
                 device='cpu'):

        # 保存完整训练字典引用，不复制一整套配置对象；以后用 self.cfg 查参数。
        self.cfg=train_cfg
        # 提取算法配置：学习遍数、小批数、gamma、clip_param、算法类名等。
        self.alg_cfg = train_cfg["algorithm"]
        # 提取策略网络配置：网络类名、隐藏层维数、初始动作标准差等。
        self.policy_cfg = train_cfg["policy"]
        # 保存专家数据配置；本函数实际直接使用 env.motion_dataset，不在此处重新读取示范文件。
        self.amp_data_cfg = train_cfg["amp_data"]
        # 保存训练设备，例如 cuda:0；与物理仿真的设备可能分别设置。
        self.device = device
        # 保存同一个环境对象的引用；:AMPEnvWrapper 是类型提示，不会复制环境。
        self.env:AMPEnvWrapper = env
        # 若环境提供特权观测，则 critic 使用它；特权观测可以包含 actor 部署时拿不到的额外信息。
        if self.env.num_privileged_obs is not None:
            # num_critic_obs 保存 critic 输入维数 C，不是观测数组本身。
            num_critic_obs = self.env.num_privileged_obs 
        else:
            # 没有特权观测时，critic 输入维数等于 actor 的观测维数 O。
            num_critic_obs = self.env.num_obs
        # 把可信训练配置中的类名字符串转换成类对象，例如 "ActorCritic" → ActorCritic；此时尚未构造网络。
        actor_critic_class = eval(self.policy_cfg["class_name"]) # ActorCritic
        # actor 输入维数 O，由包装器暴露。
        num_actor_obs = self.env.num_obs
        # 【创建 actor/critic】调用选出的类，传入 O、C、A 和 **policy_cfg 展开的其他设置。
        # ActorCritic 内创建 actor MLP、critic MLP，以及可训练动作 std；.to(device) 把参数放到训练设备。
        # 动作均值由 actor 根据观测输出；当前普通实现的 std 是独立可学习向量，不是 actor 的第二个输出头。
        actor_critic: ActorCritic = actor_critic_class( num_actor_obs=num_actor_obs,
                                                        num_critic_obs=num_critic_obs,
                                                        num_actions=self.env.num_actions,
                                                        **self.policy_cfg).to(self.device)

        # 取得包装器已经创建的专家数据集对象；可能是支持重加权的 WeightedMotionDataset。
        amp_data = env.motion_dataset
        # get_amp_observations 返回形状 [N,F] 的 AMP 特征表，shape[-1] 读取最后一维 F。
        amp_obs_dim = env.get_amp_observations().shape[-1] # amp_data.observation_dim
        # 创建 F 维统计归一化器：每个特征一份均值/方差；初始 mean=0、var=1、count 很小。
        amp_normalizer = Normalizer(amp_obs_dim)
        # 【创建判别器】输入维数是 2F，因为每条记录把当前帧 F 个数和下一帧 F 个数拼接。
        # 其余参数依次为 AMP 奖励系数、判别器隐藏层尺寸、设备、任务奖励混合比例。
        # 不是把专家和机器人拼成一条输入：两类各自都有前后两帧，分别通过同一个判别器。
        discriminator = AMPDiscriminator(
            amp_obs_dim * 2,
            train_cfg['amp_reward_coef'],
            train_cfg['amp_discr_hidden_dims'], device,
            train_cfg['amp_task_reward_lerp']).to(self.device)

        # self.discr: AMPDiscriminator = AMPDiscriminator()
        # 选择算法类；配置为 AMPPPOWeighted 时，子类会先调用父类 AMPPPO.update，再按间隔调整专家采样权重。
        alg_class = eval(self.alg_cfg["class_name"]) # PPO
        # 计算每个动作分量的标准差下限：配置比例 × 对应关节的可动范围（上限减下限的绝对值）。
        # 索引 [0,:,1]：取第0个环境、所有关节、上限；[0,:,0] 为下限。得到逐关节下限向量。
        # 这是本源码采用的尺度定义；动作后续还有缩放，不能不检查单位就把该值直接解释为最终关节角噪声。
        min_std = (
            torch.tensor(self.cfg["amp_min_normalized_std"], device=self.device) *
            (torch.abs(self.env.dof_pos_limits[0, :, 1] - self.env.dof_pos_limits[0, :, 0])))
        # 创建算法对象，把已建好的网络/数据/归一化器传进去；AMPPPO 保存的是同一批对象的引用，不复制网络。
        self.alg: AMPPPO = alg_class(actor_critic, discriminator, amp_data, amp_normalizer, device=self.device, min_std=min_std, **self.alg_cfg)
        # T=每个训练轮次从每个环境采多少控制步；当前 G1 配置为24。24步不等于一个回合。
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        # 训练轮次编号满足保存间隔时写模型文件；不是仿真每走这几步就保存。
        self.save_interval = self.cfg["save_interval"]

        # init storage and model
        # 为 PPO 分配 [T,N,...] 存储；参数依次是 N、T、actor观测形状、特权观测形状、动作形状。
        # 形状用列表传，例如 [O]。特权观测形状首项为 None 时，RolloutStorage 不单独建该表，小批生成器回退到普通观测。
        # 分配通常用零张量占位；真实经历在 act→环境step→process_env_step 时逐步写入。
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [num_actor_obs], [self.env.num_privileged_obs], [self.env.num_actions])

        # Log
        # 保存日志目录；None 表示跳过部分日志，但当前保存模型分支仍依赖有效路径，不能保证整个训练支持 None。
        self.log_dir = log_dir
        # 日志写入器尚未创建，等 learn 开始才初始化。None 是空引用，不是数值零。
        self.writer = None
        # 累计环境样本步数；一次并行控制步计入 N 条样本。
        self.tot_timesteps = 0
        # 累计采样加学习的测量耗时，单位秒。
        self.tot_time = 0
        # 训练轮次起始计数；注意本文件 load 中恢复该计数的语句被原作者注释掉了。
        self.current_learning_iteration = 0

        # 重置环境得到初始状态；两个下划线接收但不使用返回内容，不是创建两个特殊变量。
        _, _ = self.env.reset()
    
    # 【函数总览 learn：训练主循环】
    # 一个训练轮次 iteration：N个环境各采T步 → compute_returns算目标 → update做若干小批参数更新 → 日志/可选保存。
    # episode（回合）是某个环境从reset到done；可能在T步中间结束，也可能跨多个训练轮次，不能按大小嵌套理解。
    # 当前 G1 示例 T=24、epochs=5、mini_batches=4，通常每次 update 有20次 Adam step。具体以运行配置为准。
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # initialize writer
        # 设置了日志目录且还没创建 writer 时，才创建一次；后续 learn 调用复用它。
        if self.log_dir is not None and self.writer is None:
            # 日志写在 log_dir，flush_secs=10 是刷写时间设置，不是每10个训练轮次更新网络。
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        # 可选：随机化初始回合计时，让并行环境不要都在同一时刻达到时间上限。
        if init_at_random_ep_len:
            # 生成形状相同的随机整数计时缓冲；这里随机的是回合步数计数，不等于重新随机化所有物理状态。
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        # 取得 actor 当前观测 [N,O]；这时不是 actor 动作。
        obs = self.env.get_observations()
        # 取得 critic 额外观测 [N,C]，接口也可能返回 None。
        privileged_obs = self.env.get_privileged_observations()
        # 取得当前 AMP 运动特征 [N,F]，用于与执行动作后的下一帧组成运动转移。
        amp_obs = self.env.get_amp_observations()
        # 三元表达式：有特权观测就用它，否则 critic 使用普通观测。
        critic_obs = privileged_obs if privileged_obs is not None else obs
        # 把三种输入放到网络设备；.to 不代表训练，只是设备/类型转换，设备相同时可能复用对象。
        obs, critic_obs, amp_obs = obs.to(self.device), critic_obs.to(self.device), amp_obs.to(self.device)
        # .train 切换网络训练模式；不会在这里调用 backward 或修改权重，当前纯MLP也不一定有模式差异层。
        self.alg.actor_critic.train() # switch to train mode (for dropout for example)
        # 判别器同样切换训练模式；真正学习仍发生于算法 update 的 loss.backward 和 optimizer.step。
        self.alg.discriminator.train()

        # 存放本训练轮次的环境附加日志字典；不用于计算 PPO 损失。
        ep_infos = []
        # 保存最近100个已结束回合的任务奖励总和；本代码这里累计的是原始 task rewards，不是混合奖励。
        rewbuffer = deque(maxlen=100)
        # 保存最近100个已结束回合的 AMP 奖励总和。
        ampbuffer = deque(maxlen=100)
        # 保存最近100个已结束回合的判别器评分总和；不是每个回合评分的时间平均。
        discribuffer = deque(maxlen=100)
        # 保存最近100个已结束回合的控制步长度。
        lenbuffer = deque(maxlen=100)
        # 每个环境一个任务奖励累计数，形状 [N]，回合结束时由 log_loc 转存并清零相应位置。
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        # 每个环境一个 AMP 奖励累计数 [N]，日志用途。
        cur_amp_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        # 每个环境一个判别器评分累计数 [N]，日志用途。
        cur_discri_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device) 
        # 每个环境当前回合已执行的控制步数 [N]；不是统一的训练轮次计数。
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # 计算本次 learn 的结束训练轮次编号，不包含该上界。
        tot_iter = self.current_learning_iteration + num_learning_iterations
        # 【外层循环：训练轮次 iteration】每次完整执行采样、目标计算、更新与日志。不同环境回合边界独立。
        ball = self.env.unwrapped.command_manager.get_term('punch_command')
        assert abs(self.env.unwrapped.step_dt-0.02)<1e-6
        assert not ball.cfg.train_course and self.env.num_envs == 4096
        assert 5750 == self.current_learning_iteration < tot_iter == 12000
        assert ball._sampler_ready and not ball._collecting
        assert tuple(ball.cfg.ranges.punch_expected_time_range)==(.3,1.2)
        assert self.env.unwrapped.event_manager.get_term_cfg('reset_robot_joints').params['ready_fraction']==.7
        print('RECOVERY_WEIGHTS',[(k,self.env.unwrapped.reward_manager.get_term_cfg(k).weight) for k in ('fist_return','torso_upright','fist_late_speed')],flush=True)
        assert 0 < self.phase_start <= self.current_learning_iteration
        print('RECOVERY_V3',self.phase_start,self.current_learning_iteration,ball._phase_mix,ball.cfg.ranges.punch_expected_time_range,flush=True)
        assert ball.course()[1]==0.05 and (ball._radius==0.05).all()
        assert type(self.alg).__name__=='AMPPPOWeighted'
        print('BALL_CONFIG',self.env.num_envs,tot_iter,type(self.alg).__name__,ball.cfg.hand_names,ball.cfg.fist_offset,ball.course(),flush=True)
        print('BALL_INITIAL',ball.target_pos_b.amin(0).tolist(),ball.target_pos_b.amax(0).tolist(),
              (ball.actor_command[:,:3]-ball.target_pos_b).std(0).tolist(),flush=True)
        ball._episode_counts.zero_()
        ball._legacy_total.zero_()
        ball._strict_total.zero_()
        for it in range(self.current_learning_iteration, tot_iter):
            # 开始微调时保留旧输入，250轮平滑过渡到 t/1.1；每轮变化至多0.004。
            # At episode reset course() copies this threshold into the per-environment radius.
            ball.cfg.hit_check.pos_eps = (5000 - min(max(it-6000,0),2000))/100000.
            ball._phase_mix=min(1.,(it-self.phase_start)/249.)
            # 记录这一训练轮次开始采样的时间戳。
            start = time.time()
            # Rollout
            # 【阶段A：采样】inference_mode 关闭此块中的自动求导记录，减少采样开销；不等于 eval 模式。
            with torch.inference_mode():
                # 【内层循环：控制步】所有N个环境各执行一次动作，总共重复T次。不是T个回合。
                for i in range(self.num_steps_per_env):
                    # AMPPPO.act：输入旧观测，抽出 [N,A] 动作，并暂存旧value、旧log密度、均值/std和当前AMP帧。
                    actions = self.alg.act(obs, critic_obs, amp_obs)
                    # 环境实际推进一个控制步：返回新观测、任务奖励、done、附加信息和结束环境索引等。
                    # not_amp=False 选择 AMP 包装器的七字段接口；奖励此时仍是环境算的任务奖励，不是AMP混合奖励。
                    obs, privileged_obs, rewards, dones, infos, reset_env_ids, terminal_amp_states = self.env.step(actions, not_amp=False)
                    # 读取动作执行后的 AMP 特征 [N,F]；done 的环境可能已自动reset，需要结合包装器时序核对。
                    next_amp_obs = self.env.get_amp_observations()

                    # 为下一次动作/rollout末尾价值估计选择critic观测。
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    # 把环境返回的数据放到训练设备，便于后面批量运算。
                    obs, critic_obs, next_amp_obs, rewards, dones = obs.to(self.device), critic_obs.to(self.device), next_amp_obs.to(self.device), rewards.to(self.device), dones.to(self.device)

                    # Account for terminal states.
                    # 复制一张独立特征表，专用于本次前后帧配对；clone复制数据，detach则只切断求导关系且共享存储。
                    next_amp_obs_with_term = torch.clone(next_amp_obs)
                    # 为结束环境替换包装器提供的 terminal_amp_states，意图避免把结束前状态与reset后的状态错误配对。
                    # 【原源码核查点】包装器从env.step返回的obs_dict提取该值；是否真是reset前末帧取决于底层环境时序，不能仅凭变量名保证。
                    next_amp_obs_with_term[reset_env_ids] = terminal_amp_states

                    # 判别器先对前后帧评分d，再算AMP奖励，再与任务奖励混合。
                    # 下一跳 modules/amp_discriminator.py：rAMP=c*max(0,1-(d-1)^2/4)。当前G1：c=0.5，r训练=0.3*rAMP+0.7*r任务。
                    # 返回值顺序：混合奖励[N]、原始评分[N]、AMP奖励[N]；评分不是0~1概率。
                    lerp_rewards, d_logits, amp_rewards = self.alg.discriminator.predict_amp_reward(
                        amp_obs, next_amp_obs_with_term, rewards, normalizer=self.alg.amp_normalizer)
                    # 下一次控制步的当前AMP帧应使用实际当前环境的状态，包括已经reset的环境；因此用未替换的 next_amp_obs。
                    amp_obs = torch.clone(next_amp_obs)
                    # 保存一个控制步：混合奖励/done补入PPO临时记录，前后AMP帧写入replay，完整PPO记录写入storage。
                    self.alg.process_env_step(lerp_rewards, dones, infos, next_amp_obs_with_term)
                    
                    # 下面仅为日志累计；即使不进入此分支，上面的训练数据仍已保存。
                    if self.log_dir is not None:
                        # Book keeping
                        # 环境可能使用 episode 键返回回合汇总指标。
                        if 'episode' in infos:
                            # append 将一个字典加入列表尾部，不是逐项数值相加。
                            ep_infos.append(infos['episode'])
                        # 某些环境使用 log 键，兼容另一种附加日志来源。
                        if 'log' in infos:
                            # 把附加日志字典留到本轮末尾统一记录。
                            ep_infos.append(infos['log'])
                        # 按环境累加原始任务奖励；注意不是 lerp_rewards。
                        cur_reward_sum += rewards
                        # 按环境累加AMP奖励；供查看运动模仿信号。
                        cur_amp_sum += amp_rewards
                        # 按环境累加判别器原始评分；不是分类准确率。
                        cur_discri_sum += d_logits
                        # 本控制步每个环境的回合长度加1，包括刚结束的那一步。
                        cur_episode_length += 1
                        # log_loc 把done环境的任务奖励累计数转存到最近回合队列，并仅清零这些环境位置。
                        self.log_loc(cur_reward_sum, dones, rewbuffer)
                        # 用相同结束标记处理AMP奖励累计数。
                        self.log_loc(cur_amp_sum, dones, ampbuffer)
                        # 用相同结束标记处理判别器评分累计数。
                        self.log_loc(cur_discri_sum, dones, discribuffer)
                        # 用相同结束标记处理回合长度；这只是日志记账，实际reset由环境接口负责。
                        self.log_loc(cur_episode_length, dones, lenbuffer)

                # T个控制步采样结束，记录结束时间。
                stop = time.time()
                # 采样用时=结束时间-开始时间，单位秒。
                collection_time = stop - start

                # Learning step
                # 把学习计时起点设在采样结束处，后面学习耗时包括目标计算与参数更新。
                start = stop
                # 【阶段B：计算目标】用rollout末尾critic观测估计尾部value，倒序算GAE优势与回报目标。
                # 这仍在 inference_mode 块内，只整理固定学习目标，不改变网络参数；rollout末尾不必是回合末尾。
                self.alg.compute_returns(critic_obs)
            
            # 【阶段C：带梯度的参数学习】此语句已经退出 inference_mode 缩进块。
            # update 返回六个普通统计数，按位置解包：价值损失、策略损失、AMP分类损失、梯度惩罚、机器人评分、专家评分。
            # 算法内部已执行网络更新；这些返回值只供日志。AMPPPOWeighted 还会按配置间隔另行重算专家采样权重。
            mean_value_loss, mean_surrogate_loss, \
            mean_amp_loss, mean_grad_pen_loss, \
            mean_policy_pred, mean_expert_pred = \
                self.alg.update()
                
            # 记录目标计算与更新结束时间。
            stop = time.time()
            # 计算本训练轮次的学习耗时。
            learn_time = stop - start
            # 【阶段D：日志】有日志目录才写TensorBoard并打印训练信息。
            if self.log_dir is not None:
                # locals() 把 learn 当前局部变量装成字典；log 用 locs["mean_value_loss"] 等名字读取。
                self.log(locals())
                if (it+1)%50==0 or it==self.current_learning_iteration+9:
                    n,h=ball._episode_counts.tolist()
                    legacy=int(ball._legacy_total.item())
                    strict=int(ball._strict_total.item())
                    assert 0<=legacy<=strict<=h<=n, (n,h,strict,legacy)
                    self.writer.add_scalar('Ball/strict_hit_200Hz',strict/max(n,1),it)
                    ball._strict_total.zero_()
                    print('TRIPLE_HIT',it+1,n,legacy,strict,h,'mix',ball._phase_mix,flush=True)
                    self.writer.add_scalar('Ball/hit_50Hz',legacy/max(n,1),it)
                    self.writer.add_scalar('Ball/hit_200Hz',h/max(n,1),it)
                    self.writer.add_scalar('Ball/phase_mix',ball._phase_mix,it)
                    ball._legacy_total.zero_()
                    rate=h/max(1,n)
                    bounds,eps=ball.course()
                    print('BALL_METRICS',it+1,n,h,rate,eps,bounds,flush=True)
                    self.writer.add_scalar('Ball/train_hit_fraction',rate,it)
                    self.writer.add_scalar('Ball/radius_m',eps,it)
                    ball._episode_counts.zero_()
            # 轮次编号能被保存间隔整除时保存，例如it=0也满足；依据编号，不依据某个损失是否降低。
            if (it+1) % self.save_interval == 0 and it+1<tot_iter:
                self.completed=it+1
                # 保存的是网络/Adam/归一化器状态，详见下方 save；路径文件名包含当前it。
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it+1)))
            # 清空本训练轮次的附加环境日志；不清零模型参数、环境状态或最近100回合队列。
            ep_infos.clear()
        
        # 外层循环全部结束后更新 runner 的已完成轮次计数；循环内部该成员没有随it逐步写回。
        self.current_learning_iteration += num_learning_iterations
        # 训练结束再保存一次；save写入iter时读取该成员，循环中途检查点的iter值需结合上条实现理解。
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)))

    # 【函数总览 log_loc】输入每环境累计数 cur_sum、结束标记 dones、最近回合队列buffer。
    # 只转存已结束环境的统计并清零相应位置；不做仿真reset，不计算梯度。
    def log_loc(self, cur_sum, dones, buffer):
        # 找出done>0的环境行号；nonzero(as_tuple=False) 在此通常返回 [K,1]，K为本步结束环境数。
        new_ids = (dones > 0).nonzero(as_tuple=False)
        # 按行号取累计数，[K,1]再取[:,0]成[K]；转CPU→NumPy→Python列表，extend逐个加入队列。
        buffer.extend(cur_sum[new_ids][:, 0].cpu().numpy().tolist())
        # 仅清零刚结束的K个环境的累计数；其他环境回合可以跨训练轮次继续累加。
        cur_sum[new_ids] = 0

    # 【函数总览 log】输入learn的局部变量字典locs，把指标写入TensorBoard并打印终端。
    # locs不是神经网络，也不参与反向传播；width/pad只控制终端排版。
    def log(self, locs, width=80, pad=35):
        # 本训练轮次新增 N*T 条环境样本；同一并行控制步含N条，不是只加T。
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        # 累计采样加学习耗时。
        self.tot_time += locs['collection_time'] + locs['learn_time']
        # 本训练轮次耗时，用于终端显示和速度估计。
        iteration_time = locs['collection_time'] + locs['learn_time']

        # 初始化回合额外指标的显示字符串。
        ep_string = f''
        # 列表非空才汇总环境返回的附加指标。
        if locs['ep_infos']:
            # Collect all keys across all ep_info dicts (they may differ).
            # set 去重保存所有指标名字；类型标注set[str]说明集合元素预期为字符串。
            all_keys: set[str] = set()
            # 遍历本训练轮次收集的各个环境日志字典。
            for ep_info in locs['ep_infos']:
                # 把每个字典的键加入集合，兼容不同回合返回不同指标。
                all_keys.update(ep_info.keys())
            # 按排序后的键名逐个汇总，稳定显示顺序。
            for key in sorted(all_keys):
                # 创建空张量，随后拼接同名指标。
                infotensor = torch.tensor([], device=self.device)
                # 遍历所有日志字典寻找当前key。
                for ep_info in locs['ep_infos']:
                    # 某个字典没有当前key时，不读取不存在的字段。
                    if key not in ep_info:
                        # continue 跳到这个内层for的下一个字典；不是退出整个训练。
                        continue
                    # handle scalar and zero dimensional tensor infos
                    # 把非PyTorch张量的标量数据转换为张量，统一后续处理。
                    if not isinstance(ep_info[key], torch.Tensor):
                        # 外加[]使标量变成长度1的序列，例如2.5→[2.5]。
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    # 零维张量是只有一个数且没有轴的张量；torch.cat需要至少一维。
                    if len(ep_info[key].shape) == 0:
                        # 在轴0加一维：标量[]形状变[1]。
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    # 把同名指标接成一个向量；这是日志数字拼接，不是前后AMP特征拼接。
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                # numel是元素总数；没有数据时不求平均，避免空均值。
                if infotensor.numel() > 0:
                    # 对当前key的收集值求均值。
                    value = torch.mean(infotensor)
                    # TensorBoard记录一条Episode/key标量曲线，横轴为训练轮次it。
                    self.writer.add_scalar('Episode/' + key, value, locs['it'])
                    # 把同一指标追加到终端文本；.4f表示四位小数，pad控制对齐宽度。
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        # 对各动作分量的可学习std取平均，仅用于日志；这行没有更新std。
        mean_std = self.alg.actor_critic.std.mean()
        # 速度=本训练轮次环境样本数/(采样+学习秒数)，不是单个机器人的物理控制频率。
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))

        # 记录critic价值损失曲线，横轴it，纵轴该次update的小批平均值。
        self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
        # 记录actor的PPO策略损失；可为负数，不能当成准确率。
        self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
        # 记录判别器+1/-1分类平方误差。
        self.writer.add_scalar('Loss/AMP', locs['mean_amp_loss'], locs['it'])
        # 记录判别器输入梯度惩罚；不是actor梯度裁剪后的梯度范数。
        self.writer.add_scalar('Loss/AMP_grad', locs['mean_grad_pen_loss'], locs['it'])
        # 记录实际使用的学习率，adaptive设置下可能按KL改变。
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        # .item() 把单元素张量取成Python数字，写入平均动作噪声标准差。
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        # 记录训练吞吐速度。
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        # 记录本训练轮次采样用时。
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        # 记录本训练轮次目标计算和更新用时。
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        # 至少有一个已结束回合才计算回合队列均值；队列最多保存最近100个。
        if len(locs['rewbuffer']) > 0:
            # 记录最近结束回合的任务总奖励均值；不是PPO混合奖励的均值。
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            # 记录最近结束回合的平均控制步长度。
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            # 同样任务奖励曲线改用累计秒数为横轴，便于对比训练时间效率。
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            # 回合长度曲线使用累计秒数为横轴。
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)
            # 记录最近回合的AMP奖励总和均值。
            self.writer.add_scalar('Train/mean_amp_reward', statistics.mean(locs['ampbuffer']), locs['it'])
            # 记录最近回合的判别器评分总和均值；不同于update返回的机器人小批评分均值。
            self.writer.add_scalar('Train/mean_discri_logits', statistics.mean(locs['discribuffer']), locs['it'])
            # AMP回合总奖励曲线改用累计秒数作横轴。
            self.writer.add_scalar('Train/mean_amp_reward/time', statistics.mean(locs['ampbuffer']), self.tot_time)
            # 判别器回合评分总和曲线改用累计秒数作横轴。
            self.writer.add_scalar('Train/mean_discri_logits/time', statistics.mean(locs['discribuffer']), self.tot_time)

        # 构造训练轮次标题，转义字符控制终端加粗；变量str会遮盖同名内置类型，但这里只作文本使用。
        str = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "

        # 已有结束回合记录时，显示较完整的六项训练指标及回合统计。
        if len(locs['rewbuffer']) > 0:
            # 多行f字符串只在拼终端文本，不做模型训练；下方六项正是update返回的六个统计值。
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'AMP loss:':>{pad}} {locs['mean_amp_loss']:.4f}\n"""
                          f"""{'AMP grad pen loss:':>{pad}} {locs['mean_grad_pen_loss']:.4f}\n"""
                          f"""{'AMP mean policy pred:':>{pad}} {locs['mean_policy_pred']:.4f}\n"""
                          f"""{'AMP mean expert pred:':>{pad}} {locs['mean_expert_pred']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            # 尚无结束回合时使用简短显示分支；四项TensorBoard损失此前已经记录，不因此省略。
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        # 把环境附加回合指标拼到终端文本后。
        log_string += ep_string
        # 追加累计步数、当前轮次耗时、累计耗时和预计剩余时间；ETA是当前公式的估计值。
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1 - self.current_learning_iteration) * (
                               locs['num_learning_iterations'] + self.current_learning_iteration - locs['it'] - 1):.1f}s\n""")
        # 一次打印完整日志字符串；不会把这些数字再拿去更新网络。
        print(log_string)

    # 【函数总览 save】把已有参数和训练状态写入检查点；保存本身不进行梯度学习。
    def save(self, path, infos=None):
        # state_dict是参数/状态名字到张量的映射：分别保存ActorCritic、Adam内部统计、判别器。
        # amp_normalizer保存均值/方差/计数对象；iter为runner成员计数，infos是调用者附加信息。
        # 这里没有保存完整PPO rollout表和AMP replay，也没有保存所有仿真状态。
        torch.save({
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'discriminator_state_dict': self.alg.discriminator.state_dict(),
            'amp_normalizer': self.alg.amp_normalizer,
            'iter': max(self.current_learning_iteration,getattr(self,'completed',0)),
            'precision_radius_m': self.env.unwrapped.command_manager.get_term('punch_command').course()[1], 'timing_version': 3, 'phase_start': self.phase_start,
            'phase_mix':self.env.unwrapped.command_manager.get_term('punch_command')._phase_mix,
            'expert_weights': self.alg.amp_data.weights, 'rescore_ptr': self.alg.rescore_ptr,
            'infos': infos,
            }, path)

    # 【函数总览 load】读检查点并写回现有网络/归一化器；load_optimizer决定是否恢复Adam历史。
    def load(self, path, load_optimizer=True):
        # map_location把加载张量映射到训练设备；weights_only=False允许读取归一化器等Python对象，应使用可信检查点。
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        # 把权重张量按名字装回已创建的ActorCritic，而不是重新创建一个runner。
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
        # 恢复判别器权重。
        self.alg.discriminator.load_state_dict(loaded_dict['discriminator_state_dict'])
        # 恢复AMP输入归一化统计，避免加载模型后仍使用初始mean=0、var=1。
        self.alg.amp_normalizer = loaded_dict['amp_normalizer']
        # 需要继续原训练时通常也恢复Adam；只想取模型测试时可关闭。
        self.phase_start=int(loaded_dict.get('phase_start',loaded_dict['iter']))
        c=self.env.unwrapped.command_manager.get_term('punch_command')
        c._phase_mix=float(loaded_dict.get('phase_mix',0.))
        if load_optimizer:
            # 恢复Adam的m/v等状态与参数组设置；参数对象仍是已有网络里的对象。
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
            self.current_learning_iteration=int(loaded_dict['iter'])
            alg=self.alg
            alg.learning_rate=float(alg.optimizer.param_groups[0]['lr'])
            steps={int(v['step'].item()) for v in alg.optimizer.state.values() if 'step' in v}
            assert steps=={self.current_learning_iteration*20},steps
            assert alg.rescore_interval==100 and alg.amp_normalizer is not None
            weights=loaded_dict['expert_weights']
            assert weights.shape==alg.amp_data.weights.shape and torch.isfinite(weights).all()
            alg.amp_data.weights.copy_(weights)
            alg.rescore_ptr=int(loaded_dict['rescore_ptr'])
            print('BALL_RESUME',self.current_learning_iteration,steps,alg.learning_rate,alg.rescore_ptr,alg.amp_data.weights.numel(),flush=True)
        # 返回保存时附加的infos。注意上面的轮次恢复语句在原源码被注释，当前不会自动恢复iteration计数。
        return loaded_dict['infos']

    # 【函数总览 get_inference_policy】返回用于部署/测试选动作的方法，不在此处执行动作或更新参数。
    def get_inference_policy(self, device=None):
        # .eval是标准PyTorch评估模式，不等于关闭所有求导；是否无梯度还取决于调用方上下文。
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        # 调用方指定目标设备时，把网络放到该设备。
        if device is not None:
            # 迁移网络参数，不重新训练。
            self.alg.actor_critic.to(device)
        # 返回绑定方法本身（没有括号）；调用方以后以policy(obs)执行。普通实现act_inference输出均值，不随机采样。
        return self.alg.actor_critic.act_inference
