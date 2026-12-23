# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# 【中文学习注释｜服务器原文件】
# 基础接口转换：把Gym五项step结果整理成训练库接口；AMPEnvWrapper继承本类。
# unwrapped一路访问最内层真实环境；本文件的属性多为转发，不新建机器人或网络。
# 讲解按代码段组织；新增注释不参与执行。
import gymnasium as gym
import torch

from rsl_rl_amp.env import VecEnv
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv


# 【类总览 RslRlVecEnvWrapper】向量环境适配器；N个环境一起step，返回按环境排列的数组。
class RslRlVecEnvWrapper(VecEnv):
    """Wraps around Isaac Lab environment for RSL-RL library

    To use asymmetric actor-critic, the environment instance must have the attributes :attr:`num_privileged_obs` (int).
    This is used by the learning agent to allocate buffers in the trajectory memory. Additionally, the returned
    observations should have the key "critic" which corresponds to the privileged observations. Since this is
    optional for some environments, the wrapper checks if these attributes exist. If they don't then the wrapper
    defaults to zero as number of privileged observations.

    .. caution::

        This class must be the last wrapper in the wrapper chain. This is because the wrapper does not follow
        the :class:`gym.Wrapper` interface. Any subsequent wrappers will need to be modified to work with this
        wrapper.

    Reference:
        https://github.com/leggedrobotics/rsl_rl/blob/master/rsl_rl/env/vec_env.py
    """

    # 【函数总览 RslRlVecEnvWrapper.__init__】检查环境类型、查询维数和设备、设置动作空间，然后初次reset。
    def __init__(self, env: ManagerBasedRLEnv | DirectRLEnv, clip_actions: float | None = None, **kwargs):
        """Initializes the wrapper.

        Note:
            The wrapper calls :meth:`reset` at the start since the RSL-RL runner does not call reset.

        Args:
            env: The environment to wrap around.
            clip_actions: The clipping value for actions. If ``None``, then no clipping is done.

        Raises:
            ValueError: When the environment is not an instance of :class:`ManagerBasedRLEnv` or :class:`DirectRLEnv`.
        """
        # check that input is valid
        # 检查裸环境属于支持的类型；ManagerBasedRLEnv通过配置管理器计算观测/奖励，DirectRLEnv由子类直接实现。
        if not isinstance(env.unwrapped, ManagerBasedRLEnv) and not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(
                "The environment must be inherited from ManagerBasedRLEnv or DirectRLEnv. Environment type:"
                f" {type(env)}"
            )
        # initialize the wrapper
        # 保存已有环境引用和限幅阈值；self.env=env相当于保存指向对象的引用，不复制环境。
        self.env = env
        self.clip_actions = clip_actions

        # store information required by wrapper
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length

        # obtain dimensions of the environment
        # 【维数查询】从action_manager和observation_manager取维数；缺管理器时从Gym空间推导。
        if hasattr(self.unwrapped, "action_manager"):
            self.num_actions = self.unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)
        if hasattr(self.unwrapped, "observation_manager"):
            self.num_obs = self.unwrapped.observation_manager.group_obs_dim["policy"][0]
        else:
            self.num_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["policy"])
        # -- privileged observations
        if (
            hasattr(self.unwrapped, "observation_manager")
            and "critic" in self.unwrapped.observation_manager.group_obs_dim
        ):
            # critic组存在时记录其特征数；不存在时记0。本层0/None的约定要和runner回退条件一起看。
            self.num_privileged_obs = self.unwrapped.observation_manager.group_obs_dim["critic"][0]
        elif hasattr(self.unwrapped, "num_states") and "critic" in self.unwrapped.single_observation_space:
            self.num_privileged_obs = gym.spaces.flatdim(self.unwrapped.single_observation_space["critic"])
        else:
            self.num_privileged_obs = 0

        # modify the action space to the clip range
        self._modify_action_space()

        # reset at the start since the RSL-RL runner does not call reset
        # 首次reset让环境有可读取状态；reset结束单次尝试并开始新回合，不等于PPO更新。
        self.env.reset()

    # 【函数总览 RslRlVecEnvWrapper.__str__】返回包装器和内部环境的显示文字，不改变环境。
    def __str__(self):
        """Returns the wrapper name and the :attr:`env` representation string."""
        return f"<{type(self).__name__}{self.env}>"

    # 【函数总览 RslRlVecEnvWrapper.__repr__】复用__str__的调试显示。
    def __repr__(self):
        """Returns the string representation of the wrapper."""
        return str(self)

    """
    Properties -- Gym.Wrapper
    """

    # 【函数总览 RslRlVecEnvWrapper.cfg】转发裸环境配置对象。
    @property
    def cfg(self) -> object:
        """Returns the configuration class instance of the environment."""
        return self.unwrapped.cfg

    # 【函数总览 RslRlVecEnvWrapper.render_mode】转发渲染模式设置。
    @property
    def render_mode(self) -> str | None:
        """Returns the :attr:`Env` :attr:`render_mode`."""
        return self.env.render_mode

    # 【函数总览 RslRlVecEnvWrapper.observation_space】转发观测空间定义；空间是维数/范围说明，不是实时观测值。
    @property
    def observation_space(self) -> gym.Space:
        """Returns the :attr:`Env` :attr:`observation_space`."""
        return self.env.observation_space

    # 【函数总览 RslRlVecEnvWrapper.action_space】转发动作空间定义。
    @property
    def action_space(self) -> gym.Space:
        """Returns the :attr:`Env` :attr:`action_space`."""
        return self.env.action_space

    # 【函数总览 RslRlVecEnvWrapper.class_name】类方法，返回类名字符串，无需创建实例。
    @classmethod
    def class_name(cls) -> str:
        """Returns the class name of the wrapper."""
        return cls.__name__

    # 【函数总览 RslRlVecEnvWrapper.unwrapped】逐层解包装，取得真实仿真环境。
    @property
    def unwrapped(self) -> ManagerBasedRLEnv | DirectRLEnv:
        """Returns the base environment of the wrapper.

        This will be the bare :class:`gymnasium.Env` environment, underneath all layers of wrappers.
        """
        return self.env.unwrapped

    """
    Properties
    """

    # 【函数总览 RslRlVecEnvWrapper.get_observations】重算观测，返回policy与完整观测字典。
    def get_observations(self) -> tuple[torch.Tensor, dict]:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        # 基础方法返回(policy,额外字典)两项；AMP子类覆盖后只返policy，调用者应看实际使用的类。
        return obs_dict["policy"], {"observations": obs_dict}

    # 【函数总览 RslRlVecEnvWrapper.get_privileged_observations】读取critic组，供价值网络使用。
    def get_privileged_observations(self) -> tuple[torch.Tensor, None]:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        # 返回critic组；注解写tuple但实际是张量。是否存在该组由环境配置决定。
        return obs_dict["critic"]

    # 【函数总览 RslRlVecEnvWrapper.episode_length_buf】回合步数表的property/setter；每个环境有自己的计数。
    @property
    def episode_length_buf(self) -> torch.Tensor:
        """The episode length buffer."""
        return self.unwrapped.episode_length_buf

    # 【函数总览 RslRlVecEnvWrapper.episode_length_buf】回合步数表的property/setter；每个环境有自己的计数。
    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        """Set the episode length buffer.

        Note:
            This is needed to perform random initialization of episode lengths in RSL-RL.
        """
        # setter把赋值转发到真实环境的回合长度表；用于错开并行环境的时间截断时刻。
        self.unwrapped.episode_length_buf = value

    """
    Operations - MDP
    """

    # 【函数总览 RslRlVecEnvWrapper.seed】转发随机种子设置。
    def seed(self, seed: int = -1) -> int:  # noqa: D102
        return self.unwrapped.seed(seed)

    # 【函数总览 RslRlVecEnvWrapper.reset】重置底层环境并整理观测返回接口。
    def reset(self) -> tuple[torch.Tensor, dict]:  # noqa: D102
        # reset the environment
        # 底层reset返回观测字典，本层取policy并保留整个字典供其他使用。
        obs_dict, _ = self.env.reset()
        # return observations
        return obs_dict["policy"], {"observations": obs_dict}

    # 【函数总览 RslRlVecEnvWrapper.step】执行动作并把五项Gym接口转换成四项训练接口。
    def step(self, actions: torch.Tensor, *, use_old=False, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # clip actions
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        # record step information
        # 【执行控制步】底层推进仿真；终止和时间截断合成done，再把完整观测放入extras。
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        # compute dones for compatibility with RSL-RL
        dones = (terminated | truncated).to(dtype=torch.long)
        # move extra observations to the extras dict
        obs = obs_dict["policy"]
        extras["observations"] = obs_dict
        # extras["terminated"] = terminated
        # move time out information to the extras dict
        # this is only needed for infinite horizon tasks
        if not self.unwrapped.cfg.is_finite_horizon:
            # 时间截断不同于摔倒；无限时域时把此标志交给PPO做尾部价值补偿。
            extras["time_outs"] = truncated

        # return the step information
        return obs, rew, dones, extras

    # 【函数总览 RslRlVecEnvWrapper.close】转发关闭，清理环境资源。
    def close(self):  # noqa: D102
        return self.env.close()

    """
    Helper functions
    """

    # 【函数总览 RslRlVecEnvWrapper._modify_action_space】可选设置动作空间限幅，不执行动作或训练。
    def _modify_action_space(self):
        """Modifies the action space to the clip range."""
        if self.clip_actions is None:
            return

        # modify the action space to the clip range
        # note: this is only possible for the box action space. we need to change it in the future for other action spaces.
        # 修改声明的动作空间上下限；实际数值限幅仍在step的torch.clamp执行。
        self.env.unwrapped.single_action_space = gym.spaces.Box(
            low=-self.clip_actions, high=self.clip_actions, shape=(self.num_actions,)
        )
        self.env.unwrapped.action_space = gym.vector.utils.batch_space(
            self.env.unwrapped.single_action_space, self.num_envs
        )
