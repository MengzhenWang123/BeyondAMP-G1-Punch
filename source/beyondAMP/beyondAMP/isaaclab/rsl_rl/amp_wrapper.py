# 【中文学习注释｜服务器原文件】
# AMP环境适配层，连接 Isaac Lab 与训练 runner；提供AMP观测、专家数据对象以及AMP采样需要的七项step结果。
# wrapper类似C++装饰器：内部保存原环境引用，把调用转发进去并整理返回值，不复制仿真世界。
# 讲解按代码段组织；新增注释不参与执行。
import torch
from .vecenv_wrapper import RslRlVecEnvWrapper
from beyondAMP.motion.motion_dataset import MotionDataset
from beyondAMP.motion.weighted_motion_dataset import WeightedMotionDataset

# 【类总览 AMPEnvWrapper】在基础向量环境适配器上增加AMP接口与专家数据。
class AMPEnvWrapper(RslRlVecEnvWrapper):
    # 【函数总览 AMPEnvWrapper.__init__】输入原环境、可选动作限幅、专家数据配置/对象；初始化包装器并挂接专家数据。
    def __init__(self, env, clip_actions = None, *, motion_dataset=None):
        # 父类获取环境数量/观测维数并执行初次reset；此时本子类尚未把motion_dataset挂到环境。
        super().__init__(env, clip_actions)
        self.rewards_shape = self.unwrapped.reward_manager._step_reward.shape[-1]
        # 如果传入已经构造好的 MotionDataset 就直接引用；None保持None；其他输入被当作数据配置创建WeightedMotionDataset。
        if isinstance(motion_dataset, MotionDataset) or motion_dataset is None:
            self.motion_dataset = motion_dataset
        else:
            self.motion_dataset = WeightedMotionDataset(motion_dataset, env.unwrapped, env.unwrapped.device)
            
        # 把同一个专家数据对象挂到裸环境上，重置事件可通过env.motion_dataset访问；不是拷贝专家文件。
        self.unwrapped.motion_dataset = self.motion_dataset
    
    # 【函数总览 AMPEnvWrapper.get_observations】重算环境观测并只返回policy组，供actor读取。
    def get_observations(self) -> tuple[torch.Tensor, dict]:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        # 实际只返回policy数字数组；函数的tuple类型注解与本行实际返回不一致，应以return为准。
        return obs_dict["policy"]
    
    # 【函数总览 AMPEnvWrapper.get_amp_observations】重算观测并只返回amp组，供判别器读取。
    def get_amp_observations(self) -> tuple[torch.Tensor, dict]:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        # 返回单帧AMP特征[N,F]，不是判别器的两帧拼接输入，也不是关节控制动作。
        return obs_dict["amp"]
    
    # 【函数总览 AMPEnvWrapper.step】执行一个控制步；按not_amp开关提供普通播放或AMP训练返回接口。
    def step(self, actions, *, not_amp=True, **kwargs):
        # 默认not_amp=True走父类四项接口；AMP runner显式传False才走下面七项接口。
        if not_amp:
            return super().step(actions, **kwargs)
        # clip actions
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        # record step information
        # 【一步仿真】传入动作[N,A]，底层执行物理推进/奖励/终止/可能的自动重置，再返回观测字典。
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        # compute dones for compatibility with RSL-RL
        # terminated是真正终止；truncated是时间截断；逐环境取或得到done。
        dones = (terminated | truncated).to(dtype=torch.long)
        # move extra observations to the extras dict
        # 按组取policy、critic、amp并限幅；缺critic/amp时回退到policy，维数及语义仍需与配置对应。
        obs = obs_dict["policy"].clamp(-500, 500)
        privileged_obs = obs_dict.get("critic", obs).clamp(-500, 500)
        # 变量名叫terminal_amp_states，但来自底层step返回的obs_dict；自动reset环境可能已是重置观测，不能保证是真终止前特征。
        terminal_amp_states = obs_dict.get("amp", obs).clamp(-500, 500)
        extras["observations"] = obs_dict
        # reset_env_ids只包含done环境编号；下面只把这些行的AMP数据传回runner以尝试处理结束边界。
        reset_env_ids = torch.where(dones)[0]
        # extras["terminated"] = terminated
        # move time out information to the extras dict
        # this is only needed for infinite horizon tasks
        if not self.unwrapped.cfg.is_finite_horizon:
            # 无限时域任务把时间截断标记写infos，AMPPPO据此给存入奖励加价值补偿。
            extras["time_outs"] = truncated

        # return the step information
        # 七项顺序：actor观测、critic观测、任务奖励、done、额外信息、结束环境编号、这些环境的AMP行。
        return obs, privileged_obs, rew, dones, extras, reset_env_ids, terminal_amp_states[reset_env_ids]
    
    # 【函数总览 AMPEnvWrapper.dof_pos_limits】property，读取关节限位数组；访问时使用env.dof_pos_limits。
    @property
    def dof_pos_limits(self)->torch.Tensor:
        # 返回机器人关节位置限制；runner用关节范围和配置系数构造可选动作标准差下限。
        return self.unwrapped.scene["robot"].data.joint_pos_limits