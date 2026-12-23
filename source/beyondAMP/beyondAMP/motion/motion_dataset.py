# 【中文学习注释｜服务器原文件】
# 专家数据读取与相邻帧采样。npz内是离线记录的关节角/速度、身体位置/朝向/速度，不是训练时逐步调用的老师策略。
# M=所有文件总帧数，J=关节数，K=选中身体数，B=本次抽样数量，F=拼好的单帧特征维数。
# 关键路径：load_motions → 建合法相邻帧索引 → sample_batch → build_transition → yield两帧特征。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

import os
import numpy as np
import torch
from typing import Sequence, List, Union
from dataclasses import MISSING

# 优先用Isaac Lab的configclass；没有该依赖时用下方dataclass兼容实现，供其他仿真后端复用。
try:
    from isaaclab.utils import configclass
except ImportError:
    # Fallback for backends (e.g. mjlab) that don't depend on IsaacLab.
    # IsaacLab's configclass lets fields default to the MISSING sentinel and
    # still come after fields with concrete defaults; stdlib dataclass forbids
    # that. We rewrite ``= MISSING`` as ``field(default_factory=lambda: MISSING)``
    # so dataclass sees a default (and ``field(default=MISSING)`` itself means
    # "no default", so we have to use the factory route).
    from dataclasses import dataclass as _dataclass, field as _field

    # 【函数总览 _missing_factory】兼容dataclass所需的默认值工厂，每次返回MISSING哨兵。
    def _missing_factory():
        return MISSING

    # 【函数总览 configclass】兼容装饰器，处理MISSING字段后调用标准dataclass。
    def configclass(cls):  # type: ignore[no-redef]
        for name, value in list(cls.__dict__.items()):
            # MISSING是未提供配置的哨兵；改为default_factory只是让dataclass接受字段默认顺序，不读取数据。
            if value is MISSING:
                setattr(cls, name, _field(default_factory=_missing_factory))
        return _dataclass(cls)

from .utils.math import quat_apply_inverse, quat_conjugate, quat_apply
from .motion_transition import MotionTransition

# 【类总览 MotionDataset】保存离线专家帧，并提供不跨动作文件边界的相邻帧对。
class MotionDataset:
    """
    Load multiple motion files and build (s_t, s_{t+1}) transitions.
    Efficient contiguous tensors + pre-built index mapping.
    """

    # 【函数总览 MotionDataset.__init__】输入配置、环境和设备；解析身体/锚点编号，加载文件并统计特征维数。
    def __init__(
        self, 
        cfg: MotionDatasetCfg,
        env,
        device: str = "cpu",
        ):
        # 保存配置、环境和设备引用；同名参数必须由wrapper创建数据集时传来，类型从调用位置和使用方式一起判断。
        self.cfg = cfg
        self.env = env
        self.device = device
        self.robot = env.scene[cfg.asset_name]
        self.motion_files = cfg.motion_files
        self.observation_terms = cfg.amp_obs_terms
        
        body_names = cfg.body_names
        # 按配置的body_names到当前机器人查身体编号；数据文件的身体排列也必须与该编号约定一致。
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(body_names, preserve_order=True)[0], dtype=torch.long, device=device
        )

        anchor_name = cfg.anchor_name
        self.anchor_index = torch.tensor(
            self.robot.find_bodies(anchor_name, preserve_order=True)[0], dtype=torch.long, device=device
        )
        
        # 构造器这里就读专家文件并算维数；不是像PPO.storage那样先仅分配等待在线采样。
        self.load_motions()
        self.init_observation_dims()

    # 【函数总览 MotionDataset.load_motions】读取所有npz并沿时间拼表，记录fps和合法相邻帧映射。
    def load_motions(self):
        # Storage lists (later concatenated)
        # 【先分文件收集】列表装每个npz的数组；for结束后再沿时间轴合成大表。
        joint_pos_list = []
        joint_vel_list = []
        body_pos_w_list = []
        body_quat_w_list = []
        body_lin_vel_w_list = []
        body_ang_vel_w_list = []
        fps_list = []
        traj_lengths = []

        # Load all motion files
        for f in self.motion_files:
            assert os.path.isfile(f), f"Invalid motion file: {f}"
            # np.load按键读取文件；fps是记录频率，joint_pos通常[M_i,J]，身体位置[M_i,身体数,3]。
            data = np.load(f)

            # 只记录fps，没有在此自动重采样到仿真控制频率；相邻帧的物理时间间隔仍取决于数据文件。
            fps_list.append(float(data["fps"]))
            traj_len = data["joint_pos"].shape[0]
            traj_lengths.append(traj_len)

            # 把NumPy数组转float32张量；关节值直接读取，没有在此减默认角，因此需核对仿真joint_pos_rel零点。
            joint_pos_list.append(torch.tensor(data["joint_pos"], dtype=torch.float32))
            joint_vel_list.append(torch.tensor(data["joint_vel"], dtype=torch.float32))
            body_pos_w_list.append(torch.tensor(data["body_pos_w"], dtype=torch.float32))
            body_quat_w_list.append(torch.tensor(data["body_quat_w"], dtype=torch.float32))
            body_lin_vel_w_list.append(torch.tensor(data["body_lin_vel_w"], dtype=torch.float32))
            body_ang_vel_w_list.append(torch.tensor(data["body_ang_vel_w"], dtype=torch.float32))

        # Concatenate all trajectories into single big tensors
        # 【合并大表】cat(dim=0)拼时间行，随后to(device)移到指定计算设备；不把不同身体拼成新时间。
        self.joint_pos      = torch.cat(joint_pos_list, dim=0).to(self.device)
        self.joint_vel      = torch.cat(joint_vel_list, dim=0).to(self.device)
        self.body_pos_w_all      = torch.cat(body_pos_w_list, dim=0).to(self.device)
        self.body_quat_w_all     = torch.cat(body_quat_w_list, dim=0).to(self.device)
        self.body_lin_vel_w_all  = torch.cat(body_lin_vel_w_list, dim=0).to(self.device)
        self.body_ang_vel_w_all  = torch.cat(body_ang_vel_w_list, dim=0).to(self.device)

        # total_dataset_size是帧数；合法相邻对通常是Σ(每片段帧数-1)，不是总帧数。
        self.total_dataset_size = sum(traj_lengths)

        # Keep per-trajectory FPS if needed
        self.fps_list = fps_list

        # Build transition index list: (global_index_t, global_index_t+1)
        # 用每段长度建立相邻索引；不允许前一动作文件最后帧接到后一文件首帧。
        # traj_lengths只在此作为局部变量使用，当前类没有保存self._traj_lengths。
        self.index_t, self.index_tp1 = self._build_transition_indices(traj_lengths, self.device)

    # ----------------------- Property API -----------------------
    
    # 【函数总览 MotionDataset.subtract_flaten】选择配置的关键身体并展平；没有做subtract运算。
    def subtract_flaten(self, target: torch.Tensor):
        # 虽名subtract_flaten，这里只选择身体并展平，没有做数值相减。
        target = target[:, self.body_indexes]
        return target.reshape(self.total_dataset_size, -1)
    
    # 【函数总览 MotionDataset.body_pos_w】按关键身体选世界位置，输出[M,3K]。
    @property
    def body_pos_w(self):
        # 取K个身体的位置并展平；property访问ds.body_pos_w时即时计算，类定义时并无这些实测数字。
        return self.body_pos_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)
    # 【函数总览 MotionDataset.body_quat_w】按关键身体选世界朝向，输出[M,4K]。
    @property
    def body_quat_w(self):
        return self.body_quat_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)
    # 【函数总览 MotionDataset.body_lin_vel_w】按关键身体选世界线速度，输出[M,3K]。
    @property
    def body_lin_vel_w(self):
        return self.body_lin_vel_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)
    # 【函数总览 MotionDataset.body_ang_vel_w】按关键身体选世界角速度，输出[M,3K]。
    @property
    def body_ang_vel_w(self):
        return self.body_ang_vel_w_all[:, self.body_indexes].reshape(self.total_dataset_size, -1)
    
    # 【函数总览 MotionDataset.body_pos_b】意图返回锚点系身体位置；注意下面未定义属性和广播接口核查点。
    @property
    def body_pos_b(self):
        """
        body positions expressed in anchor-local frame.
        Output: (N, num_bodies * 3)
        """
        # (N, B, 3)
        pos_w = self.body_pos_w_all[:, self.body_indexes]  

        # (N, 1, 3)
        # 【可选分支核查】当前类未定义self._anchor_pos/_anchor_quat；本地坐标属性不能据注释认定可直接运行。
        anchor_pos = self._anchor_pos.unsqueeze(1)
        anchor_quat = self._anchor_quat.unsqueeze(1)

        # translate then rotate into anchor frame
        # 局部位置意图：先减锚点位置，再按锚点朝向逆旋转；还需保证数学函数支持输入的广播形状。
        rel = pos_w - anchor_pos                           # world-space relative
        rel_local = quat_apply_inverse(anchor_quat, rel)   # world → anchor

        return rel_local.reshape(self.total_dataset_size, -1)

    # 【函数总览 MotionDataset.body_quat_b】意图返回相对朝向；当前实现含四元数/向量接口不匹配，见下方说明。
    @property
    def body_quat_b(self):
        """
        body orientations expressed in anchor-local frame.
        q_local = q_anchor^{-1} ⊗ q_body
        Output: (N, num_bodies * 4)
        """
        q_body = self.body_quat_w_all[:, self.body_indexes]             # (N, B, 4)
        q_anchor = self._anchor_quat.unsqueeze(1)                       # (N, 1, 4)

        q_anchor_inv = quat_conjugate(q_anchor)                         # IsaacLab: unit quats → inverse = conjugate
        # 【实现核查】导入的quat_apply旋转的是3维向量，这里q_body最后维为4；不能把此行说成已正确实现四元数乘法。
        q_rel = quat_apply(q_anchor_inv, q_body)                        # broadcast quaternion multiply

        return q_rel.reshape(self.total_dataset_size, -1)

    # 【函数总览 MotionDataset.body_lin_vel_b】意图返回锚点系相对线速度；当前依赖_anchor_quat。
    @property
    def body_lin_vel_b(self):
        """
        body linear velocities in anchor-local frame.
        v_rel_local = R(q_anchor)^T (v_body - v_anchor)
        """
        v_body = self.body_lin_vel_w_all[:, self.body_indexes]          # (N, B, 3)
        # 局部相对线速度意图：身体世界速度-锚点世界速度，再转到锚点方向；当前仍依赖未定义_anchor_quat。
        v_anchor = self.anchor_lin_vel_w.unsqueeze(1)                   # (N, 1, 3)

        rel = v_body - v_anchor                                         # world frame
        rel_local = quat_apply_inverse(self._anchor_quat.unsqueeze(1), rel)

        return rel_local.reshape(self.total_dataset_size, -1)

    # 【函数总览 MotionDataset.body_ang_vel_b】意图返回锚点系相对角速度；当前依赖_anchor_quat。
    @property
    def body_ang_vel_b(self):
        """
        body angular velocities in anchor-local frame.
        ω_rel_local = R(q_anchor)^T (ω_body - ω_anchor)
        """
        w_body = self.body_ang_vel_w_all[:, self.body_indexes]          # (N, B, 3)
        w_anchor = self.anchor_ang_vel_w.unsqueeze(1)                   # (N, 1, 3)

        rel = w_body - w_anchor
        rel_local = quat_apply_inverse(self._anchor_quat.unsqueeze(1), rel)

        return rel_local.reshape(self.total_dataset_size, -1)

    
    # 【函数总览 MotionDataset.anchor_height】从锚点位置取z列。
    @property
    def anchor_height(self):
        # 锚点位置最后一列作为高度；只有配置恰好一个锚点时才自然对应它的z坐标。
        return self.anchor_pos_w[:, -1]
    
    # 【函数总览 MotionDataset.anchor_pos_w】取锚点世界位置。
    @property
    def anchor_pos_w(self):
        # anchor_index从锚点名解析，输出通常[M,3]；四元数对应[M,4]，速度对应[M,3]。
        return self.body_pos_w_all[:, self.anchor_index].reshape(self.total_dataset_size, -1)
    # 【函数总览 MotionDataset.anchor_quat_w】取锚点世界朝向。
    @property
    def anchor_quat_w(self):
        return self.body_quat_w_all[:, self.anchor_index].reshape(self.total_dataset_size, -1)
    # 【函数总览 MotionDataset.anchor_lin_vel_w】取锚点世界线速度。
    @property
    def anchor_lin_vel_w(self):
        return self.body_lin_vel_w_all[:, self.anchor_index].reshape(self.total_dataset_size, -1)
    # 【函数总览 MotionDataset.anchor_ang_vel_w】取锚点世界角速度。
    @property
    def anchor_ang_vel_w(self):
        return self.body_ang_vel_w_all[:, self.anchor_index].reshape(self.total_dataset_size, -1)
        
    # 【函数总览 MotionDataset.base_lin_vel】将锚点线速度转到锚点自身朝向坐标系。
    @property
    def base_lin_vel(self):
        """
        Base (anchor) linear velocity expressed in base frame.
        Shape: (N, 3)
        """
        v_w = self.anchor_lin_vel_w                       # (N, 3)
        q_w = self.anchor_quat_w                          # (N, 4)

        # 将世界速度用锚点姿态逆旋转到基座坐标；不减锚点速度，因为本身就要描述基座运动。
        v_b = quat_apply_inverse(q_w, v_w)                # world → base
        return v_b

    # 【函数总览 MotionDataset.base_ang_vel】将锚点角速度转到自身朝向坐标系。
    @property
    def base_ang_vel(self):
        """
        Base (anchor) angular velocity expressed in base frame.
        Shape: (N, 3)
        """
        w_w = self.anchor_ang_vel_w                       # (N, 3)
        q_w = self.anchor_quat_w                          # (N, 4)

        w_b = quat_apply_inverse(q_w, w_w)                # world → base
        return w_b


    # ----------------------- Transition index builder -----------------------

    # 【函数总览 MotionDataset.observation_dim_cast】输入特征名，返回该项最后一维长度；未知名字报错。
    def observation_dim_cast(self, name)->int:
        # shape_cast_table = {
        #     "displacement": self.body_indexes.shape[-1]
        # }
        # 按特征名动态读取同名数组/property；shape[-1]得到每帧该特征列数。
        if hasattr(self, name):
            obs_term: torch.Tensor = getattr(self, name)
            assert isinstance(obs_term, torch.Tensor), f"invalid observation name: {name} for get dim"
            return obs_term.shape[-1]
        else:
            raise NotImplementedError(f"Failed for term: {name}")

    # 【函数总览 MotionDataset.init_observation_dims】按amp_obs_terms顺序统计各项及总特征数。
    def init_observation_dims(self):
        # 【维数】例如joint_pos29、joint_vel29，observation_dims=[29,29]，observation_dim=58。
        observation_dims = []
        for obs_term in self.observation_terms:
            # observation_terms.append(obs_term)
            observation_dims.append(self.observation_dim_cast(obs_term))
        self.observation_dim = sum(observation_dims)
        self.observation_dims = observation_dims

    # ----------------------- Transition index builder -----------------------

    # 【函数总览 MotionDataset._build_transition_indices】输入每个动作文件的帧数；输出合法相邻帧的两个全局索引表。
    def _build_transition_indices(self, traj_lengths: List[int], device: str):
        """
        Build valid (t, t+1) pairs without crossing trajectory boundaries.
        """
        idx_t = []
        idx_tp1 = []

        # 【不跨片段配对】例两段长度3、2：合法对(0,1),(1,2),(3,4)；(2,3)跨文件，被排除。
        offset = 0
        for L in traj_lengths:
            if L < 2:
                offset += L
                continue
            # arange右端不含；长度L产生L-1个t，再以t+1获得下一帧索引。
            t = torch.arange(offset, offset + L - 1)
            idx_t.append(t)
            idx_tp1.append(t + 1)
            offset += L

        idx_t = torch.cat(idx_t).to(device)
        idx_tp1 = torch.cat(idx_tp1).to(device)
        return idx_t, idx_tp1

    # ----------------------- Batch Sampling API -----------------------

    # 【函数总览 MotionDataset.sample_batch】输入本批转移数量B；返回两组帧索引，每组[B]。
    def sample_batch(self, batch_size: int):
        """
        Sample a batch of transitions:
            s_t → s_{t+1}

        Returns dict:
            {
                "joint_pos_t": ...,
                "joint_pos_tp1": ...,
                ...
            }
        """
        # 【实际返回】均匀抽的是合法“转移对”的编号，再映射成全局帧索引；返回(t,tp1)，不是原docstring写的dict。
        idx = torch.randint(0, len(self.index_t), (batch_size,), device=self.device)
        t = self.index_t[idx]
        tp1 = self.index_tp1[idx]
        return t, tp1

    # 【函数总览 MotionDataset.feed_forward_generator】生成指定数量的小批，每次yield前后两帧特征数组。
    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        for idx in range(0, num_mini_batch):
            # 生成器每次恢复执行都再抽一批索引；build_transition才把索引换成实际特征数字。
            t, tp1 = self.sample_batch(mini_batch_size)
            res_t, res_tp1 = self.build_transition(t, tp1)
            # yield交出两个[B,F]数组并暂停；下次next才继续循环，不是一次返回全部小批。
            yield res_t, res_tp1
            
    # 【函数总览 MotionDataset.build_transition】输入两组帧索引，按配置列顺序拼出两个[B,F]专家特征数组。
    def build_transition(self, t, tp1):
        res_t, res_tp1 = [], []
        for term in self.observation_terms:
            # 按同一个term和两组对应行号取前/后帧；例如先取两帧关节角，再取两帧关节速度。
            _t, _tp1 = getattr(self, term)[t], getattr(self, term)[tp1]
            res_t.append(_t); res_tp1.append(_tp1)
        # cat(dim=-1)拼特征列：[B,29]+[B,29]→[B,58]；返回两帧，判别器使用时还要再拼成[B,116]。
        res_t, res_tp1 = torch.cat(res_t, dim=-1), torch.cat(res_tp1, dim=-1)
        return res_t, res_tp1
        

# 【类总览 MotionDatasetCfg】数据路径、身体选择和特征名配置；MISSING字段需要任务配置填入。
@configclass
class MotionDatasetCfg:
    # class_type是配置的构造类字段；本Isaac AMPWrapper实际硬编码WeightedMotionDataset，不能只凭本字段判断实例类型。
    class_type          : type[MotionDataset] = MotionDataset
    asset_name          : str = "robot"
    motion_files        : List[str] = MISSING
    body_names          : List[str] = MISSING
    amp_obs_terms       : List[str] = MISSING
    anchor_name         : str = MISSING
