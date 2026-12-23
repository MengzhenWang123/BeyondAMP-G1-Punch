# 【中文学习注释｜服务器原文件】
# 带权专家数据采样：保留MotionDataset的帧表，只改变抽中某个合法相邻对的频率。
# 与PPO ratio不同：本文件weights是专家样本抽取概率权重，不是新旧策略动作密度比。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

import torch
from typing import List, Literal

from .motion_dataset import MotionDataset, MotionDatasetCfg, configclass

# 【类总览 WeightedMotionDataset】在合法转移索引上增加加权随机抽样。
class WeightedMotionDataset(MotionDataset):
    """
    Extend MotionDataset with weighted sampling on transition pairs (t, t+1).
    """

    # 【函数总览 WeightedMotionDataset.__init__】加载父类数据，再初始化/归一化每个合法转移的权重。
    def __init__(
        self,
        cfg: MotionDatasetCfg,
        env,
        device="cpu",
        traj_weights: List[float] | None = None,
        transition_weights: torch.Tensor | None = None,
    ):
        # 父类先加载全部帧和合法转移索引；本层给每个合法转移建立一个权重。
        super().__init__(cfg, env, device)
        num_transitions = len(self.index_t)
        if transition_weights is not None:
            assert transition_weights.shape[0] == num_transitions
            # 提供转移权重就复制到当前设备；不提供则全1，归一化后各对等概率。
            self.weights = transition_weights.to(device).clone()
        else:
            self.weights = torch.ones(len(self.index_t)).to(device)

        # traj_weights这里只保存；构造器没有调用_build_transition_weights_from_traj，因此传片段权重不等于已经生效。
        self._traj_weights = traj_weights
        self.norm_weights()

    # ---------------------------------------------------------
    # Normalization
    # ---------------------------------------------------------
    # 【函数总览 WeightedMotionDataset.norm_weights】把所有转移权重缩放至和约1。
    def norm_weights(self):
        # 例原权重[1,3]→约[0.25,0.75]；加1e-9防除零，不负责修复负权重或NaN。
        self.weights = self.weights / (self.weights.sum() + 1e-9)

    # 【函数总览 WeightedMotionDataset.update_weights】输入一整张转移权重表；按sum/mean/replace分支修改后归一化。
    def update_weights(self, weights: torch.Tensor, method: Literal["sum", "mean", "replace"]="sum", inplace=True):
        # sum和mean当前都执行旧权重+新权重再归一化；mean未实现单独的平均公式，inplace参数也未被读取。
        if method in ["sum", "mean"]:
            self.weights += weights
            self.norm_weights()
        elif method == "replace":
            # replace用新数字覆盖同一数组，再归一化；copy_与self.weights=weights的引用绑定不同。
            self.weights.copy_(weights.to(self.device))
            self.norm_weights()
        else:
            raise NotImplementedError(f"Method: {method} not implemented.")

    # ------------------------------------------------------------------
    # Build from trajectory-level weights
    # ------------------------------------------------------------------
    # 【函数总览 WeightedMotionDataset._build_transition_weights_from_traj】可选工具，意图将每片段权重复制到其L-1个合法转移；当前依赖未保存的长度属性。
    def _build_transition_weights_from_traj(self, traj_weights):
        """
        Convert trajectory-level weights to transition-level weights.

        Params:
            traj_weights (List[float] or None)

        Returns:
            Tensor of shape (#transitions,)
        """
        if traj_weights is None:
            return torch.ones(len(self.index_t))

        traj_weights = torch.tensor(traj_weights, dtype=torch.float32)

        weights = []
        # 此辅助函数需要self._traj_lengths，但所示基类没有设置它；主构造路径也没有调用本辅助函数。
        for w, L in zip(traj_weights, self._traj_lengths):
            if L >= 2:
                # L frames → L-1 transitions
                weights.append(torch.full((L - 1,), float(w)))

        return torch.cat(weights, dim=0)

    # ---------------------------------------------------------
    # Sampling
    # ---------------------------------------------------------
    # 【函数总览 WeightedMotionDataset.sample_batch】按权重抽合法转移，返回全局帧索引(t,tp1)。
    def sample_batch(self, batch_size: int, replacement = True):
        # multinomial按weights抽“合法转移行号”；replacement=True允许同一专家转移在一批里重复出现。
        idx = torch.multinomial(self.weights, batch_size, replacement=replacement)
        # 把抽样行号同时映射到前帧和后帧，保持配对，不会各自独立抽两帧。
        t   = self.index_t[idx]
        tp1 = self.index_tp1[idx]
        return t, tp1


# 【类总览 WeightedMotionDatasetCfg】声明加权数据集类型；实际构造路径还需检查wrapper。
@configclass
class WeightedMotionDatasetCfg(MotionDatasetCfg):
    class_type: type[WeightedMotionDataset] = WeightedMotionDataset
