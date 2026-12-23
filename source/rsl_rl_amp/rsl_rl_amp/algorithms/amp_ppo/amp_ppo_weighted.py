# 【中文学习注释｜服务器原文件】
# 当前G1 Punch配置选择的算法子类。PPO/判别器损失仍在父类AMPPPO.update中，子类只增加专家采样权重更新。
# 权重更新改变以后更常抽哪段专家转移，不会直接修改老师动作数字。
# 讲解按代码段组织；新增注释不参与执行。
"""
AMPPPOWithWeightedDataset
---------------------------------------------------------------
An extension of AMPPPO that integrates discriminator-driven
importance weighting on expert transitions. Designed for AMP
(Adversarial Motion Priors) settings where sampling probability
over expert motion transitions can be dynamically adapted.

This implementation:
  • Computes transition-level scores from the discriminator.
  • Converts the scores into positive weights.
  • Updates the WeightedMotionDataset in-place.
  • Keeps the PPO/AMP update loop untouched (clean override).
"""

from __future__ import annotations
import torch
from torch.nn.functional import sigmoid

from beyondAMP.motion.weighted_motion_dataset import WeightedMotionDataset
from .amp_ppo import AMPPPO  # your original AMP+PPO algorithm


# 【类总览 AMPPPOWeighted】继承父类全部训练逻辑，并定期调整专家转移抽样分布。
class AMPPPOWeighted(AMPPPO):
    """
    AMPPPO extension with expert transition reweighting.
    After every PPO/AMP update, the discriminator signal is used
    to update sampling weights inside the expert dataset.

    Requirements:
      • self.amp_data must be a WeightedMotionDataset
        providing update_weights(new_weights: Tensor).
      • Discriminator takes concatenated (state, next_state).
    """
    amp_data: WeightedMotionDataset
    # 【函数总览 AMPPPOWeighted.__init__】先调用AMPPPO构造，再保存重评分间隔/权重系数和计数器。
    def __init__(
            self, *args, 
            weight_update_coef: float = 1.0, 
            rescore_interval: int = None,
            **kwargs
        ):
        """
        Args:
            weight_update_coef (float):
                Controls how sharply the discriminator score influences
                sampling weights. The mapping is:
                    w = exp(weight_update_coef * score)
        """
        # super().__init__把网络/优化器/缓冲区等交给父类构造；*args展开位置参数、**kwargs展开关键字参数。
        super().__init__(*args, **kwargs)
        self.weight_update_coef = weight_update_coef
        self.rescore_interval = rescore_interval
        self.rescore_size = None
        # TODO alow not full dataset update
        
        # 计数器从0开始；None表示禁用重评分，不等同于每步都评分。
        self.rescore_ptr = 0

    # ------------------------------------------------------------------
    # 【函数总览 AMPPPOWeighted._compute_transition_scores】无求导地对专家相邻帧评分；返回分数和两组帧索引。
    @torch.no_grad()
    def _compute_transition_scores(self) -> torch.Tensor:
        """
        Evaluate every expert transition using the discriminator.

        Returns:
            Tensor: shape [N_transitions],
                    each entry in [0, 1] (sigmoid(d)).
        """
        if self.rescore_size is None:
            # 默认rescore_size=None：取所有合法转移。此实现一次构造全量特征，不是自动分块推理。
            t, tp1 = self.amp_data.index_t, self.amp_data.index_tp1
        else:
            t, tp1 = self.amp_data.sample_batch(self.rescore_size, replacement=False)
        # 先拿到前后帧数字[B,F]；可选归一化后再按列拼成判别器输入[B,2F]。
        expert_state, expert_next_state = \
            self.amp_data.build_transition(t, tp1)

        # Optional normalization
        if self.amp_normalizer is not None:
            expert_state = self.amp_normalizer.normalize_torch(expert_state, self.device)
            expert_next_state = self.amp_normalizer.normalize_torch(expert_next_state, self.device)

        # Concatenate inputs for discriminator
        inp = torch.cat([expert_state, expert_next_state], dim=-1)  # (B, D_s+D_s)
        d = self.discriminator(inp)  # (B,1)

        # Stable scoring function in [0,1]
        # sigmoid(d)=1/(1+exp(-d))把原始分数映射到[0,1]；不表示判别器本来就是概率分类器。
        score = sigmoid(d).squeeze(-1)
        # 实际返回三项(score,t,tp1)，类型注解/docstring只写Tensor不完整；按解包调用核对。
        return score, t, tp1

    # ------------------------------------------------------------------
    # 【函数总览 AMPPPOWeighted._score_to_weight】静态函数，指数映射w=exp(coef*score)，输出正权重。
    @staticmethod
    def _score_to_weight(score: torch.Tensor, coef: float) -> torch.Tensor:
        """
        Convert discriminator scores into positive sampling weights.

        Mapping (commonly used in AMP/GAIL literature):
            w = exp(coef * score)

        Args:
            score: Tensor in [0,1], shape [N_transitions]
            coef: positive scalar controlling sharpness

        Returns:
            Tensor of positive weights.
        """
        # 例如coef=1，score为0/1时权重为1/e；分数更高的专家转移更常被抽中。
        return torch.exp(coef * score)

    # ------------------------------------------------------------------
    # 【函数总览 AMPPPOWeighted.update】先父类训练，再可选更新专家抽样权重，最后把六个日志均值交回runner。
    def update(self):
        """
        Override the high-level update:

        Step 1: Call the standard PPO + AMP update.
        Step 2: Compute discriminator-based scores.
        Step 3: Convert scores → weights and update dataset.
        """
        # -----------------------------
        # Step 1: PPO + AMP update
        # -----------------------------
        # 【先完整训练】父类完成多小批PPO+判别器更新并返回六个均值日志；本层不重新写这些损失。
        log_info = super().update()  # execute original algorithm

        # -----------------------------
        # Step 2: discriminative scoring
        # -----------------------------
        if self.rescore_interval is not None:
            # 【再定期重评分】计数初始0，第一次也触发；之后按rescore_interval的update次数间隔触发。
            if self.rescore_ptr % self.rescore_interval == 0:
                scores, t, tp1 = self._compute_transition_scores()
                new_weights = self._score_to_weight(scores, self.weight_update_coef)
                # 默认update_weights(method=sum)：旧归一化权重加新权重后再归一化；不是直接replace。
                # 默认全量评分时与整张权重表对齐；可选部分评分分支未在此按索引回填整表，不宜认为已通用支持。
                self.amp_data.update_weights(new_weights)
                self.rescore_ptr = 0
            self.rescore_ptr += 1

        # 把父类的六个均值原样返回runner用于日志；这里的return不会再做一次参数更新。
        return log_info
