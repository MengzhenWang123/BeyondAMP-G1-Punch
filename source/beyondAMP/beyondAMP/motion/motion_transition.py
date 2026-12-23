# 【中文学习注释｜服务器原文件】
# dataclass形式的专家转移结构定义：每字段是一对(当前帧数组,下一帧数组)。
# 当前MotionDataset主生成器实际yield两个拼好数组，未在该路径构造MotionTransition实例。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

import os
import numpy as np
import torch
from typing import Sequence, List, Union, Tuple
from dataclasses import dataclass, MISSING

# 【类总览 MotionTransition】一种结构化数据容器，概念类似C++ struct；六字段按运动量拆分保存前后两帧。
@dataclass
class MotionTransition:
    # Tuple[Tensor,Tensor]是类型提示，声明一对张量；不在类定义时自动加载joint_pos数据。
    joint_pos:      Tuple[torch.Tensor, torch.Tensor]
    joint_vel:      Tuple[torch.Tensor, torch.Tensor]
    body_pos_w:     Tuple[torch.Tensor, torch.Tensor]
    body_quat_w:    Tuple[torch.Tensor, torch.Tensor]
    body_lin_vel_w: Tuple[torch.Tensor, torch.Tensor]
    body_ang_vel_w: Tuple[torch.Tensor, torch.Tensor]