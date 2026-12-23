# 【中文学习注释｜服务器原文件】
# AMP特征组定义：单帧状态向量送入判别器前，要与MotionDataset按相同顺序构造的专家特征对应。
# 特征是描述姿态/速度的数字，例如某关节角0.6弧度；不是“老师直接给机器人输出的控制命令”。
# 讲解按代码段组织；新增注释不参与执行。
from __future__ import annotations

from isaaclab.utils import configclass

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm

import beyondAMP.mdp as mdp

"""
Not that you should update the 
"""
# 【类总览 AMPObsBaseCfg】观测组公共基类，提供关键身体选择工具。
@configclass
class AMPObsBaseCfg(ObsGroup):
    # 【函数总览 AMPObsBaseCfg.adjust_key_body_indexes】输入观测项名列表和身体名列表，原地更新SceneEntityCfg并返回self。
    def adjust_key_body_indexes(self, terms:list, key_bodys:list):
        # 遍历指定的观测项名称；getattr(self,term_name)等价于按字符串读self.xxx属性。
        for term_name in terms:
            term:ObsTerm = getattr(self, term_name)
            if "asset_cfg" in term.params:
                # 更换每项选择的身体名称，环境初始化时再把名字解析为编号；返回self便于链式调用。
                term.params["asset_cfg"].body_names = key_bodys
            else:
                term.params["asset_cfg"] = SceneEntityCfg(name="robot", body_names=key_bodys)
        return self

# 【类总览 AMPObsBaiscCfg】原源码拼写Baisc保留；只含关节角/速度，当前Punch使用它。
@configclass
class AMPObsBaiscCfg(AMPObsBaseCfg):
    # Basic先关节角相对值，再关节速度相对值；29关节时单帧58维、相邻两帧拼后116维。
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    
# 专家数据按这张名字表拼接列；列身份靠配置顺序对应，不是靠数值大小自动识别。
AMPObsBaiscTerms = ["joint_pos", "joint_vel"]

# 【类总览 AMPObsClassicCfg】额外包括基座线/角速度的AMP观测版本。
@configclass
class AMPObsClassicCfg(AMPObsBaseCfg):
    # Classic在基础关节状态外加入基座线/角速度，单帧再增加6个数字。
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    
AMPObsClassicTerms = ["joint_pos", "joint_vel", "base_lin_vel", "base_ang_vel"]
