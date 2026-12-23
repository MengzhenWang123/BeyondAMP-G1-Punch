# from isaaclab_tasks.manager_based.locomotion.velocity.mdp import \
#     joint_pos_rel, joint_vel_rel, base_lin_vel, base_ang_vel, \
#         base_pos_z, body_pose_w

# 【中文学习注释｜服务器原文件】
# 把Isaac Lab已有MDP函数和本项目自定义观测/事件/奖励集中导出，配置里可统一写mdp.xxx。
# 讲解按代码段组织；新增注释不参与执行。
# 按导入顺序放入当前模块命名空间；后导入的同名函数会覆盖先导入的名字，追实现时不要只看函数名。
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *
from .observations import *
from .events import *
from .rewards import *