
# 【中文学习注释｜服务器原文件】
# 专家运动文件路径索引。这里只保存字符串；MotionDataset.load_motions 才调用 np.load 读取数字。
# 讲解按代码段组织；新增注释不参与执行。
# Punch 专家文件相对路径，以进程工作目录为基准；由 G1 amp_ppo_cfg.py 的 motion_files=[file_punch] 使用。
file_punch = "data/demo/punch/punch.npz"

# 其他任务的专家路径用于对照；不代表本次 Punch 同时学习这些动作。
file_soccer_shoot = "data/datasets/MocapG1Full/shoot.npz"

file_velocity_dog_move = "data/demo/dog_move/dog_move.npz"

file_velocity_knee_walk = "data/demo/knee_walk/knee_walk.npz"