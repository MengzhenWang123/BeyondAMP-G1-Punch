# 【中文学习注释｜服务器原文件】
# G1关键身体列表和参考锚点名，供专家数据和扩展AMP身体观测选择；身体link与关节joint不同。
# 讲解按代码段组织；新增注释不参与执行。
# 列表顺序决定选出身体特征的顺序；pelvis是骨盆，torso是躯干，wrist是手腕。
g1_key_body_names = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

# 锚点选择躯干torso_link；锚点是用于取参考位置/朝向的已有身体，不是另造物理物体。
g1_anchor_name = "torso_link"