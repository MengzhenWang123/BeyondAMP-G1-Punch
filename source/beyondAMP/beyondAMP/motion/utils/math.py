# 【中文学习注释｜服务器原文件】
# 运动数据独立使用的四元数工具；四元数顺序[w,x,y,z]，向量是[x,y,z]。
# 四元数是描述空间旋转的4个数，与29个关节角/动作不是同一个概念。
# 讲解按代码段组织；新增注释不参与执行。
import torch

# torch.jit.script编译这个函数；注释放在装饰器之前，保持装饰器与定义关系。
@torch.jit.script
def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply an inverse quaternion rotation to a vector.

    Args:
        quat: The quaternion in (w, x, y, z). Shape is (..., 4).
        vec: The vector in (x, y, z). Shape is (..., 3).

    Returns:
        The rotated vector in (x, y, z). Shape is (..., 3).
    """
    # store shape
    # 记录原向量形状；下面展开成二维计算，最后view恢复原形。
    shape = vec.shape
    # reshape to (N, 3) for multiplication
    # 此实现把quat和vec各自展平；并非任意前导维广播，调用者应保证展开后行数可配对。
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    # extract components from quaternions
    xyz = quat[:, 1:]
    # cross是三维叉乘；t=2×(四元数虚部×向量)，用于单位四元数的旋转展开公式。
    t = xyz.cross(vec, dim=-1) * 2
    # 逆旋转公式：v-w*t+xyz×t；单位姿态下将世界向量转到局部方向。
    return (vec - quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


# 【函数总览 quat_conjugate】四元数共轭；输入/输出最后维均4。
@torch.jit.script
def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Computes the conjugate of a quaternion.

    Args:
        q: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

    Returns:
        The conjugate quaternion in (w, x, y, z). Shape is (..., 4).
    """
    shape = q.shape
    q = q.reshape(-1, 4)
    # 共轭保持实部w、虚部xyz取负；对于单位四元数，共轭等于逆旋转。
    return torch.cat((q[..., 0:1], -q[..., 1:]), dim=-1).view(shape)


# 【函数总览 quat_apply】四元数旋转三维向量；输入quat最后维4、vec最后维3。
@torch.jit.script
def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply a quaternion rotation to a vector.

    Args:
        quat: The quaternion in (w, x, y, z). Shape is (..., 4).
        vec: The vector in (x, y, z). Shape is (..., 3).

    Returns:
        The rotated vector in (x, y, z). Shape is (..., 3).
    """
    # store shape
    shape = vec.shape
    # reshape to (N, 3) for multiplication
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    # extract components from quaternions
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2
    # 正向旋转公式：v+w*t+xyz×t；接收3维向量，不能把另一个4维四元数当vec直接传入。
    return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)