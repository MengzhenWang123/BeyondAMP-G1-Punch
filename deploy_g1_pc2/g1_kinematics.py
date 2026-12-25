"""Pure-NumPy exact Forward Kinematics for Unitree G1 29-DoF (rev_1_0, mode_machine=5).

Computes:
  1) T_pelvis_torso(q_waist_yaw, q_waist_roll, q_waist_pitch) -> converts Gemini 335 xyz_torso to xyz_pelvis
  2) right_fist_in_pelvis(q_29) -> exact 3D fist position in pelvis frame for zero-GT FK retract trigger
Zero external dependencies beyond numpy; verified against g1_29dof.xml MuJoCo FK.
"""
import numpy as np


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


# Exact link offsets & fixed rotations from g1_29dof.xml (rev_1_0)
_P_WAIST_YAW = np.array([0.0, 0.0, 0.0])
_P_WAIST_ROLL = np.array([-0.0039635, 0.0, 0.044])
_P_WAIST_PITCH = np.array([0.0, 0.0, 0.0])

# Right arm kinematic chain from torso_link to right_wrist_yaw_link (from g1_29dof.xml)
_P_R_SH_PITCH = np.array([0.0039563, -0.10021, 0.24778])
_Q_R_SH_PITCH = _quat_to_rot(0.990264, -0.139201, 1.38722e-05, -9.86868e-05)
_P_R_SH_ROLL = np.array([0.0, -0.038, -0.013831])
_Q_R_SH_ROLL = _quat_to_rot(0.990268, 0.139172, 0.0, 0.0)
_P_R_SH_YAW = np.array([0.0, -0.00624, -0.1032])
_P_R_ELBOW = np.array([0.015783, 0.0, -0.080518])
_P_R_WR_ROLL = np.array([0.1, -0.00188791, -0.01])
_P_R_WR_PITCH = np.array([0.038, 0.0, 0.0])
_P_R_WR_YAW = np.array([0.046, 0.0, 0.0])

# Default training fist offset relative to right_wrist_yaw_link (m)
DEFAULT_FIST_OFFSET = np.array([0.167, 0.039, 0.006], dtype=np.float64)

# Unitree G1 29-DoF lowstate/lowcmd index mapping (unitree_hg)
IDX_WAIST_YAW = 12
IDX_WAIST_ROLL = 13
IDX_WAIST_PITCH = 14
IDX_R_SH_PITCH = 22
IDX_R_SH_ROLL = 23
IDX_R_SH_YAW = 24
IDX_R_ELBOW = 25
IDX_R_WR_ROLL = 26
IDX_R_WR_PITCH = 27
IDX_R_WR_YAW = 28


def torso_in_pelvis(q_hg: np.ndarray):
    """Return (p_torso_pelvis, R_torso_pelvis) given 29-dim unitree_hg joint positions."""
    R = _rz(float(q_hg[IDX_WAIST_YAW]))
    p = _P_WAIST_YAW + R @ _P_WAIST_ROLL
    R = R @ _rx(float(q_hg[IDX_WAIST_ROLL]))
    p = p + R @ _P_WAIST_PITCH
    R = R @ _ry(float(q_hg[IDX_WAIST_PITCH]))
    return p, R


def torso_point_to_pelvis(xyz_torso: np.ndarray, q_hg: np.ndarray) -> np.ndarray:
    """Convert a 3D point in torso_link frame (from Gemini 335 T_torso_color) into pelvis frame."""
    p_t, R_t = torso_in_pelvis(q_hg)
    return p_t + R_t @ np.asarray(xyz_torso, dtype=np.float64)


def right_fist_in_pelvis(q_hg: np.ndarray, fist_offset: np.ndarray = DEFAULT_FIST_OFFSET) -> np.ndarray:
    """Compute exact 3D right-fist position in pelvis frame from 29-dim unitree_hg joint encoders."""
    p, R = torso_in_pelvis(q_hg)

    p = p + R @ _P_R_SH_PITCH
    R = R @ _Q_R_SH_PITCH @ _ry(float(q_hg[IDX_R_SH_PITCH]))

    p = p + R @ _P_R_SH_ROLL
    R = R @ _Q_R_SH_ROLL @ _rx(float(q_hg[IDX_R_SH_ROLL]))

    p = p + R @ _P_R_SH_YAW
    R = R @ _rz(float(q_hg[IDX_R_SH_YAW]))

    p = p + R @ _P_R_ELBOW
    R = R @ _ry(float(q_hg[IDX_R_ELBOW]))

    p = p + R @ _P_R_WR_ROLL
    R = R @ _rx(float(q_hg[IDX_R_WR_ROLL]))

    p = p + R @ _P_R_WR_PITCH
    R = R @ _ry(float(q_hg[IDX_R_WR_PITCH]))

    p = p + R @ _P_R_WR_YAW
    R = R @ _rz(float(q_hg[IDX_R_WR_YAW]))

    return p + R @ np.asarray(fist_offset, dtype=np.float64)
