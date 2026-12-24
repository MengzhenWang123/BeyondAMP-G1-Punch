"""50 Hz Real-Robot Deployment Controller for BeyondAMP v5.8 on G1 EDU PC2 (Orin NX, g1-sdk311).

Safety & Single-Button Physical Remote + Keyboard Controls:
  - Robot MUST be suspended on gantry and in Debug Mode (yellow LED: L2+B -> L2+R2 -> L2+A -> L2+B)
  - Startup: 3.0s smooth linear ramp (INIT) to default_angles -> holds still in WAIT_START
  - Remote START   (or key ']')     : Activate 50 Hz v5.8 closed-loop standing & chest guard (WAIT)
  - Remote A       (or key 't')     : Trigger ONE safe fixed-target test punch (0.44, -0.10, 0.24)
  - Remote X       (or key 'v')     : Toggle Gemini 335 live vision punching
  - Remote SELECT  (or key 'r')     : Pause vision punching and return to WAIT chest guard
  - Remote B / L2+B (or key 'o')    : SAFE DAMPING STOP (sends 1.0s kp=0, kd=8 damping frames, then exits)
  - Ctrl+C                          : Also caught -> sends 1.0s kp=0, kd=8 damping frames before exit!
"""
import argparse
import select
import signal
import sys
import termios
import time
import tty
import numpy as np

from g1_kinematics import DEFAULT_FIST_OFFSET, right_fist_in_pelvis, torso_point_to_pelvis

# G1 29-DoF IsaacLab PD gains & action scales (exact match to g1.py / sim2sim_mujoco.py)
OMEGA = 2.0 * np.pi * 10.0
ZETA = 2.0
A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425

# Unitree HG lowcmd/lowstate canonical 29-joint order (indices 0..28)
HG_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

NEUTRAL = np.array([0.46, -0.09, 0.26], dtype=np.float64)
BOX_LO = np.array([0.30, -0.24, 0.10], dtype=np.float64)
BOX_HI = np.array([0.54,  0.04, 0.36], dtype=np.float64)
WAIT, ATTACK, RECOVER = 0, 1, 2


def joint_params(name: str):
    if "hip_pitch" in name or "hip_yaw" in name:
        return A7520_14, 88.0
    if "hip_roll" in name or "knee" in name:
        return A7520_22, 139.0
    if "ankle" in name or name in ("waist_roll_joint", "waist_pitch_joint"):
        return 2.0 * A5020, 50.0
    if name == "waist_yaw_joint":
        return A7520_14, 88.0
    if "wrist_pitch" in name or "wrist_yaw" in name:
        return A4010, 5.0
    return A5020, 25.0


def default_pos(name: str) -> float:
    if "hip_pitch" in name: return -0.312
    if "knee" in name: return 0.669
    if "ankle_pitch" in name: return -0.363
    if "elbow" in name: return 0.6
    if name in ("left_shoulder_roll_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"): return 0.2
    if name == "right_shoulder_roll_joint": return -0.2
    return 0.0


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz
    q_vec = np.array([x, y, z], dtype=np.float64)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


class NumpyPolicy:
    def __init__(self, npz_path: str):
        p = np.load(npz_path, allow_pickle=True)
        self.layers = [(p[f"w{i}"], p[f"b{i}"]) for i in range(4)]
        self.pol_names = [str(n) for n in p["joint_names"]]
        # Permutation maps: pol_idx -> hg_idx
        self.pol_to_hg = np.array([HG_NAMES.index(n) for n in self.pol_names], dtype=np.int32)
        self.q_def_pol = np.array([default_pos(n) for n in self.pol_names], dtype=np.float64)
        self.scale_pol = np.array([0.25 * joint_params(n)[1] / (joint_params(n)[0] * OMEGA ** 2) for n in self.pol_names], dtype=np.float64)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        h = obs
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        return h


# Unitree wireless_remote 16-bit key bitmasks (40-byte frame header 0x55 0x51, bytes[2..3] little-endian)
BTN_START  = 1 << 2   # 0x0004
BTN_SELECT = 1 << 3   # 0x0008
BTN_L2     = 1 << 5   # 0x0020
BTN_A      = 1 << 8   # 0x0100
BTN_B      = 1 << 9   # 0x0200
BTN_X      = 1 << 10  # 0x0400


class RemoteEdgeDecoder:
    """Decode rising-edge single-button presses from rt/lowstate.wireless_remote (0x55 0x51)."""
    def __init__(self):
        self.prev_mask = 0

    def update(self, msg):
        raw = bytes(msg.wireless_remote)
        if len(raw) < 4 or raw[0] != 0x55 or raw[1] != 0x51:
            return 0, 0
        mask = raw[2] | (raw[3] << 8)
        rising = mask & (~self.prev_mask)
        self.prev_mask = mask
        return mask, rising


def read_key_nonblocking():
    if select.select([sys.stdin], [], [], 0.0)[0]:
        return sys.stdin.read(1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="eth0", help="PC2 wired interface connected to PC1 (default: eth0)")
    ap.add_argument("--policy", required=True, help="Path to policy_3700.npz or policy_4100.npz")
    ap.add_argument("--z-comp", type=float, default=0.032, help="Dexterous hand Z gravity-sag compensation in meters (default +0.032 for 383g Revo2; 0.0 for default hand)")
    ap.add_argument("--x-comp", type=float, default=0.055, help="Dexterous hand X fist-length compensation in meters (+0.055 for clenched Revo2; 0.0 for default hand)")
    ap.add_argument("--ball-color", default="red", choices=["red", "green", "orange", "yellow"])
    ap.add_argument("--no-camera", action="store_true", help="Disable Gemini 335 camera (for first bring-up / 't' dry-run punch)")
    ap.add_argument("--dry-run", action="store_true", help="Read-only rt/lowstate check without sending rt/lowcmd")
    args = ap.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    policy = NumpyPolicy(args.policy)
    kp_hg = np.array([joint_params(n)[0] * OMEGA ** 2 for n in HG_NAMES], dtype=np.float64)
    kd_hg = np.array([2.0 * ZETA * joint_params(n)[0] * OMEGA for n in HG_NAMES], dtype=np.float64)
    q_def_hg = np.array([default_pos(n) for n in HG_NAMES], dtype=np.float64)
    fist_offset = DEFAULT_FIST_OFFSET.copy()
    fist_offset[0] -= args.x_comp  # Real Revo2 knuckle offset for encoder FK retract trigger

    ChannelFactoryInitialize(0, args.iface)
    state_lock_box = {"msg": None, "ts": 0.0}

    def on_lowstate(msg: LowState_):
        state_lock_box["msg"] = msg
        state_lock_box["ts"] = time.monotonic()

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_lowstate, 10)
    pub = None if args.dry_run else ChannelPublisher("rt/lowcmd", LowCmd_)
    if pub is not None:
        pub.Init()
    crc = CRC()

    print(f"[Deploy] Waiting for rt/lowstate on {args.iface}...", flush=True)
    t_wait = time.monotonic()
    while state_lock_box["msg"] is None:
        if time.monotonic() - t_wait > 5.0:
            raise RuntimeError("Timeout waiting for rt/lowstate! Check iface and network.")
        time.sleep(0.02)
    msg0 = state_lock_box["msg"]
    print(f"[Deploy] Connected! mode_machine={msg0.mode_machine} (expected 5), tick={msg0.tick}", flush=True)
    if args.dry_run:
        q0 = np.array([msg0.motor_state[i].q for i in range(29)])
        print("[DryRun] Fist pos in pelvis (m):", np.round(right_fist_in_pelvis(q0, fist_offset), 4))
        return

    tracker = None
    if not args.no_camera:
        from gemini335_ball_tracker import Gemini335BallTracker
        tracker = Gemini335BallTracker(color_preset=args.ball_color)
        tracker.start()

    stop_flag = {"stop": False}
    def handle_sigint(_sig, _frame):
        stop_flag["stop"] = True
    signal.signal(signal.SIGINT, handle_sigint)

    def send_cmd(q_tgt_hg: np.ndarray, kp: np.ndarray, kd: np.ndarray):
        cmd = unitree_hg_msg_dds__LowCmd_()
        cmd.mode_pr = 0
        cmd.mode_machine = msg0.mode_machine
        for i in range(29):
            cmd.motor_cmd[i].mode = 1
            cmd.motor_cmd[i].q = float(q_tgt_hg[i])
            cmd.motor_cmd[i].dq = 0.0
            cmd.motor_cmd[i].kp = float(kp[i])
            cmd.motor_cmd[i].kd = float(kd[i])
            cmd.motor_cmd[i].tau = 0.0
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

    def send_damping_and_exit():
        print("\n[SAFE DAMPING] Sending 1.0s damping frames (kp=0, kd=8)...", flush=True)
        z = np.zeros(29)
        kd_damp = np.full(29, 8.0)
        for _ in range(50):
            send_cmd(z, z, kd_damp)
            time.sleep(0.02)
        if tracker is not None:
            tracker.stop()
        print("[SAFE DAMPING] Done. Safe to power off or hand over.", flush=True)

    old_tty = termios.tcgetattr(sys.stdin)
    rem = RemoteEdgeDecoder()
    try:
        tty.setcbreak(sys.stdin.fileno())
        # Stage 1: 3.0s smooth ramp to default_angles (hanging safe stance)
        q_start = np.array([state_lock_box["msg"].motor_state[i].q for i in range(29)], dtype=np.float64)
        print("[INIT] 3.0s smooth ramp to default_angles (keep suspended! Remote B/L2+B or key 'o' to damp)...", flush=True)
        t0 = time.monotonic()
        while True:
            k_in = read_key_nonblocking()
            mask, rising = rem.update(state_lock_box["msg"])
            if stop_flag["stop"] or (k_in in ("o", "O")) or (mask & BTN_B):
                return
            alpha = min((time.monotonic() - t0) / 3.0, 1.0)
            send_cmd((1.0 - alpha) * q_start + alpha * q_def_hg, kp_hg, kd_hg)
            if alpha >= 1.0:
                break
            time.sleep(0.02)

        print("[INIT DONE] Lower gantry gently so feet touch ground (keep safety rope!). Press Remote START (or ']') to enable 50 Hz policy; B/L2+B (or 'o') to damp.", flush=True)
        while True:
            k_in = read_key_nonblocking()
            mask, rising = rem.update(state_lock_box["msg"])
            if stop_flag["stop"] or (k_in in ("o", "O")) or (mask & BTN_B):
                return
            if k_in == "]" or ((rising & BTN_START) and not (mask & BTN_L2)):
                break
            send_cmd(q_def_hg, kp_hg, kd_hg)
            time.sleep(0.02)

        print("[ACTIVE] 50 Hz v5.8 policy RUNNING in WAIT chest guard! Remote: A=test punch, X=toggle vision, SELECT=pause, B/L2+B=DAMP STOP (Keys: t/v/r/o)", flush=True)
        last_action_pol = np.zeros(29, dtype=np.float64)
        phase = WAIT
        vision_enabled = False
        paid_est = False
        target_b_latched = NEUTRAL.copy()
        phase_t0 = time.monotonic()
        atk_t0 = time.monotonic()
        hit_mark_t = -1.0
        prev_fist_b = None
        last_recover_end = 0.0

        while not stop_flag["stop"]:
            loop_t0 = time.monotonic()
            ms = state_lock_box["msg"]
            k_in = read_key_nonblocking()
            mask, rising = rem.update(ms)
            l2_held = bool(mask & BTN_L2)
            if (k_in in ("o", "O")) or (mask & BTN_B):
                break
            elif k_in == "v" or ((rising & BTN_X) and not l2_held):
                vision_enabled = not vision_enabled
                print(f"[MODE] Vision punching = {vision_enabled}", flush=True)
            elif k_in == "r" or ((rising & BTN_SELECT) and not l2_held):
                vision_enabled = False
                phase = WAIT
                paid_est = False
                phase_t0 = loop_t0
                print("[MODE] Forced return to WAIT guard.", flush=True)
            elif (k_in == "t" or ((rising & BTN_A) and not l2_held)) and phase == WAIT:
                target_b_latched = np.array([0.44, -0.10, 0.24], dtype=np.float64)
                phase = ATTACK; paid_est = False; atk_t0 = phase_t0 = loop_t0; hit_mark_t = -1.0
                print(f"[TEST PUNCH] Triggered fixed target {target_b_latched}", flush=True)

            if loop_t0 - state_lock_box["ts"] > 0.20:
                print("[ERROR] rt/lowstate stale (>200ms)! Entering damping!", flush=True)
                break

            q_hg = np.array([ms.motor_state[i].q for i in range(29)], dtype=np.float64)
            dq_hg = np.array([ms.motor_state[i].dq for i in range(29)], dtype=np.float64)
            quat = np.array(ms.imu_state.quaternion, dtype=np.float64)  # w,x,y,z
            wb = np.array(ms.imu_state.gyroscope, dtype=np.float64)
            pg = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
            # Safety tilt guard (>45 deg -> immediate damping)
            if abs(np.arccos(np.clip(-pg[2], -1.0, 1.0))) > 0.78:
                print("[SAFETY] Excessive torso tilt (>45 deg)! Entering damping!", flush=True)
                break

            # Encoder FK fist position & velocity in pelvis frame (for zero-GT strict_fk_40ms retract)
            fist_b = right_fist_in_pelvis(q_hg, fist_offset)
            vel_b = np.zeros(3) if prev_fist_b is None else (fist_b - prev_fist_b) / 0.02
            prev_fist_b = fist_b

            # Vision update (Gemini 335 torso -> pelvis via waist FK)
            if vision_enabled and tracker is not None:
                xyz_t, _ = tracker.get_latest(max_age_s=0.15)
                if xyz_t is not None:
                    xyz_p = torso_point_to_pelvis(xyz_t, q_hg)
                    in_box = np.all(xyz_p >= BOX_LO) and np.all(xyz_p <= BOX_HI)
                    if phase == WAIT and in_box and (loop_t0 - last_recover_end > 1.0):
                        target_b_latched = xyz_p.copy()
                        phase = ATTACK; paid_est = False; atk_t0 = phase_t0 = loop_t0; hit_mark_t = -1.0
                        print(f"[VISION] Ball detected -> ATTACK {np.round(xyz_p*100,1)} cm", flush=True)
                    elif phase == ATTACK and in_box:
                        target_b_latched = xyz_p.copy()

            # Zero-GT strict_fk_40ms state machine (verified 95.6-96.9% 3cm / 100% 5cm in Sim2Sim)
            if phase == ATTACK:
                elapsed = loop_t0 - atk_t0
                if elapsed >= 0.08 and hit_mark_t < 0.0:
                    vec_e = target_b_latched - fist_b
                    dist_e = float(np.linalg.norm(vec_e))
                    vproj_e = float(vel_b @ vec_e) / max(dist_e, 1e-6)
                    cos_e = vproj_e / max(float(np.linalg.norm(vel_b)), 1e-6)
                    if dist_e < 0.030 and vproj_e > 0.55 and vel_b[0] > 0.50 and cos_e > 0.72:
                        hit_mark_t = loop_t0
                if (hit_mark_t > 0.0 and (loop_t0 - hit_mark_t) >= 0.04) or elapsed >= 0.65:
                    paid_est = True
                    phase = RECOVER
                    phase_t0 = loop_t0
                    print(f"[RECOVER] Triggered ({'FK+40ms' if hit_mark_t > 0 else 'timeout'}) at t={elapsed:.2f}s", flush=True)
            elif phase == RECOVER:
                if (loop_t0 - phase_t0) >= 1.50:
                    phase = WAIT
                    phase_t0 = loop_t0
                    last_recover_end = loop_t0
                    print("[WAIT] Returned to chest guard.", flush=True)

            # Build 105-dim policy observation (apply Revo2 X/Z compensation ONLY to policy target input)
            if phase == ATTACK:
                xyz_cmd = target_b_latched + np.array([args.x_comp, 0.0, args.z_comp], dtype=np.float64)
                prog = min(max((loop_t0 - atk_t0) / 1.2, 0.0), 1.0)
            else:
                xyz_cmd = NEUTRAL
                prog = 1.0
            rec = min(max((loop_t0 - phase_t0) / 1.2, 0.0), 1.0) if phase == RECOVER else 0.0
            cmd9 = np.concatenate([xyz_cmd, [prog, 0.0, float(phase == WAIT), float(phase == RECOVER),
                                             float(paid_est and phase != WAIT), rec]])
            q_pol = q_hg[policy.pol_to_hg]
            dq_pol = dq_hg[policy.pol_to_hg]
            # Base lin_vel is ~0 during stationary punch (no external mocap on real G1)
            obs = np.concatenate([pg, np.zeros(3), wb, q_pol - policy.q_def_pol, dq_pol, last_action_pol, cmd9])

            act_pol = policy(obs)
            last_action_pol = act_pol
            q_tgt_pol = policy.q_def_pol + policy.scale_pol * act_pol
            q_tgt_hg = q_def_hg.copy()
            q_tgt_hg[policy.pol_to_hg] = q_tgt_pol
            send_cmd(q_tgt_hg, kp_hg, kd_hg)

            dt = time.monotonic() - loop_t0
            if dt < 0.02:
                time.sleep(0.02 - dt)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        send_damping_and_exit()


if __name__ == "__main__":
    main()
