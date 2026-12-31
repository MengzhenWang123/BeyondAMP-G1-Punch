"""50 Hz Real-Robot Visual Walk-to-Punch Controller for Unitree G1 EDU PC2 (Orin NX, g1-sdk311).

Combines:
  1) Adaptive 3D sphere-center vision (Gemini 335 RGB-D, ray/sphere_fit, HSV or YOLO backend, 0.22..2.50 m)
  2) Multi-terrain soft-contact AMP walking policy (5-frame proprioceptive history, zero mocap, zero depth-in-actor)
  3) v6.0-widebox AMP continuous punching policy (exact same G1_CYLINDER_CFG PD gains & action scales)
  4) Smooth 0.30s joint-target crossfade between WALK and PUNCH + full physical remote safety interlocks.

Safety & Controls:
  - Robot MUST be suspended on gantry and in Debug Mode (yellow LED: L2+B -> L2+R2 -> L2+A -> L2+B)
  - Remote START   (or ']') : Enable 50 Hz closed-loop standing (vel_cmd = [0, 0, 0])
  - Remote X       (or 'v') : Toggle live autonomous visual Walk-to-Punch
  - Remote A       (or 't') : Trigger ONE safe stationary test punch (0.44, -0.10, 0.24)
  - Remote SELECT  (or 'r') : Pause vision & hold zero-velocity standing
  - Remote B / L2+B (or 'o'): SAFE DAMPING STOP (1.0s kp=0, kd=8) + save 50 Hz telemetry
"""
import argparse
from datetime import datetime
import math
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import select
import signal
import sys
import termios
import time
import tty
import numpy as np

from g1_kinematics import DEFAULT_FIST_OFFSET, right_fist_in_pelvis, torso_point_to_pelvis
from walk_history_policy import WalkHistoryPolicy
from deploy_punch_pc2 import (
    OMEGA, ZETA, HG_NAMES, NEUTRAL, CAL_BOX_LO, CAL_BOX_HI,
    WAIT, ATTACK, RECOVER, BTN_START, BTN_SELECT, BTN_L2, BTN_A, BTN_B, BTN_X,
    joint_params, default_pos, quat_rotate_inverse, NumpyPolicy, RemoteEdgeDecoder, read_key_nonblocking,
)

MODE_WALK, MODE_PUNCH = 0, 1
GOAL_X, GOAL_Y = 0.44, -0.08  # Optimal right-hand punch sweet spot in pelvis frame (m)


def compute_approach_cmd(xyz_cal: np.ndarray) -> tuple[np.ndarray, bool]:
    """Map calibrated 3D ball center in pelvis frame to smooth (vx, vy, vyaw) approach velocity."""
    x, y, z = float(xyz_cal[0]), float(xyz_cal[1]), float(xyz_cal[2])
    in_sweet_xy = (0.38 <= x <= 0.52) and (-0.24 <= y <= 0.10)
    in_sweet_z = (0.085 <= z <= 0.41)
    if in_sweet_xy and in_sweet_z:
        return np.zeros(3, dtype=np.float64), True

    dx = x - GOAL_X
    dy = y - GOAL_Y
    yaw_err = math.atan2(dy, max(x, 0.25))
    # Keep non-zero approach commands strictly above the policy's 0.10 stand-still deadzone
    if abs(yaw_err) < 0.08:
        vyaw = 0.0
    else:
        vyaw = float(math.copysign(np.clip(1.2 * abs(yaw_err), 0.25, 0.65), yaw_err))

    # Gate forward speed down while rotating to face off-axis targets
    heading_gate = max(0.0, 1.0 - abs(yaw_err) / 0.55)
    if abs(dx) < 0.04 or heading_gate < 0.25:
        vx = 0.0
    else:
        vx_mag = float(np.clip(0.95 * abs(dx), 0.24, 0.60)) * heading_gate
        vx = float(math.copysign(max(vx_mag, 0.20), dx))

    # Use subtle lateral stepping only when reasonably close and facing target
    if x < 0.90 and abs(yaw_err) < 0.35 and abs(dy) >= 0.05:
        vy = float(math.copysign(np.clip(0.8 * abs(dy), 0.18, 0.25), dy))
    else:
        vy = 0.0
    return np.array([vx, vy, vyaw], dtype=np.float64), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--walk-policy", required=True, help="Path to multi-terrain 5-frame history walk .npz")
    ap.add_argument("--punch-policy", required=True, help="Path to v6.0-widebox punch .npz (e.g. policy_5100_v60.npz)")
    ap.add_argument("--detector", default="hsv", choices=["hsv", "yolo"])
    ap.add_argument("--yolo-model", default="yolov8n.pt")
    ap.add_argument("--ball-color", default="red", choices=["red", "green", "orange", "yellow"])
    ap.add_argument("--center-mode", default="sphere_fit", choices=["ray", "sphere_fit", "surface"])
    ap.add_argument("--x-comp", type=float, default=None)
    ap.add_argument("--y-comp", type=float, default=0.0)
    ap.add_argument("--z-comp", type=float, default=None)
    ap.add_argument("--no-camera", action="store_true")
    args = ap.parse_args()

    if args.x_comp is None:
        args.x_comp = -0.015 if args.center_mode == "surface" else -0.044
    if args.z_comp is None:
        args.z_comp = -0.053 if args.center_mode == "surface" else -0.033
    comp_vec = np.array([args.x_comp, args.y_comp, args.z_comp], dtype=np.float64)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    walk_pol = WalkHistoryPolicy(args.walk_policy, HG_NAMES, default_pos, joint_params, OMEGA)
    punch_pol = NumpyPolicy(args.punch_policy)
    kp_hg = np.array([joint_params(n)[0] * OMEGA ** 2 for n in HG_NAMES], dtype=np.float64)
    kd_hg = np.array([2.0 * ZETA * joint_params(n)[0] * OMEGA for n in HG_NAMES], dtype=np.float64)
    q_def_hg = np.array([default_pos(n) for n in HG_NAMES], dtype=np.float64)
    fist_offset = DEFAULT_FIST_OFFSET.copy()

    ChannelFactoryInitialize(0, args.iface)
    state_box = {"msg": None, "ts": 0.0}

    def on_lowstate(msg: LowState_):
        state_box["msg"] = msg
        state_box["ts"] = time.monotonic()

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_lowstate, 10)
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    crc = CRC()

    t_w = time.monotonic()
    while state_box["msg"] is None:
        if time.monotonic() - t_w > 5.0:
            raise RuntimeError("Timeout waiting for rt/lowstate!")
        time.sleep(0.02)
    msg0 = state_box["msg"]
    print(f"[WalkPunch] Connected! mode_machine={msg0.mode_machine}, center_mode={args.center_mode}", flush=True)

    tracker = None
    if not args.no_camera:
        from gemini335_ball_tracker import Gemini335BallTracker
        tracker = Gemini335BallTracker(
            color_preset=args.ball_color,
            center_mode=args.center_mode,
            backend=args.detector,
            yolo_model=args.yolo_model,
            max_depth_m=2.50,
        )
        tracker.start()

    stop_flag = {"stop": False}
    signal.signal(signal.SIGINT, lambda _s, _f: stop_flag.__setitem__("stop", True))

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

    log_buf = {k: [] for k in ("t", "mode", "phase", "pg", "wb", "q_hg", "vel_cmd", "q_tgt_hg", "fist_b", "ball_cal")}

    def send_damping_and_exit():
        print("\n[SAFE DAMPING] 1.0s damping (kp=0, kd=8)...", flush=True)
        z = np.zeros(29)
        kd_d = np.full(29, 8.0)
        for _ in range(50):
            send_cmd(z, z, kd_d)
            time.sleep(0.02)
        if tracker is not None:
            tracker.stop()
        if log_buf["t"]:
            os.makedirs("logs", exist_ok=True)
            out = os.path.join("logs", f"walk_punch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz")
            np.savez_compressed(out, **{k: np.asarray(v) for k, v in log_buf.items()})
            print(f"[LOG] Saved {len(log_buf['t'])} frames -> {out}", flush=True)

    old_tty = termios.tcgetattr(sys.stdin)
    rem = RemoteEdgeDecoder()
    try:
        tty.setcbreak(sys.stdin.fileno())
        q_start = np.array([state_box["msg"].motor_state[i].q for i in range(29)], dtype=np.float64)
        print("[INIT] 3.0s smooth ramp to default_angles...", flush=True)
        t0 = time.monotonic()
        while True:
            k_in = read_key_nonblocking()
            mask, _ = rem.update(state_box["msg"])
            if stop_flag["stop"] or (k_in in ("o", "O")) or (mask & BTN_B):
                return
            alpha = min((time.monotonic() - t0) / 3.0, 1.0)
            send_cmd((1.0 - alpha) * q_start + alpha * q_def_hg, kp_hg, kd_hg)
            if alpha >= 1.0:
                break
            time.sleep(0.02)

        print("[INIT DONE] Lower feet gently. Press START (or ']') to enable Walk-to-Punch; B/L2+B (or 'o') to damp.", flush=True)
        while True:
            k_in = read_key_nonblocking()
            mask, rising = rem.update(state_box["msg"])
            if stop_flag["stop"] or (k_in in ("o", "O")) or (mask & BTN_B):
                return
            if k_in == "]" or ((rising & BTN_START) and not (mask & BTN_L2)):
                break
            send_cmd(q_def_hg, kp_hg, kd_hg)
            time.sleep(0.02)

        print("[ACTIVE] Walk-to-Punch ready! Remote: X=vision loop, A=test punch, SELECT=pause, B/L2+B=DAMP", flush=True)
        mode = MODE_WALK
        vision_enabled = False
        vel_cmd = np.zeros(3, dtype=np.float64)
        q_prev_tgt_hg = q_def_hg.copy()
        blend_t0 = -10.0
        blend_from_hg = q_def_hg.copy()
        BLEND_DUR = 0.30

        # Punch sub-state
        phase = WAIT
        paid_est = False
        target_b_latched = NEUTRAL.copy()
        last_action_punch = np.zeros(29, dtype=np.float64)
        phase_t0 = atk_t0 = time.monotonic()
        hit_mark_t = -1.0
        prev_fist_b = None
        last_recover_end = 0.0
        wait_blend_t0 = -10.0
        vis_hist = []
        calm_since = None
        far_since = None

        def switch_mode(new_mode: int, now_t: float, reason: str):
            nonlocal mode, blend_t0, blend_from_hg, phase, last_action_punch, wait_blend_t0, calm_since, far_since
            if new_mode == mode:
                return
            blend_from_hg = q_prev_tgt_hg.copy()
            blend_t0 = now_t
            mode = new_mode
            calm_since = None
            far_since = None
            if new_mode == MODE_WALK:
                walk_pol.reset()
            else:
                phase = WAIT
                last_action_punch = np.zeros(29, dtype=np.float64)
                wait_blend_t0 = now_t
            print(f"[SWITCH -> {'WALK' if new_mode == MODE_WALK else 'PUNCH'}] {reason}", flush=True)

        while not stop_flag["stop"]:
            loop_t0 = time.monotonic()
            ms = state_box["msg"]
            k_in = read_key_nonblocking()
            mask, rising = rem.update(ms)
            l2_held = bool(mask & BTN_L2)
            if (k_in in ("o", "O")) or (mask & BTN_B):
                break
            elif k_in == "v" or ((rising & BTN_X) and not l2_held):
                vision_enabled = not vision_enabled
                if not vision_enabled:
                    vel_cmd[:] = 0.0
                    switch_mode(MODE_WALK, loop_t0, "vision paused")
                print(f"[MODE] Live Walk-to-Punch vision = {vision_enabled}", flush=True)
            elif k_in == "r" or ((rising & BTN_SELECT) and not l2_held):
                vision_enabled = False
                vel_cmd[:] = 0.0
                switch_mode(MODE_WALK, loop_t0, "forced zero-vel stand")
            elif (k_in == "t" or ((rising & BTN_A) and not l2_held)) and phase == WAIT:
                switch_mode(MODE_PUNCH, loop_t0, "manual test punch")
                target_b_latched = np.array([0.44, -0.10, 0.24], dtype=np.float64) - comp_vec
                phase = ATTACK; paid_est = False; atk_t0 = phase_t0 = loop_t0; hit_mark_t = -1.0

            if loop_t0 - state_box["ts"] > 0.20:
                print("[ERROR] rt/lowstate stale (>200ms)! Damping!", flush=True)
                break

            q_hg = np.array([ms.motor_state[i].q for i in range(29)], dtype=np.float64)
            dq_hg = np.array([ms.motor_state[i].dq for i in range(29)], dtype=np.float64)
            quat = np.array(ms.imu_state.quaternion, dtype=np.float64)
            wb = np.array(ms.imu_state.gyroscope, dtype=np.float64)
            pg = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))
            if abs(math.acos(float(np.clip(-pg[2], -1.0, 1.0)))) > 0.78:
                print("[SAFETY] Tilt >45 deg! Damping!", flush=True)
                break

            fist_b = right_fist_in_pelvis(q_hg, fist_offset)
            vel_b = np.zeros(3) if prev_fist_b is None else (fist_b - prev_fist_b) / 0.02
            prev_fist_b = fist_b

            ball_cal_log = np.full(3, np.nan, dtype=np.float64)
            if vision_enabled and tracker is not None:
                xyz_t, rad_m, ts_cam = tracker.get_latest_full(max_age_s=0.18)
                if xyz_t is not None:
                    xyz_p = torso_point_to_pelvis(xyz_t, q_hg)
                    xyz_cal = xyz_p + comp_vec
                    ball_cal_log = xyz_cal.copy()

                    z_ok = 0.05 <= float(xyz_cal[2]) <= 0.45

                    if mode == MODE_WALK:
                        if not z_ok:
                            # Ignore out-of-height targets (e.g. red floor mats/shoes or overhead red objects)
                            vel_cmd *= 0.85
                            calm_since = None
                        else:
                            raw_cmd, in_sweet = compute_approach_cmd(xyz_cal)
                            # Smooth velocity slew rate so walking policy never sees command snaps
                            vel_cmd = 0.80 * vel_cmd + 0.20 * raw_cmd
                            if in_sweet and float(np.linalg.norm(wb)) < 0.35:
                                if calm_since is None:
                                    calm_since = loop_t0
                                elif (loop_t0 - calm_since) >= 0.40:
                                    switch_mode(MODE_PUNCH, loop_t0, f"arrived at ball {np.round(xyz_cal*100,1)} cm (R={rad_m*100:.1f}cm)")
                            else:
                                calm_since = None
                    else:
                        # MODE_PUNCH: trigger when steady in calibrated v6.0 box, or walk if valid-height ball moved far away
                        in_box = bool(np.all(xyz_cal >= CAL_BOX_LO) and np.all(xyz_cal <= CAL_BOX_HI))
                        too_far = z_ok and ((xyz_cal[0] > 0.62) or (xyz_cal[0] < 0.32) or (abs(xyz_cal[1] - GOAL_Y) > 0.24))
                        if phase == WAIT and too_far and (loop_t0 - last_recover_end > 0.8):
                            if far_since is None:
                                far_since = loop_t0
                            elif (loop_t0 - far_since) >= 0.40:
                                switch_mode(MODE_WALK, loop_t0, f"ball moved out of reach {np.round(xyz_cal*100,1)} cm")
                        else:
                            far_since = None

                        if mode == MODE_PUNCH and phase == WAIT and in_box and (loop_t0 - last_recover_end > 1.0) and (loop_t0 - blend_t0 >= BLEND_DUR):
                            if not vis_hist or (ts_cam != vis_hist[-1][0]):
                                if vis_hist and (loop_t0 - vis_hist[-1][2]) > 0.25:
                                    vis_hist.clear()
                                vis_hist.append((ts_cam, xyz_p.copy(), loop_t0))
                                if len(vis_hist) > 5:
                                    vis_hist.pop(0)
                            if len(vis_hist) >= 5:
                                pts = np.asarray([h[1] for h in vis_hist[-5:]], dtype=np.float64)
                                med = np.median(pts, axis=0)
                                if float(np.max(np.linalg.norm(pts - med, axis=1))) < 0.020:
                                    target_b_latched = med
                                    vis_hist.clear()
                                    phase = ATTACK; paid_est = False; atk_t0 = phase_t0 = loop_t0; hit_mark_t = -1.0
                                    print(f"[PUNCH] Ball steady (R={rad_m*100:.1f}cm) -> ATTACK {np.round((med+comp_vec)*100,1)} cm", flush=True)
                        elif mode == MODE_PUNCH and phase == ATTACK and in_box:
                            if np.linalg.norm((target_b_latched + comp_vec) - fist_b) > 0.15 and np.linalg.norm(xyz_p - target_b_latched) < 0.08:
                                target_b_latched = xyz_p.copy()
                else:
                    # Ball lost: brake smoothly to zero velocity in WALK mode
                    if mode == MODE_WALK:
                        vel_cmd *= 0.85
                        calm_since = None

            # Compute active policy target
            if mode == MODE_WALK:
                q_tgt_pol = walk_pol.step(wb, pg, vel_cmd, q_hg, dq_hg)
                q_tgt_hg = q_def_hg.copy()
                q_tgt_hg[walk_pol.pol_to_hg] = q_tgt_pol
            else:
                if phase == ATTACK:
                    elapsed = loop_t0 - atk_t0
                    xyz_cal_tgt = target_b_latched + comp_vec
                    if elapsed >= 0.08 and hit_mark_t < 0.0:
                        dist_e = float(np.linalg.norm(xyz_cal_tgt - fist_b))
                        if (dist_e < 0.040 and vel_b[0] > 0.40) or (
                            elapsed >= 0.22 and fist_b[0] >= xyz_cal_tgt[0] - 0.015 and dist_e < 0.065
                        ):
                            hit_mark_t = loop_t0
                    if (hit_mark_t > 0.0 and (loop_t0 - hit_mark_t) >= 0.04) or elapsed >= 0.65:
                        paid_est = True
                        phase = RECOVER
                        phase_t0 = loop_t0
                elif phase == RECOVER:
                    if (loop_t0 - phase_t0) >= 1.50:
                        phase = WAIT
                        phase_t0 = loop_t0
                        last_recover_end = loop_t0
                        wait_blend_t0 = loop_t0

                if phase == ATTACK:
                    xyz_cmd = target_b_latched + comp_vec
                    prog = min(max((loop_t0 - atk_t0) / 1.2, 0.0), 1.0)
                    cmd_tail = np.array([prog, 0.0, 0.0, 0.0, float(paid_est), 0.0], dtype=np.float64)
                elif phase == RECOVER:
                    xyz_cmd = NEUTRAL
                    rec = min(max((loop_t0 - phase_t0) / 1.2, 0.0), 1.0)
                    cmd_tail = np.array([1.0, 0.0, 0.0, 1.0, float(paid_est), rec], dtype=np.float64)
                else:
                    xyz_cmd = NEUTRAL
                    b_alpha = min(max((loop_t0 - wait_blend_t0) / 0.8, 0.0), 1.0)
                    rec_tail = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
                    wait_tail = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    cmd_tail = (1.0 - b_alpha) * rec_tail + b_alpha * wait_tail

                cmd9 = np.concatenate([xyz_cmd, cmd_tail])
                q_pol = q_hg[punch_pol.pol_to_hg]
                dq_pol = dq_hg[punch_pol.pol_to_hg]
                obs = np.concatenate([pg, np.zeros(3), wb, q_pol - punch_pol.q_def_pol, dq_pol, last_action_punch, cmd9])
                act_pol = punch_pol(obs)
                last_action_punch = act_pol
                q_tgt_hg = q_def_hg.copy()
                q_tgt_hg[punch_pol.pol_to_hg] = punch_pol.q_def_pol + punch_pol.scale_pol * act_pol

            # 0.30s smooth crossfade across WALK <-> PUNCH mode transitions
            sw_alpha = min(max((loop_t0 - blend_t0) / BLEND_DUR, 0.0), 1.0)
            q_send_hg = (1.0 - sw_alpha) * blend_from_hg + sw_alpha * q_tgt_hg
            q_prev_tgt_hg = q_send_hg
            send_cmd(q_send_hg, kp_hg, kd_hg)

            log_buf["t"].append(loop_t0)
            log_buf["mode"].append(mode)
            log_buf["phase"].append(phase)
            log_buf["pg"].append(pg)
            log_buf["wb"].append(wb)
            log_buf["q_hg"].append(q_hg)
            log_buf["vel_cmd"].append(vel_cmd.copy())
            log_buf["q_tgt_hg"].append(q_send_hg)
            log_buf["fist_b"].append(fist_b)
            log_buf["ball_cal"].append(ball_cal_log)

            dt = time.monotonic() - loop_t0
            if dt < 0.02:
                time.sleep(0.02 - dt)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        send_damping_and_exit()


if __name__ == "__main__":
    main()
