#!/usr/bin/env python3
"""MuJoCo closed-loop Sim2Sim for continuous_v5 (18 s, 4 balls, no robot reset).

Everything that is *physics* runs in MuJoCo (not a replay of Isaac Lab trajectories):
  - 200 Hz physics (dt=0.005), 50 Hz policy (decimation=4), same as training
  - PD torque = K (q_target - q) - D dq, computed every physics step as MuJoCo <position> actuators
    (implicitfast integrator, force limited to the same effort limits as the Isaac Lab actuators)
  - K = armature * (2*pi*10)^2, D = 2*zeta*armature*(2*pi*10), zeta=2  (identical to robots/g1.py)
  - q_target = q_default + scale * action, scale = 0.25 * effort / K   (identical to G1_ACTION_SCALE)
  - observation = [projected_gravity, base_lin_vel_b, base_ang_vel_b, q-q_default, dq, last_action, punch_command(9)]
    with the same uniform observation noise as training (can be disabled)
The task state machine (WAIT/ATTACK/RECOVER, 30 Hz noisy target, 1-2 step delay, neutral target when no ball)
and the 200 Hz hit test (3 cm, >0.5 m/s toward target, 0.3-1.2 s window) are re-implemented in numpy.

Usage (WSL):  python3 sim2sim_mujoco.py --policy policy_1400.npz --episodes 200 --workers 4 --tag m1400
"""
import argparse
import multiprocessing as mp
import re
import time
from pathlib import Path

import mujoco as mj
import numpy as np

ART = Path("/mnt/c/Users/86133/Documents/ChatGPT/beyound/artifacts")
ROBOT = ART / "php_final_review_20261120/replay_assets/g1"

OMEGA = 2.0 * np.pi * 10.0
ZETA = 2.0
A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425

READY_FIST = np.array([0.2829, -0.1382, 0.1790])  # v5.5 Expert Frame-179 retracted chest-guard ready fist pos in torso frame
NEUTRAL = np.array([0.40, -0.12, 0.21])
FIST_OFFSET = np.array([0.167, 0.039, 0.006])
DT = 0.005
DECIM = 4
STEP_DT = DT * DECIM

# (label, attack_step, to_wait_step, clear_target_when_waiting, end_step)  -- identical to eval_4ball_v5.py
SCHEDULE = [("A", 100, 195, False, 275), ("B", 275, 370, True, 475),
            ("C", 475, 570, False, 650), ("D", 650, 745, True, 900)]
T_STEPS = 900
SHOWCASE = np.array([[0.40, -0.12, 0.21], [0.47, -0.02, 0.30], [0.33, -0.22, 0.12], [0.44, -0.19, 0.28]])
WAIT, ATTACK, RECOVER = 0, 1, 2


def joint_params(name):
    """armature, effort limit for a G1 joint (same grouping as robotlib g1.py)."""
    if "hip_pitch" in name or "hip_yaw" in name:
        return A7520_14, 88.0
    if "hip_roll" in name or "knee" in name:
        return A7520_22, 139.0 if ("knee" in name or "hip_roll" in name) else 88.0
    if "ankle" in name:
        return 2.0 * A5020, 50.0
    if name in ("waist_roll_joint", "waist_pitch_joint"):
        return 2.0 * A5020, 50.0
    if name == "waist_yaw_joint":
        return A7520_14, 88.0
    if "wrist_pitch" in name or "wrist_yaw" in name:
        return A4010, 5.0
    return A5020, 25.0  # shoulders, elbow, wrist_roll


def default_pos(name):
    if "hip_pitch" in name:
        return -0.312
    if "knee" in name:
        return 0.669
    if "ankle_pitch" in name:
        return -0.363
    if "elbow" in name:
        return 0.6
    if name == "left_shoulder_roll_joint":
        return 0.2
    if name == "left_shoulder_pitch_joint":
        return 0.2
    if name == "right_shoulder_roll_joint":
        return -0.2
    if name == "right_shoulder_pitch_joint":
        return 0.2
    return 0.0


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class Sim:
    def __init__(self, policy_npz, friction=True, obs_noise=True, torque_scale=1.0):
        p = np.load(policy_npz, allow_pickle=True)
        self.layers = [(p[f"w{i}"], p[f"b{i}"]) for i in range(4)]
        self.names = [str(n) for n in p["joint_names"]]
        self.obs_noise = obs_noise
        xml = (ROBOT / "g1_29dof.xml").read_text(encoding="utf-8")
        xml = xml.replace("./meshes/", (ROBOT / "meshes").as_posix() + "/")
        # Replace the torque motors by position actuators with the Isaac Lab PD gains.
        acts = []
        for n in self.names:
            arm, eff = joint_params(n)
            k = arm * OMEGA ** 2
            kv = 2.0 * ZETA * arm * OMEGA
            acts.append(f'<position name="{n}" joint="{n}" kp="{k:.6f}" kv="{kv:.6f}" '
                        f'forcerange="{-eff * torque_scale:.3f} {eff * torque_scale:.3f}"/>')
        xml = re.sub(r"<!--.*?-->", "", xml, flags=re.S)
        xml = re.sub(r"<actuator>.*?</actuator>", "<actuator>" + "".join(acts) + "</actuator>", xml, flags=re.S)
        xml = xml.replace("<worldbody>", '<option timestep="0.005" integrator="implicitfast"/>'
                          '<worldbody><geom type="plane" name="floor" size="0 0 .1"/>', 1)
        self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(self.m)
        if not friction:
            self.m.dof_frictionloss[:] = 0.0
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)] for n in self.names])
        self.dadr = np.array([m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)] for n in self.names])
        self.aid = np.array([mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in self.names])
        assert (self.aid >= 0).all() and (self.qadr >= 0).all()
        self.q_def = np.array([default_pos(n) for n in self.names])
        self.scale = np.array([0.25 * joint_params(n)[1] / (joint_params(n)[0] * OMEGA ** 2) for n in self.names])
        self.pelvis = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "torso_link")
        self.wrist = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        assert min(self.pelvis, self.torso, self.wrist) >= 0
        self.foot_geoms = [g for g in range(m.ngeom) if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or "").endswith("_collision")
                           and "foot" in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or "")]
        self.jacp = np.zeros((3, m.nv))

    # ------------------------------------------------------------------ helpers
    def policy(self, obs):
        h = obs
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = elu(h)
        return h

    def tip(self):
        d, m = self.d, self.m
        R = d.xmat[self.wrist].reshape(3, 3)
        pos = d.xpos[self.wrist] + R @ FIST_OFFSET
        mj.mj_jac(m, d, self.jacp, None, pos, self.wrist)
        return pos.copy(), self.jacp @ d.qvel

    def kin(self):
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)

    def reset(self, rng):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0
        q = self.q_def + rng.uniform(-0.03, 0.03, 29)  # ready_fraction=1.0 reset of the eval scripts
        d.qpos[self.qadr] = q
        d.qpos[2] = 0.9
        mj.mj_forward(m, d)
        low = min(d.geom_xpos[g][2] - m.geom_size[g][1] * abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) - m.geom_size[g][0]
                  for g in self.foot_geoms)
        d.qpos[2] = 0.9 - low + 0.001
        d.ctrl[self.aid] = self.q_def
        mj.mj_forward(m, d)
        self.kin()

    # ------------------------------------------------------------------ one episode
    def run(self, seed, balls_b, save=False):
        rng = np.random.default_rng(seed)
        self.reset(rng)
        m, d = self.m, self.d
        noise = self.obs_noise
        phase, paid, latched, slow = WAIT, False, False, False
        sampled_at = phase_start = 0
        k = 0
        target_w = None
        frames = np.tile(NEUTRAL, (3, 1))
        observed = NEUTRAL.copy()
        last_action = np.zeros(29)

        def base():
            return d.qpos[:3].copy(), d.xmat[self.pelvis].reshape(3, 3).copy()

        pos0, R0 = base()
        target_w = R0 @ NEUTRAL + pos0

        def target_b_now():
            p, R = base()
            return R.T @ (target_w - p) if latched else NEUTRAL.copy()

        def cam_noise(x):
            return x + np.clip(rng.standard_normal(3), -3, 3) * 0.005

        def build_obs():
            p, R = base()
            pg = R.T @ np.array([0.0, 0.0, -1.0])
            vb = R.T @ d.qvel[:3]
            wb = d.qvel[3:6].copy()
            qj = d.qpos[self.qadr]
            dq = d.qvel[self.dadr]
            if noise:
                vb = vb + rng.uniform(-0.5, 0.5, 3)
                wb = wb + rng.uniform(-0.2, 0.2, 3)
                qj = qj + rng.uniform(-0.01, 0.01, 29)
                dq = dq + rng.uniform(-0.5, 0.5, 29)
            xyz = frames[(k - 2) % 3] if slow else frames[(k - 1) % 3]
            if phase != ATTACK:
                xyz = NEUTRAL
            elapsed = (k - sampled_at) * STEP_DT if phase == ATTACK else 1.2
            prog = min(max(elapsed / 1.2, 0.0), 1.0)
            rec = min(max((k - phase_start) * STEP_DT / 1.2, 0.0), 1.0) if phase == RECOVER else 0.0
            cmd = np.concatenate([xyz, [prog, 0.0, float(phase == WAIT), float(phase == RECOVER),
                                        float(paid and phase != WAIT), rec]])
            return np.concatenate([pg, vb, wb, qj - self.q_def, dq, last_action, cmd])

        # per-step / per-substep records
        n_sub = T_STEPS * DECIM
        p_dist = np.zeros(n_sub)
        p_vel = np.zeros(n_sub)
        spd = np.zeros(T_STEPS); ferr = np.zeros(T_STEPS); tilt = np.zeros(T_STEPS); bspd = np.zeros(T_STEPS)
        floc = np.zeros((T_STEPS, 3))
        ph_hist = np.zeros(T_STEPS, dtype=int)
        traj = None
        if save:
            traj = {k_: [] for k_ in ("root_pos", "root_quat", "joint_pos", "hand_w", "target_w", "phase",
                                      "ball_vis", "hit", "ball_id", "dist", "hand_spd")}
        ball_id, ball_vis = -1, False
        fell_at = -1
        obs = build_obs()

        for step in range(T_STEPS):
            for bi, (lbl, t_atk, t_wait, clear, _) in enumerate(SCHEDULE):
                if step == t_atk:  # new ball appears, robot is NOT reset
                    p, R = base()
                    tb = balls_b[bi]
                    target_w = R @ tb + p
                    init = cam_noise(tb)
                    frames[:] = init
                    observed = init.copy()
                    slow = rng.random() < 0.5
                    phase, sampled_at, phase_start, paid, latched = ATTACK, k, k, False, True
                    ball_id, ball_vis = bi, True
                    obs = build_obs()
                elif step == t_wait:
                    if phase == RECOVER:
                        phase, phase_start = WAIT, k
                        if clear:
                            latched = False
                            p, R = base()
                            target_w = R @ NEUTRAL + p
                            observed = NEUTRAL.copy()
                            frames[:] = NEUTRAL
                    if clear:
                        ball_vis = False
                    obs = build_obs()

            action = self.policy(obs)
            d.ctrl[self.aid] = self.q_def + self.scale * action
            last_action = action
            sub_hit = False
            p_cur, R_cur = base()
            tb_cur = R_cur.T @ (target_w - p_cur)
            for sub in range(1, DECIM + 1):
                mj.mj_step(m, d)
                self.kin()
                tp, tv = self.tip()
                vec = target_w - tp
                dist = np.linalg.norm(vec)
                vproj = float(tv @ vec) / max(dist, 1e-6)
                tspd = float(np.linalg.norm(tv))
                cos_al = vproj / max(tspd, 1e-6)
                p_s, R_s = base()
                vx_b = float((R_s.T @ tv)[0])
                hx_b = float((R_s.T @ (tp - p_s))[0])
                tx_b = float((R_s.T @ (target_w - p_s))[0])
                fwd_ok = (vx_b > 0.50) and (cos_al > 0.70) and (hx_b <= tx_b + 0.04)
                j = step * DECIM + sub - 1
                p_dist[j], p_vel[j] = dist, (vproj if fwd_ok else -abs(vproj))
                if phase == ATTACK:
                    ticks = (k - sampled_at) * DECIM + sub
                    if 16 <= ticks <= 240 and dist < 0.03 and vproj > 0.5 and fwd_ok:
                        sub_hit = True
            k += 1
            if phase == ATTACK and sub_hit and not paid:
                paid = True
            # command update: ATTACK -> RECOVER after first hit or 1.2 s timeout
            if phase == ATTACK and (paid or (k - sampled_at) * STEP_DT >= 1.2 - 1e-9):
                phase, phase_start = RECOVER, k
            if k * 30 // 50 != (k - 1) * 30 // 50:
                observed = cam_noise(target_b_now()) if phase == ATTACK else NEUTRAL.copy()
            frames[k % 3] = observed
            obs = build_obs()

            # --- logging
            p, R = base()
            Rt = d.xmat[self.torso].reshape(3, 3)
            tp, tv = self.tip()
            local = Rt.T @ (tp - d.xpos[self.torso])
            spd[step] = np.linalg.norm(tv)
            ferr[step] = np.linalg.norm(local - READY_FIST)
            floc[step] = local
            tilt[step] = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (Rt[0, 2] ** 2 + Rt[1, 2] ** 2) * 0 - 0.0, -1, 1))) if False else \
                np.degrees(np.arccos(np.clip(Rt[2, 2], -1.0, 1.0)))
            bspd[step] = np.linalg.norm(R.T @ d.qvel[:3])
            ph_hist[step] = phase
            if save:
                traj["root_pos"].append(p); traj["root_quat"].append(d.qpos[3:7].copy())
                traj["joint_pos"].append(d.qpos[self.qadr].copy()); traj["hand_w"].append(tp)
                traj["target_w"].append(target_w.copy()); traj["phase"].append(phase)
                traj["ball_vis"].append(ball_vis); traj["hit"].append(paid); traj["ball_id"].append(ball_id)
                traj["dist"].append(np.linalg.norm(tp - target_w)); traj["hand_spd"].append(spd[step])
            pg = R.T @ np.array([0.0, 0.0, -1.0])
            if p[2] < 0.2 or abs(np.arccos(np.clip(-pg[2], -1, 1))) > 0.8:
                fell_at = step
                break

        n_done = step + 1
        out = dict(fell_at=fell_at, n_done=n_done, p_dist=p_dist, p_vel=p_vel, spd=spd, ferr=ferr, floc=floc, tilt=tilt,
                   bspd=bspd, phase=ph_hist)
        if save:
            if n_done < T_STEPS:  # pad with last frame so the video has constant length
                for key, arr in traj.items():
                    arr.extend([arr[-1]] * (T_STEPS - n_done))
            out["traj"] = {k_: np.array(v) for k_, v in traj.items()}
        return out


_SIM = None


def _init(policy, friction, noise, tscale):
    global _SIM
    _SIM = Sim(policy, friction=friction, obs_noise=noise, torque_scale=tscale)


def _work(job):
    seed, balls, save = job
    return _SIM.run(seed, balls, save)


def sample_balls(rng):
    lo = np.array([0.30, -0.24, 0.10]); hi = np.array([0.50, 0.00, 0.32])
    balls = []
    for i in range(4):
        for _ in range(50):
            b = rng.uniform(lo, hi)
            if i == 0 or np.linalg.norm(b - balls[-1]) >= 0.12:
                break
        balls.append(b)
    return np.array(balls)


def analyze(results):
    n = len(results)
    alive = np.array([r["fell_at"] < 0 for r in results])
    all4 = alive.copy()
    for bi, (lbl, t_atk, t_wait, clear, t_end) in enumerate(SCHEDULE):
        lo, hi = t_atk * 4 + 16, t_atk * 4 + 240
        h = {3: np.zeros(n, bool), 4: np.zeros(n, bool), 5: np.zeros(n, bool)}
        rep = rep8 = 0
        mind = []
        for i, r in enumerate(results):
            ok = r["fell_at"] < 0 or r["fell_at"] * 4 > hi
            if not ok:
                continue
            d_w, v_w = r["p_dist"][lo:hi + 1], r["p_vel"][lo:hi + 1]
            mind.append(d_w.min())
            for cm in (3, 4, 5):
                h[cm][i] = ((d_w < cm / 100.0) & (v_w > 0.5)).any()
            if h[3][i]:
                t_hit = lo + int(np.argmax((d_w < 0.03) & (v_w > 0.5)))
                e1 = min(t_end * 4, len(r["p_dist"]))
                di, vi = r["p_dist"][t_hit + 1:e1], r["p_vel"][t_hit + 1:e1]
                left = np.where(di >= 0.10)[0]
                if len(left):
                    j0 = left[0]
                    rep += bool(((di[j0:] < 0.05) & (vi[j0:] > 0.5)).any())
                    rep8 += bool(((di[j0:] < 0.08) & (vi[j0:] > 0.3)).any())
        all4 &= h[3]
        nh = int(h[3].sum())
        print(f"BALL_{lbl} | 3/4/5cm={nh}/{int(h[4].sum())}/{int(h[5].sum())} of {n} ({100*nh/n:.2f}%) | "
              f"median_min_dist={100*np.median(mind):.2f}cm | repeat_5cm_0.5={rep}/{nh} ({100*rep/max(1,nh):.1f}%) | "
              f"repeat_8cm_0.3={rep8}/{nh} ({100*rep8/max(1,nh):.1f}%)", flush=True)
    print(f"SURVIVAL_18S | {int(alive.sum())}/{n} ({100*alive.mean():.2f}%)", flush=True)
    print(f"E2E_ALL_4_BALLS_3CM_ALIVE | {int(all4.sum())}/{n} ({100*all4.mean():.2f}%)", flush=True)
    if (~alive).any():
        print("FALL_STEPS", sorted(int(r["fell_at"]) for r in results if r["fell_at"] >= 0)[:20], flush=True)
    surv = [r for r in results if r["fell_at"] < 0]
    if surv:
        for name, a0, a1 in (("WAIT_INIT_0.5_2.0s", 25, 100), ("REC_A_4.2_5.5s", 210, 275), ("REC_B_8.0_10.0s", 400, 475),
                             ("FINAL_WAIT_15.5_18s", 775, 900)):
            fe = np.median([r["ferr"][a0:a1].mean() for r in surv]) * 100
            fl = np.median([r["floc"][a0:a1].mean(axis=0) for r in surv], axis=0) * 100
            hs = np.median([r["spd"][a0:a1].mean() for r in surv])
            tl = np.median([r["tilt"][a0:a1].mean() for r in surv])
            bs = np.median([r["bspd"][a0:a1].mean() for r in surv])
            print(f"SEG_{name} | fist_err_cm={fe:.2f} | fist_xyz_cm=({fl[0]:+.1f},{fl[1]:+.1f},{fl[2]:+.1f}) | hand_spd={hs:.3f} | tilt_deg={tl:.2f} | base_spd={bs:.3f}", flush=True)
        att = np.concatenate([r["spd"][r["phase"] == ATTACK] for r in surv])
        pk = [r["spd"][(r["phase"] == ATTACK)].max() for r in surv if (r["phase"] == ATTACK).any()]
        print(f"ATTACK_HAND_SPEED | mean={att.mean():.2f} p95={np.percentile(att,95):.2f} peak_median={np.median(pk):.2f} "
              f"peak_max={np.max(pk):.2f} m/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=619)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_friction", action="store_true", help="zero MJCF joint frictionloss (Isaac model has none)")
    ap.add_argument("--no_noise", action="store_true", help="disable training-time observation noise")
    ap.add_argument("--torque_scale", type=float, default=1.0)
    ap.add_argument("--out", default="sim2sim_traj.npz")
    args = ap.parse_args()
    print(f"SIM2SIM policy={args.policy} episodes={args.episodes} friction={not args.no_friction} "
          f"obs_noise={not args.no_noise} torque_scale={args.torque_scale}", flush=True)
    rng = np.random.default_rng(args.seed)
    jobs = []
    for e in range(args.episodes):
        balls = SHOWCASE.copy() if e == 0 else sample_balls(rng)
        jobs.append((args.seed * 1000 + e, balls, e == 0))
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers, initializer=_init,
                                      initargs=(args.policy, not args.no_friction, not args.no_noise, args.torque_scale)) as pool:
        results = pool.map(_work, jobs, chunksize=2)
    print(f"SIM_TIME {time.time()-t0:.1f}s", flush=True)
    analyze(results)
    tr = results[0]["traj"]
    names = [str(n) for n in np.load(args.policy, allow_pickle=True)["joint_names"]]
    np.savez_compressed(
        args.out,
        root_pos=tr["root_pos"][:, None], root_quat=tr["root_quat"][:, None], joint_pos=tr["joint_pos"][:, None],
        hand_w=tr["hand_w"][:, None], target_w=tr["target_w"][:, None], phase=tr["phase"][:, None],
        ball_vis=tr["ball_vis"][:, None], hit=tr["hit"][:, None], ball_id=tr["ball_id"][:, None],
        dist=tr["dist"][:, None], hand_spd=tr["hand_spd"][:, None], balls=SHOWCASE[:, None, :], joint_names=names)
    print("SAVED", args.out, flush=True)


if __name__ == "__main__":
    main()
