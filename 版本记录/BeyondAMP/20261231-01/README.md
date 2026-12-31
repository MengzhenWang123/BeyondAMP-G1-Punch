# BeyondAMP G1 v7.0-walk-to-punch Release Report (2026-12-31)

## 1. Upgrade Overview

Upgrades the Unitree G1 EDU (29-DoF + BrainCo Revo 2 Dexterous Hands + Orbbec Gemini 335 RGB-D) system from **stationary visual punching (`v6.0-final`)** to **adaptive-vision, multi-terrain soft-contact Visual Walk-to-Punch (`v7.0`)**:

1. **Upgrade 1 — Adaptive 3D Sphere-Center Vision (`deploy_g1_pc2/gemini335_ball_tracker.py`)**:
   - Replaces legacy front-surface depth lookup (which required per-ball `-5.3 cm` Z recalibration whenever ball diameter changed) with:
     - **`ray` mode (`0.07 ms/frame`)**: Exact perspective tangent-cone radius estimation $R_{\text{est}}$ from filled silhouette area + off-axis ellipse area correction ($\cos^{3/2}\alpha$) + inward optical-ray shift to the true 3D sphere center.
     - **`sphere_fit` mode (`0.40 ms/frame`)**: Uses $R_{\text{est}}$ as radius prior and solves a 4-step Huber-weighted Gauss-Newton 3D hemisphere fit over all valid depth points inside the ball mask (eliminates front-cap depth/radius degeneracy and improves partial-occlusion accuracy).
   - Adds pluggable detector backend (`--detector hsv` zero-dep default, `--detector yolo` for YOLOv8n/YOLO11n COCO `sports ball` or custom classes).
   - Synthetic ray-traced RGB-D benchmark (`±2 mm` depth noise, 4 cm ping-pong → 7 cm balloon → 14 cm volleyball → 24 cm basketball):
     - Legacy `surface`: `1.92 ~ 11.69 cm` 3D error
     - New `ray`: **`0.02 ~ 0.24 cm`**
     - New `sphere_fit`: **`0.01 ~ 0.05 cm`** (`0.64 cm` even under 30% occlusion)

2. **Upgrade 2 — Multi-Terrain + PhysX Soft-Contact + Tight-PD Blind Locomotion (`g1_walk_mt`)**:
   - **4-Terrain Curriculum (`MULTI_TERRAIN_SOFT_CFG`, `curriculum=True`)**:
     - Flat (`30%`) + Micro-Rough `±2 cm` (`35%`) + Mild Slope `0~6.9°` (`20%`) + Low Bumps `1~3 cm` (`15%`).
   - **PhysX 5 Compliant Soft-Contact Modeling**:
     - `RigidBodyMaterialCfg(compliant_contact_stiffness=60000.0, compliant_contact_damping=1500.0)` → empirically calibrated to `~4.4 mm` two-foot static compression (`~8 mm` single-leg), matching real EVA foam anti-slip mats without inflating whole-body PD randomization.
   - **Tightened PD Randomization**:
     - Whole-body `kp ×[0.90, 1.10], kd ×[0.85, 1.15]` (ankle slightly wider `~[0.83, 1.14]`), Revo 2 wrist mass `+0.30..0.55 kg/hand`, floor friction `0.25..1.35`, external pushes `±0.5 m/s`.
   - **Asymmetric Actor-Critic (Zero Mocap / Zero Depth-in-Actor)**:
     - **Actor (`480` dims)**: 5-frame term-major proprioceptive history (`base_ang_vel*0.2`, `projected_gravity`, `velocity_commands`, `joint_pos_rel`, `joint_vel_rel*0.05`, `last_action`) — **no `base_lin_vel`, no depth map**.
     - **Critic (`880` dims)**: 5-frame privileged history with true `base_lin_vel` + `77`-ray local `height_scan`.
     - **AMP (`58` dims)**: Absolute physical `[joint_pos, joint_vel]` (elevation-invariant) trained on clean 233.3 s (11,665 frames @ 50 Hz, upright `z=0.701..0.815 m`) LAFAN1 `walk1_subject1` G1 data.
     - **Key Diagnostic Fix (`v1 → v2`)**: Aligned `amp_reward_coef` (`0.5 → 0.025`) to IsaacLab `RewardManager`'s `dt = 0.02` scaling (`amp_task_reward_lerp = 0.5`), eliminating 95%-AMP dominance and raising episode survival from `446/1000` (`4.3%` timeout) to **`1000/1000` (`99.14%` timeout)** with `track_lin_vel_xy = 1.85/2.0` (`lin_vel` curriculum maxed at `0.90 m/s`) and `track_ang_vel_z = 0.96/1.2` (`ang_vel` curriculum maxed at `0.80 rad/s`).

3. **Dual-Policy Visual Walk-to-Punch Controller (`deploy_g1_pc2/deploy_walk_punch_pc2.py`)**:
   - Shares exact `G1_CYLINDER_CFG` PD gains and `G1_ACTION_SCALE` between `walk_mt_4000.npz` and `v6.0` `policy_5100_v60.npz`.
   - Maps calibrated 3D ball center to `(vx, vy, vyaw)` (with minimum stepping floor above the `0.10` stand-still deadzone), brakes cleanly inside sweet spot, and performs a `0.30 s` joint-target linear crossfade into `v6.0` punching.

## 2. MuJoCo Zero-Shot Sim2Sim Verification (`walk_mt_4000.npz` + `policy_5100_v60.npz`)

Test conditions: **Revo 2 `+0.40 kg/hand` + `0.35` low friction + soft compliant floor (`solref=[0.025, 1.0]`) + `±0.40 m/s` external pushes + zero mocap (`5`-frame proprioceptive history only)**.

- **6-Command Walking Stress**: `6/6 (100%)` survival — Stand tilt `1.4°`, FwdSlow `0.35 / 0.40`, FwdFast `0.62 / 0.70`, TurnL `+0.61 / +0.60`, TurnR `-0.63 / -0.60`, Side tilt `0.8°`.
- **20-Episode Randomized End-to-End Walk-to-Punch** (balls at `0.85..1.40 m`, `±35°` off-axis):
  - **Survival**: **`20 / 20 (100.0%)`**
  - **Arrived & Crossfaded**: **`19 / 20 (95.0%)`**, median approach time **`2.90 s`**
  - **End-to-End `<= 3 cm` Hit Rate**: **`19 / 20 (95.0%)`** (`19/19 = 100%` conversion upon arrival)
  - **Median Punch Error**: **`2.68 cm`**

## 3. Artifacts Included in This Release
- `deploy_g1_pc2/gemini335_ball_tracker.py`
- `deploy_g1_pc2/deploy_punch_pc2.py`
- `deploy_g1_pc2/walk_history_policy.py`
- `deploy_g1_pc2/deploy_walk_punch_pc2.py`
- `releases/v7_0_walk_to_punch/walk_mt_4000.npz`
- `releases/v7_0_walk_to_punch/G1_mujoco_walk_to_punch_v3.mp4`
- `source/amp_tasks/amp_tasks/velocity/robots/g1_walk_mt/`
