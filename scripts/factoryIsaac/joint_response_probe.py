"""G1 fixed-base elbow lesson. No policy, training, task reset, or video.

Uses the task's actual robot and JointPositionAction configuration. The robot
is suspended with its base fixed at z=2 m, without a ground plane. Gravity and
actuators remain enabled. CSV samples actual physics, not a hand-written PD
simulation. This file requires the project's existing Isaac runtime.
"""
import argparse
import copy
import csv
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.kit_args += (' --/renderer/multiGpu/enabled=false'
                  ' --/renderer/multiGpu/autoEnable=false'
                  ' --/renderer/multiGpu/maxGpuCount=1')
launcher = AppLauncher(args, multi_gpu=False)
app = launcher.app


def main():
    import carb.settings
    import torch
    import amp_tasks  # noqa: F401: register the project's task configuration
    from isaaclab.assets import Articulation
    from isaaclab.actuators import ImplicitActuator
    from isaaclab.sim import SimulationContext
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    settings = carb.settings.get_settings()
    for name, expected in [('enabled', False), ('autoEnable', False), ('maxGpuCount', 1)]:
        actual = settings.get('/renderer/multiGpu/' + name)
        if actual != expected:
            raise RuntimeError(f'Multi-GPU setting did not take effect: {name}={actual}')

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'joint_response.csv').exists():
        raise FileExistsError('Use a new output directory to preserve previous records.')

    cfg = load_cfg_from_registry('beyondAMP-PunchHitTask-G1-AMPBasic', 'env_cfg_entry_point')
    sim_cfg = copy.deepcopy(cfg.sim)
    sim_cfg.device = args.device
    physics_dt = float(sim_cfg.dt)
    decimation = int(cfg.decimation)
    control_dt = physics_dt * decimation
    if not math.isclose(physics_dt, 0.005) or decimation != 4:
        raise RuntimeError('Task timing changed; review the lesson before running.')
    sim = SimulationContext(sim_cfg)

    robot_cfg = copy.deepcopy(cfg.scene.robot)
    robot_cfg.prim_path = '/World/Robot'
    # Only this private config copy changes; the project's training config stays intact.
    robot_cfg.spawn.articulation_props.fix_root_link = True
    robot_cfg.init_state.pos = (0.0, 0.0, 2.0)
    robot = Articulation(robot_cfg)
    sim.reset()
    if not robot.is_fixed_base:
        raise RuntimeError('Fixed-base configuration did not take effect.')
    if not all(isinstance(a, ImplicitActuator) for a in robot.actuators.values()):
        raise RuntimeError('Expected the task to use implicit actuators.')

    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),
                                   robot.data.default_joint_vel.clone())
    robot.reset()
    robot.update(physics_dt)

    # The real action class only needs this small environment interface.
    # No reward, command, termination, domain randomization or PPO manager is run.
    class ProbeEnvironment:
        pass

    env = ProbeEnvironment()
    env.scene = {'robot': robot}
    env.num_envs = 1
    env.device = sim.device
    action_cfg = copy.deepcopy(cfg.actions.joint_pos)
    action_cfg.debug_vis = False
    action = action_cfg.class_type(action_cfg, env)
    joint_name = 'right_elbow_joint'
    joint_id = robot.joint_names.index(joint_name)
    action_id = action._joint_names.index(joint_name)
    raw = torch.zeros((1, action.action_dim), device=sim.device)
    offset = float(robot.data.default_joint_pos[0, joint_id])
    raw[0, action_id] = 0.2
    action.process_actions(raw)
    scale = (float(action.processed_actions[0, action_id]) - offset) / 0.2
    if not math.isclose(offset, 0.6, abs_tol=1e-5) or not math.isclose(scale, 0.4385773139, abs_tol=1e-5):
        raise RuntimeError(f'Elbow action mapping changed: offset={offset}, scale={scale}')
    lower, upper = robot.data.soft_joint_pos_limits[0, joint_id].tolist()
    for value in (0.0, 0.2):
        if not lower < offset + scale * value < upper:
            raise RuntimeError('Requested target is outside the soft joint limits.')

    metadata = {
        'joint': joint_name, 'joint_id': joint_id, 'action_id': action_id,
        'joint_order': robot.joint_names, 'action_order': action._joint_names,
        'physics_dt_s': physics_dt, 'control_dt_s': control_dt,
        'default_angle_rad': offset, 'scale_rad_per_action': scale,
        'stiffness': float(robot.data.joint_stiffness[0, joint_id]),
        'damping': float(robot.data.joint_damping[0, joint_id]),
        'soft_limits_rad': [lower, upper],
        'fixed_base': True, 'root_height_m': 2.0, 'ground_present': False,
        'gravity_disabled': robot_cfg.spawn.rigid_props.disable_gravity,
        'policy_used': False, 'training_performed': False,
        'domain_randomization': False, 'task_resets': False,
        'phase_seconds': 1.0, 'phases': [['A_zero', 0.0], ['B_positive', 0.2], ['C_zero', 0.0]],
        'sampling': 'before each control step and after each physical step',
        'note': 'All other joints hold zero raw action (default position targets). '
                'No exact PhysX drive torque is inferred or reported.',
    }
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    fields = ['time_s', 'control_step', 'physics_step', 'phase', 'sample',
              'raw_action', 'processed_target_rad', 'buffer_target_rad',
              'actual_angle_rad', 'actual_velocity_rad_s', 'error_rad']
    count = 0
    control_step = 0
    summaries = []
    with (out / 'joint_response.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        def record(phase, sample, value):
            q = float(robot.data.joint_pos[0, joint_id])
            v = float(robot.data.joint_vel[0, joint_id])
            target = float(action.processed_actions[0, action_id])
            buffered = float(robot.data.joint_pos_target[0, joint_id])
            if not all(math.isfinite(x) for x in (q, v, target, buffered)):
                raise RuntimeError('Non-finite joint state; experiment stopped.')
            if abs(target - buffered) > 1e-6:
                raise RuntimeError('Processed action and position target buffer disagree.')
            row = dict(time_s=round(count * physics_dt, 8), control_step=control_step,
                       physics_step=count, phase=phase, sample=sample, raw_action=value,
                       processed_target_rad=target, buffer_target_rad=buffered,
                       actual_angle_rad=q, actual_velocity_rad_s=v, error_rad=target-q)
            writer.writerow(row)
            return row

        with torch.inference_mode():
            for phase, value in metadata['phases']:
                first = None
                for _ in range(round(1.0 / control_dt)):
                    if not app.is_running():
                        raise RuntimeError('Application stopped before experiment completed.')
                    control_step += 1
                    before_q = robot.data.joint_pos[:, joint_id].clone()
                    raw.zero_()
                    raw[0, action_id] = value
                    action.process_actions(raw)
                    action.apply_actions()
                    if not torch.equal(before_q, robot.data.joint_pos[:, joint_id]):
                        raise RuntimeError('Actual position changed before physics advanced.')
                    row = record(phase, 'before_physics', value)
                    if first is None:
                        first = row
                        print('[PHASE_START]', json.dumps(row), flush=True)
                    for _ in range(decimation):
                        action.apply_actions()
                        robot.write_data_to_sim()
                        sim.step(render=False)
                        robot.update(physics_dt)
                        count += 1
                        last = record(phase, 'after_physics', value)
                    f.flush()
                summaries.append({'phase': phase, 'start': first, 'end': last})
                print('[PHASE_END]', json.dumps(last), flush=True)
    summary = {'completed': True, 'control_steps': control_step, 'physics_steps': count,
               'simulation_seconds': count*physics_dt, 'phases': summaries}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('[DONE]', str(out / 'summary.json'), flush=True)


try:
    main()
finally:
    app.close()
