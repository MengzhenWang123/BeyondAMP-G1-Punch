"""CPU regression checks using actual command methods, without starting Isaac Sim."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch

root = Path(__file__).resolve().parents[2]
source = root / 'source/amp_tasks/amp_tasks/others/g1_punch_hit/mdp/commands.py'
base_source = Path('/home/isaac/IsaacLab/source/isaaclab/isaaclab/managers/command_manager.py')
def methods(path, name, wanted):
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    found = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in found} == set(wanted)
    return found

def rotate(q, v):
    xyz = q[:, 1:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[:, :1] * t + torch.cross(xyz, t, dim=-1)
def inverse(q, v):
    q = q.clone(); q[:, 1:] *= -1
    return rotate(q, v)

body = methods(base_source, 'CommandTerm', ['compute', '_resample'])
body += methods(source, 'UniformPunchCommand', [
    '_resample_command', '_update_command', '_refresh_time_flags', '_update_metrics', '_update_hit_info',
    'target_pos_w', 'target_pos_b', 'is_expected_hit_time', 'is_punch_action_time', 'is_post_action', 'skill_progress'])
module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='Probe', bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[]))
scope = {'torch': torch, 'Sequence': list, 'quat_apply': rotate, 'quat_apply_inverse': inverse}
exec(compile(module, str(source), 'exec'), scope)
p = scope['Probe'](); n = 8
p.device = 'cpu'; p.num_envs = n
cfg_ast = next(x for x in ast.parse(source.read_text()).body if isinstance(x, ast.ClassDef) and x.name == 'UniformPunchCommandCfg')
ranges_ast = next(x for x in cfg_ast.body if isinstance(x, ast.ClassDef) and x.name == 'Ranges')
ranges = {x.target.id: ast.literal_eval(x.value) for x in ranges_ast.body if isinstance(x, ast.AnnAssign)}
resample_ast = next(x.value for x in cfg_ast.body if isinstance(x, ast.AnnAssign) and x.target.id == 'resampling_time_range')
interval = eval(compile(ast.Expression(resample_ast), '<configuration>', 'eval'), {'float': float})
p.cfg = NS(resampling_time_range=interval, update_base_frame_target=True, use_duel_hand=False,
           ranges=NS(**ranges), hit_check=NS(pos_eps=0.08, vel_min=0.5))
p._env = NS(common_step_counter=0, step_dt=0.02)
position = torch.zeros(n, 3); position[:, 2] = 0.76
quat = torch.zeros(n, 4); quat[:, 0] = 1
quat[1] = torch.tensor([2**-0.5, 0, 0, 2**-0.5])
p.robot = NS(data=NS(root_pos_w=position, root_quat_w=quat))
p._p_target_b = torch.zeros(n,3); p._p_target_w = torch.zeros(n,3); p._hand_id = torch.zeros(n,1)
p._elapsed_time = torch.zeros(n,1); p._sampled_at_step = torch.zeros(n,dtype=torch.long)
p.time_left = torch.zeros(n); p.command_counter = torch.zeros(n,dtype=torch.long); p.metrics = {}
for name in ['on_time_hit','geom_hit','_is_punch_action_time','_is_expected_hit_time','_is_pre_action','_is_post_action']:
    setattr(p,name,torch.zeros(n,dtype=torch.bool))
p.hand_pos_w = torch.zeros(n,3); p.hand_lin_vel_w = torch.zeros(n,3)
torch.manual_seed(42)
p._resample(torch.arange(n))
for i, axis in enumerate(['pos_x','pos_y','pos_z']):
    assert torch.all((p.target_pos_b[:,i] >= ranges[axis][0]) & (p.target_pos_b[:,i] <= ranges[axis][1]))
assert torch.allclose(p.target_pos_w, rotate(quat,p.target_pos_b)+position)
world_before = p.target_pos_w.clone()
position[:,0] += 0.03
p._update_command()
assert torch.equal(p.target_pos_w,world_before)
assert torch.allclose(rotate(quat,p.target_pos_b)+position,world_before,atol=1e-6)
assert p._elapsed_time.max() == 0

# Deliberately valid geometric hits: only the clock determines on-time success.
p.hand_pos_w = p.target_pos_w.clone(); p.hand_pos_w[:,0] -= 0.05
p.hand_lin_vel_w[:,0] = 1
window_steps=[]
for step in range(1,501):
    p._env.common_step_counter = step
    # Training rewards read these properties before command.compute at the same control step.
    expected = 25 <= step <= 50
    assert bool(p.is_expected_hit_time.all()) == expected
    p.compute(0.02)
    before=p._elapsed_time.clone(); p._update_command()
    assert torch.equal(before,p._elapsed_time), 'repeated read advanced time'
    assert bool(p.on_time_hit.all()) == expected
    if expected: window_steps.append(step)
assert torch.all(p.command_counter == 1), 'unexpected resampling within an episode'
assert torch.allclose(p._elapsed_time,torch.full((n,1),10.0))
assert bool(p.is_post_action.all())
# Reset only environment 1; the other episode clocks and targets must survive.
other=p.target_pos_w[[0,2,3,4,5,6,7]].clone()
p._resample(torch.tensor([1])); p._update_command()
assert p._elapsed_time[1] == 0 and p._elapsed_time[0] == 10
assert torch.equal(other,p.target_pos_w[[0,2,3,4,5,6,7]])
assert not p.on_time_hit[1]
p._env.common_step_counter += 25; p._update_command()
p.hand_pos_w=p.target_pos_w.clone(); p.hand_pos_w[:,0]-=0.05
p.hand_lin_vel_w[:,0]=-1; p._update_hit_info()
assert not p.geom_hit.any(), 'motion away from the target counted as a hit'
p.hand_lin_vel_w[:,0]=1; p._update_hit_info()
assert p.on_time_hit[1], 'new episode window cannot open'
p.hand_pos_w[:,0]-=0.2; p._update_hit_info()
assert not p.geom_hit.any(), 'distant hand counted as a hit'
print(json.dumps({'status':'passed','checks':['sample_writeback','rotated_world_transform','fixed_world_target',
    'current_base_observation','control_clock','reward_window_before_command_update','idempotent_reads',
    'one_target_per_episode','partial_reset','valid_hit','reject_wrong_direction','reject_distance'],
    'open_window_control_steps':[window_steps[0],window_steps[-1]],'open_window_duration_steps':len(window_steps),
    'elapsed_after_500_steps_seconds':10.0},indent=2))
