"""Static URDF position IK; does not assert collision or dynamic feasibility."""
from pathlib import Path
import itertools
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
urdf = ET.parse(HERE/'g1_29dof.urdf').getroot()
joints = {j.find('child').get('link'): j for j in urdf.findall('joint')}
chain = []
link = 'right_wrist_roll_link'
while link in joints:
    joint = joints[link]
    chain.append(joint)
    link = joint.find('parent').get('link')
chain.reverse()
names = ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
         'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
         'right_shoulder_yaw_joint', 'right_elbow_joint']
bounds = {}
for joint in chain:
    if joint.get('name') in names:
        lim = joint.find('limit')
        lo, hi = float(lim.get('lower')), float(lim.get('upper'))
        mid, half = (lo+hi)/2, (hi-lo)*0.9/2
        bounds[joint.get('name')] = (mid-half, mid+half)
lower, upper = np.array([bounds[n] for n in names]).T

def fk(values):
    angles = dict(zip(names, values))
    transform = np.eye(4)
    for joint in chain:
        origin = joint.find('origin')
        local = np.eye(4)
        if origin is not None:
            local[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            local[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        transform = transform @ local
        angle = angles.get(joint.get('name'), 0.0)
        if angle:
            axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            local = np.eye(4)
            local[:3, :3] = Rotation.from_rotvec(axis*angle).as_matrix()
            transform = transform @ local
    return transform[:3, 3]

previous = json.loads((HERE/'previous_reachability.json').read_text())
errors = [np.linalg.norm(fk([s['joint_positions'].get(n, 0.0) for n in names])-s['target_b'])
          for s in previous['solutions']]
assert max(errors) < 1e-6, errors
center = np.array([0.24, -0.18, 0.24])
rng = np.random.default_rng(20261103)
initial = np.array([previous['solutions'][0]['joint_positions'].get(n, 0.0) for n in names])
solutions = []
for scale in [3, 5]:
    for offset in itertools.product([-1, 0, 1], repeat=3):
        target = center + 0.02*scale*np.array(offset)
        best = None
        for start in [initial, *[rng.uniform(lower, upper) for _ in range(4)]]:
            result = least_squares(lambda q: fk(q)-target, np.clip(start, lower+1e-6, upper-1e-6),
                                   bounds=(lower, upper), max_nfev=250,
                                   ftol=1e-10, xtol=1e-10, gtol=1e-10)
            error = float(np.linalg.norm(result.fun))
            if best is None or error < best[0]:
                best = error, result.x
            if error < 1e-5:
                break
        error, angles = best
        solutions.append({'scale':scale, 'target_b':target.tolist(), 'achieved_b':fk(angles).tolist(),
                          'error_m':error, 'joint_positions':dict(zip(names, angles.tolist()))})
report = {'meaning':'Static wrist-origin position IK on 27 grid points per box, using the three waist and four right-arm joints within 90% URDF joint limits; not a balance, collision, or dynamic guarantee.',
          'previous_fk_max_error_m':max(errors), 'solutions':solutions,
          'max_error_m':max(s['error_m'] for s in solutions)}
(HERE/'reachability_grid.json').write_text(json.dumps(report, indent=2))
assert report['max_error_m'] < 0.01, report['max_error_m']
print(json.dumps({'grid_points':len(solutions), 'max_error_m':report['max_error_m']}))
