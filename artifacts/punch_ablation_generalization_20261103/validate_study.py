"""Fail the foreground queue when a process exits without complete results."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

RUN = Path(__file__).resolve().parent
plan = json.loads((RUN/'study_plan.json').read_text())
progress_path = RUN/'progress.json'
progress = json.loads(progress_path.read_text()) if progress_path.exists() else {'completed':[]}

def stamp():
    return datetime.now(timezone.utc).isoformat()

def write():
    temp = RUN/'progress.tmp'
    temp.write_text(json.dumps(progress,indent=2))
    temp.replace(progress_path)

mode = sys.argv[1]
if mode == 'model_c':
    match = [r['checkpoint'] for r in progress['completed'] if r['name']=='C_formal']
    assert len(match)==1, 'Formal model not validated'
    print(match[0])
elif mode == 'starting':
    job = plan['jobs'][int(sys.argv[2])]
    progress.update(status='RUNNING', current_job=job['name'], updated_at=stamp())
    write()
    print('[STUDY_START]',job['name'],flush=True)
elif mode == 'completed':
    job = plan['jobs'][int(sys.argv[2])]
    folder = Path(job['folder'])
    row = {'name':job['name'],'kind':job['kind'],'completed_at':stamp()}
    if job['kind']=='train':
        effective=json.loads((folder/'effective_config.json').read_text())
        assert effective['num_envs']==job['num_envs']
        assert effective['iterations']==job['iterations']
        assert effective['seed']==42 and effective['resume'] is False
        assert effective['algorithm_class']=='AMPPPOWeighted'
        assert effective['old_speed_weight']==0.3 and effective['success_weight']==50.0
        assert effective['episode_length_s']==3 and effective['physics_dt']==0.005 and effective['decimation']==4
        assert effective['target_ranges_b']==plan['training_ranges']
        model=Path(effective['log_dir'])/f"model_{job['iterations']}.pt"
        assert model.is_file(), str(model)
        with zipfile.ZipFile(model) as z:
            assert z.testzip() is None
        row.update(checkpoint=str(model),sha256=hashlib.sha256(model.read_bytes()).hexdigest(),effective_config=effective)
    else:
        result=json.loads((folder/'result.json').read_text())
        assert result['completed_episodes']==result['requested_episodes']==320
        assert len(result['episode_results'])==320 and not result['stopped_by_step_limit']
        assert result['seed']==job['seed'] and result['num_envs']==32
        assert result['algorithm_class']=='AMPPPOWeighted'
        assert result['episode_length_s']==3 and result['control_dt_s']==0.02
        assert result['target_range_scale']==job['scale']
        assert result['fixed_target_b'] is None and result['canonical_reset'] is False
        expected={}
        for axis,(lo,hi) in plan['training_ranges'].items():
            center,half=(lo+hi)/2,(hi-lo)*job['scale']/2
            expected[axis]=[center-half,center+half]
            assert all(abs(a-b)<1e-8 for a,b in zip(result['target_ranges_b'][axis],expected[axis]))
        assert sum(r['on_time_hit'] for r in result['episode_results'])==result['hit_successes']
        for r in result['episode_results']:
            assert math.isfinite(r['min_distance_m'])
            assert all(expected[a][0]-1e-5 <= v <= expected[a][1]+1e-5
                       for a,v in zip(['pos_x','pos_y','pos_z'],r['initial_target_b']))
        ood=[r for r in result['episode_results'] if not r['in_training_target_box']]
        row.update(model=job['model'],scale=job['scale'],seed=job['seed'],
                   episodes=320,hits=result['hit_successes'],hit_rate=result['hit_success_rate'],
                   early_terminations=result['fall_or_early_termination'],
                   mean_min_distance_m=result['mean_min_hand_distance_m'],
                   outside_training_box_episodes=len(ood),
                   outside_training_box_hits=sum(r['on_time_hit'] for r in ood),
                   usd_reachability_points=len(result['usd_reachability']),result_file=str(folder/'result.json'))
    progress['completed'].append(row)
    progress.update(updated_at=stamp())
    write()
    print('[STUDY_COMPLETE]',json.dumps(row),flush=True)
elif mode == 'final':
    code=int(sys.argv[2])
    progress.update(status='SUCCEEDED' if code==0 and len(progress['completed'])==len(plan['jobs']) else 'FAILED',
                    shell_exit_code=code,updated_at=stamp())
    write()
    (RUN/'study_summary.json').write_text(json.dumps(progress,indent=2))
    print('[STUDY_FINAL]',progress['status'],len(progress['completed']),flush=True)
else:
    raise ValueError(mode)
