"""Apply small CLI-only changes to frozen copies; write a foreground study queue."""
from pathlib import Path
import hashlib
import json
import shlex

HERE = Path(__file__).parent
ROOT = '/home/xiaoji/WMZ/beyondAMP'
RUN = ROOT + '/logs/punch_ablation_generalization_20261103_r1'
FROZEN = RUN + '/frozen'
PYTHON = '/home/xiaoji/miniconda3/envs/beyondamp/bin/python'
LOADER = ROOT + '/logs/punch_episode3_direct_20261031/verified_python_pinned.py'
MODEL_A = ROOT + '/logs/rsl_rl/g1_punch_hit/2026-10-31_17-18-32_episode3_single_gpu7_formal_20261031_r3/model_5000.pt'
MODEL_B = ROOT + '/logs/rsl_rl/g1_punch_hit/2026-11-01_13-58-58_episode3_success50_gpu7_formal_20261101_r1/model_5000.pt'
GPU = 6
GPU_UUID = 'GPU-a637a6f2-dc53-1949-7314-6e100a0cf5a4'

def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)

train = (HERE/'source/train.py').read_text(encoding='utf-8')
train = replace_once(train, 'parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")',
    'parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")\n'
    'parser.add_argument("--punch_old_speed_weight", type=float, choices=[0.0, 0.3], default=None)\n'
    'parser.add_argument("--study_output_dir", type=str, required=True)')
train = replace_once(train, '    # create isaac environment\n', '''    # C组仅恢复旧项；所有改动限制在本次冻结副本。
    if args_cli.task != "beyondAMP-PunchHitTask-G1-AMPBasic":
        raise ValueError("This frozen study only supports the PunchHit task")
    if args_cli.punch_old_speed_weight is not None:
        env_cfg.rewards.punch_on_time_hit_reward.weight = args_cli.punch_old_speed_weight
    import json
    import amp_tasks, beyondAMP, rsl_rl_amp, robotlib
    study_dir = Path(args_cli.study_output_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    effective = {
        "log_dir": log_dir, "num_envs": env_cfg.scene.num_envs,
        "iterations": agent_cfg.max_iterations, "seed": args_cli.seed,
        "episode_length_s": env_cfg.episode_length_s,
        "physics_dt": env_cfg.sim.dt, "decimation": env_cfg.decimation,
        "old_speed_weight": env_cfg.rewards.punch_on_time_hit_reward.weight,
        "success_weight": env_cfg.rewards.punch_success_reward.weight,
        "target_ranges_b": {name: getattr(env_cfg.commands.punch_command.ranges, name) for name in ("pos_x", "pos_y", "pos_z")},
        "algorithm_class": agent_cfg.algorithm.class_name,
        "resume": args_cli.resume,
        "module_paths": {m.__name__: m.__file__ for m in (amp_tasks, beyondAMP, rsl_rl_amp, robotlib)},
    }
    for module_path in effective["module_paths"].values():
        assert "/punch_ablation_generalization_20261103_r1/frozen/" in module_path, module_path
    (study_dir / "effective_config.json").write_text(json.dumps(effective, indent=2))
    print("[STUDY] " + json.dumps(effective), flush=True)
    # create isaac environment
''')
evaluate = (HERE/'source/evaluate_punch.py').read_text(encoding='utf-8')
evaluate = replace_once(evaluate, 'parser.add_argument("--target", type=str, required=True, help="Checkpoint path")',
    'parser.add_argument("--target", type=str, required=True, help="Checkpoint path")\n'
    'parser.add_argument("--target_range_scale", type=int, choices=[1, 3, 5], default=1)')
evaluate = replace_once(evaluate, '    if args_cli.fixed_target_b is not None:\n', '''    # 只扩大评估分布，保留策略、重置、时间窗与成功条件。
    if args_cli.target_range_scale != 1 and args_cli.fixed_target_b is not None:
        raise ValueError("Cannot combine range scaling with a fixed target")
    for axis in ("pos_x", "pos_y", "pos_z"):
        lo, hi = getattr(env_cfg.commands.punch_command.ranges, axis)
        center, half = (lo+hi)/2, (hi-lo)*args_cli.target_range_scale/2
        setattr(env_cfg.commands.punch_command.ranges, axis, (center-half, center+half))
    if args_cli.fixed_target_b is not None:
''')
evaluate = replace_once(evaluate, '        initial_sample = snapshot()\n',
    '        initial_sample = snapshot()\n'
    '        episode_target_b = command.target_pos_b.clone()\n')
evaluate = replace_once(evaluate, '"min_distance_m": min_distance, "timeout": timed_out})',
    '"min_distance_m": min_distance, "timeout": timed_out,\n'
    '                                        "initial_target_b": episode_target_b[env_id].cpu().tolist(),\n'
    '                                        "in_training_target_box": bool(((episode_target_b[env_id] >= torch.tensor([0.22, -0.20, 0.22], device=device)) & (episode_target_b[env_id] <= torch.tensor([0.26, -0.16, 0.26], device=device))).all())})')
evaluate = replace_once(evaluate, '            episode_hit[dones] = False\n',
    '            episode_target_b[dones] = command.target_pos_b[dones]\n'
    '            episode_hit[dones] = False\n')
evaluate = replace_once(evaluate, '            "fixed_target_b": args_cli.fixed_target_b,\n',
    '            "target_range_scale": args_cli.target_range_scale,\n'
    '            "fixed_target_b": args_cli.fixed_target_b,\n')
for name, text in [('train.py',train),('evaluate_punch.py',evaluate)]:
    compile(text,name,'exec')
    target=HERE/'frozen/scripts/factoryIsaac'/name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(text,encoding='utf-8',newline='\n')

jobs=[]
def train_job(label, envs, iterations):
    folder=f'{RUN}/{label}'
    tag=f'{label}_ablation_generalization_20261103_r1'
    argv=[PYTHON,LOADER,f'{FROZEN}/scripts/factoryIsaac/train.py',
          '--task=beyondAMP-PunchHitTask-G1-AMPBasic','--seed=42','--device=cuda:0',
          '--rldevice=cuda:0','--headless',f'--num_envs={envs}',f'--max_iterations={iterations}',
          '--save_interval=100',f'--run_name={tag}','--punch_old_speed_weight=0.3',
          f'--study_output_dir={folder}']
    jobs.append({'name':label,'kind':'train','argv':argv,'folder':folder,'tag':tag,'iterations':iterations,'num_envs':envs})

def eval_job(model, seed, scale):
    label=f'{model}_scale{scale}_seed{seed}'
    folder=f'{RUN}/{label}'
    checkpoint={'A':MODEL_A,'B':MODEL_B,'C':'__MODEL_C__'}[model]
    argv=[PYTHON,LOADER,f'{FROZEN}/scripts/factoryIsaac/evaluate_punch.py',
          '--task=beyondAMP-PunchHitTask-G1-AMPBasic',f'--target={checkpoint}',
          f'--seed={seed}','--device=cuda:0','--rldevice=cuda:0','--headless',
          '--num_envs=32','--episodes=320','--episode_length_s=3','--max_steps=3000',
          f'--target_range_scale={scale}',f'--output={folder}/result.json']
    if model=='B' and seed==42 and scale==5:
        argv += [f'--reachability_json={RUN}/reachability_grid.json']
    jobs.append({'name':label,'kind':'eval','argv':argv,'folder':folder,'model':model,'seed':seed,'scale':scale})

train_job('C_smoke',64,10)
for scale in [1,3,5]: eval_job('B',42,scale)
train_job('C_formal',2048,5000)
for seed in [42,43,44]:eval_job('A',seed,1)
for seed in [43,44]:
    for scale in [1,3,5]:eval_job('B',seed,scale)
for seed in [42,43,44]:eval_job('C',seed,1)

shell=['#!/usr/bin/env bash','set -euo pipefail',f'cd {shlex.quote(ROOT)}','set +u',
       'source /home/xiaoji/miniconda3/etc/profile.d/conda.sh',
       'conda activate /home/xiaoji/miniconda3/envs/beyondamp','set -u',
       f'export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={GPU_UUID}',
       'export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8',
       'export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1',
       'export PYTHONPATH='+shlex.quote(':'.join(f'{FROZEN}/source/{p}' for p in ['amp_tasks','beyondAMP','rsl_rl_amp','robotlib']))+':${PYTHONPATH:-}',
       'trap \'rc=$?; python3 '+shlex.quote(RUN+'/validate_study.py')+' final "$rc"; exit "$rc"\' EXIT']
for i,job in enumerate(jobs):
    folder=job['folder']
    job['argv'] += ['--kit_args', f'--portable-root {folder}/kit --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu={GPU} --/log/file={folder}/kit.log']
    shell += [f'mkdir -p {shlex.quote(folder)}/kit',
              'python3 '+shlex.quote(RUN+'/validate_study.py')+f' starting {i}']
    if job.get('model')=='C':
        shell += [f'MODEL_C=$(python3 {shlex.quote(RUN+"/validate_study.py")} model_c)']
    command=shlex.join(job['argv'])
    if job.get('model')=='C':
        command=command.replace('--target=__MODEL_C__','--target="$MODEL_C"')
    shell += [command, 'python3 '+shlex.quote(RUN+'/validate_study.py')+f' completed {i}']
manifest={'root':ROOT,'run':RUN,'frozen':FROZEN,'gpu_index':GPU,'gpu_uuid':GPU_UUID,
          'jobs':jobs,'seeds':[42,43,44], 'evaluation_episodes_per_seed':320,
          'training_ranges':{'pos_x':[0.22,0.26],'pos_y':[-0.20,-0.16],'pos_z':[0.22,0.26]},
          'source_change':'Frozen train CLI reward override; frozen eval CLI range scaling and per-episode initial targets; original project untouched.'}
(HERE/'study_plan.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(HERE/'run_study.sh').write_text('\n'.join(shell)+'\n',encoding='utf-8',newline='\n')
print('Prepared',len(jobs),'sequential jobs; one physical GPU.')
