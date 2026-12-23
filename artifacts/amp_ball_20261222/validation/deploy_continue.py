from pathlib import Path
import sys,io,tarfile
sys.path.insert(0,str(Path.cwd().parents[2]/'tmp'))
from amp_speed_ssh import remote
runner=Path('amp_on_policy_runner.py').read_text(encoding='utf8')
runner=runner.replace("        # self.current_learning_iteration = loaded_dict['iter']",'''            self.current_learning_iteration=int(loaded_dict['iter'])
            alg=self.alg
            alg.learning_rate=float(alg.optimizer.param_groups[0]['lr'])
            steps={int(v['step'].item()) for v in alg.optimizer.state.values() if 'step' in v}
            assert self.current_learning_iteration==5000 and steps=={100000},steps
            assert alg.rescore_interval==100 and alg.amp_normalizer is not None
            scores,_,_=alg._compute_transition_scores()
            alg.amp_data.update_weights(alg._score_to_weight(scores,alg.weight_update_coef))
            alg.rescore_ptr=100
            print('BALL_RESUME',self.current_learning_iteration,steps,alg.learning_rate,alg.rescore_ptr,alg.amp_data.weights.numel(),flush=True)''')
runner=runner.replace('if it % self.save_interval == 0:', 'if (it+1) % self.save_interval == 0 and it+1<tot_iter:\n                self.completed=it+1').replace("'model_{}.pt'.format(it)","'model_{}.pt'.format(it+1)").replace("'iter': self.current_learning_iteration,","'iter': max(self.current_learning_iteration,getattr(self,'completed',0)),\n            'expert_weights': self.alg.amp_data.weights, 'rescore_ptr': self.alg.rescore_ptr,")
runner=runner.replace("self.tot_time / (locs['it'] + 1)","self.tot_time / (locs['it'] + 1 - self.current_learning_iteration)").replace("locs['num_learning_iterations'] - locs['it']","locs['num_learning_iterations'] + self.current_learning_iteration - locs['it'] - 1")
runner=runner.replace('assert ball.cfg.train_course and self.env.num_envs == 4096', '''assert not ball.cfg.train_course and self.env.num_envs == 4096
        assert self.current_learning_iteration==5000 and tot_iter==8000
        assert ball.course()[1]==0.05 and (ball._radius==0.05).all()''')
train=Path('train.py').read_text(encoding='utf8').replace('env_cfg.commands.punch_command.train_course=True','assert args_cli.resume and not args_cli.reset_optimizer and args_cli.max_iterations==3000\n        env_cfg.commands.punch_command.train_course=False')
sh=Path('../train_ball.sh').read_text(encoding='utf8').replace('tag="ball4096_', 'tag="extend8000_').replace('> current','> current8000').replace('$PWD/source/rsl_rl_amp:', '$PWD/extend8000/rsl_rl_amp:').replace('scripts/factoryIsaac/train.py','scripts/factoryIsaac/train_extend8000.py --resume --checkpoint "$PWD"/logs/rsl_rl/g1_punch_hit/*145807/model_5000.pt').replace('--max_iterations=5000','--max_iterations=3000')
content={'scripts/factoryIsaac/train_extend8000.py':train,'extend8000/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py':runner,'extend8000/start.sh':sh}
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w:gz') as tf:
 for name,text in content.items():
  if name.endswith('.py'):compile(text,name,'exec')
  data=text.encode();h=tarfile.TarInfo(name);h.size=len(data);tf.addfile(h,io.BytesIO(data));Path('continue_'+Path(name).name).write_bytes(data)
remote('205','''set -e
cd ~/WMZ/amp_ball_20261222
umask 077
mkdir extend8000
cp -r source/rsl_rl_amp extend8000/
tar xzf -
bash -n extend8000/start.sh
tmux new-session -d -s wmz_ball8000 'bash extend8000/start.sh'
''',b.getvalue(),timeout=30).check_returncode()
