from pathlib import Path
base=Path(__file__).parent
p=base/'src/source/rsl_rl_amp/rsl_rl_amp'
def patch(path,pairs):
 f=p/path;s=f.read_text(encoding='utf8');s=s.replace('import torch\n','import torch\nimport amp_sync\n',1)
 for a,b in pairs:
  assert s.count(a)==1,(path,a);s=s.replace(a,b)
 compile(s,path,'exec');f.write_text(s,encoding='utf8')
patch('algorithms/amp_ppo/amp_ppo.py',[('kl_mean = torch.mean(kl)','kl_mean = amp_sync.avg(torch.mean(kl))'),('                loss.backward()','                loss.backward()\n                amp_sync.reduce_grads(self.optimizer)'),('self.amp_normalizer.update(policy_state.cpu().numpy())','amp_sync.update_stats(self.amp_normalizer, policy_state, expert_state)'),('self.amp_normalizer.update(expert_state.cpu().numpy())','# joint moment reduction above')])
patch('storage/rollout_storage.py',[('self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)','self.advantages = amp_sync.advantages(self.advantages)')])
patch('runners/amp_on_policy_runner.py',[('        for it in range(self.current_learning_iteration, tot_iter):','        amp_sync.start(self.alg)\n        for it in range(self.current_learning_iteration, tot_iter):'),('            self.log(locals())','            self.log(locals())\n                print("BENCH", amp_sync.rank, it, collection_time, learn_time, time.perf_counter(), flush=True)'),('        self.current_learning_iteration += num_learning_iterations','        amp_sync.check(self.alg,"final")\n        self.current_learning_iteration += num_learning_iterations')])
