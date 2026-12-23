from pathlib import Path
import sys,tarfile,io
sys.path.insert(0,str(Path.cwd().parents[2]/'tmp'))
from amp_speed_ssh import remote
def orig(name):return Path('orig_'+name).read_text(encoding='utf8')
def replace(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
s=orig('commands.py')
s=replace(s,'        # command buffers','''        # 物理步每 5ms 采样，单个控制步内任一物理步达标都保留。
        self._sub_hit = torch.zeros_like(self._valid_episode)
        self._sub_geom = torch.zeros_like(self._valid_episode)
        self._legacy_seen = torch.zeros_like(self._valid_episode)
        self._legacy_total = torch.zeros((),device=self.device,dtype=torch.long)
        self._phase_mix = 1.0
        self._sub_index = 0
        self._collecting = False
        self._sampler_ready = False
        # command buffers''')
s=replace(s,'        was_valid=self._valid_episode[env_ids]', '''        if not self._sampler_ready:
            self._bind_physics_sampler(self._env)
            self._sampler_ready = True
        was_valid=self._valid_episode[env_ids]
        self._legacy_total += (self._legacy_seen[env_ids] & was_valid).sum()
        self._legacy_seen[env_ids] = False
        self._sub_hit[env_ids] = False
        self._sub_geom[env_ids] = False''')
s=replace(s,'    def _update_hit_info(self):','''    def _bind_physics_sampler(self, env):
        # 仅在当前任务实例内挂接。reset 的场景刷新不计为物理步。
        assert env.cfg.decimation == 4 and abs(env.physics_dt - .005) < 1.e-8
        original_pre = env.recorder_manager.record_pre_step
        original_update = env.scene.update
        def begin_control_step(*args, **kwargs):
            result = original_pre(*args, **kwargs)
            self._sub_index = 0
            self._sub_hit.zero_()
            self._sub_geom.zero_()
            self._collecting = True
            return result
        def after_physics(*args, **kwargs):
            result = original_update(*args, **kwargs)
            if self._collecting:
                self._sub_index += 1
                self._sample_physics(self._sub_index)
                self._collecting = self._sub_index < env.cfg.decimation
            return result
        env.recorder_manager.record_pre_step = begin_control_step
        env.scene.update = after_physics

    def _sample_physics(self, substep):
        # common_step_counter 在四个物理步全部结束后才加一，按整数物理步比较边界。
        env = self._env
        ticks = (env.common_step_counter - self._sampled_at_step) * env.cfg.decimation + substep
        lo, hi = self.cfg.ranges.punch_expected_time_range
        inside = (ticks >= round(lo/env.physics_dt)) & (ticks <= round(hi/env.physics_dt))
        matches = self._geometry()
        self._sub_geom |= matches
        self._sub_hit |= matches & inside
        if substep == env.cfg.decimation:
            self._legacy_seen |= matches & inside

    def _update_hit_info(self):
        # 读取本控制步内累计的结果，重复读不会推进时钟或再次发奖。
        self.geom_hit = self._sub_geom.clone()
        self.on_time_hit = self._sub_hit.clone()

    def _geometry(self):''')
s=replace(s,'''        on_time = geom_hit & self._is_expected_hit_time
        
        self.geom_hit = geom_hit
        self.on_time_hit = on_time''','''        return geom_hit''')
a=s.index('        # 这里变量名 std');b=s.index('    # 【函数总览 UniformPunchCommand.is_punch_action_time',a)
s=s[:a]+'''        # 最终时间输入从回合开始递增，到 1.1s 饱和。旧模型微调时逐步过渡。
        new = (self._elapsed_time / self.cfg.ranges.punch_action_time_range[1]).clamp(0, 1)
        if self._phase_mix >= 1.0:
            return new
        lo, hi = self.cfg.ranges.punch_expected_time_range
        old = ((self._elapsed_time - (lo + hi) / 2) / (hi - lo)).clamp(0, 1)
        return torch.lerp(old, new, self._phase_mix)

'''+s[b:]
Path('commands.py').write_bytes(s.encode())


ver=Path('../validation/verify_motion.py').read_text(encoding='utf8')
ver=ver[:ver.index('        import numpy as np')]+'''        c=command
        assert c._sampler_ready
        c._phase_mix=0.
        env.unwrapped.common_step_counter=0
        c._frame_step=-1
        env.unwrapped.reset(seed=args_cli.seed)
        obs=env.get_observations()
        sampled=[]
        old=env.unwrapped.scene.update
        def probe(*args,**kw):
            ret=old(*args,**kw)
            delta=c.target_pos_w-c.hand_pos_w
            distance=delta.norm(dim=-1)
            projection=(c.hand_lin_vel_w*delta).sum(-1)/distance.clamp_min(1.e-6)
            sampled.append((distance<.05)&(projection>.5))
            return ret
        env.unwrapped.scene.update=probe
        events=[]
        prev=c._sample_physics
        def record(i):
            prev(i)
            events.append(i)
        c._sample_physics=record
        paid=[]
        reward_id=env.unwrapped.reward_manager.active_terms.index('punch_success_reward')
        for j in range(150):
            obs,_,done,infos=env.step(policy(obs),not_amp=True)
            paid.append(torch.stack([env.unwrapped.reward_manager._step_reward[:,reward_id].clone(),done.float()],1))
        assert events==[1,2,3,4]*150 and len(sampled)==600
        x=torch.stack(sampled);r=torch.stack(paid)
        valid=(r[:,:,1].cumsum(0)-r[:,:,1])==0
        x &= valid.repeat_interleave(4,dim=0)
        x[:99]=False;x[200:]=False
        fine=x.reshape(150,4,-1).any(1)
        first=fine & (fine.long().cumsum(0)==1)
        assert torch.equal((r[:,:,0]>0)&valid,first)
        print('PASS_HIT',int(x.any(0).sum()),int(x[3::4].any(0).sum()),int(first.sum()),float(r[:,:,0].max()),flush=True)
        assert x.any(0).sum()>x[3::4].any(0).sum()
        c._phase_mix=1.
        env.unwrapped.reset(seed=args_cli.seed)
        obs=env.get_observations()
        for j in range(56):
            mask=c._elapsed_time[:,0].isclose(torch.tensor(j*.02,device=device),atol=1.e-5)
            assert mask.any()
            assert torch.allclose(c.actor_command[mask,3],torch.full_like(c.actor_command[mask,3],j/55.),atol=1.e-5)
            if j in (0,24,25,55):print('PASS_TIME',j,c.actor_command[mask,3].mean().item(),flush=True)
            obs,_,done,infos=env.step(policy(obs),not_amp=True)
        print('PASS_ALL',flush=True)
'''+ver[ver.index('    except BaseException:'):]
sh=Path('../validation/diag.sh').read_text().replace('diag_motion.py','check_timing_v2.py').replace('source/amp_tasks','timing_v2/amp_tasks').replace('diag5000/ball.json','timing_v2/ball.json')
files={'timing_v2/amp_tasks/amp_tasks/others/g1_punch_hit/mdp/commands.py':s,'scripts/factoryIsaac/check_timing_v2.py':ver,'timing_v2/check.sh':sh}
def send(files,cmd):
 b=io.BytesIO()
 with tarfile.open(fileobj=b,mode='w:gz') as tf:
  for f,text in files.items():
   if f.endswith('.py'):compile(text,f,'exec')
   data=text.encode();h=tarfile.TarInfo(f);h.size=len(data);tf.addfile(h,io.BytesIO(data));Path(Path(f).name).write_bytes(data)
 remote('205','set -e\ncd ~/WMZ/amp_ball_20261222\numask 077\n'+cmd,b.getvalue(),timeout=40).check_returncode()
if __name__=='__main__':
 send(files,'''mkdir -p timing_v2
if ! test -d timing_v2/amp_tasks; then cp -r source/amp_tasks timing_v2/; fi
tar xzf -
tmux new-session -d -s wmz_timing_check 'bash timing_v2/check.sh >timing_v2/check.log 2>&1'
''')
