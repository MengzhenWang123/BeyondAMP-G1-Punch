from make_v2 import orig,replace,send
from pathlib import Path
runner=orig('amp_on_policy_runner.py')
runner=replace(runner,'assert self.current_learning_iteration==5000 and tot_iter==8000', '''assert 5500 <= self.current_learning_iteration < tot_iter == 8000
        assert ball._sampler_ready and not ball._collecting
        assert 0 < self.phase_start <= self.current_learning_iteration
        print('V2_TIMING',self.phase_start,self.current_learning_iteration,ball._phase_mix,ball.cfg.ranges.punch_expected_time_range,flush=True)''')
runner=replace(runner,'        ball._episode_counts.zero_()\n        for it', '''        ball._episode_counts.zero_()
        ball._legacy_total.zero_()
        for it''')
runner=replace(runner,'            # 记录这一训练轮次开始采样的时间戳。','''            # 开始微调时保留旧输入，250轮平滑过渡到 t/1.1；每轮变化至多0.004。
            ball._phase_mix=min(1.,(it-self.phase_start)/249.)
            # 记录这一训练轮次开始采样的时间戳。''')
runner=replace(runner,'if it==0 or (it+1)%50==0:', 'if (it+1)%50==0:')
runner=replace(runner,'                    rate=h/max(1,n)', '''                    legacy=int(ball._legacy_total.item())
                    assert 0<=legacy<=h<=n, (n,h,legacy)
                    print('DUAL_HIT',it+1,n,legacy,h,'mix',ball._phase_mix,flush=True)
                    self.writer.add_scalar('Ball/hit_50Hz',legacy/max(n,1),it)
                    self.writer.add_scalar('Ball/hit_200Hz',h/max(n,1),it)
                    self.writer.add_scalar('Ball/phase_mix',ball._phase_mix,it)
                    ball._legacy_total.zero_()
                    rate=h/max(1,n)''')
runner=replace(runner,"            'expert_weights':", """            'timing_version': 2, 'phase_start': self.phase_start,
            'phase_mix':self.env.unwrapped.command_manager.get_term('punch_command')._phase_mix,
            'expert_weights':""")
runner=replace(runner,"        if load_optimizer:\n", """        self.phase_start=int(loaded_dict.get('phase_start',loaded_dict['iter']))
        c=self.env.unwrapped.command_manager.get_term('punch_command')
        c._phase_mix=float(loaded_dict.get('phase_mix',0.))
        if load_optimizer:
""")
a=runner.index('            assert self.current_learning_iteration==5000');b=runner.index("            print('BALL_RESUME'",a)
runner=runner[:a]+'''            assert steps=={self.current_learning_iteration*20},steps
            assert alg.rescore_interval==100 and alg.amp_normalizer is not None
            weights=loaded_dict['expert_weights']
            assert weights.shape==alg.amp_data.weights.shape and torch.isfinite(weights).all()
            alg.amp_data.weights.copy_(weights)
            alg.rescore_ptr=int(loaded_dict['rescore_ptr'])
'''+runner[b:]
train=replace(orig('train_extend8000.py'),'args_cli.max_iterations==3000','0<args_cli.max_iterations<=2500')
sh=orig('start.sh').replace('extend8000','timing_v2').replace('$PWD/source/amp_tasks:', '$PWD/timing_v2/amp_tasks:').replace('> current8000','> current_v2').replace('"$PWD"/logs/rsl_rl/g1_punch_hit/*145807/model_5000.pt','"$checkpoint"').replace('--max_iterations=3000','--max_iterations="$((8000-step))"')
sh=replace(sh,'exec 9>train.lock','''step=${1:?checkpoint step}
[[ "$step" =~ ^[0-9]+$ ]] && ((step>=5500 && step<8000)) || exit 15
checkpoint="$PWD/logs/rsl_rl/g1_punch_hit/2026-12-22_21-16-45_extend8000_20261222_211630/model_${step}.pt"
test -s "$checkpoint"
exec 9>train.lock''')
sh=replace(sh,'flock -n 9','flock -w 60 9')
sh=replace(sh,'date -Is\ncard=', 'date -Is\necho "RESUME_FROM=$checkpoint"\ncard=')
sh=replace(sh,'if free>=24000 and u<65 and samples[-1][g][1]<75:', 'if free>=28000 and u<48 and samples[-1][g][1]<65:')
name='timing_v2/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py'
files={name:runner,'scripts/factoryIsaac/train_timing_v2.py':train,'timing_v2/start.sh':sh}
send(files,'''if ! test -d timing_v2/rsl_rl_amp; then cp -r extend8000/rsl_rl_amp timing_v2/; fi
tar xzf -
bash -n timing_v2/start.sh
head -15 timing_v2/start.sh
tail -2 timing_v2/start.sh
''')
