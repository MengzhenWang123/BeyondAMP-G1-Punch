from pathlib import Path
from make_v2 import replace,send,orig
folder=Path('../punch_recovery_v3');folder.mkdir(exist_ok=True)
def get(name):return Path(name).read_text(encoding='utf8')
c=get('commands.py')
c=replace(c,'        self._phase_mix = 1.0','''        self._strict_seen = torch.zeros_like(self._valid_episode)
        self._strict_total = torch.zeros_like(self._legacy_total)
        self._strict_step = torch.zeros_like(self._valid_episode)
        self._recover_at = torch.full((self.num_envs,),1.20,device=self.device)
        self._torso = self.robot.body_names.index('torso_link')
        # 实测默认站姿下拳端相对 torso_link 的位置，单位米。
        self._ready_xyz = torch.tensor(cfg.ready_fist_torso,device=self.device)
        self._phase_mix = 1.0''')
c=replace(c,'        self._legacy_seen[env_ids] = False','''        self._strict_total += (self._strict_seen[env_ids] & was_valid).sum()
        self._strict_seen[env_ids] = False
        self._strict_step[env_ids] = False
        self._recover_at[env_ids] = self.cfg.ranges.punch_expected_time_range[1]
        self._legacy_seen[env_ids] = False''')
c=replace(c,'            self._sub_hit.zero_()','            self._strict_step.zero_()\n            self._sub_hit.zero_()')
c=replace(c,'        if substep == env.cfg.decimation:\n            self._legacy_seen |= matches & inside','''        # 原标准并行记账。同一回合即使提前获得新奖励，也继续测原窗口。
        strict = matches & (ticks >= round(.5/env.physics_dt)) & (ticks <= round(1./env.physics_dt))
        self._strict_step |= strict
        self._strict_seen |= strict
        if substep == env.cfg.decimation:
            self._legacy_seen |= strict''')
c=replace(c,'        lo, hi = self.cfg.ranges.punch_expected_time_range\n        old =','        lo, hi = .5, 1.0  # 恢复旧模型时必须沿用它原来看到的编码\n        old =')
c=c.replace('到 1.1s 饱和','到 1.2s 饱和').replace('= (0.0, 1.1)','= (0.0, 1.2)').replace('= (0.5, 1.0)','= (0.3, 1.2)')
c=replace(c,'    train_course: bool = False','    ready_fist_torso: tuple = (0.22258, -0.20124, -0.19904)\n    train_course: bool = False')
r=orig('rewards.py').replace('raw * command.is_punch_action_time.float()', 'raw * (command.is_punch_action_time & ~command.success_reward_paid).float()')
r=replace(r,'    command.success_reward_paid |= first_hit','''    # 仅第一次命中时记录恢复起点。未打中的回合统一在 1.2 秒后恢复。
    command._recover_at.copy_(torch.where(first_hit,command._elapsed_time[:,0],command._recover_at))
    command.success_reward_paid |= first_hit''')
r+='''

# 这些奖励在成功奖励之后求值。给收拳留出移动时间，再要求低速。
def _recovery_gate(command, delay=0., ramp=.35):
    age = command._elapsed_time[:,0] - command._recover_at
    return ((age - delay)/ramp).clamp(0.,1.)


def fist_return(env,command_name):
    from isaaclab.utils.math import quat_apply_inverse
    c=env.command_manager.get_term(command_name)
    d=c.robot.data
    local=quat_apply_inverse(d.body_quat_w[:,c._torso],c.hand_pos_w-d.body_pos_w[:,c._torso])
    err2=(local-c._ready_xyz).square().sum(-1)
    return _recovery_gate(c) * torch.exp(-err2 / .30**2)


def torso_upright(env,command_name):
    c=env.command_manager.get_term(command_name)
    q=c.robot.data.body_quat_w[:,c._torso]
    # 1-cos(倾角)，转身本身不会改变该值。
    tilt_error=2*(q[:,1].square()+q[:,2].square())
    return _recovery_gate(c)*torch.exp(-12.*tilt_error)


def fist_late_speed(env,command_name):
    c=env.command_manager.get_term(command_name)
    speed=c.hand_lin_vel_w.norm(dim=1)
    return _recovery_gate(c,delay=.6,ramp=.3)*((speed-.2)/1.3).clamp(0.,1.)
'''
g=orig('cfg.py')
g=replace(g,'def vision_target(env,command_name):','''def reset_mixed_joints(env,env_ids,position_range,velocity_range,ready_fraction=0.):
    import torch
    # 评估默认保留旧初始化。训练入口设置为 0.7，独立地为每个重置环境抽样。
    if ready_fraction == 0.:
        return mdp.reset_joints_by_scale(env,env_ids,position_range,velocity_range)
    if env_ids is None:
        env_ids=torch.arange(env.num_envs,device=env.device)
    ready=torch.rand(len(env_ids),device=env.device)<ready_fraction
    mdp.reset_joints_by_offset(env,env_ids[ready],(-.03,.03),(0.,0.))
    mdp.reset_joints_by_scale(env,env_ids[~ready],position_range,velocity_range)


def vision_target(env,command_name):''')
g=replace(g,'func=mdp.reset_joints_by_scale,','func=reset_mixed_joints,')
g=replace(g,'            "position_range": (-1.0, 1.0),','            "ready_fraction": 0.0,\n            "position_range": (-1.0, 1.0),')
g=replace(g,'# 【类总览 G1PunchEvents】','''    # 三项均有界，RewardManager 会再乘以 0.02s。减速项使用负权重。
    fist_return = RewTerm(punch_mdp.fist_return,params={"command_name":"punch_command"},weight=.14)
    torso_upright = RewTerm(punch_mdp.torso_upright,params={"command_name":"punch_command"},weight=.10)
    fist_late_speed = RewTerm(punch_mdp.fist_late_speed,params={"command_name":"punch_command"},weight=-.06)

# 【类总览 G1PunchEvents】''')
rn=get('amp_on_policy_runner.py').replace('V2_TIMING','RECOVERY_V3').replace("'timing_version': 2", "'timing_version': 3")
rn=replace(rn,'        ball._legacy_total.zero_()\n        for it', '        ball._legacy_total.zero_()\n        ball._strict_total.zero_()\n        for it')
rn=replace(rn,'                    assert 0<=legacy<=h<=n, (n,h,legacy)','''                    strict=int(ball._strict_total.item())
                    assert 0<=legacy<=strict<=h<=n, (n,h,strict,legacy)
                    self.writer.add_scalar('Ball/strict_hit_200Hz',strict/max(n,1),it)
                    ball._strict_total.zero_()''')
rn=rn.replace("print('DUAL_HIT',it+1,n,legacy,h,", "print('TRIPLE_HIT',it+1,n,legacy,strict,h,").replace('if (it+1)%50==0:', 'if (it+1)%50==0 or it==self.current_learning_iteration+9:')
rn=replace(rn,'        assert ball._sampler_ready and not ball._collecting','''        assert ball._sampler_ready and not ball._collecting
        assert tuple(ball.cfg.ranges.punch_expected_time_range)==(.3,1.2)
        assert self.env.unwrapped.event_manager.get_term_cfg('reset_robot_joints').params['ready_fraction']==.7
        print('RECOVERY_WEIGHTS',[(k,self.env.unwrapped.reward_manager.get_term_cfg(k).weight) for k in ('fist_return','torso_upright','fist_late_speed')],flush=True)''')
train=get('train_timing_v2.py').replace('        env_cfg.commands.punch_command.train_course=False','        env_cfg.commands.punch_command.train_course=False\n        env_cfg.events.reset_robot_joints.params["ready_fraction"]=.7')
sh=get('start.sh').replace('timing_v2','recovery_v3').replace('current_v2','current_v3')
check=get('check_timing_v2.py').replace('        env = gym.make','        env_cfg.events.reset_robot_joints.params["ready_fraction"]=.7\n        env = gym.make')
check=check.replace('        paid=[]','''        dq=(c.robot.data.joint_pos-c.robot.data.default_joint_pos).abs().amax(-1)
        fraction=(dq<=.0301).float().mean().item()
        print('READY',fraction,flush=True)
        assert .55<fraction<.85
        rec=[]
        rm=env.unwrapped.reward_manager
        keys=['punch_dist_reward','punch_velocity_reward','fist_return','torso_upright','fist_late_speed']
        ix=[rm.active_terms.index(k) for k in keys]
        paid=[]''').replace('            paid.append(', '            rec.append(rm._step_reward[:,ix].clone())\n            paid.append(')
check=check.replace('        x[:99]=False;x[200:]=False','''        strict=x.clone();strict[:99]=False;strict[200:]=False
        x[:59]=False;x[240:]=False''')
check=check.replace("        print('PASS_HIT'",'''        y=torch.stack(rec)
        assert torch.isfinite(y).all()
        times=torch.arange(1,151,device=device)[:,None]
        recovery=torch.where(first.any(0),first.int().argmax(0)+1,60)
        before=(times<=recovery)&valid
        after=(times>recovery)&valid
        assert y[:,:,:2][after].abs().max()==0
        assert y[:,:,2:][before].abs().max() < 1.e-5
        assert y[:,:,4][(times<=recovery+30)&valid].abs().max() < 1.e-5
        assert (y[:,:,2:4][after].mean(0)>0).all() and y[:,:,4][after].mean()<0
        print('PASS_RECOVERY',y[:,:,2:][after].mean(0).tolist(),flush=True)
        print('STRICT_WIDE',int(strict[3::4].any(0).sum()),int(strict.any(0).sum()),int(x.any(0).sum()),flush=True)
        print('PASS_HIT' ''').replace('range(56)','range(61)').replace('j/55.','j/60.').replace('(0,24,25,55)','(0,15,24,25,60)')
ch=get('check.sh').replace('*145807/model_5000.pt','*extend*/model_5500.pt').replace('timing_v2','recovery_v3').replace('source/rsl_rl_amp','recovery_v3/rsl_rl_amp')
evalpy=get('eval_timing_v2.py').replace("command.on_time_hit.float(),tilt", "command.on_time_hit.float(),tilt").replace('r.joint_pos,command.hand_pos_w','r.joint_pos,command.hand_pos_w')
evalpy=evalpy.replace('quat_apply_inverse(r.body_quat_w[:,torso],command.hand_pos_w-r.body_pos_w[:,torso])],1)','quat_apply_inverse(r.body_quat_w[:,torso],command.hand_pos_w-r.body_pos_w[:,torso]),command._strict_step[:,None].float()],1)')
evalpy=evalpy.replace('coarse=(a[:,:,0]<.05)&(a[:,:,1]>.5)&(a[:,:,2]>0)&valid', '''strict=(a[:,:,57]>0)&valid
            coarse=(a[:,:,0]<.05)&(a[:,:,1]>.5)&(np.arange(151)[:,None]>=25)&(np.arange(151)[:,None]<=50)&valid''').replace('assert not (coarse&~fine).any()','assert not (coarse&~strict).any() and not (strict&~fine).any()').replace("'hit200',paid.sum()", "'strict200',strict.any(0).sum(),'wide200',paid.sum()").replace("'V2_","'V3_")
evalpy=replace(evalpy,"            print('V3_SCORE'", """            err=np.linalg.norm(a[126:,stable,54:57]-np.array(command.cfg.ready_fist_torso),axis=-1)
            print('FINAL_HAND_ERROR_CM',mode,np.median(err.mean(0))*100,flush=True)
            print('V3_SCORE'""")
evsh=get('eval.sh').replace('timing_v2','recovery_v3')
prefix='recovery_v3/amp_tasks/amp_tasks/others/g1_punch_hit/'
files={prefix+'mdp/commands.py':c,prefix+'mdp/rewards.py':r,prefix+'g1_punch_amp_only_env_cfg.py':g,'recovery_v3/rsl_rl_amp/rsl_rl_amp/runners/amp_on_policy_runner.py':rn,'scripts/factoryIsaac/train_recovery_v3.py':train,'scripts/factoryIsaac/check_recovery_v3.py':check,'scripts/factoryIsaac/eval_recovery_v3.py':evalpy,'recovery_v3/check.sh':ch,'recovery_v3/eval.sh':evsh,'recovery_v3/start.sh':sh}
import os
os.chdir(folder)
send(files,'''mkdir -p recovery_v3
if ! test -d recovery_v3/amp_tasks; then cp -r source/amp_tasks recovery_v3/; fi
if ! test -d recovery_v3/rsl_rl_amp; then cp -r extend8000/rsl_rl_amp recovery_v3/; fi
tar xzf -
bash -n recovery_v3/start.sh
tmux new-session -d -s wmz_recovery_check 'bash recovery_v3/check.sh >recovery_v3/check.log 2>&1'
''')
