from pathlib import Path
import tarfile
base=Path(__file__).parent
bench=base.parent/'amp_dual_speed_20261222'
task='source/amp_tasks/amp_tasks/others/g1_punch_hit/'
rl='source/rsl_rl_amp/rsl_rl_amp/'
def write(path,s):
    compile(s,path,'exec'); p=base/'src'/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf8')
def read(path):return (bench/'src'/path).read_text(encoding='utf8')
with tarfile.open(bench/'base.tar.gz') as tf:
    for path in ['algorithms/amp_ppo/amp_ppo.py','storage/rollout_storage.py','runners/amp_on_policy_runner.py']:
        text=tf.extractfile(rl+path).read().decode('utf8').replace('\r\n','\n')
        write(rl+path,text)
p=task+'mdp/commands.py';s=read(p)
s=s.replace('        # command buffers','''        assert len(self.hand_ids)==1
        self._body = int(self.hand_ids[0].item())
        self._offset = torch.tensor(cfg.fist_offset, device=self.device).expand(self.num_envs,3)
        # 评估默认用最终范围及 5cm，只有训练入口开启课程。
        self._observed = torch.zeros((self.num_envs,3), device=self.device)
        self._frames = torch.zeros((3,self.num_envs,3), device=self.device)
        self._slow = torch.zeros((self.num_envs,1),dtype=torch.bool,device=self.device)
        self._radius = torch.full((self.num_envs,),cfg.hit_check.pos_eps,device=self.device)
        self._frame_step = -1
        self._episode_counts = torch.zeros(2,device=self.device,dtype=torch.long)
        self._valid_episode = torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        # command buffers''')
i=s.index('        # target position in base frame');j=s.index('        # base (anchor)',i)
s=s[:i]+'''        ranges, radius = self.course()
        samples = torch.empty((len(env_ids), 3), device=self.device)
        for axis, bounds in enumerate(ranges):
            samples[:,axis].uniform_(*bounds)
        self._p_target_b[env_ids] = samples
        self._radius[env_ids] = radius
        # 首帧已经定位才发指令。清空该环境上回合的历史，避免跳到旧目标。
        initial = samples + self._noise(samples)
        self._frames[:,env_ids] = initial.unsqueeze(0)
        self._observed[env_ids] = initial
        self._slow[env_ids] = torch.rand((len(env_ids),1),device=self.device)<0.5
        was_valid=self._valid_episode[env_ids]
        self._episode_counts[0] += was_valid.sum()
        self._episode_counts[1] += (self.success_reward_paid[env_ids] & was_valid).sum()
        self._valid_episode[env_ids] = True

'''+s[j:]
s=s.replace('        self._update_hit_info()','''        self._update_hit_info()
        self._advance_camera()

    def course(self):
        cfg=self.cfg
        full=(cfg.ranges.pos_x, cfg.ranges.pos_y, cfg.ranges.pos_z)
        if not cfg.train_course:
            return full,cfg.hit_check.pos_eps
        it=self._env.common_step_counter / cfg.steps_per_iteration
        spread=max(0.,min(1.,(it-500)/2000))
        tighten=max(0.,min(1.,(it-1500)/1500))
        bounds=[tuple(a+(b-a)*spread for a,b in zip(start,end))
                for start,end in zip(cfg.start_box,full)]
        return bounds,0.08+(cfg.hit_check.pos_eps-0.08)*tighten

    def _noise(self, xyz):
        # 数值模拟视觉误差，尚未用实机采集的误差分布拟合。
        return torch.randn_like(xyz).clamp(-3,3)*self.cfg.camera_sigma_m

    def _advance_camera(self):
        step=self._env.common_step_counter
        if step==self._frame_step:
            return
        self._frame_step=step
        # 50 Hz 控制、30 Hz 采样，帧间保持上一个测量。每回合延迟 1 或 2 个控制步。
        if step*self.cfg.camera_hz//50 != (step-1)*self.cfg.camera_hz//50:
            self._observed.copy_(self._p_target_b + self._noise(self._p_target_b))
        self._frames[step%3].copy_(self._observed)

    @property
    def actor_command(self):
        k=self._env.common_step_counter
        xyz=torch.where(self._slow,self._frames[(k-2)%3],self._frames[(k-1)%3])
        return torch.cat([xyz,self.skill_progress,self._hand_id],dim=-1)
''')
s=s.replace('pos_eps      = self.cfg.hit_check.pos_eps','pos_eps      = self._radius').replace('距离<0.08米','距离<该回合半径')
i=s.index('        # 两个并排索引');j=s.index('    # 【函数总览 UniformPunchCommand.command】',i)
s=s[:i]+'''        d=self.robot.data
        return d.body_link_pos_w[:,self._body]+quat_apply(d.body_link_quat_w[:,self._body],self._offset)

    @property
    def hand_lin_vel_w(self):
        d=self.robot.data
        offset_w=quat_apply(d.body_link_quat_w[:,self._body],self._offset)
        return d.body_link_lin_vel_w[:,self._body]+torch.linalg.cross(d.body_link_ang_vel_w[:,self._body],offset_w)

'''+s[j:]
s=s.replace('visualize(hand_pose_w[:, :3],','visualize(self.hand_pos_w,').replace('pos_eps     : float = 0.08','pos_eps     : float = 0.05').replace('右腕静态可达的小范围；z 是基座相对高度，初始离地高度约为 0.98～1.02 米。','最终球心范围，以初始骨盆为原点。').replace('(0.22, 0.26)','(0.30, 0.50)',1).replace('(0.22, 0.26)','(0.10, 0.32)').replace('(-0.20, -0.16)','(-0.24, 0.00)')
s=s.replace('    use_duel_hand: bool = False','''    train_course: bool = False
    steps_per_iteration: int = 24
    start_box: tuple = ((0.34,0.46),(-0.18,-0.06),(0.16,0.26))
    camera_hz: int = 30
    camera_sigma_m: float = 0.005
    fist_offset: tuple = (0.167,0.039,0.006)
    use_duel_hand: bool = False''')
write(p,s)
p=task+'g1_punch_amp_only_env_cfg.py';s=read(p).replace('right_wrist_roll_link','right_wrist_yaw_link');s=s.replace('# 【类总览 G1PunchCommands】','''def vision_target(env,command_name):
    return env.command_manager.get_term(command_name).actor_command

# 【类总览 G1PunchCommands】''').replace('func=mdp.generated_commands','func=vision_target',1);write(p,s)
p='scripts/factoryIsaac/train.py';s=read(p).replace('    env_cfg.seed = args_cli.seed','''    env_cfg.seed = args_cli.seed
    if hasattr(env_cfg.commands,'punch_command'):
        assert torch.cuda.device_count()==1 and agent_cfg.num_steps_per_env==24
        env_cfg.commands.punch_command.train_course=True''');write(p,s)
p=rl+'runners/amp_on_policy_runner.py';s=(base/'src'/p).read_text(encoding='utf8');anchor='        for it in range(self.current_learning_iteration, tot_iter):';assert anchor in s
s=s.replace(anchor,'''        ball = self.env.unwrapped.command_manager.get_term('punch_command')
        assert abs(self.env.unwrapped.step_dt-0.02)<1e-6
        assert ball.cfg.train_course and self.env.num_envs == 4096
        assert type(self.alg).__name__=='AMPPPOWeighted'
        print('BALL_CONFIG',self.env.num_envs,tot_iter,type(self.alg).__name__,ball.cfg.hand_names,ball.cfg.fist_offset,ball.course(),flush=True)
        print('BALL_INITIAL',ball.target_pos_b.amin(0).tolist(),ball.target_pos_b.amax(0).tolist(),
              (ball.actor_command[:,:3]-ball.target_pos_b).std(0).tolist(),flush=True)
        ball._episode_counts.zero_()
'''+anchor)
s=s.replace('                self.log(locals())','''                self.log(locals())
                if it==0 or (it+1)%50==0:
                    n,h=ball._episode_counts.tolist()
                    rate=h/max(1,n)
                    bounds,eps=ball.course()
                    print('BALL_METRICS',it+1,n,h,rate,eps,bounds,flush=True)
                    self.writer.add_scalar('Ball/train_hit_fraction',rate,it)
                    self.writer.add_scalar('Ball/radius_m',eps,it)
                    ball._episode_counts.zero_()''');write(p,s)
