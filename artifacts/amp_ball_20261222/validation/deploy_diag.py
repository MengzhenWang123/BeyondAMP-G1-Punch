from pathlib import Path
import sys,tarfile,io
sys.path.insert(0,str(Path.cwd().parents[2]/'tmp'))
from amp_speed_ssh import remote
s=Path('verify_motion.py').read_text(encoding='utf8')
s=s.replace("        for mode,n in [('random',320),('grid',288)]:",'''        em=env.unwrapped.event_manager
        push=em.get_term_cfg('push_robot')
        normal=push.func
        calls=[]
        def record_push(env,env_ids,**kw):
            calls.append((env.common_step_counter,len(env_ids)))
            if disable:
                kw['velocity_range']={k:(0.,0.) for k in kw['velocity_range']}
            return normal(env,env_ids,**kw)
        push.func=record_push
        frames=[]
        update=env.unwrapped.scene.update
        def capture(*args,**kwargs):
            result=update(*args,**kwargs)
            delta=command.target_pos_w-command.hand_pos_w
            dist=delta.norm(dim=-1)
            vel=(command.hand_lin_vel_w*delta).sum(-1)/dist.clamp_min(1e-6)
            frames.append(torch.stack([dist,vel],1))
            return result
        env.unwrapped.scene.update=capture
        for mode,n,disable in [('random',320,False),('random',320,True),('vargrid',288,False),('grid',288,False),('grid',288,True)]:
            calls.clear()''')
s=s.replace("if mode=='grid':\n                t=", "if mode!='random':\n                t=")
s=s.replace('            for step in range(150):','            frames.clear()\n            for step in range(150):')
s=s[:s.index('            np.savez_compressed')]+'''            sub=torch.stack(frames).cpu().numpy()[:,:n]
            key=mode+('_off' if disable else '_on')
            print('DIAG',key,sub.shape,len(calls),sum(c[1] for c in calls),calls[:2],flush=True)
            np.savez_compressed(output_path.with_name(key+'.npz'),a=a[:,:,[0,1,2,3,4,5,54,57,58]],initial=a[0,:,:42],targets=targets[:n].cpu().numpy(),sub=sub,calls=np.array(calls))
'''+s[s.index('    except BaseException:'):]
compile(s,'diag','exec')
sh=Path('verify.sh').read_text().replace('9>train.lock','9>motion5000/diagnostic.lock').replace('$2>20000 && $3<65','$1!=7 && $2>34000 && $3<35').replace('verify_motion.py','diag_motion.py').replace('motion5000/ball.json','diag5000/ball.json')
b=io.BytesIO()
with tarfile.open(fileobj=b,mode='w:gz') as tf:
 for name,text in [('scripts/factoryIsaac/diag_motion.py',s),('diag5000/diag.sh',sh)]:
  data=text.encode();h=tarfile.TarInfo(name);h.size=len(data);tf.addfile(h,io.BytesIO(data));Path(Path(name).name).write_bytes(data)
remote('205','''set -e
cd ~/WMZ/amp_ball_20261222
umask 077
mkdir -p diag5000
tar xzf -
tmux new-session -d -s wmz_diag5000 'bash diag5000/diag.sh >diag5000/result.log 2>&1'
''',b.getvalue(),timeout=30).check_returncode()
