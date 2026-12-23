from make_v2 import send,replace
from pathlib import Path
s=Path('../validation/verify_motion.py').read_text(encoding='utf8')
s=replace(s,'        runner.load(resume_path)','''        runner.load(resume_path,load_optimizer=False)''')
s=replace(s,'        for mode,n in', '''        print('MODEL_PHASE',resume_path,command._phase_mix,flush=True)
        for mode,n in''')
s=replace(s,'command.on_time_hit.float(),tilt','command.on_time_hit.float(),tilt')
s=replace(s,'            assert np.array_equal(a[:,:,3]>0,(a[:,:,0]<.05)&(a[:,:,1]>.5)&(a[:,:,2]>0))','''            stop=a[:,:,-2].argmax(0)
            valid=np.arange(len(a))[:,None]<=stop
            coarse=(a[:,:,0]<.05)&(a[:,:,1]>.5)&(a[:,:,2]>0)&valid
            fine=(a[:,:,3]>0)&valid
            assert not (coarse&~fine).any()
            paid=fine.any(0)
            stable=paid & (stop==150)
            print('V2_SCORE',mode,n,'hit50',coarse.any(0).sum(),'hit200',paid.sum(),'early_term',(stop<150).sum(),'last_speed',np.median(a[126:,stable,5].mean(0)),'last_tilt',np.median(a[126:,stable,4].mean(0)),flush=True)
            if mode=='grid':print('V2_GRID',paid.reshape(-1,9).sum(0).tolist(),flush=True)''')
s=replace(s,"a[:,:,3].any(0).sum()","paid.sum()")
sh=Path('check.sh').read_text().replace('source/rsl_rl_amp','timing_v2/rsl_rl_amp').replace('check_timing_v2.py','eval_timing_v2.py').replace('logs/rsl_rl/g1_punch_hit/*145807/model_5000.pt','"$1"').replace('"$PWD/timing_v2/ball.json"','"$PWD/timing_v2/$2/ball.json"')
sh=replace(sh,'card=$(nvidia', '''test -s "$1"
[[ "$2" =~ ^[a-zA-Z0-9_]+$ ]] || exit 12
mkdir "timing_v2/$2"
card=$(nvidia''')
send({'scripts/factoryIsaac/eval_timing_v2.py':s,'timing_v2/eval.sh':sh},'''tar xzf -
bash -n timing_v2/eval.sh
tmux new-session -d -s wmz_eval5500 'bash timing_v2/eval.sh logs/rsl_rl/g1_punch_hit/*extend*/model_5500.pt baseline5500 >timing_v2/baseline5500.log 2>&1'
''')
