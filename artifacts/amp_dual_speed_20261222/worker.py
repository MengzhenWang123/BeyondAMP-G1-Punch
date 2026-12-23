import os,sys,subprocess
r=int(os.getenv('RANK','0'));cards=os.environ['SPEED_CARDS'].split(',');card=cards[r]
uuid=subprocess.check_output(['nvidia-smi','-i',card,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
os.environ['CUDA_VISIBLE_DEVICES']=uuid
os.environ['LOCAL_RANK']='0'
os.environ['SPEED_RANK']=str(r)
print('rank',r,card,uuid,flush=True)
split=[int(n) for n in os.environ["SPEED_SPLIT"].split(",")] if os.environ.get("SPEED_SPLIT") else [4096//len(cards)]*len(cards)
assert sum(split)==4096 and len(split)==len(cards) and all(n%128==0 and n>0 for n in split)
os.environ["SPEED_LOCAL_N"]=str(split[r])
print(f"local sample count {r} {split[r]}",flush=True)
args=['scripts/factoryIsaac/train.py','--task=beyondAMP-PunchHitTask-G1-AMPBasic','--num_envs='+str(split[r]),'--max_iterations='+os.environ['SPEED_STEPS'],'--seed='+str(42+r),'--device=cuda:0','--rldevice=cuda:0','--run_name='+os.environ['SPEED_TAG']+'_rank'+str(r),'--headless','--kit_args=--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/renderer/activeGpu='+card+' --/app/settings/persistent=false']
os.execv(sys.executable,[sys.executable]+args)
