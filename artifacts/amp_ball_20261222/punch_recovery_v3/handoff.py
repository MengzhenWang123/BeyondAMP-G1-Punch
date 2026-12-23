"""One-time handoff at a completed and verified 5750 checkpoint for the current run only."""
from pathlib import Path
import time, subprocess, os, signal, hashlib, zipfile, pickletools
root=Path.home()/'WMZ/amp_ball_20261222'
os.chdir(root)
old='extend8000_20261222_211630'
ck=root/'logs/rsl_rl/g1_punch_hit'/('2026-12-22_21-16-45_'+old)/'model_5750.pt'
pid=3639822
proc=Path('/proc')/str(pid)
assert 'PASS_ALL' in Path('recovery_v3/check.log').read_text()
assert not Path('current_v3').exists()
def check_old():
    args=(proc/'cmdline').read_bytes().split(b'\0')
    assert b'scripts/factoryIsaac/train_extend8000.py' in args
    assert ('--run_name='+old).encode() in args and (proc/'cwd').resolve()==root
    assert Path('current8000').read_text().strip()==old
check_old()
print('Waiting for',ck,flush=True)
end=time.monotonic()+2400
while not ck.is_file():
    if time.monotonic()>end:raise TimeoutError('no checkpoint')
    check_old()
    time.sleep(1)
for i in range(20):
    try:
        with zipfile.ZipFile(ck) as z:
            assert z.testzip() is None and ck.stat().st_size>6000000
            ops=list(pickletools.genops(z.read('model_5750/data.pkl')))
            assert any(v=='expert_weights' for _,v,_ in ops)
            assert any(v=='iter' and ops[k+2][1]==5750 for k,(_,v,_) in enumerate(ops))
        break
    except zipfile.BadZipFile:time.sleep(.25)
else:raise RuntimeError('partial checkpoint')
print('Verified',hashlib.sha256(ck.read_bytes()).hexdigest(),flush=True)
check_old()
assert not Path('current_v3').exists()
os.kill(pid,signal.SIGINT)
print('Asked old trainer to close at checkpoint',flush=True)
for i in range(90):
    if not proc.exists():break
    time.sleep(1)
if proc.exists():raise RuntimeError('old trainer still alive')
print('Starting recovery_v3',flush=True)
os.execl('/bin/bash','bash','recovery_v3/start.sh','5750')
