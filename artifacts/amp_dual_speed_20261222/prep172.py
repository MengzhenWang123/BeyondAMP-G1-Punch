from pathlib import Path
import io,tarfile,sys
sys.path.insert(0,'../beyound/tmp')
from amp_speed_ssh import remote
base=Path('../beyound/artifacts/amp_dual_speed_20261222')
read=lambda p:(base/p).read_text(encoding='utf8')
sel=read('register172.sh').split('if [[ ${1:-}')[0]
script=read('speed.sh').replace('wmz_sugar','sugar-lhy').replace('$HOME/WMZ/SUGAR-PartyMimic/runtime/lib:','')
script=script.replace('export SPEED_CARDS="$1" SPEED_STEPS="$2" SPEED_TAG="$3"','export SPEED_CARDS="$1" SPEED_STEPS=40 SPEED_TAG="dual_$(date +%Y%m%d_%H%M%S)_$$"').replace('export SPEED_SPLIT=${4:-}', 'export SPEED_SPLIT="2048,2048"')
script=sel+'''select_pair "$1"
'''+script.split('ulimit -c 0')[0].split('umask 077')[1]+'''ulimit -c 0
'''+script.split('ulimit -c 0')[1].split("export CUDA_VISIBLE_DEVICES=''")[0]+'''export CUDA_VISIBLE_DEVICES=''
echo "Saving $PWD/$SPEED_TAG.log"
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 worker.py 2>&1 | tee "$SPEED_TAG.log"
'''
(base/'bench172.sh').write_text(script,encoding='utf8')
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as tf:
 for f in [base/n for n in ('worker.py','amp_sync.py','register172.sh','bench172.sh')]+[p for p in (base/'src').rglob('*') if p.is_file() and p.suffix in ('.py','.yaml','.json','.toml')]:
  payload=f.read_bytes().replace(b'\r\n',b'\n');m=tarfile.TarInfo(f.relative_to(base).as_posix().removeprefix('src/'));m.mode=0o600;m.size=len(payload);tf.addfile(m,io.BytesIO(payload))
cmd='''set -e
umask 077
cd ~/WMZ
mkdir amp_speed_1222
cd amp_speed_1222
tar xzf -
for rel in assets/isaac/5.1/Isaac/Environments/Grid data/demo/punch data/assets/assetslib/unitree/unitree_g1/beyond data/assets/assetslib/unitree/unitree_g1/urdf; do
  mkdir -p "$rel"
  cp -a "../beyondAMP/$rel/." "$rel/"
done
bash -n register172.sh
bash -n bench172.sh
bash register172.sh --check'''
print('upload',len(buf.getvalue()))
r=remote('172',cmd,buf.getvalue());sys.exit(r.returncode)
