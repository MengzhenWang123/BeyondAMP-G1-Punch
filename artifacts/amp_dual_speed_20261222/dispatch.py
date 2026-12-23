from pathlib import Path
import sys,io,tarfile,re
sys.path.insert(0,'../beyound/tmp');from amp_speed_ssh import remote
base=Path('../beyound/artifacts/amp_dual_speed_20261222')
def deploy(files):
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w:gz') as tar:
  for name in files:
   b=(base/name).read_bytes().replace(b'\r\n',b'\n');a=tarfile.TarInfo(name.removeprefix('src/'));a.mode=0o600;a.size=len(b);tar.addfile(a,io.BytesIO(b))
 remote('205','cd ~/WMZ/amp_speed_1222 && tar xzf -',buf.getvalue()).check_returncode()
if __name__=='__main__':
 tag,cards,n=sys.argv[1:4];assert re.fullmatch(r'[a-z0-9_]+',tag) and cards in ('2','7','2,7','7,2') and 1<=int(n)<=60
 split="2560,1536" if tag.startswith("w") else ""
 deploy(['speed.sh','worker.py']+sys.argv[4:]);cmd=f'''cd ~/WMZ/amp_speed_1222 || exit 2
umask 077
test ! -e {tag}.log || exit 3
nohup bash -c 'timeout -k 18s 420s bash speed.sh {cards} {n} {tag} {split} >{tag}.log 2>&1; echo $? >{tag}.status' </dev/null >{tag}.supervisor 2>&1 &
echo $!''';remote('205',cmd).check_returncode()
