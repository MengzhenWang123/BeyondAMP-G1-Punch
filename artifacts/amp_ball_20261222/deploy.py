import io,sys,tarfile
from pathlib import Path
sys.path.insert(0,'../beyound/tmp');from amp_speed_ssh import remote
base=Path(__file__).parent
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as t:
 for f in [base/'train_ball.sh']+list((base/'src').rglob('*.py')):
  b=f.read_bytes().replace(b'\r\n',b'\n');a=tarfile.TarInfo(f.relative_to(base).as_posix().removeprefix('src/'));a.mode=0o600;a.size=len(b);t.addfile(a,io.BytesIO(b))
cmd='''set -e
umask 077
cd ~/WMZ
if [ ! -d amp_ball_20261222 ]; then
 mkdir amp_ball_20261222
 cp -a amp_speed_1222/{assets,data,scripts,source} amp_ball_20261222/
fi
cd amp_ball_20261222
if tmux has-session -t =amp_ball_1222 2>/dev/null; then exit 21; fi
flock -n train.lock -c 'tar xzf -'
bash -n train_ball.sh
tmux new-session -d -s amp_ball_1222 -c "$PWD" 'bash train_ball.sh'
tmux list-panes -t amp_ball_1222 -F '#{pane_pid} #{pane_current_command}'
'''
remote('205',cmd,buf.getvalue()).check_returncode()
