from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd().parents[2]/'tmp'))
from amp_speed_ssh import remote
cmd='''cd ~/WMZ/amp_ball_20261222 || exit 1
read tag < current8000
if test -s current_v3; then read tag < current_v3; fi
date -Is
tail -4 recovery_v3/handoff.log
grep -E 'Learning iteration|BALL_METRICS|RECOVERY_|TRIPLE_HIT|BALL_RESUME|Error:|Traceback' "$tag.log" | tail -6
tail -3 "$tag.log"
'''
remote('205',cmd,timeout=20).check_returncode()
