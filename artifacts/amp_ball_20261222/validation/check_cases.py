from pathlib import Path
import subprocess, csv, numpy as np
from PIL import Image,ImageDraw,ImageFont
ff=next(Path('../../amp_g1_target_review/lib/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
im=Image.new('RGB',(480,120),'#17283e');dr=ImageDraw.Draw(im)
for x,y,text,size,col in [(21,36,'两次判定之间达标',29,'#ffab80'),(21,83,'0.665–0.675 秒达标，50 Hz 检查漏判。',19,'#eef5ff')]:dr.text((x,y),text,fill=col,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',size),anchor='lm')
im.save('fix22.png')
# Each of the first four clips lasts 18+38+27*2+53=163 frames at 25 fps.
subprocess.run([str(ff),'-v','error','-y','-i','G1_5000_failures.mp4','-i','fix22.png','-filter_complex',"[0][1]overlay=774:88:enable='between(n,163,325)'",'-c:v','libx264','-crf','16','-threads','4','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','G1_5000_failures_checked.mp4'],check=True)
subprocess.run([str(ff),'-v','error','-y','-ss','10','-i','G1_5000_failures_checked.mp4','-frames:v','1','case22_checked.jpg'],check=True)
with open('missed_200Hz.csv','w',encoding='utf-8-sig',newline='') as o:
 w=csv.writer(o);w.writerow(['诊断测试组','环境序号','原50Hz判定','200Hz首次达标时刻(s)','距离(cm)','朝目标速度(m/s)','窗内所有达标物理时刻(s)'])
 for mode,group in [('random','随机目标'),('grid','固定初姿九宫格复测'),('vargrid','随机初姿九宫格复测')]:
  f=np.load(mode+'_on.npz');a=f['a'];s=f['sub'];e=a[:,:,-2].argmax(0);valid=np.arange(151)[:,None]<=e;h=(a[:,:,3]*valid).any(0);fine=(s[:,:,0]<.05)&(s[:,:,1]>.5)&(np.arange(1,601)[:,None]<=4*e);fine[:99]=False;fine[200:]=False
  assert np.array_equal(fine[3::4].any(0),h)
  for k in np.flatnonzero(fine.any(0)&~h):
   frames=np.flatnonzero(fine[:,k]);j=frames[0];w.writerow([group,k,'未命中',(j+1)/200,round(s[j,k,0]*100,3),round(float(s[j,k,1]),3),' / '.join('%.3f'%((l+1)/200) for l in frames)])
