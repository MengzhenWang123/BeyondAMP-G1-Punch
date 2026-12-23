from pathlib import Path
import numpy as np,mujoco as mj,sys,subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
p=Path(__file__).resolve().parent
r=p.parents[1]
robot=r/'php_final_review_20261120/replay_assets/g1'
xml=(robot/'g1_29dof.xml').read_text().replace('./meshes/',(robot/'meshes').as_posix()+'/').replace('<worldbody>', '''<visual><global offwidth="960" offheight="720"/><quality shadowsize="1024" offsamples="2"/><headlight ambient=".52 .52 .56" diffuse=".52 .52 .55" specular=".16 .16 .16"/></visual>
<asset><texture name="grid" type="2d" builtin="checker" rgb1=".24 .30 .39" rgb2=".28 .34 .42" width="128" height="128"/><material name="ground" texture="grid" texrepeat="2 2" texuniform="true"/></asset>
<worldbody><light pos="1 -2 4" dir="-.2 .4 -1"/><geom type="plane" name="floor" size="0 0 .1" material="ground"/>''')
m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m)
cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=[.12,-.05,.72];cam.distance=1.96;cam.elevation=-10;cam.azimuth=128
opt=mj.MjvOption();opt.geomgroup[3:]=0
@lru_cache(None)
def font(size):return ImageFont.truetype('/mnt/c/Windows/Fonts/msyhbd.ttc',size)
ff=next((r/'amp_g1_target_review/lib/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
small='check' in sys.argv
if not small:proc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1620x1080','-r','25','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','G1_11250_grid.mp4'],stdin=subprocess.PIPE)
with mj.Renderer(m,296,360) as rnd:
 for mode in ['grid']:
  f=np.load(mode+'.npz');a=f['a'][:,:9].astype(float);t=f['targets'][:9];names=list(f['names']);idx=[names.index(m.joint(i+1).name) for i in range(29)]
  assert np.all(a[:,:,-2].argmax(0)==150)
  origin=a[0,:,6:9].copy();origin[:,2]=0
  yaw=2*np.arctan2(a[0,:,12],a[0,:,9]);co,si=np.cos(yaw),np.sin(yaw);rot=np.stack([co,si,co*0,-si,co,co*0,co*0,co*0,co*0+1],1).reshape(9,3,3)
  for j in [6,42,45]:a[:,:,j:j+3]=np.einsum('bij,tbj->tbi',rot,a[:,:,j:j+3]-origin)
  assert np.max(abs(a[0,:,45:48]-a[0,:,6:9]-t))<1e-4
  raw=f['raw'][:,:9];good=(raw[:,:,1]<.03)&(raw[:,:,2]>.5)
  def firstat(lo,hi):
   h=good[lo-1:hi];return np.where(h.any(0),h.argmax(0)+lo,9999)
  first=firstat(60,240);old=firstat(100,200)
  def page(i,desc):
   im=Image.new('RGB',(1620,1080),'#0c1727');pen=ImageDraw.Draw(im)
   def txt(x,y,s,size=20,c='#e8effa',align='lm'):pen.text((x,y),s,fill=c,font=font(size),anchor=align)
   txt(19,40,'G1    /    11250 轮      '+('九宫格   ·   每格第 1 次' if mode=='grid' else '随机目标   ·   前 9 个环境'),30);txt(1594,40,f'{desc}      {i*.02:.2f} s      新窗 {sum(first<=i*4)}/9    旧窗 {sum(old<=i*4)}/9',26,'#57e2ca','rm')
   for k in range(9):
    x=14+535*(k%3);y=83+305*(k//3);b=a[i,k];ok=first[k]<=i*4
    d.qpos[:3]=b[6:9];mj.mju_mulQuat(d.qpos[3:7],np.array([np.cos(yaw[k]/2),0,0,-np.sin(yaw[k]/2)]),b[9:13]);d.qpos[7:]=b[13:42][idx];mj.mj_forward(m,d)
    rnd.update_scene(d,camera=cam,scene_option=opt);sc=rnd.scene
    def marker(pos,size,color):
     g=sc.geoms[sc.ngeom];mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,size),pos,np.eye(3).ravel(),np.array(color,dtype='f'));sc.ngeom+=1
    marker(b[45:48],.029,[.04,1,.40,1] if ok else [1,.15,.035,1]);marker(b[42:45],.016,[.04,.76,1,1]);
    for j in range(max(0,i-8),i):marker(a[j,k,42:45],.005,[.05,.8,1,.75])
    im.paste(Image.fromarray(rnd.render()),(x,y));pen.rectangle((x+360,y,x+525,y+295),fill='#18283e');txt(x+10,y+20,f'{k+1:02}    ({t[k,0]*100:.0f}, {t[k,1]*100:.0f}, {t[k,2]*100:.0f}) cm',16)
    x+=375;col='#63efbf' if ok else '#ffad8b' if i>=60 else '#93d8ff'
    txt(x,y+32,'已命中' if ok else '未命中' if i>=60 else '判定中' if i>=15 else '准备中',23,col)
    txt(x,y+77,'新窗首次命中',16,'#b1c6dd');txt(x,y+108,f'{first[k]/200:.3f} s' if ok else '—',22);txt(x,y+151,'旧窗首次命中',16,'#b1c6dd');txt(x,y+182,f'{old[k]/200:.3f} s' if old[k]<=i*4 else ('未命中' if i>=50 else '—'),20);txt(x,y+224,'躯干倾角',16,'#b1c6dd');txt(x,y+255,f'{b[4]:.1f}°',22)
   txt(18,1019,'红球为虚拟目标，新窗命中后变绿。蓝点为拳端。新窗 0.30–1.20 秒，旧窗 0.50–1.00 秒。',20)
   txt(18,1055,'200 Hz 判定   /   拳端距离 < 3 cm，朝向目标速度 > 0.5 m/s   /   坐标相对初始骨盆',19,'#a9c5dc');txt(1595,1055,'Isaac Lab 轨迹回放   /   无 IK 辅助   /   无实体碰撞',19,'#a9c5dc','rm');return im
  for i in ([0,30,55,150] if small else range(0,151,2)):
   pic=page(i,'原速')
   if i in (0,30,55,150):pic.resize((1080,720)).save(f'{mode}_{i}.jpg',quality=94)
   if not small:proc.stdin.write(pic.tobytes()*(16 if i in [0,150] else 1))
  if not small:
   for i in range(13,61):proc.stdin.write(page(i,'慢放  0.25×').tobytes()*2)
   proc.stdin.write(page(60,'窗口结束').tobytes()*40)
  print(mode,first,flush=True)
if not small:proc.stdin.close();assert proc.wait()==0
