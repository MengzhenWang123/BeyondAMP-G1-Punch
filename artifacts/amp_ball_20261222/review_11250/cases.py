from pathlib import Path
s=Path('grid.py').read_text(encoding='utf8');exec(s[:s.index('with mj.Renderer')].replace('1620x1080','1280x720').replace('G1_11250_grid','G1_11250_cases'))
cam.distance=2.11;cam.lookat[:]=[.14,-.04,.74]
f=np.load('random.npz');names=list(f['names']);idx=[names.index(m.joint(i+1).name) for i in range(29)]
with mj.Renderer(m,560,688) as rnd:
 for n,(j,desc) in enumerate([(0,'两个时间窗都达到 3 cm'),(11,'提前命中，旧窗未达到 3 cm'),(78,'达到 4 cm，未达到 3 cm'),(41,'只达到 5 cm'),(10,'三个距离标准均未达到')]):
  a=f['a'][:,j].astype(float);raw=f['raw'][:,j];t=f['targets'][j]*100
  assert a[:,58].argmax()==150
  yaw=2*np.arctan2(a[0,12],a[0,9]);co,si=np.cos(yaw),np.sin(yaw);origin=a[0,6:9].copy();origin[2]=0
  for z in [6,42,45]:a[:,z:z+3]=(a[:,z:z+3]-origin)@np.array([[co,-si,0],[si,co,0],[0,0,1]])
  times=[]
  for lo,hi in [(100,200),(60,240)]:
   h=(raw[lo-1:hi,1,None]<np.array([.03,.04,.05],np.float32))&(raw[lo-1:hi,2,None]>.5)
   times.append(np.where(h.any(0),lo+h.argmax(0),9999))
  near=np.min(np.where(raw[59:240,2]>.5,raw[59:240,1]*100,np.inf));cache={}
  def render(i):
   if i in cache:return cache[i]
   b=a[i];d.qpos[:3]=b[6:9];mj.mju_mulQuat(d.qpos[3:7],np.array([np.cos(yaw/2),0,0,-np.sin(yaw/2)]),b[9:13]);d.qpos[7:]=b[13:42][idx];mj.mj_forward(m,d)
   rnd.update_scene(d,camera=cam,scene_option=opt);sc=rnd.scene
   def marker(pos,size,color):
    g=sc.geoms[sc.ngeom];mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,size),pos,np.eye(3).ravel(),np.array(color,dtype='f'));sc.ngeom+=1
   marker(b[45:48],.03,[.04,1,.40,1] if times[1][0]<=4*i else [1,.15,.035,1]);marker(b[42:45],.013,[.04,.76,1,1])
   for k in range(max(i-10,0),i):marker(a[k,42:45],.005,[.05,.8,1,.7])
   cache[i]=Image.fromarray(rnd.render());return cache[i]
  def page(i,rate):
   im=Image.new('RGB',(1280,720),'#0b1726');pen=ImageDraw.Draw(im);im.paste(render(i),(16,78))
   def txt(x,y,s,size=21,c='#e6f1ff',anchor='lm'):pen.text((x,y),s,font=font(size),anchor=anchor,fill=c)
   mint='#6cedc6';grey='#abc2dd';txt(18,38,f'G1   /   11250 轮     ·     随机目标   {n+1}/5     ·     {desc}',26);txt(1256,38,f'{rate}     {i*.02:.2f} s',24,mint,'rm')
   txt(30,106,f'环境 {j}     ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) cm',19)
   txt(736,105,'首次达标时间',26);txt(736,153,'距离',20,grey);txt(883,153,'旧窗 0.5–1.0 s',20,grey);txt(1072,153,'新窗 0.3–1.2 s',20,grey)
   for k in range(3):
    y=211+58*k;txt(736,y,f'< {3+k} cm',23)
    for col,x in enumerate([883,1072]):
     tick=times[col][k];hit=tick<=4*i;ended=i>=[50,60][col];txt(x,y,f'{tick/200:.3f} s' if hit else '未命中' if ended else '—',22,mint if hit else '#ffa986' if ended else grey)
   pen.line((736,365,1250,365),fill='#294660',width=2)
   for k,(title,value) in enumerate([('当前拳端距离',f'{a[i,0]*100:.1f} cm'),('朝向目标速度',f'{a[i,1]:+.2f} m/s'),('躯干倾角',f'{a[i,4]:.1f}°'),('新窗内速度达标时的最近距离',f'{near:.2f} cm')]):
    txt(736,410+60*k,title,20,grey);txt(1250,410+60*k,value,24,'#ffffff','rm')
   txt(18,678,'蓝点为拳端，红球在新窗满足 3 cm 后变绿。朝向速度需 > 0.5 m/s。',18,grey);txt(1256,678,'200 Hz 判定   /   Isaac Lab 轨迹回放   /   虚拟目标',18,grey,'rm');return im
  for i in range(0,151,2):
   pic=page(i,'原速');proc.stdin.write(pic.tobytes()*(12 if i in [0,150] else 1))
   if i==60:pic.save(f'case{j}.jpg',quality=93)
  for i in range(13,38):proc.stdin.write(page(i,'慢放 0.25×').tobytes()*2)
  print(j,near,flush=True)
proc.stdin.close();assert proc.wait()==0
