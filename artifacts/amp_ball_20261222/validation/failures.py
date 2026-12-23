from pathlib import Path
s=Path('replay.py').read_text(encoding='utf-8-sig')
exec(s[:s.index('small=')])
proc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','25','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','G1_5000_failures.mp4'],stdin=subprocess.PIPE)
cases=[('grid',12,23,'出拳过早','0.44、0.46 秒均达标，窗口还没打开。'),('random',22,34,'接近时减速','进了 5 cm，但窗内靠近时的速度不足。'),('random',17,34,'擦边错过','窗内最近仍有 5.24 cm，差约 2.4 毫米。'),('random',42,51,'出拳过晚','1.02 秒才达标，已超过窗口 0.02 秒。'),('random',34,7,'回合提前结束','仅运行 0.14 秒，还没进入命中窗口。')]
cam.lookat[:]=[.14,-.06,.77];cam.distance=1.92;cam.azimuth=118
with mj.Renderer(m,560,736) as rnd:
 for seq,(mode,num,freeze,title,note) in enumerate(cases,1):
  f=np.load(mode+'.npz');a=f['a'][:,num].astype(float);t=f['targets'][num];names=list(f['names']);idx=[names.index(m.joint(i+1).name) for i in range(29)]
  end=int(a[:,-2].argmax());a=a[:end+1];assert not a[:,3].any();origin=a[0,6:9].copy();origin[2]=0
  yaw=2*np.arctan2(a[0,12],a[0,9]);co,si=np.cos(yaw),np.sin(yaw);rot=np.array([[co,si,0],[-si,co,0],[0,0,1]])
  for j in [6,42,45]:a[:,j:j+3]=(a[:,j:j+3]-origin)@rot.T
  assert np.max(abs(a[0,45:48]-a[0,6:9]-t))<1e-4
  def frame(i,desc):
   im=Image.new('RGB',(1280,720),'#0b1422');pen=ImageDraw.Draw(im)
   def text(x,y,s,size=22,c='#eef5ff',align='lm'):pen.text((x,y),s,fill=c,font=font(size),anchor=align)
   b=a[i];d.qpos[:3]=b[6:9];mj.mju_mulQuat(d.qpos[3:7],np.array([np.cos(yaw/2),0,0,-np.sin(yaw/2)]),b[9:13]);d.qpos[7:]=b[13:42][idx];mj.mj_forward(m,d);rnd.update_scene(d,camera=cam,scene_option=opt);sc=rnd.scene
   def mark(pos,size,color):
    g=sc.geoms[sc.ngeom];mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,size),pos,np.eye(3).ravel(),np.array(color,dtype='f'));sc.ngeom+=1
   mark(b[45:48],.03,[1,.15,.035,1]);mark(b[42:45],.014,[.04,.76,1,1]);
   for j in range(max(0,i-12),i):mark(a[j,42:45],.004,[.05,.8,1,.8])
   im.paste(Image.fromarray(rnd.render()),(20,84));pen.rectangle((770,84,1260,643),fill='#17283e')
   green='#60ebc0';red='#ffab80';grey='#b5c5d9';cyan='#79dafa'
   text(24,42,f'G1    /    5000 轮    ·    未命中回放       {seq:02} / 05',28);text(1252,42,('九宫格' if mode=='grid' else '随机目标')+f'    环境 {num}    ·    种子 619',22,grey,'rm')
   text(40,117,desc,23,cyan);text(735,117,f'{i*.02:.2f} s',27,'#ffffff','rm')
   text(796,125,title,31,red);text(796,173,note,20)
   text(796,219,'目标坐标   ('+',  '.join(f'{x*100:.1f}' for x in t)+') cm',19,grey)
   for k,(key,val,ok) in enumerate([('时间窗   0.50–1.00 s',f'{i*.02:.2f} s',bool(b[2])),('拳端距离   < 5 cm',f'{b[0]*100:.2f} cm',b[0]<.05),('朝目标速度   > 0.5 m/s',f'{b[1]:+.2f} m/s',b[1]>.5)]):
    y=290+k*75;text(796,y,key,20);text(1235,y,val,24,green if ok else red,'rm');pen.line((796,y+36,1235,y+36),fill='#354760')
   text(796,518,'绿色表示该项达标，三项需同时满足。',19,grey)
   pen.rectangle((796,569,1235,580),fill='#53647c');pen.rectangle((796+146,569,796+292,580),fill=green);xx=796+min(439,i*439/75);pen.ellipse((xx-7,567,xx+7,581),fill='white')
   text(796,609,'0',17,grey);text(942,609,'0.5',17,grey,'mm');text(1088,609,'1.0',17,grey,'mm');text(1235,609,'1.5 s',17,grey,'rm')
   text(22,682,'红球为目标，蓝点为右拳前端。负速度表示正在远离目标。',20,grey);text(1257,682,'Isaac Lab 轨迹回放   /   无实体碰撞',19,grey,'rm')
   return im
  def emit(i,desc,count):
   pic=frame(i,desc)
   if desc=='关键帧':pic.save(f'failure_{seq}.jpg',quality=94)
   proc.stdin.write(pic.tobytes()*count)
  emit(0,'准备',18)
  for i in range(0,min(end,75)+1,2):emit(i,'原速',1)
  for i in range(max(0,freeze-16),min(end,freeze+11)+1):
   if i==freeze:emit(i,'关键帧',53)
   else:emit(i,'慢放  0.25×',2)
  print(seq,num,freeze,a[freeze,:4],flush=True)
proc.stdin.close();assert proc.wait()==0
