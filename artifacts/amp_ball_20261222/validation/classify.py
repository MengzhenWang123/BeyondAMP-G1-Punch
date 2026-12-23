from pathlib import Path
import csv, numpy as np
from collections import Counter
with open('failures.csv','w',encoding='utf-8-sig',newline='') as out:
 w=csv.writer(out);w.writerow(['组别','环境编号','前方cm','左侧cm','上方cm','分类（优先检查窗外达标）','距离速度同时达标时间s','窗内最近时刻s','窗内最近距离cm','最近时朝目标速度m/s','窗内5cm以内最大朝向速度m/s','回合结束s','到达时限','视频案例'])
 for mode in ('grid','random'):
  f=np.load(mode+'.npz');counts=Counter();recovery=[];pose=[];a=f['a'];full=[]
  for i,t in enumerate(f['targets']):
   b=a[:,i];end=int(b[:,-2].argmax());b=b[:end+1];window=b[:,2].astype(bool);near=(b[:,0]<.05)&window;geom=(b[:,0]<.05)&(b[:,1]>.5);hit=b[:,3].astype(bool)
   assert (hit==(geom&window)).all() and b[-1,-2] and np.max(abs(b[:,45:48]-b[0,45:48]))<1e-5
   if hit.any():
    if end==150:
     full.append([b[125:,5].mean(),b[-1,4],b[25:51,54].max()-b[75,54],b[25:51,54].max()-b[-1,54]])
    continue
   group='随机目标' if mode=='random' else '九宫格'
   reason='提前终止，时间窗未开' if not window.any() else '仅窗外距离和速度同时达标' if geom.any() else '窗内进入5厘米但朝向速度不足' if near.any() else '窗内未进入5厘米'
   counts[reason]+=1
   j=int(np.argmin(np.where(window,b[:,0],np.inf)))
   w.writerow([group,i,*[round(float(x)*100,2) for x in t],reason,' / '.join('%.2f'%(k*.02) for k in np.flatnonzero(geom)),*([j*.02,'%.3f'%(b[j,0]*100),'%.3f'%b[j,1]] if window.any() else ['','','']),'%.3f'%b[near,1].max() if near.any() else '',round(end*.02,2),int(b[-1,-1]),{('grid',12):1,('random',22):2,('random',17):3,('random',42):4,('random',34):5}.get((mode,i),'')])
  print(mode,counts,len(full),np.median(full,0),sum(np.array(full)[:,2]>=.1),sum(np.array(full)[:,3]>=.1))
