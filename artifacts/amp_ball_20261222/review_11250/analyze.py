import numpy as np,csv
with open('episodes_11250.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['场景','环境编号','X_cm','Y_cm','Z_cm','结束秒','超时']+[label+str(d)+'cm首次命中秒' for label in ('旧窗','新窗') for d in (3,4,5)]+['新窗速度达标时最近距离cm','末段收拳误差cm','末段速度m/s','末段倾角度'])
 for mode in ['random','grid']:
  b=np.load(mode+'.npz');a=b['a'];t=b['targets'];raw=b['raw'];end=a[:,:,58].argmax(0);v=(raw[:,:,2]>.5)&(np.arange(600)[:,None]<4*end)
  def check(lo,hi):return (v[lo-1:hi,:,None] & (raw[lo-1:hi,:,1,None]<np.array([.03,.04,.05],np.float32)))
  def first(lo,hi):
   h=check(lo,hi);return np.where(h.any(0),(lo+h.argmax(0))*.005,np.nan)
  old,new=first(100,200),first(60,240);print(mode)
  for d in range(3):
   off=np.isnan(old[:,d]);early=check(60,99)[:,:,d].any(0)&off;late=check(201,240)[:,:,d].any(0)&off
   print(d+3, np.isfinite(old[:,d]).sum(),np.isfinite(new[:,d]).sum(),early.sum(),late.sum(),(early&late).sum())
  near=np.min(np.where(v[59:240],raw[59:240,:,1]*100,np.inf),0);stable=end==150
  err=np.linalg.norm(a[126:,:,54:57]-[.22258,-.20124,-.19904],axis=2).mean(0)*100
  measures=np.stack([err,a[126:,:,5].mean(0),a[126:,:,4].mean(0)],1)
  print('tail3',np.median(measures[stable&np.isfinite(new[:,0])],axis=0))
  if mode=='random':
   for cond in [old[:,0]>0,(new[:,0]<.5)&np.isnan(old[:,0]),new[:,0]>1.,(near>=3)&(near<4),(near>=4)&(near<5),near>=5]:
    print([(int(i),round(near[i],2),new[i].round(3).tolist(),t[i].round(2).tolist()) for i in np.where(cond&stable)[0][:2]])
  for j in range(len(t)):
   w.writerow([mode,j,*np.round(t[j]*100,3),end[j]*.02,int(a[end[j],j,59]),*[round(x,3) if np.isfinite(x) else '' for x in np.r_[old[j],new[j]]],round(near[j],4),*(np.round(measures[j],3) if stable[j] else ['']*3)])
