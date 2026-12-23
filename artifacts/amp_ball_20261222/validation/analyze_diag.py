import numpy as np
for m in ['random','grid','vargrid']:
 for push in ['on','off'] if m!='vargrid' else ['on']:
  f=np.load(m+'_'+push+'.npz');a=f['a'];s=f['sub'];e=a[:,:,-2].argmax(0);valid=np.arange(151)[:,None]<=e;h=(a[:,:,3]*valid).any(0);fine=(s[:,:,0]<.05)&(s[:,:,1]>.5)&(np.arange(1,601)[:,None]<=4*e);fineh=fine[99:200].any(0)
  print(m,push,'ctrl',sum(h),'fine',sum(fineh),'miss',sum(h&~fineh),'early',sum(fine[:99].any(0)&~fineh),'match',abs((s[3::4]-a[1:,:,:2])*valid[1:,:,None]).max());
  if m!='random':print('grid',h.reshape(-1,9).sum(0),fineh.reshape(-1,9).sum(0));
  if push=='on':
   ini=f['initial'];target=f['targets'];a0=a;h0=h;e0=e
   if m!='vargrid':
    orig=np.load(m+'.npz')['a'];print('match original',np.sum((orig[:,:,3]*valid).any(0)!=h));
    for i in ([6,12] if m=='grid' else [22,17,42]):
     print(i,[(float((j+1)*.005),round(float(s[j,i,0]*100),2),round(float(s[j,i,1]),3)) for j in np.flatnonzero(fine[:,i])[:12]])
  else:
   print('initial and target max diff',abs(ini-f['initial']).max(),abs(target-f['targets']).max(),'prepush',abs(a0[:51]-a[:51]).max(),sum(h0!=h));valid=(e==150)&(e0==150)&h&h0
   for b in [a0,a]:
    print('N',valid.sum(),'last .5s median speed',np.median(b[126:,valid,5].mean(0)),'end tilt',np.median(b[150,valid,4]),'last .5s median tilt',np.median(b[126:,valid,4].mean(0)),'retraction10',sum(b[25:51,valid,6].max(0)-b[-1,valid,6]>.1))
