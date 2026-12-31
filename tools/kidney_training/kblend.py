"""Finder + kidney_r12c: mix chosen on validation patients, then test read once."""
import sys,csv,numpy as np; sys.path[:0]=['/home/user/repo','/home/user/repo/tools']
import fscore as F; from sklearn.metrics import roc_auc_score as A; from pathlib import Path
T=sys.argv[1]; B='/home/user/data_body/'; net=None; D={}
for s in('val','test'):
    r=list(csv.DictReader(open(f'/home/user/repo/splits/kidney_{s}.csv'))); y=np.array([int(q['label']) for q in r]); h=np.array([q['path'][:4]=='kits' for q in r]); c=Path(f'kfs_{s}.npy')
    if not c.exists():
        net=net or F.load('kfinder.pt'); np.save(c,F.score(net,[B+q['path'] for q in r],320,False))
    z=np.load(f'/home/user/repo/models/kidney{T}_probs.npz'); assert (z[s+'_y']==y).all(); D[s]=(z[s+'_p'] if s+'_p' in z else z[s],y,h,np.load(c))
def mix(p,f,w,b):
    l=lambda v:np.log(np.clip(v,1e-4,1-1e-4)/(1-np.clip(v,1e-4,1-1e-4))); t=1/(1+np.exp(-((1-w)*l(p[:,3])+w*l(f)+b))); q=p.copy(); q[:,:3]*=((1-t)/np.clip(1-p[:,3],1e-6,1))[:,None]; q[:,3]=t; return q
def sc(q,y,h): a=q.argmax(1)==y; return a[~h].mean(),a[h].mean(),A(y[h]==3,q[h,3]),A(y[~h]==3,q[~h,3])
p,y,h,f=D['val']; best=max(((np.mean(sc(mix(p,f,w,b),y,h)[:2]),-w,b) for w in np.arange(0,1.01,.1) for b in np.arange(-1.5,1.6,.25))); w,b=-best[1],best[2]
print('chosen w',round(w,1),'bias',b)
for s in D:
    p,y,h,f=D[s]
    for n,q in(('net alone',p),('mix',mix(p,f,w,b))): print(s,n,'Dhaka %.3f US %.3f | AUC US %.3f Dhaka %.3f'%sc(q,y,h))
