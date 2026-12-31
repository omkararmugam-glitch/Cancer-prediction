"""Kidney + tumour outlines (KiTS19) -> a finder with two maps: kidney (incl. tumour) and tumour."""
import sys,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from net import Finder; from sklearn.metrics import roc_auc_score
torch.set_num_threads(4); torch.manual_seed(0); z=np.load('kseg.npz'); s=z['split']; EP=int(sys.argv[1])
X=torch.from_numpy(z['x']); M=torch.from_numpy(z['m']); tr=np.flatnonzero(s=='train'); va=np.flatnonzero(s=='val')
def aug(x,m):
    n=len(x); x=x[:,None].float()/255; m=torch.stack([m>0,m==2],1).float()
    s=torch.empty(n).uniform_(.7,1.15); sy=s*torch.empty(n).uniform_(.9,1.1); a=torch.empty(n).uniform_(-.2,.2); fl=torch.where(torch.rand(n)<.5,-1.,1.); lim=(1-s).abs()+.04
    th=torch.stack([torch.stack([s*fl*a.cos(),-s*a.sin(),(torch.rand(n)*2-1)*lim],1),torch.stack([sy*fl*a.sin(),sy*a.cos(),(torch.rand(n)*2-1)*lim],1)],1)
    g=F.affine_grid(th,x.shape,align_corners=False); x=F.grid_sample(x,g,align_corners=False); m=F.grid_sample(m,g,align_corners=False)
    v=lambda lo,hi:torch.empty(n,1,1,1).uniform_(lo,hi)
    x=x.clamp(1e-4,1)**torch.exp(v(-.4,.4)); x=(x-.4)*v(.7,1.4)+.4+v(-.1,.1); return (x+torch.randn_like(x)*v(0,.05)).clamp(0,1),(m>.5).float()
nrm=lambda x:((x-.449)/.226).expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
def loss(o,m):
    m=F.max_pool2d(m,2); p=o.sigmoid(); d=1-(2*(p*m).sum((2,3))+20)/(p.sum((2,3))+m.sum((2,3))+20); return F.binary_cross_entropy_with_logits(o,m)+(d*torch.tensor([.3,1.])).sum(1).mean()
net=Finder('/home/user/effb0.pth'); net.head=nn.Conv2d(32,2,1); net=net.to(memory_format=torch.channels_last)
B=16; st=len(tr)//B; opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=EP*st,pct_start=.15); best=-1
for e in range(EP):
    net.train(); t=time.time(); pm=np.random.RandomState(e).permutation(tr); L=0
    for i in range(st):
        j=pm[i*B:i*B+B]; x,m=aug(X[j],M[j]); opt.zero_grad(); l=loss(net(nrm(x)),m); l.backward(); opt.step(); sch.step(); L+=l.item()
        if e==0 and i==4: print('s/step',(time.time()-t)/5,flush=True)
    net.eval()
    with torch.no_grad(): P=torch.cat([net(nrm(X[va[i:i+16],None].float()/255)).sigmoid() for i in range(0,len(va),16)])
    m=F.max_pool2d(torch.stack([M[va]>0,M[va]==2],1).float(),2); h=(P>.5).float(); d=2*(h*m).sum((2,3))/(h.sum((2,3))+m.sum((2,3))).clamp(min=1); has=(m[:,1].sum((1,2))>0)
    sc=P[:,1].flatten(1).topk(40,1).values.mean(1); A=roc_auc_score(has,sc); D=d[has,1].mean().item()
    print(f'ep{e+1} loss {L/st:.3f} kidney dice {d[:,0].mean():.3f} tumour dice {D:.3f} slice AUC {A:.3f} {time.time()-t:.0f}s',flush=True)
    torch.save(net.state_dict(),'kfinder.pt')  # last epoch: no picking
