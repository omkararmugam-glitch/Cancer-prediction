"""One network, two jobs: outline the tumour and name the class. python mt.py lung|kidney EPOCHS TAG"""
import sys,time,copy,json,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from net import Finder; from sklearn.metrics import roc_auc_score
torch.set_num_threads(4)
class MT(nn.Module):
    """U-Net on EfficientNet-B0; the class head sees the whole slice (encoder) and the strongest spots of the outline branch."""
    def __init__(s,nc,maps,w=None):
        super().__init__(); s.u=Finder(w) if w else Finder(); s.u.head=nn.Conv2d(32,maps,1); s.sp=nn.Conv2d(32+maps,64,1); s.fc=nn.Linear(320+64,nc); s.dp=nn.Dropout(.3)
    def forward(s,x):
        f=s.u.enc(x); y=f[-1]
        for u,k in zip(s.u.up,f[-2::-1]): y=u(torch.cat([F.interpolate(y,size=k.shape[-2:],mode='bilinear',align_corners=False),k],1))
        o=s.u.head(y); g=F.avg_pool2d(F.silu(s.sp(torch.cat([y,o],1))),4).amax((2,3)); return o,s.fc(s.dp(torch.cat([f[-1].mean((2,3)),g],1)))
def window(x,p=.4):
    """Re-display some lung-window slices in a soft-tissue window (lungs black), as many hospitals save them."""
    x=x.clone()
    for i in range(len(x)):
        if torch.rand(1)<p:
            g=x[i][x[i]>.35]
            if len(g)<500: continue
            t=g.median(); lo=t-float(torch.empty(1).uniform_(.05,.28)); hi=t+float(torch.empty(1).uniform_(.06,.3)); x[i]=((x[i]-lo)/(hi-lo)).clamp(0,1)
    return x
nrm=lambda x:((x-.449)/.226).expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
def maps(m,K): return (torch.stack([m>0,m==2],1) if K=='kidney' else (m>0)[:,None]).float()
def aug(x,m,flip=.5):
    n=len(x); v=lambda lo,hi:torch.empty(n,1,1,1).uniform_(lo,hi); s=torch.empty(n).uniform_(.75,1.12); sy=s*torch.empty(n).uniform_(.9,1.1); a=torch.empty(n).uniform_(-.2,.2); fl=torch.where(torch.rand(n)<flip,-1.,1.); lim=(1-s).abs()+.04
    th=torch.stack([torch.stack([s*fl*a.cos(),-s*a.sin(),(torch.rand(n)*2-1)*lim],1),torch.stack([sy*fl*a.sin(),sy*a.cos(),(torch.rand(n)*2-1)*lim],1)],1); g=F.affine_grid(th,x.shape,align_corners=False)
    x=F.grid_sample(x,g,align_corners=False); m=F.grid_sample(m,g,align_corners=False)
    if torch.rand(1)<.3: q=int(torch.randint(150,240,(1,))); x=F.interpolate(F.interpolate(x,size=(q,q),mode='bilinear',antialias=True),size=x.shape[-2:],mode='bilinear')
    x=x.clamp(1e-4,1)**torch.exp(v(-.5,.5)); x=(x-.4)*v(.65,1.4)+.4+v(-.12,.12); return (x+torch.randn_like(x)*v(0,.06)).clamp(0,1),(m>.5).float()
@torch.no_grad()
def predict(net,X,flip=True):
    net.eval(); P=[]; E=[]
    for i in range(0,len(X),32):
        x=X[i:i+32,None].float()/255; o,c=net(nrm(x)); p=c.softmax(1); e=o.sigmoid()
        if flip: o2,c2=net(nrm(x.flip(3))); p=(p+c2.softmax(1))/2; e=(e+o2.sigmoid().flip(3))/2
        P.append(p); E.append(e[:,-1].flatten(1).topk(30,1).values.mean(1))
    return torch.cat(P).numpy(),torch.cat(E).numpy()
def report(P,E,y,src,c):
    o=[]
    for a in np.unique(src):
        k=src==a; t=y[k]==c; auc=lambda v:round(float(roc_auc_score(t,v[k])),3) if 0<t.sum()<len(t) else None
        o.append(f'{a[:9]} n{k.sum()} acc {(P[k].argmax(1)==y[k]).mean():.3f} auc {auc(P[:,c])}/{auc(E)}')
    return ' | '.join(o)
if __name__=='__main__':
    K,EP,TAG=sys.argv[1],int(sys.argv[2]),sys.argv[3]; torch.manual_seed(0); z=np.load(f'mt_{K}.npz'); X=torch.from_numpy(z['x']); M=torch.from_numpy(z['m']); H=torch.from_numpy(z['h']>0).float(); y=z['y']; s=z['s']; src=z['src']; Y=torch.from_numpy(y).long(); NC=y.max()+1; can=dict(lung=1,kidney=3)[K]; nm=2 if K=='kidney' else 1
    tr=np.flatnonzero(s=='train'); va=np.flatnonzero(s=='val'); w=np.zeros(len(tr))
    for a in np.unique(src[tr]):
        k=src[tr]==a; cs=np.unique(y[tr][k])
        for c in cs: q=k&(y[tr]==c); w[q]=np.sqrt(k.sum())*np.sqrt(q.sum())/sum(np.sqrt((k&(y[tr]==d)).sum()) for d in cs)/q.sum()
    w/=w.sum(); B=16; st=len(tr)//B; net=MT(NC,nm,'/home/user/effb0.pth'); INIT=len(sys.argv)>4 and net.load_state_dict(torch.load(sys.argv[4])); LR=4e-4 if INIT else 1e-3; net=net.to(memory_format=torch.channels_last); ema=copy.deepcopy(net)
    opt=torch.optim.AdamW(net.parameters(),LR,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(opt,LR,total_steps=EP*st+1,pct_start=.15); it=0; rg=np.random.RandomState(0); wt=torch.tensor([.3,1.]) if nm==2 else torch.ones(1)
    for e in range(EP):
        net.train(); t=time.time(); L=[0,0]; pm=rg.choice(tr,st*B,p=w)
        for i in range(st):
            j=pm[i*B:i*B+B]; x0=X[j][:,None].float()/255; x,m=aug(window(x0) if K=='lung' else x0,maps(M[j],K)); o,c=net(nrm(x)); h=H[j]; m=F.max_pool2d(m,2); p=o.sigmoid()
            d=((1-(2*(p*m).sum((2,3))+20)/(p.sum((2,3))+m.sum((2,3))+20))*wt).sum(1); b=F.binary_cross_entropy_with_logits(o,m,reduction='none').mean((1,2,3)); sg=((d+b)*h).sum()/h.sum().clamp(min=1); ce=F.cross_entropy(c,Y[j],label_smoothing=.05); l=ce+.7*sg
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); sch.step(); it+=1; L[0]+=ce.item(); L[1]+=sg.item(); dc=min(.998,(1+it)/(10+it))
            with torch.no_grad():
                for a,b_ in zip(ema.state_dict().values(),net.state_dict().values()): a.mul_(dc).add_(b_,alpha=1-dc) if a.dtype.is_floating_point else a.copy_(b_)
            if e==0 and i==9: print('s/step',(time.time()-t)/10,'steps',st,flush=True)
        P,E=predict(ema,X[va],False); print(f'ep{e+1} ce {L[0]/st:.3f} seg {L[1]/st:.3f} {time.time()-t:.0f}s ||',report(P,E,y[va],src[va],can),flush=True); torch.save(ema.state_dict(),f'mt_{K}{TAG}.pt')
        if K=='lung': g=torch.Generator().manual_seed(0); torch.manual_seed(5); Q,E=predict(ema,(window(X[va][:,None].float()/255,1.)[:,0]*255).byte(),False); torch.manual_seed(100+e); print('   soft window ||',report(Q,E,y[va],src[va],can),flush=True)
