"""Judge one zoomed lung: tumour yes/no + outline. python lzt.py EPOCHS TAG [STEPS]"""
import sys,time,copy,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from mt import MT,nrm,window; from sklearn.metrics import roc_auc_score as A
torch.set_num_threads(4); V=256
def warp(x,m,tr):
    n=len(x)
    if tr: v=lambda lo,hi:torch.empty(n,1,1,1).uniform_(lo,hi); s=torch.empty(n).uniform_(.68,1.05); sy=s*torch.empty(n).uniform_(.9,1.1); a=torch.empty(n).uniform_(-.25,.25); fl=torch.where(torch.rand(n)<.5,-1.,1.); r=lambda:(torch.rand(n)*2-1)*((1-s).clamp(min=0)+.03)
    else: s=sy=torch.full((n,),.92); a=torch.zeros(n); fl=torch.ones(n); r=lambda:torch.zeros(n)
    th=torch.stack([torch.stack([s*fl*a.cos(),-s*a.sin(),r()],1),torch.stack([sy*fl*a.sin(),sy*a.cos(),r()],1)],1); g=F.affine_grid(th,(n,1,V,V),align_corners=False); x=F.grid_sample(x,g,align_corners=False)
    if m is None: return x
    m=(F.grid_sample(m,F.affine_grid(th,(n,1,V//2,V//2),align_corners=False),align_corners=False)>.5).float()
    if torch.rand(1)<.3: q=int(torch.randint(110,210,(1,))); x=F.interpolate(F.interpolate(x,size=(q,q),mode='bilinear',antialias=True),size=(V,V),mode='bilinear')
    x=x.clamp(1e-4,1)**torch.exp(v(-.45,.45)); x=(x-.4)*v(.65,1.45)+.4+v(-.12,.12); return (x+torch.randn_like(x)*v(0,.06)).clamp(0,1),m
@torch.no_grad()
def predict(net,X,tta=True):
    """-> per crop: P(tumour), strongest outline spot"""
    net.eval(); P=[]
    for i in range(0,len(X),48):
        x=warp(X[i:i+48,None].float()/255,None,False); q=[]
        for w in([x,x.flip(3)] if tta else [x]): o,c=net(nrm(w)); q.append(torch.stack([c.softmax(1)[:,1],o.sigmoid().flatten(1).topk(12,1).values.mean(1)],1))
        P.append(sum(q)/len(q))
    return torch.cat(P).numpy()
if __name__=='__main__':
    EP,TAG=int(sys.argv[1]),sys.argv[2]; torch.manual_seed(0); z=np.load('lz.npz'); i,m,s,f,y=z['i'],z['m'],z['s'],z['f'],z['y']; src=np.array([q.split('/')[0] for q in f]); ar=m.reshape(len(m),-1).sum(1); L=(ar>=6).astype(int); big=np.zeros(len(f)); np.maximum.at(big,i,ar)
    hm=np.isin(src,['dx_raw','nsclc_raw','lndb_raw','msd_raw']); edge=(ar>0)&(ar<.35*big[i]); tr=np.flatnonzero((s[i]=='train')&hm[i]&~edge&((ar==0)|(ar>=6))); w=np.zeros(len(tr)); su=src[i[tr]]
    for a in np.unique(su):
        for c in(0,1): k=(su==a)&(L[tr]==c); w[k]=np.sqrt((su==a).sum())*.5/k.sum()
    w*=np.where((ar[tr]>0)&(ar[tr]<150),1.5,1); w/=w.sum(); ev=np.flatnonzero((s[i]=='val')&hm[i]); X=torch.from_numpy(z['x']); M=torch.from_numpy(m.astype('uint8')); Y=torch.from_numpy(L)
    B=16; st=int(sys.argv[3]) if len(sys.argv)>3 else len(tr)//B; print(len(tr),'crops, tumour',L[tr].mean().round(3),'steps',st,{str(a):np.bincount(L[tr][su==a]).tolist() for a in np.unique(su)},flush=True); net=MT(2,1,'/home/user/effb0.pth').to(memory_format=torch.channels_last); ema=copy.deepcopy(net); rg=np.random.RandomState(0); it=0
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=EP*st+1,pct_start=.15)
    for e in range(EP):
        net.train(); T0=time.time(); l0=[0,0]; pm=rg.choice(tr,st*B,p=w)
        for q in range(st):
            j=pm[q*B:q*B+B]; x,k=warp(window(X[j][:,None].float()/255),M[j][:,None].float(),True); o,c_=net(nrm(x)); p=o.sigmoid(); d=(1-(2*(p*k).sum((1,2,3))+8)/(p.sum((1,2,3))+k.sum((1,2,3))+8)).mean(); b=F.binary_cross_entropy_with_logits(o,k); ce=F.cross_entropy(c_,Y[j],label_smoothing=.05)
            (ce+.7*(d+b)).backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); opt.zero_grad(); sch.step(); it+=1; dc=min(.998,(1+it)/(10+it)); l0[0]+=ce.item(); l0[1]+=(d+b).item()
            with torch.no_grad():
                for a,b_ in zip(ema.state_dict().values(),net.state_dict().values()): a.mul_(dc).add_(b_,alpha=1-dc) if a.dtype.is_floating_point else a.copy_(b_)
            if q==19 and e==0: print('s/step %.2f'%((time.time()-T0)/20),flush=True)
        P=predict(ema,X[ev],False); S=np.zeros((len(f),2)); np.maximum.at(S,i[ev],P); r=[]
        for a in np.unique(su): k=(s=='val')&(src==a); t=y[k]==1; r.append(f'{a[:-4]} {A(t,S[k,0]):.3f}/{A(t,S[k,1]):.3f}')
        k=(s=='val')&hm; t=y[k]==1; sm=(big[k]>0)&(big[k]<60); print(f'ep{e+1} ce {l0[0]/st:.3f} seg {l0[1]/st:.3f} {time.time()-T0:.0f}s || slice auc',' | '.join(r),f'| small tumours vs normal {A(np.r_[np.ones(sm.sum()),np.zeros((~t).sum())],np.r_[S[k,0][sm],S[k,0][~t]]):.3f} (n {sm.sum()})',flush=True); torch.save(ema.state_dict(),f'lz{TAG}.pt')
