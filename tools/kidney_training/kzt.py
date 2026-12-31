"""Judge a zoomed kidney: normal / tumour / cyst + outline. python kzt.py EPOCHS TAG"""
import sys,time,copy,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from mt import MT,nrm; from sklearn.metrics import roc_auc_score as A
torch.set_num_threads(4); V=224
def aug(x,m):
    n=len(x); v=lambda lo,hi:torch.empty(n,1,1,1).uniform_(lo,hi); s=torch.empty(n).uniform_(.7,1.05); sy=s*torch.empty(n).uniform_(.88,1.12); a=torch.empty(n).uniform_(-.6,.6); fl=torch.where(torch.rand(n)<.5,-1.,1.); r=lambda:(torch.rand(n)*2-1)*.18
    th=torch.stack([torch.stack([s*fl*a.cos(),-s*a.sin(),r()],1),torch.stack([sy*fl*a.sin(),sy*a.cos(),r()],1)],1); g=F.affine_grid(th,(n,1,V,V),align_corners=False); x=F.grid_sample(x,g,align_corners=False); m=F.grid_sample(m,g,align_corners=False)
    if torch.rand(1)<.4: q=int(torch.randint(70,180,(1,))); x=F.interpolate(F.interpolate(x,size=(q,q),mode='bilinear',antialias=True),size=(V,V),mode='bilinear')
    x=x.clamp(1e-4,1)**torch.exp(v(-.45,.45)); x=(x-.45)*v(.65,1.5)+.45+v(-.13,.13); return (x+torch.randn_like(x)*v(0,.07)).clamp(0,1),(m>.5).float()
def view(x,z=.85): th=torch.tensor([[z,0,0],[0,z,0]]).float().expand(len(x),-1,-1); return F.grid_sample(x,F.affine_grid(th,(len(x),1,V,V),align_corners=False),align_corners=False)
@torch.no_grad()
def predict(net,X,tta=True):
    net.eval(); P=[]
    for i in range(0,len(X),48):
        x=view(X[i:i+48,None].float()/255); o,c=net(nrm(x)); e=o.sigmoid()[:,1:].flatten(2).topk(40,2).values.mean(2); p=c.softmax(1)
        if tta: o,c=net(nrm(x.flip(3))); p=(p+c.softmax(1))/2; e=(e+o.sigmoid()[:,1:].flatten(2).topk(40,2).values.mean(2))/2
        P.append(torch.cat([p,e],1))
    return torch.cat(P).numpy()
def slices(P,i,n):
    """strongest tumour / cyst answer over the kidneys of a slice -> (n,2)"""
    o=np.zeros((n,2)); 
    for j,p in zip(i,P): o[j]=np.maximum(o[j],[p[1],p[2]])
    return o
if __name__=='__main__':
    EP,TAG=int(sys.argv[1]),sys.argv[2]; torch.manual_seed(0); z=np.load('kz.npz'); i=z['i']; X=torch.from_numpy(z['x']); m=z['m']; f=z['f']; y=z['y']; s=z['s']; src=np.array([q.split('/')[0] for q in f])
    t,c=(m==2).sum((1,2)),(m==3).sum((1,2)); L=np.where(t>=40,1,np.where(c>=40,2,0)); dh=src[i]=='kidney_raw'; M=torch.from_numpy(np.stack([m>0,m==2,m==3],1).astype('uint8')); Y=torch.from_numpy(L)
    tr=np.flatnonzero((s[i]=='train')&(~dh|(y[i]==1))&~((t>0)&(t<40))); w=np.zeros(len(tr)); 
    for a in range(3): k=L[tr]==a; w[k]=[.45,.4,.15][a]/k.sum()
    H=torch.from_numpy((~dh).astype('float32')); B=16; st=len(tr)//B; print(len(tr),np.bincount(L[tr]),flush=True); net=MT(3,3,'/home/user/effb0.pth').to(memory_format=torch.channels_last); ema=copy.deepcopy(net); rg=np.random.RandomState(0); it=0
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=EP*st+1,pct_start=.15); wt=torch.tensor([.2,1.,.6]); ev=np.flatnonzero(s[i]=='val')
    for e in range(EP):
        net.train(); T0=time.time(); l0=[0,0]; pm=rg.choice(tr,st*B,p=w)
        for q in range(st):
            j=pm[q*B:q*B+B]; x,k=aug(X[j][:,None].float()/255,M[j].float()); o,c_=net(nrm(x)); k=F.max_pool2d(k,2); p=o.sigmoid(); h=H[j]; d=((1-(2*(p*k).sum((2,3))+20)/(p.sum((2,3))+k.sum((2,3))+20))*wt).sum(1); b=F.binary_cross_entropy_with_logits(o,k,reduction='none').mean((1,2,3)); sg=((d+b)*h).sum()/h.sum().clamp(min=1); ce=F.cross_entropy(c_,Y[j],label_smoothing=.05)
            (ce+.7*sg).backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); opt.zero_grad(); sch.step(); it+=1; dc=min(.998,(1+it)/(10+it)); l0[0]+=ce.item(); l0[1]+=sg.item()
            with torch.no_grad():
                for a,b_ in zip(ema.state_dict().values(),net.state_dict().values()): a.mul_(dc).add_(b_,alpha=1-dc) if a.dtype.is_floating_point else a.copy_(b_)
        P=predict(ema,X[ev],False); S=slices(P,i[ev],len(f)); E=np.zeros(len(f)); np.maximum.at(E,i[ev],P[:,3]); r=[]
        for a in('kits_raw','kits23_raw','kidney_raw'): k=(s=='val')&(src==a); r.append(f'{a[:9]} tumour auc {A(y[k]==3,S[k,0]):.3f}/{A(y[k]==3,E[k]):.3f}')
        k=(s=='val')&(src!='kidney_raw'); print(f'ep{e+1} ce {l0[0]/st:.3f} seg {l0[1]/st:.3f} {time.time()-T0:.0f}s ||',' | '.join(r),f'| US tumour yes/no acc {((S[k,0]>.5)==(y[k]==3)).mean():.3f}',flush=True); torch.save(ema.state_dict(),f'kz{TAG}.pt')
