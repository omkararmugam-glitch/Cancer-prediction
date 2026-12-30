"""Benign vs malignant on the zoomed-in lump. usage: cls.py EPOCHS TAG SEED"""
import sys,time,numpy as np,torch,torch.nn.functional as F,timm
from sklearn.metrics import roc_auc_score
from seglib import nrm
torch.set_num_threads(4); EP,TAG,SEED=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]); torch.manual_seed(SEED); np.random.seed(SEED)
def load(n):
    z=np.load(f'crop_{n}.npz'); k=z['y']<2; return torch.from_numpy(z['x'][k]),torch.from_numpy(z['y'][k]).long(),z['p'][k]
X,Y,P=load('train'); q=load('qamebi'); X,Y,P=torch.cat([X,q[0]]),torch.cat([Y,q[1]]),np.concatenate([P,q[2]]); H={n:load(n) for n in('val','dev')}
src=np.array([p.split('/')[0] for p in P]); w=np.zeros(len(P))
for s in set(src):                      # hospitals: weight ~ sqrt(size); classes even inside each hospital
    for c in(0,1):
        k=(src==s)&(Y.numpy()==c)
        if k.any(): w[k]=np.sqrt((src==s).sum())/k.sum()
print(dict(zip(*np.unique(src,return_counts=True))),flush=True)
def view(x,n,train):
    x=x[:,None].float()/255
    if train:
        s=torch.empty(n).uniform_(.6,1.1); r=torch.exp(torch.empty(n).uniform_(-.13,.13)); a=torch.empty(n).uniform_(-.25,.25); fl=torch.where(torch.rand(n)<.5,-1.,1.)
        t=(torch.rand(n,2)*2-1)*.16
    else: s=torch.full((n,),.85); r=torch.ones(n); a=torch.zeros(n); fl=torch.ones(n); t=torch.zeros(n,2)
    th=torch.stack([torch.stack([s*r*fl*a.cos(),-s*a.sin(),t[:,0]],1),torch.stack([s/r*fl*a.sin(),s/r*a.cos(),t[:,1]],1)],1)
    x=F.grid_sample(x,F.affine_grid(th,(n,1,224,224),align_corners=False),align_corners=False)
    if train:
        v=lambda lo,hi:torch.empty(n,1,1,1).uniform_(lo,hi)
        x=x.clamp(1e-4,1)**torch.exp(v(-.45,.45)); x=(x-.3)*v(.6,1.5)+.3+v(-.1,.1)
        if torch.rand(1)<.4: k=int(torch.randint(1,3,(1,)))*2+1; x=F.avg_pool2d(x,k,1,k//2)
        x=(x+torch.randn_like(x)*v(0,.06)).clamp(0,1)
    return nrm(x).contiguous(memory_format=torch.channels_last)
@torch.no_grad()
def pred(m,x):
    m.eval(); return torch.cat([(m(v)+m(v.flip(3))).div(2).softmax(1)[:,1] for i in range(0,len(x),32) for v in[view(x[i:i+32],len(x[i:i+32]),False)]]).numpy()
if __name__=='__main__':
    net=timm.create_model('tf_efficientnetv2_s',num_classes=1000,drop_rate=.3,drop_path_rate=.1); net.load_state_dict(torch.load('w/v2s_ok.pth')); net.reset_classifier(2); net=net.to(memory_format=torch.channels_last)
    from timm.utils import ModelEmaV3
    ema=ModelEmaV3(net,decay=.998); B=32; st=len(X)//B; opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=.02)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-4,total_steps=EP*st,pct_start=.15); W=torch.from_numpy(w)
    for e in range(EP):
        net.train(); t=time.time(); idx=torch.multinomial(W,st*B,True); L=0
        for i in range(st):
            j=idx[i*B:i*B+B]; x,y=view(X[j],B,True),F.one_hot(Y[j],2).float()*.92+.04
            if torch.rand(1)<.5: l=np.random.beta(.3,.3); q=torch.randperm(B); x=l*x+(1-l)*x[q]; y=l*y+(1-l)*y[q]
            opt.zero_grad(); o=-(y*net(x).log_softmax(1)).sum(1).mean(); o.backward(); opt.step(); sch.step(); ema.update(net); L+=o.item()
        r={n:roc_auc_score(h[1],pred(ema.module,h[0])) for n,h in H.items()}
        print(f'ep{e+1} loss {L/st:.3f} AUC val {r["val"]:.3f} dev {r["dev"]:.3f} {time.time()-t:.0f}s',flush=True)
        torch.save(ema.module.state_dict(),f'cls{TAG}.pt')       # last epoch is used: no picking by epoch
