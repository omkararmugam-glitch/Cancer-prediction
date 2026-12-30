import sys,time,numpy as np,torch,torch.nn.functional as F
from net import Finder
torch.set_num_threads(4); torch.manual_seed(0)
z=np.load('seg.npz'); EP=int(sys.argv[1])
T=lambda a:torch.from_numpy(a)
X,M=T(z['train_x']),T(z['train_m']); VX,VM=T(z['val_x']),T(z['val_m'])
def aug(x,m):
    n=len(x); x=x[:,None].float()/255; m=m[:,None].float()
    s=torch.empty(n).uniform_(.65,1.25); sy=s*torch.empty(n).uniform_(.85,1.18); a=torch.empty(n).uniform_(-.2,.2)
    fl=torch.where(torch.rand(n)<.5,-1.,1.); lim=(1-s).abs()+.05
    th=torch.stack([torch.stack([s*fl*a.cos(),-s*a.sin(),(torch.rand(n)*2-1)*lim],1),torch.stack([sy*fl*a.sin(),sy*a.cos(),(torch.rand(n)*2-1)*lim],1)],1)
    g=F.affine_grid(th,x.shape,align_corners=False); x=F.grid_sample(x,g,align_corners=False); m=F.grid_sample(m,g,align_corners=False)
    v=lambda lo,hi:torch.empty(n,1,1,1).uniform_(lo,hi)
    x=x.clamp(1e-4,1)**torch.exp(v(-.5,.5)); x=(x-.3)*v(.6,1.5)+.3+v(-.12,.12)
    if torch.rand(1)<.4: k=int(torch.randint(1,3,(1,)))*2+1; x=F.avg_pool2d(x,k,1,k//2)
    return (x+torch.randn_like(x)*v(0,.06)).clamp(0,1),(m>.5).float()
nrm=lambda x:((x-.449)/.226).expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
def loss(o,m):
    m=F.max_pool2d(m,2); p=o.sigmoid(); d=1-(2*(p*m).sum((1,2,3))+20)/(p.sum((1,2,3))+m.sum((1,2,3))+20)
    return F.binary_cross_entropy_with_logits(o,m)+d.mean()
net=Finder('/home/user/effb0.pth').to(memory_format=torch.channels_last)
B=24; opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); st=len(X)//B
sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=EP*st,pct_start=.15); best=0
for e in range(EP):
    net.train(); t=time.time(); pm=torch.randperm(len(X)); L=0
    for i in range(st):
        j=pm[i*B:i*B+B]; x,m=aug(X[j],M[j]); opt.zero_grad(); l=loss(net(nrm(x)),m); l.backward(); opt.step(); sch.step(); L+=l.item()
        if e==0 and i==5: print('sec/step',(time.time()-t)/6,flush=True)
    net.eval()
    with torch.no_grad(): P=torch.cat([net(nrm(VX[i:i+32,None].float()/255)).sigmoid() for i in range(0,len(VX),32)])
    m=F.max_pool2d(VM[:,None].float(),2); has=m.sum((1,2,3))>0; h=(P>.5).float(); d=2*(h*m).sum((1,2,3))/(h.sum((1,2,3))+m.sum((1,2,3)).clamp(min=1))
    D=d[has].mean().item(); print(f'ep{e+1} loss {L/st:.3f} val dice {D:.3f} found(dice>.3) {(d[has]>.3).float().mean():.3f} normals left empty {(h[~has].sum((1,2,3))<60).float().mean():.2f} {time.time()-t:.0f}s',flush=True)
    if D>best: best=D; torch.save(net.state_dict(),'finder.pt')
