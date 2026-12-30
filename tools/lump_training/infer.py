import torch,torch.nn.functional as F
from seglib import nrm
torch.set_num_threads(4)
def view(x,n,train):
    x=x[:,None].float()/255
    if train:
        s=torch.empty(n).uniform_(.5,1.); r=torch.exp(torch.empty(n).uniform_(-.13,.13)); a=torch.empty(n).uniform_(-.25,.25); fl=torch.where(torch.rand(n)<.5,-1.,1.)
        t=(torch.rand(n,2)*2-1)*.16
    else: s=torch.full((n,),.7); r=torch.ones(n); a=torch.zeros(n); fl=torch.ones(n); t=torch.zeros(n,2)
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
