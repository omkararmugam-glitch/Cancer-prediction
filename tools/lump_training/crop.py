"""Find the lump, cut a square 2x its size from the original scan (so 1.4x can be taken later with jitter), store at 320 px."""
import sys,csv,os,json,numpy as np,torch
from PIL import Image
from scipy import ndimage as nd
from net import Finder
from seglib import nrm
torch.set_num_threads(4)
net=Finder(); net.load_state_dict(torch.load('finder.pt')); net.eval().to(memory_format=torch.channels_last)
def box(P,W,H):
    pk=float(P.max()); lab,n=nd.label(P>=.5*pk); best=max(range(1,n+1),key=lambda i:P[lab==i].sum())
    ys,xs=np.where(lab==best); h,w=P.shape; x0,x1,y0,y1=xs.min()/w*W,(xs.max()+1)/w*W,ys.min()/h*H,(ys.max()+1)/h*H
    return (x0+x1)/2,(y0+y1)/2,max(x1-x0,y1-y0,.12*min(W,H)),pk,float((P>.5).mean())
def cut(im,cx,cy,s,k=2.):
    r=s*k/2; return im.crop((round(cx-r),round(cy-r),round(cx+r),round(cy+r))).resize((320,320),Image.BICUBIC)
@torch.no_grad()
def run(paths):
    C,I=[],[]
    for i in range(0,len(paths),32):
        ims=[Image.open(p).convert('L') for p in paths[i:i+32]]
        x=torch.from_numpy(np.stack([np.asarray(m.resize((256,256),Image.BILINEAR)) for m in ims]))[:,None].float()/255
        p=(net(nrm(x)).sigmoid()+net(nrm(x.flip(3))).sigmoid().flip(3))/2
        for m,q in zip(ims,p[:,0].numpy()):
            b=box(q,*m.size); I.append(b); C.append(np.asarray(cut(m,*b[:3])))
    return np.array(C),np.array(I)
if __name__=='__main__':
    for n in sys.argv[1:]:
        rs=[(r['path'],int(r['label'])) for r in csv.DictReader(open(n+'.csv'))]
        c,i=run([p if p[0]=='/' else '/home/user/data/'+p for p,_ in rs]); np.savez(f'crop_{n}.npz',x=c,info=i,y=[y for _,y in rs],p=[p for p,_ in rs]); print(n,c.shape,flush=True)
