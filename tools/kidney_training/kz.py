"""Zoomed kidneys. python kz.py -> kz.npz: a 256 px square (box x1.7) round every kidney, from expert outlines (train) or the finder (val/test)."""
import csv,glob,os,sys,numpy as np,torch; sys.path[:0]=['/home/user/repo','/home/user/lump']
from PIL import Image; from scipy import ndimage as nd; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor as X; from common import BodyCrop
D='/home/user/data/'; M='/home/user/lump/masks/'; KS='/home/user/ext_data/r12/kitseg/'; Z=256
def lab(f):
    if f.startswith('kits23'): return np.asarray(Image.open(M+f[:-4]+'.png'))
    m=np.asarray(Image.open(KS+Path(f).stem[1:]+'_m.png')); t=(m>0).astype('uint8'); 
    if (m==127).any(): t[m==254]=2
    return t
def load(f):
    """grey image and mask, both cropped to the body at full detail"""
    im=Image.open(D+f).convert('RGB'); m=lab(f) if f.startswith('kits') else np.zeros(im.size[::-1],'uint8'); g,m=BodyCrop()(im,m); return np.asarray(g.convert('L')),m
def small(f): g,m=load(f); return np.asarray(Image.fromarray(g).resize((320,320),Image.BILINEAR))
def boxes(k,minf=.0012):
    """boxes of the (at most 3) largest kidney blobs of a boolean map, as fractions of its side"""
    l,n=nd.label(nd.binary_closing(k,iterations=2)); a=np.bincount(l.ravel())[1:] if n else np.zeros(0); o=[]
    for i in np.argsort(-a)[:3]:
        if a[i]<minf*k.size: continue
        y,x=np.where(l==i+1); o.append(((x.min()+x.max()+1)/2/k.shape[1],(y.min()+y.max()+1)/2/k.shape[0],max(np.ptp(x),np.ptp(y))/k.shape[0]))
    return o
def cut(a,b,c=1.7,z=Z,mode=Image.BICUBIC):
    s=a.shape[0]; r=max(b[2]*c,.16)*s/2; return np.asarray(Image.fromarray(a).crop((round(b[0]*s-r),round(b[1]*s-r),round(b[0]*s+r),round(b[1]*s+r))).resize((z,z),mode))
def crops(q):
    f,s,pm=q; g,m=load(f); B=boxes(m>0) if s=='train' and f.startswith('kits') else boxes(pm); o=[]
    for b in B:
        k=cut(m,b,mode=Image.NEAREST); o.append((cut(g,b),k,b))
    return o
if __name__=='__main__':
    R=[(r['path'],int(r['label']),s) for s in('train','val','test') for r in csv.DictReader(open(f'/home/user/repo/splits/kidney_{s}.csv'))]
    with X(4) as e: S=np.array(list(e.map(small,[r[0] for r in R],chunksize=30)))
    from fscore import load as L,nrm; net=L('kfinder.pt'); torch.set_num_threads(4); K=np.zeros((len(R),160,160),bool); ev=np.zeros(len(R),'float32')
    with torch.no_grad():
        for i in range(0,len(R),32): p=net(nrm(torch.from_numpy(S[i:i+32])[:,None].float()/255)).sigmoid(); K[i:i+32]=(p[:,0]>.5).numpy(); ev[i:i+32]=p[:,1].flatten(1).topk(40,1).values.mean(1)
    with X(4) as e: C=list(e.map(crops,[(r[0],r[2],K[i]) for i,r in enumerate(R)],chunksize=30))
    I=[(i,)+c for i,cs in enumerate(C) for c in cs]; np.savez('kz.npz',i=np.array([c[0] for c in I]),x=np.array([c[1] for c in I]),m=np.array([c[2] for c in I]),f=np.array([r[0] for r in R]),y=np.array([r[1] for r in R]),s=np.array([r[2] for r in R]),ev=ev)
    n=np.bincount([c[0] for c in I],minlength=len(R)); src=np.array([r[0].split('/')[0] for r in R]); print(len(I),{a:(round(n[src==a].mean(),2),'no kidney',int((n[src==a]==0).sum())) for a in np.unique(src)})
    W=Image.new('L',(1800,410)); q=[j for j in np.random.RandomState(0).permutation(len(I)) if (I[j][2]==2).any()][:5]+[j for j in np.random.RandomState(1).permutation(len(I)) if not (I[j][2]>=2).any()][:4]
    for a,j in enumerate(q): W.paste(Image.fromarray(I[j][1]).resize((200,200)),(a*200,0)); W.paste(Image.fromarray(I[j][2]*80).resize((200,200)),(a*200,205))
    W.save('/tmp/kz.png')
