"""Zoomed lungs. python lz.py -> lz.npz: a 300 px square round each lung (box x1.12, widened with the mirror image of the other lung, so a tumour that hides part of a lung stays inside)."""
import csv,sys,numpy as np; sys.path[:0]=['/home/user/repo','/home/user/lump']; from PIL import Image; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor as X; from common import BodyCrop; import os
D='/home/user/data/'; M='/home/user/lump/masks/'; Z=300
def boxes(g):
    """two boxes (cx, cy, side) as fractions of a body-cropped grey slice"""
    a=np.asarray(Image.fromarray(g).resize((192,192),Image.BILINEAR)).astype('float32'); h=np.bincount(a.astype('uint8').ravel(),minlength=256).astype(float); c=h.cumsum(); mu=(h*np.arange(256)).cumsum(); w=c/c[-1]; t=np.argmax((mu[-1]/c[-1]*w-mu/c[-1])**2/(w*(1-w)+1e-9)); b=a>t; b=nd.binary_closing(b,iterations=2); body=nd.binary_fill_holes(b); l=body&~b; l=nd.binary_opening(l,iterations=2); lab,n=nd.label(l); o=[None,None]
    for side in(0,1):
        k=np.zeros_like(l); k[:,96*side:96*side+96]=l[:,96*side:96*side+96]; 
        if k.sum()>250: y,x=np.where(k); y0,y1=np.percentile(y,[1,99]); x0,x1=np.percentile(x,[1,99]); o[side]=[x0,y0,x1,y1]
    mir=lambda q:[191-q[2],q[1],191-q[0],q[3]]
    if o[0] is None and o[1] is None: o=[[18,30,94,150],[97,30,173,150]]
    o=[mir(o[1]) if o[0] is None else o[0],mir(o[0]) if o[1] is None else o[1]]; u=[[min(p,q) if i<2 else max(p,q) for i,(p,q) in enumerate(zip(s,mir(r)))] for s,r in((o[0],o[1]),(o[1],o[0]))]
    return [((q[0]+q[2]+1)/384,(q[1]+q[3]+1)/384,min(.72,max(.3,1.12*max(q[2]-q[0],q[3]-q[1])/192))) for q in u]
def cut(a,b,z=Z,mode=Image.BICUBIC): s=a.shape[0]; r=b[2]*s/2; return np.asarray(Image.fromarray(a).crop((round(b[0]*s-r),round(b[1]*s-r),round(b[0]*s+r),round(b[1]*s+r))).resize((z,z),mode))
def one(f):
    im=Image.open(D+f).convert('RGB'); p=M+f[:-4]+'.png'; has=os.path.exists(p); m=np.asarray(Image.open(p)) if has else np.zeros(im.size[::-1],'uint8'); g,m=BodyCrop()(im,(m>0).astype('uint8')*255); g=np.asarray(g.convert('L')); B=boxes(g); return has,[(cut(g,b),cut(m,b,150,Image.BOX)>25,b) for b in B],(m>0).sum()
if __name__=='__main__':
    R=[(r['path'],int(r['label']),s) for s in('train','val','test') for r in csv.DictReader(open(f'/home/user/repo/splits/lung_{s}.csv'))]; new=('dx_raw','nsclc_raw','lndb_raw','msd_raw'); R=[r for r in R if r[2]!='train' or r[0].startswith(new) or r[1]==2]
    if len(sys.argv)>1: rg=np.random.RandomState(0); R=[R[i] for i in rg.permutation(len(R))[:int(sys.argv[1])]]
    with X(4) as e: O=list(e.map(one,[r[0] for r in R],chunksize=20))
    i=np.repeat(np.arange(len(R)),2); x=np.stack([c[0] for o in O for c in o[1]]); m=np.stack([c[1] for o in O for c in o[1]]); tot=np.array([o[2] for o in O]); src=np.array([r[0].split('/')[0] for r in R]); y=np.array([r[1] for r in R]); inn=np.bincount(i,m.reshape(len(m),-1).sum(1)>0,minlength=len(R))>0; print(len(R),{str(a):('mask',round(np.mean([O[j][0] for j in np.flatnonzero(src==a)]),2),'tumour inside a crop',round(inn[(src==a)&(tot>0)].mean(),3) if ((src==a)&(tot>0)).any() else None,'side',round(np.mean([b[2] for j in np.flatnonzero(src==a) for _,_,b in O[j][1]]),2)) for a in np.unique(src)})
    if len(sys.argv)>1:
        W=Image.new('L',(1800,410)); 
        for a,j in enumerate(np.flatnonzero(m.reshape(len(m),-1).any(1))[:9]): W.paste(Image.fromarray(x[j]).resize((200,200)),(a*200,0)); W.paste(Image.fromarray(m[j].astype('uint8')*255).resize((200,200)),(a*200,205))
        W.save('/tmp/lz.png')
    else: np.savez('lz.npz',i=i,x=x,m=m,has=np.array([o[0] for o in O]),f=np.array([r[0] for r in R]),y=y,s=np.array([r[2] for r in R]),b=np.array([c[2] for o in O for c in o[1]]))
