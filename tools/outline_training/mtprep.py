"""Rows, patient splits and 288 px body-cropped arrays for the outline+diagnosis networks. python mtprep.py lung|kidney"""
import csv,glob,os,re,sys,numpy as np; sys.path[:0]=['/home/user/repo','/home/user/lump']
from PIL import Image; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor as X; from common import BodyCrop
K=sys.argv[1]; D='/home/user/data/'; M='/home/user/lump/masks/'; Z=288; b=BodyCrop(); C=dict(lung=['Benign','Malignant','Normal'],kidney=['Cyst','Normal','Stone','Tumor'])[K]; SP='/home/user/repo/splits/'
NEW=dict(lung=['dx_raw','nsclc_raw','lndb_raw','msd_raw'],kidney=['kits23_raw'])[K]
pid=lambda r:re.match(dict(d=r'([A-Z]\d+)',n=r'(LUNG1-\d+)',l=r'(LNDb-\d+)',m=r'(m\d+)',k=r'(case_\d+)')[r[0]],os.path.basename(r))[1]
def rows():
    R=[]
    for s in('train','val','test'):
        for r in csv.DictReader(open(f'{SP}{K}_{s}.csv')): R.append((r['path'],int(r['label']),s))
    if K=='lung': z=np.load('lseg.npz'); ms={f'm{c:03d}':s for c,s in zip(z['case'],z['split'])}
    for h in NEW:
        F=[os.path.relpath(p,D) for p in sorted(glob.glob(D+h+'/*/*'))]; u=sorted({pid(f) for f in F}); np.random.RandomState(0).shuffle(u); n=len(u); q={p:'test' if i<max(8,.12*n) else 'val' if i<max(16,.24*n) else 'train' for i,p in enumerate(u)}
        if h=='msd_raw': q=ms
        for f in F:
            if h=='lndb_raw' and np.asarray(Image.open(M+f[:-4]+'.png')).sum()<70: continue
            R.append((f,[c.lower() for c in C].index(f.split('/')[1].lower()),q[pid(f)]))
    return R
kz=None
def load(r):
    f,l,s=r; p=(D if not f.startswith(('lung_raw','chestct','kidney_raw','kits_raw')) else '/home/user/data_cache/')+f; im=Image.open(p).convert('RGB'); m=None; h=0
    if os.path.exists(M+f[:-4]+'.png'): m=np.asarray(Image.open(M+f[:-4]+'.png')); h=1
    elif f.startswith('kits_raw'): h=2; m=None
    if m is None: im=b(im); mm=np.zeros((Z,Z),'uint8'); 
    else: im,mm=b(im,m); mm=np.asarray(Image.fromarray(mm).resize((Z,Z),Image.NEAREST))
    if h==0 and K=='lung' and l==2: h=1   # no tumour on a normal slice: an empty outline is known
    return np.asarray(im.convert('L').resize((Z,Z),Image.BILINEAR)),mm,h
if __name__=='__main__':
    R=rows()
    with X(4) as e: Q=list(e.map(load,R,chunksize=40))
    x=np.array([q[0] for q in Q]); m=np.array([q[1] for q in Q]); h=np.array([q[2] for q in Q])
    if K=='kidney':   # outlines of the first 210 KiTS patients were prepared earlier at 320 px
        z=np.load('kseg.npz'); nm={n:i for i,n in enumerate(z['name'])}; km=z['m']
        for i in np.flatnonzero(h==2): m[i]=np.asarray(Image.fromarray(km[nm[Path(R[i][0]).stem[1:]]]).resize((Z,Z),Image.NEAREST)); h[i]=1
    src=np.array([r[0].split('/')[0] for r in R]); y=np.array([r[1] for r in R]); s=np.array([r[2] for r in R])
    np.savez(f'mt_{K}.npz',x=x,m=m,h=h,y=y,s=s,src=src,f=np.array([r[0] for r in R]))
    for a in np.unique(src): print(a,{t:np.bincount(y[(src==a)&(s==t)],minlength=len(C)).tolist() for t in('train','val','test')},'outlined',int(h[src==a].sum()))
    W=Image.new('L',(1800,400)); T=np.random.RandomState(3).choice(np.flatnonzero((m>0).any((1,2))),9)
    for i,j in enumerate(T): W.paste(Image.fromarray(x[j]).resize((200,200)),(i*200,0)); W.paste(Image.fromarray((m[j].astype(int)*80).clip(0,255).astype('uint8')).resize((200,200)),(i*200,200))
    W.save(f'/tmp/mt_{K}.png')
