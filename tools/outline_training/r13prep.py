import csv,glob,os,sys,numpy as np; sys.path[:0]=['/home/user/repo','/home/user/lump']
from PIL import Image; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor as X; from kprep import window
R='/home/user/ext_data/r13/'; D='/home/user/data/'; M='/home/user/lump/masks/'
def sv(a,m,rel):
    p=Path(D+rel+'.jpg'); p.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(a).save(p,quality=95)
    if m is not None: q=Path(M+rel+'.png'); q.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(m).save(q)
G=lambda p:np.asarray(Image.open(p).convert('L'))
def dx(p):
    b=os.path.basename(p)[:-6]; a=G(p); m=(G(p[:-5]+'m.png')>0).astype('uint8'); t=m.any(); c=a[60:450,60:450]
    if not t and ((c<70)&(c>2)).mean()<.12: return
    sv(a,m,f'dx_raw/{"malignant" if t else "normal"}/{b}')
def ns(p):
    b=os.path.basename(p)[:-6]; m=(G(p[:-5]+'m.png')>0).astype('uint8'); sv(G(p),m,f'nsclc_raw/{"malignant" if "_T" in b else "normal"}/{b}')
def k(p):
    b=os.path.basename(p)[:-6]; a=np.asarray(Image.open(p)).astype(float).T[::-1,::-1]; m=np.asarray(Image.open(p[:-5]+'m.png')).T[::-1,::-1].astype('uint8'); sv(window(a),m,f'kits23_raw/{dict(T="Tumor",C="Cyst",N="Normal")[b[-1]]}/{b}')
def ln(r):
    a=G(R+'lndb/'+r['image_png']); m=(G(R+'lndb/'+r['mask_png'])>0).astype('uint8') if os.path.exists(R+'lndb/'+r['mask_png']) else None
    if m is not None and (m.shape!=a.shape or not m.any()): m=None
    sv(a,m,f'lndb_raw/{"malignant" if r["label"]=="1" else "benign"}/{r["patient"]}_{int(r["slice_z"]):03d}'); return m is not None
def pad(r):
    s=R+'pad/'+r['img_id'][:-4]+'.jpg'; c='malignant' if r['diagnostic'] in('BCC','SCC','MEL') else 'benign'; p=Path(f'{D}pad_raw/{c}/{r["img_id"][:-4]}.jpg'); p.parent.mkdir(parents=True,exist_ok=True); p.exists() or os.link(s,p)
def msd():
    z=np.load('/home/user/lump/lseg.npz')
    for i,(x,m,c,s) in enumerate(zip(z['x'],z['m'],z['case'],z['split'])): sv(x,(m>0).astype('uint8'),f'msd_raw/{"malignant" if m.any() else "normal"}/m{c:03d}_{i:05d}')
if __name__=='__main__':
    with X(4) as e:
        for f,l in((dx,glob.glob(R+'dx/*_i.png')),(ns,glob.glob(R+'ns/*_i.jpg')),(k,glob.glob(R+'k23/*_i.png'))): list(e.map(f,l,chunksize=20))
        q=list(e.map(ln,list(csv.DictReader(open(R+'lndb/LNDbPng/metadata_png.csv'))),chunksize=20)); print('lndb masks',sum(q))
    [pad(r) for r in csv.DictReader(open(R+'pad_meta.csv'))]; msd()
    for d in('dx_raw','nsclc_raw','lndb_raw','msd_raw','kits23_raw','pad_raw'): print(d,{c:len(os.listdir(D+d+'/'+c)) for c in os.listdir(D+d)})
