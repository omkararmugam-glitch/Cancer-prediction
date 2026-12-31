# Order: kprep.py, kset.py (labels), kseg.py (finder), then train.py kidney, then kblend.py. Paths are those of the training machine.
import csv,glob,sys,numpy as np; sys.path.insert(0,'/home/user/repo')
from common import BodyCrop; from PIL import Image; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor; from scipy import ndimage as nd
sp={}
for s in('train','val','test'):
    for r in csv.DictReader(open(f'/home/user/repo/splits/kidney_{s}.csv')):
        if 'kits_raw' in r['path']: sp[Path(r['path']).stem[1:].split('_')[0]]=s
b=BodyCrop(); Z=320
def window(a):   # soft-tissue window from the image itself
    c=a[128:384,128:384]; q=c[c>np.percentile(c,15)]; lo,hi=np.percentile(q,3),np.percentile(q,98.5); lo,hi=lo-.1*(hi-lo),hi+.15*(hi-lo); return (np.clip((a-lo)/(hi-lo),0,1)*255).astype('uint8')
def f(p):
    a=window(np.asarray(Image.open(p).convert('L')).astype(float)); m=np.asarray(Image.open(p.replace('_i.png','_m.png')))
    t=(m>0).astype('uint8'); both=(m==127).any()     # the copy stretches labels per slice: with both labels 127 = kidney, 254 = tumour
    if both: t[m==254]=2
    im,t=b(Image.fromarray(a).convert('RGB'),t); t=np.asarray(Image.fromarray(t).resize((Z,Z),Image.NEAREST))
    keep=(t==2).sum()>=40 if both else nd.label(t)[1]>=2    # single-blob slices without a kidney label could be tumour only: left out
    im.resize((400,400)).save(f'/tmp/kk/{Path(p).stem[:-2]}.png') if keep else None
    return np.asarray(im.convert('L').resize((Z,Z),Image.BILINEAR)),t,keep
if __name__=='__main__':
    Path('/tmp/kk').mkdir(exist_ok=True); P=sorted(glob.glob('/home/user/ext_data/r12/kitseg/*_i.png'))
    with ProcessPoolExecutor(4) as e: R=list(e.map(f,P,chunksize=20))
    k=np.array([r[2] for r in R]); c=np.array([Path(p).name.split('_')[0] for p in P]); s=np.array([sp[q] for q in c]); x=np.array([r[0] for r in R])[k]; m=np.array([r[1] for r in R])[k]
    np.savez('kseg.npz',x=x,m=m,case=c[k],split=s[k],name=np.array([Path(p).stem[:-2] for p in P])[k]); print(len(x),{q:(int((s[k]==q).sum()),int(((m==2).any((1,2))&(s[k]==q)).sum())) for q in('train','val','test')})
    W=Image.new('L',(1600,400)); T=np.random.RandomState(0).choice(np.flatnonzero((m==2).any((1,2))),8)
    for i,j in enumerate(T): W.paste(Image.fromarray(x[j]).resize((200,200)),(i*200,0)); W.paste(Image.fromarray(m[j]*127).resize((200,200)),(i*200,200))
    W.save('/tmp/k2.png')
