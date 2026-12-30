import csv,glob,os,numpy as np
from PIL import Image
R='/home/user/'; rows=lambda s:[(r['path'],int(r['label'])) for r in csv.DictReader(open(f'{R}repo/splits/breast_{s}.csv'))]
S={s:rows(s) for s in('train','val','test')}
N=lambda d:[(f'{d}/{c}/{f}',y) for y,c in enumerate(('benign','malignant')) for f in sorted(os.listdir(f'{R}data/{d}/{c}'))]
new=sum([N(d) for d in('uscases_raw','buscotweb_raw','us3m_raw')],[]); dev=N('buet_raw')+N('tuhd_raw')
def V(rs):
    a=np.array([np.asarray(Image.open(f'{R}data_cache/{p}').convert('L').resize((32,32),Image.BILINEAR),np.float32).ravel() for p,_ in rs])
    a-=a.mean(1,keepdims=True); return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-6)
hold=S['val']+S['test']+dev; vh=V(hold)
tr=S['train']+new; vt=V(tr); mx=(vt@vh.T).max(1); keep=mx<.95
print('train',len(tr),'dropped near-copies of held-out',int((~keep).sum()),'of which old',int((~keep[:len(S["train"])]).sum()))
tr=[r for r,k in zip(tr,keep) if k]
for n,rs in(('train',tr),('val',S['val']),('test',S['test']),('dev',dev)):
    csv.writer(open(f'{n}.csv','w')).writerows([('path','label')]+rs); print(n,len(rs),np.bincount([y for _,y in rs]))
