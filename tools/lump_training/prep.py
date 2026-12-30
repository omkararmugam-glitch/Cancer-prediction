"""Pair outlined scans with their masks at 256 px (grey), keeping the shipped split."""
import csv,glob,os,sys
import numpy as np
from PIL import Image
R='/home/user/'; B=R+'data/'
U=glob.glob(R+'ext_data/r4/ResNet50_BUS-UCLM/BUS_UCLM/BUS-UCLM*/BUS-UCLM*/BUS-UCLM/masks')[0]
def mask(p):
    d,f=p.split('/')[0],p.split('/')[-1]
    if d=='breast_raw':
        c=f.split(' ')[0]; ms=glob.glob(glob.escape(f'{B}breast_raw/data/raw/Dataset_BUSI_with_GT/{c}/{f[:-4]}_mask')+'*.png')
    elif d=='busbra_raw': ms=[f'{R}dl/busbra/BUSBRA/Masks/mask_{f[4:]}']
    elif d=='busuclm_raw': ms=[f'{U}/{f}']
    else: return None
    ms=[m for m in ms if os.path.exists(m)]
    return ms or 'missing'
out={}
for s in('train','val','test'):
    X,M,P,Y=[],[],[],[]; miss=0
    for r in csv.DictReader(open(R+f'repo/splits/breast_{s}.csv')):
        m=mask(r['path'])
        if m is None: continue
        if m=='missing': miss+=1; continue
        im=Image.open(B+r['path']).convert('L')
        a=np.zeros((256,256),bool)
        ok=True
        for q in m:
            k=Image.open(q).convert('RGB')
            if abs(k.width/k.height-im.width/im.height)>.03: ok=False
            a|=np.asarray(k.resize((256,256),Image.NEAREST)).max(2)>60
        if not ok: miss+=1; continue
        X.append(np.asarray(im.resize((256,256),Image.BILINEAR))); M.append(a); P.append(r['path']); Y.append(int(r['label']))
    print(s,len(X),'missing',miss,'empty masks by label',{y:(sum(not m.any() for m,q in zip(M,Y) if q==y),Y.count(y)) for y in(0,1,2)},'mean area',np.mean(M))
    out.update({s+'_x':np.array(X),s+'_m':np.array(M),s+'_p':np.array(P),s+'_y':np.array(Y)})
np.savez('seg.npz',**out)
