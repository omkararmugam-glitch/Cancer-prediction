"""Choose zoom members, weight and the "not sure" cut-off on val + the two dev hospitals only."""
import sys,csv,numpy as np,torch
sys.path[:0]=['/home/user/repo','/home/user/repo/tools']
import evalkit as E, lump; from pathlib import Path
from sklearn.metrics import roc_auc_score,f1_score; from scipy.optimize import minimize_scalar
import shutil; shutil.copy('cls_v.pt',E.MODELS/'breast_zoom_v2s.pt'); D=Path('/home/user/data')
raw=E.Members(E.members('breast')); M={'a':{'file':'breast_zoom.pt','view':.7},'w':{'file':'breast_zoom_wide.pt','view':1.0},'v':{'file':'breast_zoom_v2s.pt','view':.85,'arch':'tf_efficientnetv2_s'}}
Z={k:lump.Zoom({'finder':'breast_finder.pt','weight':.5,'members':[m]}) for k,m in M.items()}; out={}
for n in('val','dev'):
    rs=[(r['path'],int(r['label'])) for r in csv.DictReader(open(n+'.csv'))]; ps=[p for p,_ in rs]; out[n+'_y']=np.array([y for _,y in rs]); out[n+'_s']=np.array([p.split('/')[0] for p in ps])
    out[n+'_f']=E.member_probs(raw,ps,D)
    for k,z in Z.items(): out[f'{n}_{k}']=np.concatenate([z.read([E.load_image(p,D) for p in ps[i:i+32]])[0] for i in range(0,len(ps),32)])
np.savez('b3.npz',**out)
