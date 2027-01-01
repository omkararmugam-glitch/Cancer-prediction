import sys,re,os,numpy as np,torch; from mt import MT; import kzt; from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression as LR; from sklearn.ensemble import ExtraTreesClassifier as ET; from sklearn.neural_network import MLPClassifier; from sklearn.pipeline import make_pipeline as mp; from sklearn.preprocessing import StandardScaler as SC,PolynomialFeatures as PF; from sklearn.model_selection import GroupKFold
T=sys.argv[1]; z=np.load('kz.npz',mmap_mode='r'); i,f,y,s,ev=[z[k] for k in('i','f','y','s','ev')]; src=np.array([q.split('/')[0] for q in f]); use=np.flatnonzero(s!='train'); F=np.load('kzfull.npy'); c=f'kzS{T}.npy'
if not os.path.exists(c):
    torch.set_num_threads(2); net=MT(3,3); net.load_state_dict(torch.load(f'kz{T}.pt')); k=np.isin(i,use); Q=kzt.predict(net,torch.from_numpy(z['x'][k])); o=np.zeros((len(f),8)); 
    for j,p in zip(i[k],Q): o[j,:4]=np.maximum(o[j,:4],p[1:]); o[j,4]+=1; o[j,5]+=p[1]; o[j,6]+=p[0]; o[j,7]+=p[2]
    np.save(c,o[use])
S=np.load(c); lo=lambda v:np.log(np.clip(v,1e-3,1-1e-3)/(1-np.clip(v,1e-3,1-1e-3))); V=np.c_[lo(F),lo(S[:,:4]),S[:,4],lo(ev[use])]; Y,SS,R=y[use],s[use],src[use]; va=np.flatnonzero(SS=='val'); te=SS=='test'
gp=np.array([re.sub(r'_\d+_?[TCN]?\.\w+$','',q) for q in f[use]]); import csv; G=dict(r[:2] for r in csv.reader(open('/home/user/repo/splits/kidney_groups.csv'))); gp=np.array([G[q] for q in f[use]]); g=(R!='kidney_raw').astype(int); w=np.where(g==0,.5/(g[va]==0).sum(),.5/(g[va]==1).sum())*len(va)
def fit(n,a):
    if n=='mlp': return [mp(SC(),MLPClassifier((16,),alpha=3,max_iter=800,random_state=r,early_stopping=False)).fit(V[a],Y[a]) for r in range(5)]
    m={'lr':LR(C=.01,max_iter=5000),'lr2':mp(SC(),PF(2,include_bias=False),LR(C=.003,max_iter=5000)),'et':ET(400,min_samples_leaf=5,random_state=0),'et10':ET(400,min_samples_leaf=10,random_state=0)}[n]
    return [m.fit(V[a],Y[a],**{(m.steps[-1][0]+'__' if hasattr(m,'steps') else '')+'sample_weight':w[a]})]
pr=lambda ms,b:np.mean([m.predict_proba(V[b]) for m in ms],0); O={}
for n in('lr','lr2','et','et10','mlp'):
    o=np.zeros((len(Y),4))
    for a,b in GroupKFold(5).split(va,groups=gp[va]): o[va[b]]=pr(fit(n,va[a]),va[b])
    q=[(o[va][R[va]==h].argmax(1)==Y[va][R[va]==h]).mean().round(3) for h in np.unique(R)]; O[n]=np.mean([q[0],np.average(q[1:],weights=[364,167])]); print(n,'cv',q,round(O[n],4))
b=max(O,key=O.get); P=pr(fit(b,va),np.arange(len(Y))); print('chosen on validation:',b)
for h in np.unique(R): k=te&(R==h); print('test',h,k.sum(),'acc %.3f tumour auc %.3f yes/no %.3f'%((P[k].argmax(1)==Y[k]).mean(),A(Y[k]==3,P[k,3]),((P[k].argmax(1)==3)==(Y[k]==3)).mean()),[np.bincount(P[k&(Y==c)].argmax(1),minlength=4).tolist() for c in range(4)])
import json
if b=='mlp':
    ms=fit('mlp',va); json.dump([{'mean':m[0].mean_.tolist(),'scale':m[0].scale_.tolist(),'w':[c.tolist() for c in m[1].coefs_],'b':[c.tolist() for c in m[1].intercepts_]} for m in ms],open('kzmlp.json','w')); k=np.flatnonzero(te); np.savez('kzcheck.npz',f=f[use][k],P=P[k])
# files for calibrate.py --cached: validation answers are out-of-fold, so the cut-offs are not set on answers the combiner was fitted to
o=np.zeros((len(Y),4))
for a,q in GroupKFold(5).split(va,groups=gp[va]): o[va[q]]=pr(fit(b,va[a]),va[q])
np.savez_compressed('/home/user/repo/models/kidney_eval.npz',val_members=o[va][None],test_members=P[te][None],val_y=Y[va],test_y=Y[te])
import csv as C; R0=lambda s:[r['path'] for r in C.DictReader(open(f'/home/user/repo/splits/kidney_{s}.csv'))]; assert R0('val')==list(f[use][va]) and R0('test')==list(f[use][te]); print('order ok')
