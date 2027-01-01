import numpy as np,torch,mt; from sklearn.metrics import roc_auc_score as A, f1_score as F
z=np.load('mt_lung.npz'); k=z['s']=='val'; y,src=z['y'][k],z['src'][k]; X=torch.from_numpy(z['x'][k]); torch.manual_seed(5); W=(mt.window(X[:,None].float()/255,1.)[:,0]*255).byte(); R={}
for t in('_a','_b'):
    n=mt.MT(3,1); n.load_state_dict(torch.load(f'mt_lung{t}.pt')); R[t]=(mt.predict(n,X)[0],mt.predict(n,W)[0])
R['avg']=tuple((R['_a'][i]+R['_b'][i])/2 for i in(0,1)); np.savez('lgpick.npz',**{t+str(i):R[t][i] for t in R for i in(0,1)},y=y,src=src)
for t in R:
    for i,w in enumerate(('normal','soft')):
        P=R[t][i]; a={str(s):round(float((P[src==s].argmax(1)==y[src==s]).mean()),3) for s in np.unique(src)}; print(t,w,'all %.3f mean %.3f cancer yes/no %.3f f1 %.3f'%((P.argmax(1)==y).mean(),np.mean(list(a.values())),((P.argmax(1)==1)==(y==1)).mean(),F(y,P.argmax(1),average='macro')),a)
