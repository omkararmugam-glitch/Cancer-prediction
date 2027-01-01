"""Which display setting is a chest CT saved in? 24-bin histogram of the body-cropped slice -> logistic regression. Fitted on training patients only."""
import json,numpy as np,torch,mt; from sklearn.linear_model import LogisticRegression as LR
z=np.load('mt_lung.npz'); s,src=z['s'],z['src']; r=np.random.RandomState(0); tr=np.concatenate([r.choice(np.flatnonzero((s=='train')&(src==a)),min(300,((s=='train')&(src==a)).sum()),False) for a in np.unique(src)])
def soft(X,seed): torch.manual_seed(seed); return (mt.window(torch.from_numpy(X)[:,None].float()/255,1.)[:,0]*255).byte().numpy()
def H(X): c=X[:,29:259,29:259].reshape(len(X),-1); return np.stack([np.bincount(a//11,minlength=24)/a.size for a in c])**.5
A=z['x'][tr]; V=np.r_[H(A),H(soft(A,1))]; t=np.r_[np.zeros(len(A)),np.ones(len(A))]; m=LR(C=10,max_iter=5000).fit(V,t)
v=s=='val'; X=z['x'][v]; g=[m.predict_proba(H(q))[:,1] for q in(X,soft(X,5))]; p=np.load('lgpick.npz'); y,vs=p['y'],p['src']
print('display found right: normal %.3f soft %.3f'%((g[0]<.5).mean(),(g[1]>.5).mean()),{str(a):round(float((g[0][vs==a]<.5).mean()),3) for a in np.unique(vs)})
for i,w in enumerate(('normal','soft')):
    P=(1-g[i][:,None])*p[f'_a{i}']+g[i][:,None]*p[f'_b{i}']; print('routed',w,'all %.3f'%(P.argmax(1)==y).mean(),{str(a):round(float((P[vs==a].argmax(1)==y[vs==a]).mean()),3) for a in np.unique(vs)})
json.dump({'coef':m.coef_[0].round(4).tolist(),'intercept':round(float(m.intercept_[0]),4)},open('lgroute.json','w'))
