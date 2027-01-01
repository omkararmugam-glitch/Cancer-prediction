"""Weigh the whole-slice lung networks and the zoomed lungs; the share of the zoom network is chosen on validation (lowest log-loss).
python lzmix.py TAG [write]      needs lz.npz (lz.py), lz{TAG}.pt (lzt.py) and the whole-slice answers in lung_eval_r13.npz"""
import csv,json,os,sys,numpy as np,torch; sys.path[:0]=['/home/user/repo','/home/user/repo/tools','/home/user/lump']; import calibrate as C; from sklearn.metrics import roc_auc_score as A
T=sys.argv[1]; z=np.load('lz.npz',mmap_mode='r'); i,f,y,s=[z[k] for k in('i','f','y','s')]; use=np.flatnonzero(s!='train'); c=f'lzS{T}.npy'
if not os.path.exists(c):
    import lzt; from mt import MT
    net=MT(2,1); net.load_state_dict(torch.load(f'lz{T}.pt')); k=np.isin(i,use); Q=lzt.predict(net.to(memory_format=torch.channels_last),torch.from_numpy(z['x'][k])); o=np.zeros((len(f),2)); np.maximum.at(o,i[k],Q); np.save(c,o[use])
S=np.load(c)[:,0]; E=np.load('lung_eval_r13.npz'); assert [p for q in('val','test') for p,_ in C.split_rows('lung',q)]==list(f[use]); q=np.concatenate([E['val_members'].mean(0),E['test_members'].mean(0)]); Y,va=y[use],s[use]=='val'; src=np.array([p.split('/')[0] for p in f[use]])
b='lz_big.npy'
if not os.path.exists(b): a=z['m'].reshape(len(i),-1).sum(1); g=np.zeros(len(f)); np.maximum.at(g,i,a); np.save(b,g)
big=np.sqrt(np.load(b)[use]*4/np.pi)/150; lo=lambda v:np.log(np.clip(v,1e-3,1-1e-3)/(1-np.clip(v,1e-3,1-1e-3)))
def mix(w): r=1/(1+np.exp(-((1-w)*lo(q[:,1])+w*lo(S)))); o=q[:,[0,2]]/q[:,[0,2]].sum(1,keepdims=True)*(1-r)[:,None]; return np.c_[o[:,0],r,o[:,1]]
def rep(t,P,k):
    h=P.argmax(1)==Y; c=Y==1; o=f'{t:20s} right {h[k].mean():.3f} cancer auc {A(c[k],P[k,1]):.3f} found {(P[k&c,1]>.5).mean():.3f} cleared {(P[k&~c,1]<=.5).mean():.3f} |'
    for a,l,u in(('small',0,.08),('mid',.08,.16),('large',.16,9)): j=k&c&(big>0)&(big>=l)&(big<u); o+=f' {a} {(P[j,1]>.5).mean():.2f} (n {j.sum()})'
    return o+' | '+' '.join(f'{x[:-4]} {h[k&(src==x)].mean():.3f}' for x in np.unique(src))
nl=lambda P:-np.log(np.clip(P[va][np.arange(va.sum()),Y[va]],1e-6,1)).mean(); L={w:round(float(nl(mix(w) if w else q)),4) for w in(0,.1,.2,.3,.4,.5,.6)}; w=min(L,key=L.get); print('validation log-loss by share',L,'->',w); print(rep('validation before',q,va)); print(rep('validation now',mix(w),va))
if len(sys.argv)>2:
    P=mix(w) if w else q; print(rep('test before',q,~va)); print(rep('test now',P,~va)); np.savez_compressed('/home/user/repo/models/lung_eval.npz',val_members=P[va][None],test_members=P[~va][None],val_y=Y[va],test_y=Y[~va])
    m=json.load(open('/home/user/repo/models/lung.json')); m['zoom']|={'kind':'lungzoom','zoom':'lung_zoom.pt','share':w}; json.dump(m,open('/home/user/repo/models/lung.json','w'),indent=1)
