"""mtscore.py lung|kidney TAG  -> test split per hospital + never-seen sets, choice-free"""
import sys,glob,numpy as np,torch; from concurrent.futures import ProcessPoolExecutor as X
sys.path[:0]=['/home/user/repo','/home/user/lump']; import mt; from common import BodyCrop; from PIL import Image; from sklearn.metrics import roc_auc_score as A
def ld(p): return np.asarray(BodyCrop()(Image.open(p).convert('RGB')).convert('L').resize((288,288),Image.BILINEAR))
if __name__=='__main__':
    K,T=sys.argv[1:3]; z=np.load(f'mt_{K}.npz'); y,s,src=z['y'],z['s'],z['src']; c=dict(lung=1,kidney=3)[K]; net=mt.MT(int(y.max())+1,2 if K=='kidney' else 1); net.load_state_dict(torch.load(f'mt_{K}{T}.pt')); X0=z['x']; out={}
    for q in('val','test'):
        k=s==q; P,E=mt.predict(net,torch.from_numpy(X0[k])); print(q,mt.report(P,E,y[k],src[k],c),flush=True); out[q+'_p']=P; out[q+'_e']=E; out[q+'_y']=y[k]; out[q+'_src']=src[k]; out[q+'_f']=z['f'][k]
    if K=='lung':
        I='/home/user/ext_data/r12/iran_sorted/'; B='/home/user/data/birlung_raw/'
        for n,L in(('iran',[(p,1) for p in sorted(glob.glob(I+'malignant/*'))]+[(p,2) for p in sorted(glob.glob(I+'normal/*'))]),('chennai',[(p,l) for l,d in enumerate(('benign','malignant','normal')) for p in sorted(glob.glob(B+d+'/*'))])):
            with X(3) as e: V=np.array(list(e.map(ld,[p for p,_ in L],chunksize=10)))
            t=np.array([l for _,l in L]); P,E=mt.predict(net,torch.from_numpy(V)); print(n,len(t),'acc %.3f auc %.3f/%.3f'%((P.argmax(1)==t).mean(),A(t==1,P[:,1]),A(t==1,E)),[np.bincount(P[t==i].argmax(1),minlength=3).tolist() for i in range(3)],flush=True); out[n+'_p']=P; out[n+'_e']=E; out[n+'_y']=t
    np.savez(f'mts_{K}{T}.npz',**out)
