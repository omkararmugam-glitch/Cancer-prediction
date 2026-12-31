import sys,glob,csv,numpy as np,torch,torch.nn as nn; sys.path[:0]=['/home/user/repo','/home/user/repo/tools']
from net import Finder; from common import BodyCrop; from PIL import Image; from sklearn.metrics import roc_auc_score
torch.set_num_threads(3); b=BodyCrop(); nrm=lambda x:((x-.449)/.226).expand(-1,3,-1,-1)
def load(f): n=Finder(); n.head=nn.Conv2d(32,2,1); n.load_state_dict(torch.load(f)); return n.eval()
@torch.no_grad()
def score(net,ps,Z,body=True):
    o=[]
    for i in range(0,len(ps),16):
        x=np.stack([np.asarray((b(Image.open(p).convert('RGB')) if body else Image.open(p)).convert('L').resize((Z,Z),Image.BILINEAR)) for p in ps[i:i+16]]); x=torch.from_numpy(x)[:,None].float()/255
        q=(net(nrm(x)).sigmoid()+net(nrm(x.flip(3))).sigmoid().flip(3))/2; o.append(q[:,1].flatten(1).topk(40,1).values.mean(1))
    return torch.cat(o).numpy()
if __name__=='__main__':
    n=load('lfinder.pt'); I='/home/user/ext_data/r12/ct-scan-images/CT-Scan images/CT-Scan images/CT-Scan Images/'; a=sorted(glob.glob(I+'Cancerous*/*')); c=sorted(glob.glob(I+'Non*/*')); s=score(n,a+c,288); y=np.r_[np.ones(len(a)),np.zeros(len(c))]
    print('Iran AUC',round(float(roc_auc_score(y,s)),3),np.quantile(s[y==1],[.1,.5,.9]).round(3),np.quantile(s[y==0],[.1,.5,.9]).round(3)); np.save('iran_s.npy',s)
    for sp in('val','test'):
        r=list(csv.DictReader(open(f'/home/user/repo/splits/lung_{sp}.csv'))); s=score(n,['/home/user/data_body/'+q['path'] for q in r],288,False); y=np.array([int(q['label']) for q in r]); h=np.array([q['path'].split('/')[0] for q in r]); np.savez(f'lung_fs_{sp}.npz',s=s,y=y,h=h)
        for u in np.unique(h):
            k=h==u; print(sp,u,[(int(((y==c)&k).sum()),np.quantile(s[(y==c)&k],[.25,.5,.75]).round(2).tolist()) for c in range(3) if ((y==c)&k).any()],'mal vs normal AUC',round(float(roc_auc_score(y[k&(y!=0)]==1,s[k&(y!=0)])),3) if len(set(y[k&(y!=0)]))>1 else '')
