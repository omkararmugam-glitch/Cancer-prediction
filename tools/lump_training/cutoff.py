"""Lowest confidence cut-off with >= 90% right among answered scans on the validation split AND on the two held-out hospitals."""
import json,numpy as np,sys; sys.path[:0]=['/home/user/repo']
import lump,trust; J='/home/user/repo/models/breast.json'; m=json.load(open(J)); z=np.load('b3.npz'); B=lump.Zoom.__new__(lump.Zoom); B.weight=m['zoom']['weight']; D={}
for n in('val','dev'):
    P=B.blend(z[n+'_f'],(z[n+'_a']+z[n+'_w'])/2); D[n]=(trust.scale(P.mean(0),m['calibration']['temperature']),z[n+'_y'],(P.argmax(2)!=P[0].argmax(1)).any(0))
for t in np.round(np.arange(.4,.99,.01),2):
    r={}
    for n,(p,y,d) in D.items(): a=(p.max(1)>=t)&~d; r[n]=(round(float(a.mean()),3),round(float((p.argmax(1)==y)[a].mean()),3))
    if all(v[1]>=.9 for v in r.values()): break
print('cut-off',t,r); m['abstain_below_fixed']=float(t); m['abstain_note']={'rule':__doc__,'answered_and_right':r}; json.dump(m,open(J,'w'),indent=1)
