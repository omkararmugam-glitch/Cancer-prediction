import csv,shutil,numpy as np; from pathlib import Path; from PIL import Image; from kprep import window
z=np.load('kseg.npz'); R=[]
for D in('data','data_cache','data_body'): shutil.rmtree(f'/home/user/{D}/kits_raw',ignore_errors=True)
for n,m,s in zip(z['name'],z['m'],z['split']):
    c='Tumor' if (m==2).any() else 'Normal'; rel=f'kits_raw/{c}/k{n}.png'; a=Image.fromarray(window(np.asarray(Image.open(f'/home/user/ext_data/r12/kitseg/{n}_i.png').convert('L')).astype(float))).convert('RGB')
    for D in('data','data_cache'): p=Path('/home/user',D,rel); p.parent.mkdir(parents=True,exist_ok=True); a.save(p)
    p=Path('/home/user/data_body',rel); p.parent.mkdir(parents=True,exist_ok=True); shutil.copy(f'/tmp/kk/{n}.png',p); R.append((s,rel,3 if c=='Tumor' else 1))
S='/home/user/repo/splits/'
for s in('train','val','test'):
    o=[r for r in csv.reader(open(f'{S}kidney_{s}.csv')) if 'kits_raw' not in r[0]]; csv.writer(open(f'{S}kidney_{s}.csv','w')).writerows(o+[(p,y) for q,p,y in R if q==s]); print(s,len(o)-1,sum(q==s for q,_,_ in R))
o=[r for r in csv.reader(open(S+'kidney_groups.csv')) if 'kits_raw' not in r[0]]; g=max(int(r[1]) for r in o[1:])+1; csv.writer(open(S+'kidney_groups.csv','w')).writerows(o+[(p,g+int(Path(p).stem[1:].split('_')[0])) for _,p,_ in R])
