import pickle,numpy as np,json
from cfg import *
from groups import extent
M=pickle.load(open(WD+'/model.pkl','rb'))
A=pickle.load(open(WD+'/pred2group.pkl','rb'))
G=pickle.load(open(WD+'/groups.pkl','rb'))
ID=pickle.load(open(WD+'/oldid.pkl','rb'))   # (f,j)->k
Ls={0:[],1:[]}; As={0:[],1:[]}; Es={0:[],1:[]}
for (f,j),k in ID.items():
    d=M[f][j]
    if d['score']<0.8 or np.hypot(*(d['pts'][1]-C))-R>-40: continue
    p=d['pts']; Ls[k].append(np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2]))
    g=A.get((f,j))
    if g is not None: As[k].append(G[f][g]['area']); Es[k].append(extent(G[f][g]['obj'])[0])
out={'LREF':{k:float(np.median(Ls[k])) if Ls[k] else 30.0 for k in (0,1)},'AREF':{k:float(np.median(As[k])) if As[k] else 250.0 for k in (0,1)},'EREF':{k:float(np.median(Es[k])) if Es[k] else 35.0 for k in (0,1)}}
json.dump(out,open(WD+'/ref.json','w')); print(out, {k:len(Ls[k]) for k in (0,1)})
