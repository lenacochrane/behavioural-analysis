import numpy as np, pickle, sys
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
sys.path.insert(0,'/home/claude/rt/code')
from trk import Obj, M
from bl import C, R
G=pickle.load(open(WD+'/groups.pkl','rb'))
def pred_group(f,pts):
    best=None
    for gi,g in enumerate(G[f]):
        D=g['obj'].dil(2); n=sum(D.contains(p) for p in pts)
        if n>=2 and (best is None or n>best[1]): best=(gi,n)
    return best[0] if best else None
A={}
for f,ds in M.items():
    for j,d in enumerate(ds):
        A[(f,j)]=pred_group(f,d['pts'])
pickle.dump(A,open(WD+'/pred2group.pkl','wb'))
