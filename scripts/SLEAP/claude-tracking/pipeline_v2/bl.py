import numpy as np, pickle
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
B=pickle.load(open(WD+'/blobs.pkl','rb'))

NA=1480
def ang(p): v=np.asarray(p)-C; return (np.arctan2(v[1],v[0])%(2*np.pi))/(2*np.pi)*NA
def mask(b): return np.unpackbits(b['mask'],count=b['shape'][0]*b['shape'][1]).reshape(b['shape']).astype(bool)
def near(f,a,da=15,amin=12):
    return [b for b in B[f] if b['area']>=amin and abs((ang(b['c'])-a+NA/2)%NA-NA/2)<=da]
