import os, json, sys, numpy as np
sys.path.insert(0,'/home/claude/oct13')
from paths import P as PATHS
VID=os.environ['VID']; WD=os.environ['WD']
_a=json.load(open(f'/home/claude/oct13/{VID}_arena.json'))
C=np.array(_a[:2],float); R=float(_a[2])
N=int(np.load(WD+'/full.npy',mmap_mode='r').shape[0])
_rf=WD+'/ref.json'
if os.path.exists(_rf):
    _r=json.load(open(_rf)); LREF={int(k):v for k,v in _r['LREF'].items()}; AREF={int(k):v for k,v in _r['AREF'].items()}; EREF={int(k):v for k,v in _r['EREF'].items()}
else:
    LREF={0:30.0,1:30.0}; AREF={0:250,1:250}; EREF={0:35.0,1:35.0}
