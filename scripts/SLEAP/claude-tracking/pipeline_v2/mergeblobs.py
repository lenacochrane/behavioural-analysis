import pickle, glob, numpy as np
from cfg import *
B={}
for p in sorted(glob.glob(WD+'/blobs_*.pkl')): B.update(pickle.load(open(p,'rb')))
assert len(B)==N,(len(B),N)
pickle.dump(B,open(WD+'/blobs.pkl','wb'))
cnt=np.array([len([b for b in B[f] if b['area']>=20]) for f in range(N)])
print('blobs>=20px per frame: mean',cnt.mean().round(2),'max',cnt.max(),' per 300:',[round(cnt[a:a+300].mean(),1) for a in range(0,N,300)])
