import numpy as np, pickle
from common import *
yy,xx=np.mgrid[0:1400,0:1400]; rr=np.hypot(xx-C0[0],yy-C0[1])-R
ri=np.round(rr).astype(int)
fr=[f for f in np.linspace(0,N-1,24).astype(int) if REFF[f]]
acc={r:[] for r in range(-40,90)}
for f in fr:
    d=np.abs(diff(f))
    for r in range(-40,90):
        m=ri==r; v=d[m]
        acc[r].append(np.percentile(v,99))
T=np.array([np.median(acc[r]) for r in range(-40,90)])
Tsm=np.maximum.reduce([np.r_[T[0],T[:-1]],T,np.r_[T[1:],T[-1]]])
thr=np.maximum(7.0,1.6*Tsm)
np.save(WD+'/thr_r.npy',thr)
print(' '.join(f'{r}:{t:.0f}' for r,t in zip(range(-40,90),thr) if r%3==0))
