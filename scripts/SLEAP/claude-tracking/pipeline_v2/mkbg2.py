import numpy as np, pickle
from cfg import *
from vit import G
F=np.load(WD+'/full.npy',mmap_mode='r')
P=pickle.load(open(WD+'/paths.pkl','rb'))
Hh,Ww=F.shape[1:]
# known body positions per larva (centroid of chosen group), with gaps filled: interpolated between observations, held at the last/first position at the ends
pos=np.full((2,N,2),np.nan)
for k in (0,1):
    for f,j,s in P['p%d'%k]:
        if j is not None: pos[k,f]=G[f][j]['c']
    has=np.where(~np.isnan(pos[k,:,0]))[0]
    if len(has)==0: continue
    for i in range(2): pos[k,:,i]=np.interp(np.arange(N),has,pos[k,has,i])
RAD=45
KN=np.arange(0,N+600,600); KN[-1]=min(KN[-1],N)
samp=np.arange(0,N,5)
yy,xx=np.mgrid[0:Hh,0:Ww]
BG=np.zeros((len(KN),Hh,Ww),np.float32)
for y0 in range(0,Hh,100):
    y1=min(Hh,y0+100)
    S=np.stack([F[f,y0:y1] for f in samp]).astype(np.float32)
    msk=np.zeros(S.shape,bool)
    for i,f in enumerate(samp):
        for k in (0,1):
            c=pos[k,f]
            if np.isnan(c[0]) or c[1]<y0-RAD or c[1]>y1+RAD: continue
            msk[i]|=np.hypot(xx[y0:y1]-c[0],yy[y0:y1]-c[1])<RAD
    S[msk]=np.nan
    allmed=np.nanmedian(S,0)
    for ki,k in enumerate(KN):
        sel=(samp>=k-600)&(samp<k+600)
        sub=S[sel]; med=np.nanmedian(sub,0); cnt=np.sum(~np.isnan(sub),0)
        med=np.where(cnt>=20,med,allmed)
        BG[ki,y0:y1]=med
    print('rows',y0,flush=True)
BG=np.nan_to_num(BG,nan=0.0)
import os
if not os.path.exists(WD+'/segbg0.npy'): os.rename(WD+'/segbg.npy',WD+'/segbg0.npy')
np.save(WD+'/segbg.npy',BG); print('empty background saved')
