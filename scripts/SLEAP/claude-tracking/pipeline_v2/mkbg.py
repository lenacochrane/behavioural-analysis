import numpy as np, pickle
from cfg import *
F=np.load(WD+'/full.npy',mmap_mode='r'); SH=np.load(WD+'/shift.npy')
SHREF=np.median(SH,0); REFF=np.all(np.abs(SH-SHREF)<0.6,axis=1)
refidx=np.where(REFF)[0]
KN=np.arange(0,N+600,600); KN[-1]=min(KN[-1],N)
H,W=F.shape[1:]
BG=np.zeros((len(KN),H,W),np.float32)
for i,k in enumerate(KN):
    sel=refidx[(refidx>=k-600)&(refidx<k+600)]
    if len(sel)<150:
        d=np.abs(refidx-k); sel=np.sort(refidx[np.argsort(d)[:600]])
    sel=sel[::max(1,len(sel)//240)]
    for y0 in range(0,H,200):
        BG[i,y0:y0+200]=np.median(np.stack([F[f,y0:y0+200] for f in sel]).astype(np.float32),0)
    print('knot',k,len(sel),flush=True)
np.save(WD+'/segbg.npy',BG)
# non-reference periods with a stable shift
per=[]; f=0
while f<N:
    if REFF[f]: f+=1; continue
    g=f
    while g+1<N and not REFF[g+1] and np.all(np.abs(SH[g+1]-SH[f])<0.6): g+=1
    if g-f+1>=150: per.append((f,g))
    f=g+1
for i,(a,b) in enumerate(per):
    sel=list(range(a,b+1))[::max(1,(b-a+1)//90)]
    B=np.zeros((H,W),np.float32)
    for y0 in range(0,H,200): B[y0:y0+200]=np.median(np.stack([F[f,y0:y0+200] for f in sel]).astype(np.float32),0)
    np.save(WD+f'/bgP{i}.npy',B)
pickle.dump(per,open(WD+'/periods.pkl','wb'))
print('reference frames',REFF.sum(),'of',N,'; stable shifted periods',per,'; transitional frames',int(N-REFF.sum()-sum(b-a+1 for a,b in per)))
