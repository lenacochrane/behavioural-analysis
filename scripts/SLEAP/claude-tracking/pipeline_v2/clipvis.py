import sys,pickle,numpy as np; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
RMAX=46.0
from common import bg, frame
BGI=bg(1000)
CUR=[None]
def r(p):
    x,y=int(round(p[0])),int(round(p[1]))
    if not(0<=x<1400 and 0<=y<1400): return 99
    v=BGI[max(0,y-1):y+2,max(0,x-1):x+2].mean()
    w=frame(CUR[0],x-1,y-1,3,3).mean()
    return 0.0 if (v>28 or w>14) else 99.0
nclip=0; ndrop=0; drops=[]
for k in (0,1):
    for f in range(N):
        if SRC[k,f] in ('','model','manual'): continue
        q=X[k,f].copy(); CUR[0]=f
        if max(r(q[0]),r(q[1]),r(q[2]))<=RMAX: continue
        # dense polyline head->tail, keep visible run containing the most points
        pts=np.vstack([q[0]+(q[1]-q[0])*t for t in np.linspace(0,1,20,endpoint=False)]+[q[1]+(q[2]-q[1])*t for t in np.linspace(0,1,21)])
        vis=np.array([r(p)<=RMAX for p in pts])
        if vis.sum()<2: X[k,f]=np.nan; SRC[k,f]=''; ndrop+=1; drops.append((k,f)); continue
        idx=np.where(vis)[0]; a,b=idx[0],idx[-1]
        seg=pts[a:b+1]; L=np.sum(np.linalg.norm(np.diff(seg,axis=0),axis=1))
        if L<8: X[k,f]=np.nan; SRC[k,f]=''; ndrop+=1; drops.append((k,f)); continue
        cum=np.r_[0,np.cumsum(np.linalg.norm(np.diff(seg,axis=0),axis=1))]
        t=0.53*L; i=np.searchsorted(cum,t)-1; i=max(0,min(i,len(seg)-2)); w=(t-cum[i])/(cum[i+1]-cum[i]+1e-9)
        X[k,f]=np.array([seg[0],seg[i]+(seg[i+1]-seg[i])*w,seg[-1]]); nclip+=1
d['X']=X; d['SRC']=SRC; pickle.dump(d,open(WD+'/final.pkl','wb'))
print('clipped to visible part:',nclip,' dropped (not visible):',ndrop,drops[:40])
