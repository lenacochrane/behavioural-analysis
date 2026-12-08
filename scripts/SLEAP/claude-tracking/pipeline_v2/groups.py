import numpy as np, pickle, cv2, sys
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
sys.path.insert(0,'/home/claude/rt/code')
from bl import B, mask, C, R
from trk import Obj
def extent(o):
    ys,xs=np.nonzero(o.m); P=np.c_[xs,ys].astype(float)
    if len(P)<3: return 0.0,0.0
    c=P.mean(0); u,s,vt=np.linalg.svd(P-c,full_matrices=False)
    pr=(P-c)@vt[0]; pr2=(P-c)@vt[1]
    return float(pr.max()-pr.min()), float(pr2.max()-pr2.min())
def build(f,gap=3,maxext=48):
    bs=[b for b in B[f] if b['area']>=12]
    n=len(bs); 
    if n==0: return []
    objs=[Obj.from_blobs([b]) for b in bs]
    # adjacency: masks within `gap` px
    adj=[[False]*n for _ in range(n)]
    for i in range(n):
        D=objs[i].dil(gap)
        for j in range(i+1,n):
            if D.overlap_blob(bs[j])>0: adj[i][j]=adj[j][i]=True
    # greedy union respecting max extent
    parent=list(range(n))
    def find(a):
        while parent[a]!=a: a=parent[a]
        return a
    pairs=sorted([(i,j) for i in range(n) for j in range(i+1,n) if adj[i][j]],key=lambda p:-(bs[p[0]]['area']+bs[p[1]]['area']))
    for i,j in pairs:
        ri,rj=find(i),find(j)
        if ri==rj: continue
        mem=[k for k in range(n) if find(k) in (ri,rj)]
        o=Obj.from_blobs([bs[k] for k in mem])
        if extent(o)[0]<=maxext: parent[rj]=ri
    out=[]
    for r in set(find(k) for k in range(n)):
        mem=[k for k in range(n) if find(k)==r]
        o=Obj.from_blobs([bs[k] for k in mem]); L,W=extent(o)
        ys,xs=np.nonzero(o.m)
        rr=np.hypot(xs+o.x0-C[0],ys+o.y0-C[1])-R
        out.append(dict(obj=o,blobs=[B[f].index(bs[k]) for k in mem],area=o.area,c=o.c,L=L,W=W,rmed=float(np.median(rr)),rmin=float(rr.min()),rmax=float(rr.max())))
    return out
if __name__=='__main__':
    G={}
    for f in range(N):
        G[f]=build(f)
        if f%300==0: print(f,len(G[f]),flush=True)
    pickle.dump(G,open(WD+'/groups.pkl','wb'))
