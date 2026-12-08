import numpy as np, cv2
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from skimage.morphology import skeletonize
from scipy.ndimage import binary_fill_holes
from collections import deque
FRAC=0.53   # body position along midline from head (model convention ~ 14.95/(14.95+13.2))
def longest_path(sk):
    ys,xs=np.nonzero(sk)
    if len(ys)==0: return None
    idx={(y,x):i for i,(y,x) in enumerate(zip(ys,xs))}
    nb=[[] for _ in ys]
    for i,(y,x) in enumerate(zip(ys,xs)):
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                if dy==dx==0: continue
                j=idx.get((y+dy,x+dx))
                if j is not None: nb[i].append((j,np.hypot(dy,dx)))
    def far(s):
        dist={s:0.0}; prev={s:None}; dq=deque([s])
        # Dijkstra-lite (small graphs): repeated relaxation
        import heapq
        h=[(0.0,s)]; dist={s:0.0}; prev={s:None}
        while h:
            d,u=heapq.heappop(h)
            if d>dist[u]: continue
            for v,w in nb[u]:
                nd=d+w
                if nd<dist.get(v,1e9): dist[v]=nd; prev[v]=u; heapq.heappush(h,(nd,v))
        e=max(dist,key=dist.get); return e,dist[e],prev
    a,_,_=far(0); b,L,prev=far(a)
    path=[]; u=b
    while u is not None: path.append((xs[u],ys[u])); u=prev[u]
    return np.array(path,float)  # from b to a
def resample(path,n=None,step=1.0):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    if d[-1]<1e-6: return path[:1],d
    s=np.arange(0,d[-1]+1e-9,step) if n is None else np.linspace(0,d[-1],n)
    return np.c_[np.interp(s,d,path[:,0]),np.interp(s,d,path[:,1])],s
def extend_to_boundary(mask,path,maxext=8):
    """extend both ends of the midline along its end tangent until leaving the mask"""
    out=[path]
    h,w=mask.shape
    for end in (0,1):
        p=path if end==1 else path[::-1]
        k=min(len(p)-1,5)
        if k<1: continue
        t=p[-1]-p[-1-k]; n=np.linalg.norm(t)
        if n<1e-6: continue
        t/=n; ext=[]
        for s in np.arange(1,maxext+0.01,0.5):
            q=p[-1]+t*s; xi,yi=int(round(q[0])),int(round(q[1]))
            if not(0<=xi<w and 0<=yi<h) or not mask[yi,xi]: break
            ext.append(q)
        if ext:
            if end==1: out.append(np.array(ext))
            else: out.insert(0,np.array(ext)[::-1])
    return np.vstack(out)
def midline(mask):
    m=binary_fill_holes(cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0)
    if m.sum()<8: return None
    sm=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)>0.5
    sk=skeletonize(sm if sm.sum()>=8 else m)
    path=longest_path(sk)
    if path is None or len(path)<2:
        ys,xs=np.nonzero(m); P=np.c_[xs,ys].astype(float); c=P.mean(0)
        u,s,vt=np.linalg.svd(P-c,full_matrices=False); ax=vt[0]; pr=(P-c)@ax
        path=np.array([c+ax*pr.min(),c+ax*pr.max()])
    path,_=resample(path,step=0.5)
    path=extend_to_boundary(m,path)
    return path
def pose_from_midline(path,inset=0.0):
    p,s=resample(path,step=0.25); L=s[-1]
    if L<1e-6: return np.array([p[0],p[0],p[0]]),0.0
    def at(t): t=np.clip(t,0,L); return np.array([np.interp(t,s,p[:,0]),np.interp(t,s,p[:,1])])
    a=min(inset,L*0.2)
    h=at(a); tl=at(L-a); b=at(a+(L-2*a)*FRAC)
    return np.array([h,b,tl]),L-2*a
