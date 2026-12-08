import cv2, numpy as np
from skimage.morphology import skeletonize
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import lil_matrix
UP=4
def diffimg(bg,gray): return cv2.GaussianBlur(bg-gray.astype(np.float32),(0,0),1.0)
def find_blob(d, center, rad=40, thr=14, minarea=12):
    cx,cy=int(center[0]),int(center[1])
    x0,y0=max(cx-rad,0),max(cy-rad,0); x1,y1=min(cx+rad,d.shape[1]),min(cy+rad,d.shape[0])
    win=d[y0:y1,x0:x1]; m=(win>thr).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8); best=None;bd=1e9
    for k in range(1,n):
        if st[k,4]<minarea: continue
        c=cen[k]+[x0,y0]; dist=np.hypot(*(c-[cx,cy]))
        if dist<bd: bd=dist;best=k
    if best is None: return None
    return dict(mask=(lab==best),off=(x0,y0),win=win,area=int(st[best,4]),cen=cen[best]+[x0,y0])
def pose_from_blob(b, thr=14):
    x0,y0=b['off']; win=b['win']; mask=b['mask']
    ys,xs=np.nonzero(mask); pad=4
    ya,yb=max(ys.min()-pad,0),min(ys.max()+pad+1,win.shape[0]); xa,xb=max(xs.min()-pad,0),min(xs.max()+pad+1,win.shape[1])
    sub=win[ya:yb,xa:xb]; msub=mask[ya:yb,xa:xb]
    big=cv2.resize(sub,None,fx=UP,fy=UP,interpolation=cv2.INTER_CUBIC)
    mbig=cv2.resize(msub.astype(np.uint8),None,fx=UP,fy=UP,interpolation=cv2.INTER_NEAREST)>0
    bm=(big>thr)&cv2.dilate(mbig.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    bm=cv2.morphologyEx(bm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    sk=skeletonize(bm>0); pts=np.argwhere(sk)
    if len(pts)<3: return None
    idx={tuple(p):i for i,p in enumerate(pts)}; G=lil_matrix((len(pts),len(pts)))
    for i,(r,c) in enumerate(pts):
        for dr in(-1,0,1):
            for dc in(-1,0,1):
                if dr==dc==0: continue
                j=idx.get((r+dr,c+dc))
                if j is not None: G[i,j]=np.hypot(dr,dc)
    G=G.tocsr(); D=shortest_path(G,directed=False); D[np.isinf(D)]=-1
    i,j=np.unravel_index(np.argmax(D),D.shape)
    _,P=shortest_path(G,directed=False,indices=[i],return_predecessors=True)
    path=[j]
    while path[-1]!=i: path.append(P[0,path[-1]])
    path=pts[path][:,::-1].astype(float)
    def extend(p,q):
        v=p-q; n=np.linalg.norm(v)
        if n==0: return p
        v/=n; cur=p.copy()
        for _ in range(40):
            nx=cur+v; r,c=int(round(nx[1])),int(round(nx[0]))
            if r<0 or c<0 or r>=bm.shape[0] or c>=bm.shape[1] or not bm[r,c]: break
            cur=nx
        return cur
    k=min(6,len(path)-1); e0=extend(path[0],path[k]); e1=extend(path[-1],path[-1-k])
    path=np.vstack([e0,path,e1]); seg=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    mid=path[np.searchsorted(seg,seg[-1]/2)]
    conv=lambda p:(p+0.5)/UP-0.5+[xa+x0,ya+y0]
    q=np.array([conv(e0),conv(mid),conv(e1)])
    for a,bb in [(0,1),(2,1)]:
        v=q[bb]-q[a]; n=np.linalg.norm(v)
        if n>2: q[a]=q[a]+v/n
    return q
def find_blobs(d, center, rad=40, thr=14, minarea=12):
    """all connected dark blobs within rad of center (nearest first)"""
    cx,cy=int(center[0]),int(center[1])
    x0,y0=max(cx-rad,0),max(cy-rad,0); x1,y1=min(cx+rad,d.shape[1]),min(cy+rad,d.shape[0])
    if x1<=x0 or y1<=y0: return []
    win=d[y0:y1,x0:x1]; m=(win>thr).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8); out=[]
    for k in range(1,n):
        if st[k,4]<minarea: continue
        c=cen[k]+[x0,y0]
        out.append((np.hypot(*(c-[cx,cy])),dict(mask=(lab==k),off=(x0,y0),win=win,area=int(st[k,4]),cen=c)))
    return [b for _,b in sorted(out,key=lambda t:t[0])]
