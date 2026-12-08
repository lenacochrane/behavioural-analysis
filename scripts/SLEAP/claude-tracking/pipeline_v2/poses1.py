import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from vit import G
from trk import M, Obj
from common import diff
from pose import midline, pose_from_midline
P=pickle.load(open(WD+'/paths.pkl','rb'))
A=pickle.load(open(WD+'/pred2group.pkl','rb'))
pass
from groups import extent
def plen(p): return float(np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2]))
def split_reflection(f,o):
    """inside the wall: if the mask has a lighter part and a darker part lying further out, drop the darker outer part"""
    H,W=o.m.shape; d=diff(f,o.x0,o.y0,W,H)
    yy,xx=np.mgrid[0:H,0:W]; rr=np.hypot(xx+o.x0-C[0],yy+o.y0-C[1])-R
    wall=o.m&(rr>-12); light=wall&(d<-3); dark=wall&(d>3)
    if light.sum()<0.2*o.m.sum() or dark.sum()<0.2*o.m.sum(): return o,False
    if rr[dark].mean()<rr[light].mean()+3: return o,False
    keep=o.m&~(dark&(rr>rr[light].mean()+2))
    keep=cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0
    n,lab,st,_=cv2.connectedComponentsWithStats(keep.astype(np.uint8),8)
    if n>2: keep=lab==(1+np.argmax(st[1:,4]))
    return Obj(o.x0,o.y0,keep),True
def mirror_split(o):
    """larva on the agar next to the wall: drop the part of the mask that is the mirror image of the agar part (reflection in the wall)"""
    ys,xs=np.nonzero(o.m)
    X=xs+o.x0-C[0]; Y=ys+o.y0-C[1]; rr=np.hypot(X,Y)-R; th=np.arctan2(Y,X)
    th0=np.arctan2(*(np.array([X.mean(),Y.mean()]))[::-1]); s=((th-th0+np.pi)%(2*np.pi)-np.pi)*R
    best=(0,None)
    for rm in range(-14,3):
        ag=rr<rm-1; wl=rr>rm+1
        if ag.sum()<20 or wl.sum()<20: continue
        A=set(zip(np.round(s[ag]).astype(int),np.round(rr[ag]).astype(int)))
        Ad=set((a+da,b+db) for a,b in A for da in (-1,0,1) for db in (-1,0,1))
        mir=list(zip(np.round(s[wl]).astype(int),np.round(2*rm-rr[wl]).astype(int)))
        frac=sum(1 for p in mir if p in Ad)/len(mir)
        if frac>best[0]: best=(frac,rm)
    if best[0]>=0.45:
        rm=best[1]; keep=np.zeros_like(o.m); sel=rr<rm+1
        keep[ys[sel],xs[sel]]=True
        n,lab,st,_=cv2.connectedComponentsWithStats(keep.astype(np.uint8),8)
        if n>2: keep=lab==(1+np.argmax(st[1:,4]))
        return Obj(o.x0,o.y0,keep),True
    return o,False
def neck_split(o):
    """mask = larva + its reflection joined by a thin neck in the wall: keep the inner part (the reflection is the outer shape)"""
    ys,xs=np.nonzero(o.m)
    rr=np.hypot(xs+o.x0-C[0],ys+o.y0-C[1])-R
    if len(rr)<40: return o,False
    lo,hi=int(np.floor(rr.min())),int(np.ceil(rr.max()))
    bins=np.arange(lo,hi+1); cnt=np.array([((rr>=b)&(rr<b+1)).sum() for b in bins])
    best=None
    for i,b in enumerate(bins):
        if not (-8<=b<=18): continue
        inner=rr<b; outer=rr>=b+1
        if inner.sum()<0.25*len(rr) or outer.sum()<0.2*len(rr): continue
        if np.median(rr[outer])>=36: continue
        ci=cnt[:i].max() if i>0 else 0; co=cnt[i+1:].max() if i+1<len(cnt) else 0
        if cnt[i]<=0.35*min(ci,co):
            if best is None or cnt[i]<best[1]: best=(b,cnt[i])
    if best is None: return o,False
    b=best[0]; keep=np.zeros_like(o.m); sel=rr<b+0.5; keep[ys[sel],xs[sel]]=True
    n,lab,st,_=cv2.connectedComponentsWithStats(keep.astype(np.uint8),8)
    if n>2: keep=lab==(1+np.argmax(st[1:,4]))
    return Obj(o.x0,o.y0,keep),True
def corridor(o,ref,r):
    m=np.zeros(o.m.shape,np.uint8)
    p=[(int(round(x-o.x0)),int(round(y-o.y0))) for x,y in ref]
    for a,b in zip(p[:-1],p[1:]): cv2.line(m,a,b,1,int(2*r+1))
    for q in p: cv2.circle(m,q,int(r),1,-1)
    return Obj(o.x0,o.y0,o.m&(m>0))
out={}
for k in (0,1):
    path=P['p%d'%k]; pj={f:j for f,j,s in path if j is not None}
    # good model anchors on the path
    anc={}
    for f,j in pj.items():
        for jj,d in enumerate(M.get(f,[])):
            if A[(f,jj)]==j and plen(d['pts'])>=0.6*LREF[k] and d['score']>0.5: anc[f]=d['pts']
    af=np.array(sorted(anc))
    res={}; nsplit=0; ncor=0; nmir=0; nneck=0
    for f,j in pj.items():
        o=G[f][j]['obj']
        big = o.m.sum()>1.35*AREF[k] or extent(o)[0]>1.25*EREF[k]
        o2=o
        if big:
            o2,sp=split_reflection(f,o2); nsplit+=sp
            o2,sp2=mirror_split(o2); nmir+=sp2
            o2,sp3=neck_split(o2); nneck+=sp3
        # corridor between close model anchors
        if f not in anc and len(af):
            i=np.searchsorted(af,f)
            if 0<i<len(af) and af[i]-af[i-1]<=20:
                a,b=af[i-1],af[i]; t=(f-a)/(b-a); ref=(1-t)*anc[a]+t*anc[b]
                o3=corridor(o2,ref,7+0.5*min(f-a,b-f))
                if o3.m.sum()>=0.5*o2.m.sum(): o2=o3; ncor+=1
        ml=midline(o2.m)
        if ml is None: continue
        ml=ml+[o2.x0,o2.y0]; q,L=pose_from_midline(ml,3.5)
        res[f]=dict(ml=ml,pose=q,L=L,area=int(o2.m.sum()),j=j,obj=o2)
    out[k]=res; print(k,len(res),'reflection-split',nsplit,'mirror-split',nmir,'neck-split',nneck,'corridor-clipped',ncor)
pickle.dump(out,open(WD+'/poses1.pkl','wb'))
