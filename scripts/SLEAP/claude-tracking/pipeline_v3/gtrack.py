# gap tracker on v2 difference images. usage: gtrack.py pkl_in pkl_out "k:s-e,..."
import sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/rt/code')
from common import diff, C0, R
from scipy import ndimage
X0=None
def plen(p): return np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2])
def comp_pose(ys,xs,w,prevpose,L):
    P=np.stack([xs,ys],1).astype(float); wt=w/ w.sum()
    c=(P*wt[:,None]).sum(0)
    Q=P-c; cov=(Q*wt[:,None]).T@Q; ev,evec=np.linalg.eigh(cov); ax=evec[:,1]
    pr=Q@ax; lo,hi=np.percentile(pr,4),np.percentile(pr,96)
    e1=c+ax*hi; e2=c+ax*lo
    # body = point of the blob nearest to the midpoint (keeps curvature a bit)
    mid=c+ax*(lo+hi)/2
    if prevpose is not None and not np.isnan(prevpose).any():
        if np.linalg.norm(e1-prevpose[0])+np.linalg.norm(e2-prevpose[2])>np.linalg.norm(e2-prevpose[0])+np.linalg.norm(e1-prevpose[2]): e1,e2=e2,e1
    return np.array([e1,mid,e2]), hi-lo
def track(k,s,e,X,thr=5.0,hw=45,maxjump=14,rev=False):
    A=X[k,e+1] if rev else X[k,s-1]; Lref=np.nanmedian([plen(X[k,f]) for f in range(max(0,s-200),min(X.shape[1],e+200)) if not np.isnan(X[k,f]).any()])
    prev=A.copy(); out={}; info={}
    for f in (range(e,s-1,-1) if rev else range(s,e+1)):
        c=np.nanmean(prev,0).astype(int); x0,y0=c-hw
        D=diff(f,x0,y0,2*hw,2*hw,s=1.2)
        # exclude the other larva
        o=1-k
        for g in (f,):
            q=X[o,g]
            if not np.isnan(q).any():
                for p in np.linspace(q[0],q[2],12):
                    cv2.circle(D,tuple((p-[x0,y0]).astype(int)),9,0,-1)
        m=D>thr; m=ndimage.binary_opening(m,iterations=1); m=ndimage.binary_closing(m,iterations=3)
        lab,n=ndimage.label(m)
        best=None
        for i in range(1,n+1):
            ys,xs=np.nonzero(lab==i)
            if len(ys)<40: continue
            pts=np.stack([xs+x0,ys+y0],1)
            dmin=np.min(np.linalg.norm(pts[:,None,:]-prev[None,:,:],axis=2))
            if dmin>maxjump: continue
            score=len(ys)-4*dmin
            if best is None or score>best[0]: best=(score,ys,xs,dmin)
        if best is None: info[f]='lost'; continue
        _,ys,xs,dmin=best
        w=D[ys,xs]
        pose,L=comp_pose(ys+y0,xs+x0,w,prev,Lref)
        if L>1.5*Lref:   # blob merged with something: shrink to Lref around the end nearest the previous head
            ax=(pose[0]-pose[2])/np.linalg.norm(pose[0]-pose[2]); h=pose[0]; pose=np.array([h,h-ax*Lref/2,h-ax*Lref])
        out[f]=pose; info[f]=f'ok n={len(ys)} L={L:.0f} d={dmin:.0f}'; prev=pose
    return out,info,Lref
if __name__=='__main__':
    X=pickle.load(open(sys.argv[1],'rb'))['X'].copy(); res={}
    for tok in sys.argv[3].split(','):
        k,r=tok.split(':'); s,e=map(int,r.split('-')); k=int(k)
        o,i,L=track(k,s,e,X)
        if e+1<X.shape[1] and not np.isnan(X[k,e+1]).any():
            ob,ib,_=track(k,s,e,X,rev=True)
            dis=[f for f in range(s,e+1) if f in o and f in ob and np.linalg.norm(o[f][1]-ob[f][1])>6]
            print(f'   fwd/bwd disagree (>6px) at {len(dis)} frames {dis[:12]}')
            mid=(s+e)/2; o2={}
            for f in range(s,e+1):
                pick=(o if f<=mid else ob)
                alt=(ob if f<=mid else o)
                if f in pick: o2[f]=pick[f]
                elif f in alt: o2[f]=alt[f]
            # re-orient backward-tracked poses to forward head continuity
            fs=sorted(o2)
            for a,b in zip(fs,fs[1:]):
                P,Q=o2[a],o2[b]
                if np.linalg.norm(P[0]-Q[2])+np.linalg.norm(P[2]-Q[0])<np.linalg.norm(P[0]-Q[0])+np.linalg.norm(P[2]-Q[2]): o2[b]=Q[::-1].copy()
            o=o2; i={f:('ok' if f in o else 'lost') for f in range(s,e+1)}
        B=X[k,e+1] if e+1<X.shape[1] else None
        last=max(o) if o else None
        endd=np.linalg.norm(o[last][1]-B[1]) if (B is not None and last==e and not np.isnan(B).any()) else None
        lost=[f for f in i if i[f]=='lost']
        print(f'L{k} {s}-{e}: tracked {len(o)}/{e-s+1}, Lref {L:.0f}, lost {lost[:10]}{"..." if len(lost)>10 else ""}, end-to-anchor dist {endd}')
        res[(k,s,e)]=(o,i)
        for f,p in o.items(): X[k,f]=p
    pickle.dump(res,open(sys.argv[2],'wb'))
