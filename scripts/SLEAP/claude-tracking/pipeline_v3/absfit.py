import sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/rt/code')
from common import diff
from scipy import ndimage
def absfit(f,c,prev,Lref,thr=6.0,hw=45,rad=22,other=None):
    c=np.asarray(c).astype(int); x0,y0=c-hw
    A=np.abs(diff(f,x0,y0,2*hw,2*hw,s=1.2))
    if other is not None and not np.isnan(other).any():
        for p in np.linspace(other[0],other[2],14): cv2.circle(A,tuple((p-[x0,y0]).astype(int)),8,0,-1)
    m=A>thr; m=ndimage.binary_opening(m,iterations=1); m=ndimage.binary_closing(m,iterations=2)
    lab,n=ndimage.label(m); yy,xx=np.mgrid[0:2*hw,0:2*hw]; disk=np.hypot(xx-hw,yy-hw)<rad
    best=None
    for i in range(1,n+1):
        ov=((lab==i)&disk).sum()
        if ov>20 and (best is None or ov>best[0]): best=(ov,i)
    if best is None: return None
    ys,xs=np.nonzero(lab==best[1]); w=A[ys,xs]
    P=np.stack([xs+x0,ys+y0],1).astype(float); wt=w/w.sum(); cc=(P*wt[:,None]).sum(0)
    Q=P-cc; cov=(Q*wt[:,None]).T@Q; ev,evec=np.linalg.eigh(cov); ax=evec[:,1]; pr=Q@ax
    lo,hi=np.percentile(pr,5),np.percentile(pr,95); L=hi-lo
    if L>1.3*Lref:  # too long: keep Lref centred on weighted centroid
        lo,hi=-Lref/2,Lref/2
    e1=cc+ax*hi; e2=cc+ax*lo; pose=np.array([e1,cc+ax*(lo+hi)/2,e2])
    if prev is not None and np.linalg.norm(e1-prev[0])+np.linalg.norm(e2-prev[2])>np.linalg.norm(e2-prev[0])+np.linalg.norm(e1-prev[2]): pose=pose[::-1].copy()
    return pose,L
