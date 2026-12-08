import numpy as np
from common import diff
def pose_contrast(f,q,off=7,s=1.5):
    x0,y0=int(q[:,0].min())-20,int(q[:,1].min())-20; w=int(q[:,0].max())-x0+21; h=int(q[:,1].max())-y0+21
    d=np.maximum(diff(f,x0,y0,w,h,s=s),0)
    ax=q[0]-q[2]; n=np.linalg.norm(ax)
    if n<1e-6: return 0.0
    nv=np.array([-ax[1],ax[0]])/n
    def samp(shift):
        v=[]
        for a,b in ((q[0],q[1]),(q[1],q[2])):
            for t in np.linspace(0.1,0.9,8):
                p=a+(b-a)*t+nv*shift; xi,yi=int(round(p[0]))-x0,int(round(p[1]))-y0
                if 0<=xi<w and 0<=yi<h: v.append(d[yi,xi])
        return np.mean(v) if v else 0.0
    on=samp(0); side=(samp(off)+samp(-off))/2
    return on/(side+0.5)
