import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from segfit2 import candidates
from trk import Obj
def snap(f,q,k=1,r=7):
    x0,y0=int(q[:,0].min())-r-2,int(q[:,1].min())-r-2; w=int(q[:,0].max())-x0+r+3; h=int(q[:,1].max())-y0+r+3
    m=np.zeros((h,w),np.uint8); p=[(int(round(x-x0)),int(round(y-y0))) for x,y in q]
    cv2.line(m,p[0],p[1],1,2*r+1); cv2.line(m,p[1],p[2],1,2*r+1)
    cs=candidates(f,Obj(x0,y0,m>0),LREF[k],topk=60)
    best=None
    for s,h_,c,t,L in cs:
        dd=min(np.linalg.norm(h_-q[0])+np.linalg.norm(t-q[2]),np.linalg.norm(t-q[0])+np.linalg.norm(h_-q[2]))/2+0.5*np.linalg.norm(c-q[1])
        sc=s-0.02*dd
        if best is None or sc>best[0]: best=(sc,h_,c,t)
    _,h_,c,t=best
    if np.linalg.norm(h_-q[0])>np.linalg.norm(t-q[0]): h_,t=t,h_
    return np.array([h_,c,t])
if __name__=='__main__':
    O=pickle.load(open(WD+'/overrides.pkl','rb'))
    S={}
    for (k,f),q in O.items():
        if q is None: continue
        S[(k,f)]=snap(f,q,k)
        print(k,f,'moved by',np.linalg.norm(S[(k,f)]-q,axis=1).round(1))
    pickle.dump(S,open(WD+'/overrides_snapped.pkl','wb'))
