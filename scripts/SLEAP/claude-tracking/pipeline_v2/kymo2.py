import numpy as np,cv2,pickle
from cfg import *
from common import diff
def kymo2(a0,a1,r0,r1,f0,f1,step,out,avg=5,gain=25,paths=None,res=0.2):
    th=np.radians(np.arange(a0,a1,res)); rr=np.arange(r0,r1,1.0)
    X=C[0]+(R+rr[:,None])*np.cos(th)[None]; Y=C[1]+(R+rr[:,None])*np.sin(th)[None]
    x0,y0=int(X.min())-3,int(Y.min())-3; w=int(X.max())-x0+4; h=int(Y.max())-y0+4
    rows=[]
    for f in range(f0,f1,step):
        acc=0
        for g in range(f,min(N,f+avg)):
            acc=acc+np.maximum(diff(g,x0,y0,w,h,s=1.5),0)
        acc/=avg
        p=cv2.remap(acc.astype(np.float32),(X-x0).astype(np.float32),(Y-y0).astype(np.float32),cv2.INTER_LINEAR)
        rows.append(p.max(0))
    K=np.clip(np.array(rows)*gain,0,255).astype(np.uint8)
    im=cv2.cvtColor(255-K,cv2.COLOR_GRAY2BGR)
    if paths:
        for (pf,col) in paths:
            for i,f in enumerate(range(f0,f1,step)):
                if f in pf:
                    v=pf[f]-C; a=np.degrees(np.arctan2(v[1],v[0]))%360; ai=int((a-a0)/res)
                    if 0<=ai<im.shape[1]: im[i,ai]=col
    big=cv2.resize(im,(im.shape[1]*2,im.shape[0]*2),interpolation=cv2.INTER_NEAREST)
    for i,f in enumerate(range(f0,f1,step)):
        if (f-f0)%(step*20)==0: cv2.putText(big,str(f),(2,i*2+10),0,0.35,(0,0,255),1)
    for a in range(int(a0),int(a1),5): cv2.putText(big,str(a),(int((a-a0)/res*2),big.shape[0]-3),0,0.35,(0,128,0),1)
    cv2.imwrite(out,big)
