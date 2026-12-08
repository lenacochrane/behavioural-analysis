import pickle,numpy as np,cv2
from cfg import *
from common import frame, diff
from crops import draw_pose
def movview(k,frames,out,hw=28,scale=3,ncol=10):
    d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
    ts=[]
    for f in frames:
        if np.isnan(X[k,f,1,0]): continue
        c=X[k,f,1]; x0,y0=int(c[0])-hw,int(c[1])-hw
        raw=frame(f,x0,y0,2*hw,2*hw); v=raw[raw>25]; lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>30 else (0,80)
        im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
        dd=np.clip(128-diff(f,x0,y0,2*hw,2*hw,s=1.5)*8,0,255).astype(np.uint8)
        t=cv2.cvtColor(cv2.resize(np.vstack([im,dd]),None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        draw_pose(t,X[k,f]+[0,2*hw],x0,y0,scale,(0,140,255))
        cv2.putText(t,f'{f} {SRC[k,f][:4]}',(2,12),0,0.4,(0,0,255),1); ts.append(t)
    while len(ts)%ncol: ts.append(np.zeros_like(ts[0]))
    cv2.imwrite(out,np.vstack([np.hstack(ts[i:i+ncol]) for i in range(0,len(ts),ncol)]))
