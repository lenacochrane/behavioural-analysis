import pickle,numpy as np,cv2,sys
from cfg import *
from common import frame, diff
from crops import draw_pose
from contrast import pose_contrast
def fixview(k,frames,out,hw=45,scale=2,ncol=10,center=None):
    d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
    c=np.nanmean(X[k,frames[0]:frames[-1]+1,1],0) if center is None else center
    x0,y0=int(c[0])-hw,int(c[1])-hw; ts=[]
    for f in frames:
        raw=frame(f,x0,y0,2*hw,2*hw); v=raw[raw>25]; lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>30 else (0,80)
        im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
        dd=np.clip(128-diff(f,x0,y0,2*hw,2*hw,s=1.5)*8,0,255).astype(np.uint8)   # darker-than-background shown dark
        t=cv2.cvtColor(cv2.resize(np.vstack([im,dd]),None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        if not np.isnan(X[k,f,1,0]):
            draw_pose(t,X[k,f],x0,y0,scale,(0,140,255)); draw_pose(t,X[k,f]+[0,2*hw],x0,y0,scale,(0,140,255))
        o=1-k
        if not np.isnan(X[o,f,1,0]): draw_pose(t,X[o,f],x0,y0,scale,(255,0,255))
        cv2.putText(t,f'{f} {SRC[k,f][:4]}',(2,12),0,0.4,(0,0,255),1); ts.append(t)
    while len(ts)%ncol: ts.append(np.zeros_like(ts[0]))
    cv2.imwrite(out,np.vstack([np.hstack(ts[i:i+ncol]) for i in range(0,len(ts),ncol)]))
