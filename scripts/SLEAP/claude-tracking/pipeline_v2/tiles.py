import numpy as np,cv2,pickle,sys
from cfg import *
from common import frame, diff
from crops import draw_pose
def tiles(frames,center,out,hw=40,scale=2,ncol=6,gain=None,poses=None):
    M=pickle.load(open(WD+'/model.pkl','rb'))
    ts=[]
    for f in frames:
        x0,y0=int(center[0])-hw,int(center[1])-hw
        raw=frame(f,x0,y0,2*hw,2*hw)
        if gain: im=np.clip(raw*gain,0,255).astype(np.uint8)
        else:
            v=raw[raw>25]; lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>30 else (0,80)
            im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
        dd=np.clip(128+diff(f,x0,y0,2*hw,2*hw)*5,0,255).astype(np.uint8)
        t=cv2.cvtColor(cv2.resize(np.hstack([im,dd]),None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        for d in M.get(f,[]):
            if np.abs(d['pts'][1]-center).max()<hw: draw_pose(t,d['pts'],x0,y0,scale,(255,0,255))
        if poses is not None and f in poses:
            for q,col in poses[f]: draw_pose(t,q,x0,y0,scale,col); draw_pose(t,q+[2*hw,0],x0,y0,scale,col)
        cv2.putText(t,str(f),(3,14),0,0.5,(0,0,255),1); ts.append(t)
    while len(ts)%ncol: ts.append(np.zeros_like(ts[0]))
    cv2.imwrite(out,np.vstack([np.hstack(ts[i:i+ncol]) for i in range(0,len(ts),ncol)]))
