import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import frame, diff
from crops import draw_pose
from trk import M
def rd(k,frames,out,hw=30,scale=3,ncol=4,center=None,gain=5):
    d=pickle.load(open(WD+'/final.pkl','rb')); X=d['X']; SRC=d['SRC']
    tiles=[]
    for f in frames:
        c=X[k,f,1] if center is None else center
        if np.isnan(c[0]): continue
        x0,y0=int(c[0])-hw,int(c[1])-hw
        raw=frame(f,x0,y0,2*hw,2*hw); v=raw[raw>25]
        lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>30 else (0,60)
        im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
        dd=np.clip(128+diff(f,x0,y0,2*hw,2*hw)*gain,0,255).astype(np.uint8)
        t=np.hstack([im,dd]); t=cv2.cvtColor(cv2.resize(t,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        for dd_ in M.get(f,[]):
            draw_pose(t,dd_['pts'],x0,y0,scale,(255,0,255))
        if not np.isnan(X[k,f,1,0]):
            draw_pose(t,X[k,f],x0,y0,scale,(0,140,255)); draw_pose(t,X[k,f]+[2*hw,0],x0,y0,scale,(0,140,255))
        cv2.putText(t,f'{f} {SRC[k,f]}',(3,14),0,0.5,(0,0,255),1); tiles.append(t)
    while len(tiles)%ncol: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+ncol]) for i in range(0,len(tiles),ncol)]))
if __name__=='__main__':
    k=int(sys.argv[1]); a,b,s=map(int,sys.argv[2:5]); rd(k,range(a,b,s),sys.argv[5])
