import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import frame
from crops import draw_pose
from trk import M
def dv(k,frames,out,hw=24,scale=4,ncol=8,gain=3.0):
    d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
    tiles=[]
    for f in frames:
        c=X[k,f,1]
        if np.isnan(c[0]): continue
        x0,y0=int(c[0])-hw,int(c[1])-hw
        raw=frame(f,x0,y0,2*hw,2*hw)
        im=np.clip(raw*gain,0,255).astype(np.uint8)
        im=cv2.cvtColor(cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        for dd in M.get(f,[]): draw_pose(im,dd['pts'],x0,y0,scale,(255,0,255))
        draw_pose(im,X[k,f],x0,y0,scale,(0,140,255),2)
        cv2.putText(im,f'{f} {SRC[k,f]}',(3,14),0,0.45,(0,0,255),1); tiles.append(im)
    while len(tiles)%ncol: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+ncol]) for i in range(0,len(tiles),ncol)]))
if __name__=='__main__':
    k=int(sys.argv[1]); a,b,s=map(int,sys.argv[2:5]); dv(k,range(a,b,s),sys.argv[5])
