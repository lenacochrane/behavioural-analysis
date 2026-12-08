import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import frame, diff
from crops import draw_pose
from trk import M
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
def tile(k,f,hw=26,scale=4,showdiff=True):
    p=X[k,f]
    if np.isnan(p[1,0]): return None
    cx,cy=p[1]; x0,y0=int(round(cx))-hw,int(round(cy))-hw
    raw=np.clip(frame(f,x0,y0,2*hw,2*hw),0,255).astype(np.uint8)
    v=raw[raw>25]; lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>50 else (0,255)
    enh=np.clip((raw.astype(float)-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
    im=cv2.cvtColor(cv2.resize(enh,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    if showdiff:
        dd=np.abs(diff(f,x0,y0,2*hw,2*hw))>7
        m=cv2.resize(dd.astype(np.uint8),None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
        cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cs,-1,(255,255,0),1)
    other=1-k
    if not np.isnan(X[other,f,1,0]): draw_pose(im,X[other,f],x0,y0,scale,(0,140,255))
    s=SRC[k,f]
    col=(255,0,255) if s=='model' else ((0,255,0) if s in ('mask','clip') else ((0,255,255) if s.startswith('template') else (0,128,255)))
    if s!='model':
        for dd_ in M.get(f,[]): draw_pose(im,dd_['pts'],x0,y0,scale,(180,0,180))
    draw_pose(im,p,x0,y0,scale,col,2 if s!='model' else 1)
    cv2.putText(im,f"{f} {s}",(3,14),0,0.45,(0,0,255),1)
    return im
def sheets(k,frames,prefix,ncol=6,nrow=6,**kw):
    tiles=[t for t in (tile(k,f,**kw) for f in frames) if t is not None]
    paths=[]
    per=ncol*nrow
    for si in range(0,len(tiles),per):
        ts=tiles[si:si+per]
        while len(ts)%ncol: ts.append(np.zeros_like(ts[0]))
        im=np.vstack([np.hstack(ts[i:i+ncol]) for i in range(0,len(ts),ncol)])
        p=f'{prefix}_{si//per:02d}.png'; cv2.imwrite(p,im); paths.append(p)
    return paths
if __name__=='__main__':
    k=int(sys.argv[1]); a,b,s=map(int,sys.argv[2:5]); pre=sys.argv[5]
    only=sys.argv[6] if len(sys.argv)>6 else 'added'
    fr=[f for f in range(a,b,s) if (only=='all' or SRC[k,f] not in ('','model'))]
    print(sheets(k,fr,pre))
