import numpy as np, cv2, sys
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
sys.path.insert(0,'/home/claude/rt/code')
from common import frame
def crop(f,cx,cy,hw=60,scale=4,enh=True,raw=False):
    x0,y0=int(round(cx))-hw,int(round(cy))-hw
    c=frame(f,x0,y0,2*hw,2*hw)
    c=np.clip(c,0,255).astype(np.uint8)
    if enh: c=cv2.createCLAHE(2.0,(4,4)).apply(c)
    c=cv2.resize(c,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(c,cv2.COLOR_GRAY2BGR),(x0,y0)
def draw_pose(c,pts,x0,y0,scale,col,thick=1):
    """pts: [head, body, tail]; head = filled dot, tail = open circle."""
    p=[(int(round((x-x0+0.5)*scale-0.5)),int(round((y-y0+0.5)*scale-0.5))) if np.isfinite(x) else None for x,y in pts]
    for a,b in zip(p[:-1],p[1:]):
        if a and b: cv2.line(c,a,b,col,thick)
    if p[0]: cv2.circle(c,p[0],max(3,scale+1),col,-1)
    if p[1]: cv2.circle(c,p[1],2,col,-1)
    if p[2]: cv2.circle(c,p[2],max(3,scale),col,1)
def sheet(items,ncol,path,hw=60,scale=3,enh=True):
    tiles=[]
    for it in items:
        c,(x0,y0)=crop(it['f'],it['cx'],it['cy'],hw,scale,it.get('enh',enh))
        for pts,col in it.get('poses',[]): draw_pose(c,pts,x0,y0,scale,col)
        cv2.putText(c,it.get('label',str(it['f'])),(3,14),0,0.45,(0,0,255),1)
        tiles.append(c)
    if not tiles: return
    while len(tiles)%ncol: tiles.append(np.zeros_like(tiles[0]))
    rows=[np.hstack(tiles[i:i+ncol]) for i in range(0,len(tiles),ncol)]
    cv2.imwrite(path,np.vstack(rows))
