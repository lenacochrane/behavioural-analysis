import sys,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import frame
def grid(frames,x0,y0,w,h,scale,out,ncol=4,stretch=True,poses=None):
    tiles=[]
    for f in frames:
        raw=frame(f,x0,y0,w,h); v=raw[raw>25]
        lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>50 else (0,255)
        im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
        im=cv2.cvtColor(cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        for gx in range((x0//10+1)*10,x0+w,10):
            px=int((gx-x0+0.5)*scale); cv2.line(im,(px,0),(px,h*scale),(0,160,255) if gx%50 else (0,0,255),1)
            if gx%20==0: cv2.putText(im,str(gx),(px+2,h*scale-4),0,0.35,(0,0,255),1)
        for gy in range((y0//10+1)*10,y0+h,10):
            py=int((gy-y0+0.5)*scale); cv2.line(im,(0,py),(w*scale,py),(0,160,255) if gy%50 else (0,0,255),1)
            if gy%20==0: cv2.putText(im,str(gy),(2,py-2),0,0.35,(0,0,255),1)
        if poses is not None and f in poses:
            q=poses[f]; p=[(int((x-x0+0.5)*scale),int((y-y0+0.5)*scale)) for x,y in q]
            cv2.line(im,p[0],p[1],(0,255,0),1); cv2.line(im,p[1],p[2],(0,255,0),1); cv2.circle(im,p[0],4,(0,255,0),-1); cv2.circle(im,p[2],4,(0,255,0),1)
        cv2.putText(im,str(f),(3,14),0,0.5,(255,0,0),2); tiles.append(im)
    while len(tiles)%ncol: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+ncol]) for i in range(0,len(tiles),ncol)]))
if __name__=='__main__':
    a=list(map(int,sys.argv[1].split(','))); x0,y0,w,h,sc=map(int,sys.argv[2:7]); grid(a,x0,y0,w,h,sc,sys.argv[7])
