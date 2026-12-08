import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import frame, bg
BG0=bg(1000)
def outside_mask(f,cx,cy,hw=40):
    x0,y0=int(cx)-hw,int(cy)-hw
    b=bg(f,x0,y0,2*hw,2*hw); I=cv2.GaussianBlur(frame(f,x0,y0,2*hw,2*hw),(0,0),0.8)
    dark=cv2.erode((b<25).astype(np.uint8),np.ones((3,3),np.uint8))>0
    m=dark&(I>20)
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))>0
    return m,x0,y0
if __name__=='__main__':
    d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
    res={}
    for k in (0,1):
        for f in range(N):
            if np.isnan(X[k,f,1,0]): continue
            c=X[k,f,1]
            if np.hypot(c[0]-C[0],c[1]-C[1])-R<25: continue
            m,x0,y0=outside_mask(f,*c)
            n,lab,st,cen=cv2.connectedComponentsWithStats(m.astype(np.uint8),8)
            best=0
            for i in range(1,n):
                if st[i,4]<15: continue
                dd=np.hypot(cen[i,0]+x0-c[0],cen[i,1]+y0-c[1])
                if dd<30: best+=st[i,4]
            res[(k,f)]=best
    pickle.dump(res,open(WD+'/outside.pkl','wb'))
    for k in (0,1):
        fs=[f for (kk,f),a in res.items() if kk==k and a>=30]
        out=[]
        for i in sorted(fs):
            if out and i-out[-1][1]<=3: out[-1][1]=i
            else: out.append([i,i])
        print(k,'frames with larva (partly) outside the edge:',len(fs),out)
