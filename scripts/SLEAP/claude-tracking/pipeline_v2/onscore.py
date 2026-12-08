import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import diff
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
def on_frac(k,f,thr=6):
    p=X[k,f]; x0,y0=int(np.nanmin(p[:,0]))-6,int(np.nanmin(p[:,1]))-6
    w=int(np.nanmax(p[:,0]))-x0+7; h=int(np.nanmax(p[:,1]))-y0+7
    dd=np.abs(diff(f,x0,y0,w,h))
    dd=cv2.dilate((dd>thr).astype(np.uint8),np.ones((3,3),np.uint8))
    pts=[]
    for a,b in ((p[0],p[1]),(p[1],p[2])):
        for t in np.linspace(0,1,12,endpoint=False): pts.append(a+(b-a)*t)
    pts.append(p[2])
    v=[dd[int(round(q[1]))-y0,int(round(q[0]))-x0] for q in pts]
    return float(np.mean(v))
if __name__=='__main__':
    res={}
    for k in (0,1):
        for f in range(N):
            if SRC[k,f] in ('','model'): continue
            res[(k,f)]=on_frac(k,f)
    pickle.dump(res,open(WD+'/onscore.pkl','wb'))
    for k in (0,1):
        bad=sorted(f for (kk,f),v in res.items() if kk==k and v<0.75)
        out=[]
        for i in bad:
            if out and i-out[-1][1]<=4: out[-1][1]=i
            else: out.append([i,i])
        print('larva',k,'frames with pose partly off the larva:',len(bad),out)
