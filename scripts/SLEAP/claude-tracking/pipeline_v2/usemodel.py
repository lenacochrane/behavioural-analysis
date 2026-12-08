import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from trk import M
from common import frame, diff, bg
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC,MOD=d['X'],d['SRC'],d['MOD']
used=set((f,MOD[k,f]) for k in (0,1) for f in range(N) if SRC[k,f]=='model')
def on_larva(f,pts):
    x0,y0=int(pts[:,0].min())-4,int(pts[:,1].min())-4; w=int(pts[:,0].max())-x0+5; h=int(pts[:,1].max())-y0+5
    dd=np.abs(diff(f,x0,y0,w,h)); b=bg(f,x0,y0,w,h); I=frame(f,x0,y0,w,h)
    fg=cv2.dilate(((dd>5)|((b<25)&(I>14))).astype(np.uint8),np.ones((3,3),np.uint8))>0
    return sum(fg[int(round(p[1]))-y0,int(round(p[0]))-x0] for p in pts)
n=0; log=[]
for f,ds in M.items():
    for j,dd in enumerate(ds):
        if (f,j) in used: continue
        p=dd['pts']; Lm=np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2])
        if Lm<0.45*min(LREF.values()) and np.hypot(*(p[1]-C))-R>-14: continue   # dot-like rim prediction: not restored
        for k in (0,1):
            if np.isnan(X[k,f,1,0]) or SRC[k,f] in ('model','manual'): continue
            dist=np.linalg.norm(dd['pts'][1]-X[k,f,1])
            if dist>15: continue
            if on_larva(f,dd['pts'])>=2:
                X[k,f]=dd['pts']; SRC[k,f]='model'; MOD[k,f]=j; used.add((f,j)); n+=1; log.append((k,f)); break
pickle.dump(d,open(WD+'/final.pkl','wb'))
print('model predictions on the larva restored:',n,log)
