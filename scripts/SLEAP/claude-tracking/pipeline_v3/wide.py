# wide.py her.pkl res.pkl cx,cy hw frames(a-b:st) out
import sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/rt/code')
from common import frame, diff
H=pickle.load(open(sys.argv[1],'rb')); X=H['X'].copy()
if sys.argv[2] not in ('-','F'):
    res=pickle.load(open(sys.argv[2],'rb'))
    for (k,s,e),(o,i) in res.items():
        for f,p in o.items(): X[k,f]=p
cx,cy=map(int,sys.argv[3].split(',')); hw=int(sys.argv[4]); a,b=sys.argv[5].split('-'); b,st=b.split(':')
S=max(1,int(160/hw)); ts=[]
for f in range(int(a),int(b)+1,int(st)):
    x0,y0=cx-hw,cy-hw
    raw=frame(f,x0,y0,2*hw,2*hw); v=raw[raw>15]; lo,hi=np.percentile(v,1),np.percentile(v,99.5)
    im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
    dd=np.clip(128-diff(f,x0,y0,2*hw,2*hw,s=1.2)*6,0,255).astype(np.uint8)
    t=cv2.cvtColor(cv2.resize(np.hstack([im,dd]),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    for kk,col in [(0,(0,0,255)),(1,(255,80,0))]:
        q0=X[kk,f]
        if np.isnan(q0).any(): continue
        for off in (0,2*hw):
            q=((q0-[x0-off,y0]+0.5)*S).astype(int); cv2.polylines(t,[q.reshape(-1,1,2)],False,col,1); cv2.circle(t,tuple(q[0]),3,col,-1)
    cv2.putText(t,str(f),(2,12),0,0.45,(0,0,255),1); ts.append(t)
nc=3
while len(ts)%nc: ts.append(np.zeros_like(ts[0]))
cv2.imwrite(sys.argv[6],np.vstack([np.hstack(ts[i:i+nc]) for i in range(0,len(ts),nc)])); print(len(ts))
