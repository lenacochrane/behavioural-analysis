# v2look.py k frames(a-b:st) out [hw]  uses $WD/final.pkl
import sys,os,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/rt/code')
from common import frame, diff
from cfg import C,R
k=int(sys.argv[1]); a,b=sys.argv[2].split('-'); b,st=b.split(':'); out=sys.argv[3]; hw=int(sys.argv[4]) if len(sys.argv)>4 else 45
d=pickle.load(open(os.environ['WD']+'/'+os.environ.get('FIN','final.pkl'),'rb')); X,S=d['X'],d['SRC']
S2=2; ts=[]; last=None
for f in range(int(a),int(b)+1,int(st)):
    p=X[k,f]; c=p[1] if not np.isnan(p[1,0]) else last
    if c is None: continue
    last=c; c=c.astype(int); x0,y0=c-hw
    raw=frame(f,x0,y0,2*hw,2*hw); v=raw[raw>15]; lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>30 else (0,80)
    im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
    dd=np.clip(128-diff(f,x0,y0,2*hw,2*hw,s=1.2)*6,0,255).astype(np.uint8)
    t=cv2.cvtColor(cv2.resize(np.vstack([im,dd]),None,fx=S2,fy=S2,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
    for off in (0,2*hw):
        cc=((C-[x0,y0-off])*S2).astype(int)
        for dr,col in [(0,(0,200,255)),(44,(255,200,0))]: cv2.circle(t,tuple(cc),int((R+dr)*S2),col,1)
        for kk in (0,1):
            q0=X[kk,f]
            if np.isnan(q0).any(): continue
            col=(0,0,255) if kk==k else (255,80,0)
            q=((q0-[x0,y0-off]+0.5)*S2).astype(int); cv2.polylines(t,[q.reshape(-1,1,2)],False,col,1); cv2.circle(t,tuple(q[0]),3,col,-1)
    cv2.putText(t,f'{f} {S[k,f][:4]}',(2,12),0,0.4,(0,0,255),1); ts.append(t)
nc=10
while len(ts)%nc: ts.append(np.zeros_like(ts[0]))
cv2.imwrite(out,np.vstack([np.hstack(ts[i:i+nc]) for i in range(0,len(ts),nc)])); print(len(ts))
