# gsheet.py her.pkl res.pkl outprefix [gaps filter "k:s"]
import sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/rt/code')
from common import frame, diff
F=pickle.load(open(sys.argv[1],'rb')); X=F['X']; SRC=F['SRC']; out=sys.argv[3]
keys=sorted(F['gaps'], key=lambda x:(x[1],x[0]))
if len(sys.argv)>4: keys=[x for x in keys if f'{x[0]}:{x[1]}' in sys.argv[4].split(',')]
hw=36; S=2; rows=[]
for (k,s,e) in keys:
    n=e-s+1; inner=sorted(set(np.linspace(s,e,min(n,int(sys.argv[2]))).astype(int).tolist()))
    fr=[max(0,s-1)]+inner+([e+1] if e+1<3600 else [])
    ts=[]
    for f in fr:
        p=X[k,f]
        c=(p[1] if not np.isnan(p[1,0]) else np.nanmean(X[k,max(0,s-3):e+3,1],0)).astype(int); x0,y0=c-hw
        raw=frame(f,x0,y0,2*hw,2*hw); v=raw[raw>15]; lo,hi=(np.percentile(v,1),np.percentile(v,99.5)) if len(v)>30 else (0,80)
        im=np.clip((raw-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
        dd=np.clip(128-diff(f,x0,y0,2*hw,2*hw,s=1.2)*6,0,255).astype(np.uint8)
        t=cv2.cvtColor(cv2.resize(np.vstack([im,dd]),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        filled = s<=f<=e
        for kk in (0,1):
            q0=X[kk,f]
            if np.isnan(q0).any(): continue
            col=((0,0,255) if filled else (0,170,0)) if kk==k else (255,80,0)
            for off in (0,2*hw):
                q=((q0-[x0,y0-off]+0.5)*S).astype(int); cv2.polylines(t,[q.reshape(-1,1,2)],False,col,1); cv2.circle(t,tuple(q[0]),3,col,-1)
        cv2.putText(t,str(f)+' '+(SRC[k,f][:2] if s<=f<=e else ''),(2,12),0,0.4,(0,0,255),1); ts.append(t)
    while len(ts)<int(sys.argv[2])+2: ts.append(np.zeros_like(ts[0]))
    r=np.hstack(ts); cv2.putText(r,f'L{k} {s}-{e}',(r.shape[1]-110,r.shape[0]-5),0,0.45,(0,255,0),1); rows.append(r)
for j in range(0,len(rows),4):
    cv2.imwrite(f'{out}_{j//4}.png',np.vstack(rows[j:j+4]))
print(len(rows))
