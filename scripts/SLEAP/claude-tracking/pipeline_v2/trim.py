import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import frame, diff, bg
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
def dense(q,step=0.5):
    segs=[]; 
    for a,b in ((q[0],q[1]),(q[1],q[2])):
        n=max(2,int(np.linalg.norm(b-a)/step)); segs.append(a+(b-a)*np.linspace(0,1,n,endpoint=False)[:,None])
    segs.append(q[2][None]); return np.vstack(segs)
def at_frac(P,fr):
    cum=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; t=fr*cum[-1]
    i=max(0,min(np.searchsorted(cum,t)-1,len(P)-2)); w=(t-cum[i])/(cum[i+1]-cum[i]+1e-9)
    return P[i]+(P[i+1]-P[i])*w, cum[-1]
ntrim=0; flag=[]
for k in (0,1):
    for f in range(N):
        s=SRC[k,f]
        if s in ('','model','manual') or np.isnan(X[k,f,1,0]): continue
        q=X[k,f]; x0,y0=int(np.min(q[:,0]))-8,int(np.min(q[:,1]))-8; w=int(np.max(q[:,0]))-x0+9; h=int(np.max(q[:,1]))-y0+9
        dd=np.abs(diff(f,x0,y0,w,h)); b=bg(f,x0,y0,w,h); I=frame(f,x0,y0,w,h)
        fg=(dd>5)|((b<25)&(I>14))
        fg=cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        fg=cv2.dilate(fg,np.ones((3,3),np.uint8))>0
        P=dense(q)
        on=np.array([fg[int(round(p[1]))-y0,int(round(p[0]))-x0] for p in P])
        # fill gaps <= 3px (6 samples)
        idx=np.where(on)[0]
        if len(idx)==0: flag.append((k,f)); continue
        runs=[[idx[0],idx[0]]]
        for i in idx[1:]:
            if i-runs[-1][1]<=6: runs[-1][1]=i
            else: runs.append([i,i])
        a,bb=max(runs,key=lambda r:r[1]-r[0])
        if a==0 and bb==len(P)-1: continue
        seg=P[a:bb+1]; L=np.sum(np.linalg.norm(np.diff(seg,axis=0),axis=1)) if len(seg)>1 else 0
        if L<0.35*LREF[k]: flag.append((k,f)); continue
        body,_=at_frac(seg,0.53)
        X[k,f]=np.array([seg[0],body,seg[-1]]); ntrim+=1
d['X']=X; pickle.dump(d,open(WD+'/final.pkl','wb'))
print('trimmed',ntrim,'flagged (little foreground under pose):',len(flag),flag[:60])
