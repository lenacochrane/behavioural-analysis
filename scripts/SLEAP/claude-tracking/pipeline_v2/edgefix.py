import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import frame, diff, bg
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
pass
def rad(p): return float(np.hypot(*(p-C))-R)
n=0; fixed=[]
for k in (0,1):
    for f in range(N):
        if SRC[k,f] in ('','model','manual') or np.isnan(X[k,f,1,0]): continue
        c=X[k,f,1]
        if rad(c)<30: continue
        hw=30; x0,y0=int(c[0])-hw,int(c[1])-hw
        b=bg(f,x0,y0,2*hw,2*hw); I=cv2.GaussianBlur(frame(f,x0,y0,2*hw,2*hw),(0,0),0.7); dd=diff(f,x0,y0,2*hw,2*hw)
        black=cv2.erode((b<25).astype(np.uint8),np.ones((3,3),np.uint8))>0
        over=black&(I>13)
        if over.sum()<15: continue
        nearb=cv2.dilate(black.astype(np.uint8),np.ones((5,5),np.uint8))>0
        fg=over|((~black)&(~nearb)&(np.abs(dd)>8))|((~black)&nearb&(np.abs(dd)>14))
        fg=cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        nl,lab,st,cen=cv2.connectedComponentsWithStats(fg,8)
        best=None
        for i in range(1,nl):
            if st[i,4]<15: continue
            ov=(over&(lab==i)).sum()
            dist=np.hypot(cen[i,0]+x0-c[0],cen[i,1]+y0-c[1])
            if ov>=10 and dist<20 and (best is None or ov>best[1]): best=(i,ov)
        if best is None: continue
        ys,xs=np.nonzero(lab==best[0]); P=np.c_[xs+x0,ys+y0].astype(float)
        cc=P.mean(0); u,s,vt=np.linalg.svd(P-cc,full_matrices=False); ax=vt[0]; pr=(P-cc)@ax
        lo,hi=np.percentile(pr,3),np.percentile(pr,97); L=hi-lo
        if L>1.25*LREF[k]:
            mid=(lo+hi)/2; lo,hi=mid-0.62*LREF[k],mid+0.62*LREF[k]; L=hi-lo
        ins=min(2.0,0.08*L); h=cc+ax*(hi-ins); t=cc+ax*(lo+ins)
        q0=X[k,f]
        if np.linalg.norm(h-q0[0])+np.linalg.norm(t-q0[2])>np.linalg.norm(t-q0[0])+np.linalg.norm(h-q0[2]): h,t=t,h
        X[k,f]=np.array([h,(h+t)/2,t]); SRC[k,f]='edge'; n+=1; fixed.append(f)
pickle.dump(d,open(WD+'/final.pkl','wb'))
print('edge poses from the larva visible over the black rim:',n)
