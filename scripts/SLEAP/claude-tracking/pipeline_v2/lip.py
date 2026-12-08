import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from outside import outside_mask
from vit import G
PS=pickle.load(open(WD+'/poses1.pkl','rb'))
B2=pickle.load(open(WD+'/build2.pkl','rb'))
pass
n=0
for k in (0,1):
    for f,r in B2[k].items():
        if r['kind']=='model': continue
        c=r['pose'][1]
        if np.hypot(*(c-C))-R<30: continue
        m,x0,y0=outside_mask(f,*c,hw=40)
        nl,lab,st,cen=cv2.connectedComponentsWithStats(m.astype(np.uint8),8)
        U=np.zeros_like(m)
        for i in range(1,nl):
            if st[i,4]>=8 and np.hypot(cen[i,0]+x0-c[0],cen[i,1]+y0-c[1])<22: U|=lab==i
        if U.sum()<8: continue
        o=PS[k][f]['obj'] if f in PS[k] else G[f][r['j']]['obj']
        H,W=o.m.shape; ys,xs=np.nonzero(o.m); X_=xs+o.x0; Y_=ys+o.y0
        rr=np.hypot(X_-C[0],Y_-C[1])-R; sel=rr>30
        xi=X_[sel]-x0; yi=Y_[sel]-y0; ok=(xi>=0)&(xi<80)&(yi>=0)&(yi<80)
        U2=U.copy(); U2[yi[ok],xi[ok]]=True
        n2,lab2,st2,_=cv2.connectedComponentsWithStats(U2.astype(np.uint8),8)
        # keep the component(s) overlapping the outside part
        keep=np.zeros_like(U2)
        for i in range(1,n2):
            if (U&(lab2==i)).any(): keep|=lab2==i
        ys,xs=np.nonzero(keep); P=np.c_[xs+x0,ys+y0].astype(float)
        if len(P)<12: continue
        cc=P.mean(0); u,s,vt=np.linalg.svd(P-cc,full_matrices=False); ax=vt[0]; pr=(P-cc)@ax
        lo,hi=np.percentile(pr,3),np.percentile(pr,97)
        L=hi-lo; ins=min(2.0,0.1*L)
        h=cc+ax*(hi-ins); t=cc+ax*(lo+ins)
        if L>1.3*LREF[k]:   # too long -> centre a larva-length window on the outside part
            ys2,xs2=np.nonzero(U); co=np.c_[xs2+x0,ys2+y0].mean(0); po=(co-cc)@ax
            a=np.clip(po-0.5*LREF[k],lo,hi-LREF[k]); h=cc+ax*(a+LREF[k]); t=cc+ax*a
        q0=r['pose']
        if np.linalg.norm(h-q0[0])+np.linalg.norm(t-q0[2])>np.linalg.norm(t-q0[0])+np.linalg.norm(h-q0[2]): h,t=t,h
        r['pose']=np.array([h,h+(t-h)*0.5,t]); r['kind']='lip'; n+=1
pickle.dump(B2,open(WD+'/build2.pkl','wb'))
print('lip poses:',n)
