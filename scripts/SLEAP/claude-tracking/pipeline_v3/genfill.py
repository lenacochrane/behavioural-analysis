# genfill.py base.pkl out.pkl   (env VID, WD set; WD needs full.npy, shift.npy, segbg.npy)
# base.pkl: dict X[2,N,3,2], left[2,N] (frames where the larva is out of the dish), lock (frames <= lock untouched), C
import sys,pickle,numpy as np
sys.path.insert(0,'/home/claude/rt/code'); sys.path.insert(0,'/home/claude/rt/g20')
from common import diff
import gtrack, absfit as _af
from absfit import absfit
import common as _cm, os
from cfg import R as _R
_RM=os.environ.get('RMAX')   # "k:a-b:dr;..."  inside these frames ignore pixels beyond R+dr (reflections in the wall)
_RMS=[]
if _RM:
    for t in _RM.split(';'):
        kk,ab,dr=t.split(':'); a_,b_=map(int,ab.split('-')); _RMS.append((int(kk),a_,b_,float(dr)))
_CUR=[None]
_odiff=_cm.diff
def _diff(f,x0=0,y0=0,w=1400,h=1400,s=1.0):
    D=_odiff(f,x0,y0,w,h,s)
    for kk,a_,b_,dr in _RMS:
        if _CUR[0]==kk and a_<=f<=b_:
            yy,xx=np.mgrid[y0:y0+h,x0:x0+w]; D=D.copy(); D[np.hypot(xx-_cm.C0[0],yy-_cm.C0[1])>_R+dr]=0
    return D
gtrack.diff=_diff; _af.diff=_diff; diff=_diff
B=pickle.load(open(sys.argv[1],'rb')); X=B['X'].copy(); left=B['left']; C=B['C']; LOCK=B.get('lock',-1)
N=X.shape[1]
def runs(m):
    o=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: o.append((s,i-1)); s=None
    if s is not None: o.append((s,len(m)-1))
    return o
def plen(p): return np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2])
def support(f,p,thr=4.0):
    pts=np.concatenate([np.linspace(p[0],p[1],8),np.linspace(p[1],p[2],8)]); c=p[1].astype(int); x0,y0=c-50
    D=diff(f,x0,y0,100,100,s=1.2); ij=np.clip((pts-[x0,y0]).round().astype(int),0,99)
    return float((D[ij[:,1],ij[:,0]]>thr).mean())
def pol(p): q=p-C; return np.arctan2(q[:,1],q[:,0]), np.hypot(q[:,0],q[:,1])
def interp(A,B_,a):
    if np.linalg.norm(A[0]-B_[2])+np.linalg.norm(A[2]-B_[0])<np.linalg.norm(A[0]-B_[0])+np.linalg.norm(A[2]-B_[2]): B_=B_[::-1]
    ta,ra=pol(A); tb,rb=pol(B_); dt=(tb-ta+np.pi)%(2*np.pi)-np.pi; t=ta+a*dt; r=ra+a*(rb-ra)
    return np.stack([C[0]+r*np.cos(t),C[1]+r*np.sin(t)],1)
gaps=[(k,s,e) for k in range(2) for s,e in runs(np.isnan(X[k,:,1,0])&~left[k]) if s>LOCK]
edge=[(k,s,e) for k,s,e in gaps if s==0 or np.isnan(X[k,s-1]).any()]
gaps=[g for g in gaps if g not in edge]
SRC=np.full((2,N),'',dtype='<U6'); report=[]
for k,s,e in sorted(gaps,key=lambda g:g[1]):
    _CUR[0]=k
    hasB=e+1<N and not np.isnan(X[k,e+1]).any() and not left[k,e+1]
    o,i,L=gtrack.track(k,s,e,X)
    ob={}
    if hasB: ob,_,_=gtrack.track(k,s,e,X,rev=True)
    mid=(s+e)/2 if hasB else e+1; P={}
    for f in range(s,e+1):
        a,b=(o,ob) if f<=mid else (ob,o)
        if f in a: P[f]=a[f]
        elif f in b: P[f]=b[f]
    Lref=L if np.isfinite(L) else 35; good={}
    for f,p in P.items():
        if 0.7*Lref<=plen(p)<=1.35*Lref and support(f,p)>=0.6: good[f]=p
    fs=sorted(good); bad=set()
    for j,f in enumerate(fs):
        nb=[good[g][1] for g in fs[max(0,j-2):j]+fs[j+1:j+3]]
        if len(nb)>=2 and np.linalg.norm(good[f][1]-np.mean(nb,0))>9: bad.add(f)
    good={f:p for f,p in good.items() if f not in bad}
    # second chance: |diff| fit near previous good pose, other larva masked
    prev=X[k,s-1]; nabs=0
    for f in range(s,e+1):
        if f in good: prev=good[f]; continue
        r=absfit(f,prev[1],prev,Lref,other=X[1-k,f])
        if r is not None and 0.75*Lref<=r[1]<=1.3*Lref and np.linalg.norm(r[0][1]-prev[1])<12:
            good[f]=r[0]; prev=r[0]; nabs+=1
    anch={s-1:X[k,s-1]}
    if hasB: anch[e+1]=X[k,e+1]
    keys=sorted(list(good)+list(anch)); allp={**good,**anch}; nint=0
    for f in range(s,e+1):
        if f in good: X[k,f]=good[f]; SRC[k,f]='track'; continue
        lo=max(g for g in keys if g<f); hi=[g for g in keys if g>f]
        if not hi: X[k,f]=allp[lo]; SRC[k,f]='hold'; nint+=1; continue
        hi=min(hi); X[k,f]=interp(allp[lo],allp[hi],(f-lo)/(hi-lo)); SRC[k,f]='interp'; nint+=1
    for f in range(s,e+1):
        Pp,Q=X[k,f-1],X[k,f]
        if np.linalg.norm(Pp[0]-Q[2])+np.linalg.norm(Pp[2]-Q[0])<np.linalg.norm(Pp[0]-Q[0])+np.linalg.norm(Pp[2]-Q[2]): X[k,f]=Q[::-1].copy()
    dd=[]
    for f in range(s,e+1):
        f0,f1=max(0,f-3),min(N-1,f+3); v=X[k,f1,1]-X[k,f0,1]
        if np.isnan(v).any() or np.linalg.norm(v)<4: continue
        h=X[k,f,0]-X[k,f,2]; dd.append(np.dot(h,v)>0)
    fl=''
    if len(dd)>=3 and np.mean(dd)<0.4: X[k,s:e+1]=X[k,s:e+1,::-1].copy(); fl='flipped'
    hf=round(float(np.mean(dd)),2) if dd else None
    report.append((k,s,e,len(good),nint,hf,fl))
    print(f'L{k} {s}-{e}: on-larva {len(good)} (abs {nabs}), interp {nint}, headfirst {hf} {fl}',flush=True)
pickle.dump(dict(X=X,SRC=SRC,gaps=gaps,edge=edge,report=report),open(sys.argv[2],'wb'))
print('edge gaps (start/end, not filled):',edge)
