import numpy as np, pickle, cv2
from cfg import *
from common import diff, bg, frame
from segfit2 import candidates
from trk import Obj
M=pickle.load(open(WD+'/model.pkl','rb'))
d=pickle.load(open(f'/home/claude/oct13/{VID}_fix3.pkl','rb')); Xold=d['X']
Lr=LREF[1]; SPOT=np.array([545.,254.])
# local background for this corner of the wall: frames 300-360 (larva 1 is far away, the static mark it left is still there)
RX0,RY0,RW,RH=480,150,260,160
LBG=np.median(np.stack([frame(g,RX0,RY0,RW,RH) for g in range(300,361,2)]),0)
import segfit2, common
_orig=common.diff
# the dark mark the larva left on the wall (still there in frames 250-260 when larva 1 is >50 px away)
_dm=cv2.GaussianBlur(LBG-frame(255,RX0,RY0,RW,RH),(0,0),1.0)
yy,xx=np.mgrid[RY0:RY0+RH,RX0:RX0+RW]
MARK=cv2.dilate(((_dm>4)&(np.hypot(xx-SPOT[0],yy-SPOT[1])<30)).astype(np.uint8),np.ones((5,5),np.uint8))>0
_dmk=np.stack([cv2.GaussianBlur(LBG-frame(g,RX0,RY0,RW,RH),(0,0),1.0) for g in range(160,170)])
print('mark pixels',MARK.sum())
def ldiff(f,x0=0,y0=0,w=1400,h=1400,s=1.0):
    if RX0<=x0 and RY0<=y0 and x0+w<=RX0+RW and y0+h<=RY0+RH:
        b=LBG[y0-RY0:y0-RY0+h,x0-RX0:x0-RX0+w]
        d=cv2.GaussianBlur(b-frame(f,x0,y0,w,h),(0,0),s)
        d=np.maximum(d-OFFS,0)*25.0/(25.0-OFFS)   # the larva is clearly darker than the wall; weaker changes (meniscus line, faint reflection) ignored
        d[MARK[y0-RY0:y0-RY0+h,x0-RX0:x0-RX0+w]]=0
        return d
    return _orig(f,x0,y0,w,h,s)
segfit2.diff=ldiff; diff=ldiff
import os; OFFS=float(os.environ.get('OFFS','8'))
def plen(p): return float(np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2]))
def on_larva(f,pts):
    x0,y0=int(pts[:,0].min())-4,int(pts[:,1].min())-4; w=int(pts[:,0].max())-x0+5; h=int(pts[:,1].max())-y0+5
    dd=cv2.GaussianBlur(LBG[y0-RY0:y0-RY0+h,x0-RX0:x0-RX0+w]-frame(f,x0,y0,w,h),(0,0),1.0); fg=cv2.dilate((dd>6).astype(np.uint8),np.ones((3,3),np.uint8))>0
    return int(sum(fg[int(round(p[1]))-y0,int(round(p[0]))-x0] for p in pts))
# frames where old track_1 sat on the static mark
bad=[f for f in range(150,260) if np.linalg.norm(Xold[1,f,1]-SPOT)<5 and f>=162]
F0,F1=min(bad),max(bad); print('old track_1 on static mark:',F0,'-',F1,len(bad))
# moving-larva model detections
mov={}
for f in range(F0,F1+8):
    ds=[(j,dd) for j,dd in enumerate(M.get(f,[])) if dd['pts'][1][1]<400 and np.linalg.norm(dd['pts'][1]-SPOT)>6]
    if ds: mov[f]=max(ds,key=lambda x:x[1]['score'])
fs=sorted(mov); E={}
for f in range(F0-6,F0):
    E[f]=Xold[1,f,1]; mov_prev=f
for f in range(F0,F1+8):
    if f in mov: E[f]=mov[f][1]['pts'][1]
    else:
        a=max([g for g in fs if g<f]+[F0-1]); b=min([g for g in fs if g>f]); pa=mov[a][1]['pts'][1] if a in mov else Xold[1,a,1]; t=(f-a)/(b-a); E[f]=(1-t)*pa+t*mov[b][1]['pts'][1]
res={}; cands={}
for f in range(F0,F1+1):
    if f in mov:
        j,dd=mov[f]
        if plen(dd['pts'])>=0.45*Lr and on_larva(f,dd['pts'])>=2:
            res[f]=('model',j,dd['pts'].copy()); continue
    r=22; x0,y0=int(E[f][0])-r,int(E[f][1])-r
    yy,xx=np.mgrid[0:2*r,0:2*r]; m=np.hypot(xx-r,yy-r)<=r
    cs=candidates(f,Obj(x0,y0,m),Lr,topk=50)
    cands[f]=[(s,h,c,t) for s,h,c,t,L in cs]
    res[f]=('fit',None,None)
# DP over all frames F0..F1 (model frames fixed)
fr=list(range(F0,F1+1))
def opts(f):
    if res[f][0]=='model': p=res[f][2]; return [(0.0,p[0],p[1],p[2])]
    return cands[f]
cost={fr[0]:np.array([-10*o[0] for o in opts(fr[0])])}; back={}
for a,b in zip(fr[:-1],fr[1:]):
    oa=opts(a); ob=opts(b)
    H=np.array([o[1] for o in oa]); Bc=np.array([o[2] for o in oa]); T=np.array([o[3] for o in oa])
    nb=[];bk=[]
    for s,h,bb,t in ob:
        d1=(np.linalg.norm(H-h,axis=1)+np.linalg.norm(T-t,axis=1))/2; d2=(np.linalg.norm(H-t,axis=1)+np.linalg.norm(T-h,axis=1))/2
        disp=np.minimum(d1,d2)*0.67+np.linalg.norm(Bc-bb,axis=1)*0.33
        tc=cost[a]+0.4*np.maximum(0,disp-1.0)
        i=int(np.argmin(tc)); nb.append(tc[i]-10*s); bk.append(i)
    cost[b]=np.array(nb); back[b]=bk
j=int(np.argmin(cost[fr[-1]])); pose={}
for f in reversed(fr):
    o=opts(f)[j]; pose[f]=np.array([o[1],o[2],o[3]])
    if f in back: j=back[f][j]
# orientation of fitted frames: Viterbi with motion unary, continuity, model frames anchored unless they move tail-first
body={f:pose[f][1] for f in fr}
for f in range(F0-6,F0): body[f]=E[f]
for f in range(F1+1,F1+8): body[f]=E[f]
def motion(f,hw=6):
    lo=[body[g] for g in range(f-hw,f-1) if g in body]; hi=[body[g] for g in range(f+2,f+hw+1) if g in body]
    return np.mean(hi,0)-np.mean(lo,0)
alts={f:(pose[f],pose[f][::-1].copy()) for f in fr}
mflip=set()
for f in fr:
    if res[f][0]=='model':
        v=motion(f); a=pose[f][0]-pose[f][2]
        if np.linalg.norm(v)>=8 and v@a<0: mflip.add(f)
n=len(fr); C2=np.zeros((n,2)); BK=np.zeros((n,2),int)
def unary(f):
    u=np.zeros(2)
    if res[f][0]=='model' and f not in mflip: u[1]=1e9
    if res[f][0]=='model' and f in mflip: u[1]=1e9   # model prediction itself is never flipped
    v=motion(f); nv=np.linalg.norm(v)
    if nv>=5 and res[f][0]!='model':
        a=alts[f][0][0]-alts[f][0][2]; m=float(v@a/(nv*np.linalg.norm(a)+1e-9)); w=4*min(1,(nv-3)/10)
        u[0]+=w*(1-m)/2; u[1]+=w*(1+m)/2
    return u
C2[0]=unary(fr[0])
for i in range(1,n):
    f0,f1=fr[i-1],fr[i]; u=unary(f1)
    for s1 in (0,1):
        best=None
        for s0 in (0,1):
            p0=alts[f0][s0]; p1=alts[f1][s1]
            pc=0.5*(np.linalg.norm(p1[0]-p0[0])+np.linalg.norm(p1[2]-p0[2]))
            if f0 in mflip or f1 in mflip: pc=0
            c=C2[i-1,s0]+pc
            if best is None or c<best[0]: best=(c,s0)
        C2[i,s1]=best[0]+u[s1]; BK[i,s1]=best[1]
s=int(np.argmin(C2[-1])); final={}
for i in range(n-1,-1,-1):
    f=fr[i]; final[f]=(res[f][0],res[f][1],alts[f][s]); s=BK[i,s]
MAN={162:((541,224),(546,240)),163:((540,223),(545,238)),164:((539,223),(544,236)),165:((539,221),(543,235)),
     175:((556,212.5),(548,215.5),(542,221)), 180:((569,213),(543,220)), 224:((689,214),(675,219),(661,220)),
     213:((651,209),(657,217),(666,220)),214:((652,210),(658,218),(668,220)),215:((653,211),(659,218),(670,220))}
FORCE_MODEL=[196]
for f in FORCE_MODEL:
    j,dd=mov[f]; final[f]=('model',j,dd['pts'].copy())
for f,v in MAN.items():
    v=np.array(v,float)
    if len(v)==2: v=np.array([v[0],v[0]+(v[1]-v[0])*0.53,v[1]])
    final[f]=('manual',None,v)
pickle.dump(dict(final=final,F0=F0,F1=F1,mflip=mflip),open(WD+'/fix13.pkl','wb'))
for f in fr:
    k,j,p=final[f]; print(f,k,j,p.round(0).tolist(),round(plen(p)),'motion',motion(f).round(0).tolist())
