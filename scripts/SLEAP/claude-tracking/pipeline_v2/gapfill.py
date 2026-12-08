import numpy as np, pickle, sys
from cfg import *
from faint import faint_candidates as candidates
from trk import Obj
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
LOG=[]
def runs(m):
    out=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: out.append((s,i-1)); s=None
    if s is not None: out.append((s,len(m)-1))
    return out
# 1) drop short isolated runs that sit next to the other larva (fragments of it)
for k in (0,1):
    o=1-k
    for a,b in runs(~np.isnan(X[k,:,1,0])):
        if b-a+1>5: continue
        near=[np.linalg.norm(X[k,f,1]-X[o,f,1]) for f in range(a,b+1) if not np.isnan(X[o,f,1,0])]
        prev=[f for f in range(max(0,a-150),a) if not np.isnan(X[k,f,1,0])]
        if near and min(near)<35 and not prev:
            X[k,a:b+1]=np.nan; SRC[k,a:b+1]=''; LOG.append(('drop',k,a,b))
def polar(p): v=p-C; return np.arctan2(v[1],v[0]), np.hypot(*v)
def unpolar(th,r): return C+r*np.array([np.cos(th),np.sin(th)])
def fill(k,a,b,smin=0.3,vis_frac=0.0,maxsub=10):
    pa,pb=X[k,a],X[k,b]; L=b-a-1
    tha,ra=polar(pa[1]); thb,rb=polar(pb[1]); dth=(thb-tha+np.pi)%(2*np.pi)-np.pi
    if np.linalg.norm(pa[1]-pb[1])>20+4*L: return 'too far'
    fr=list(range(a+1,b)); cands={}; sc={}
    for f in fr:
        t=(f-a)/(b-a); E=unpolar(tha+t*dth,ra+t*(rb-ra))
        r=int(min(40,12+0.8*min(f-a,b-f)))
        yy,xx=np.mgrid[0:2*r,0:2*r]; m=np.hypot(xx-r,yy-r)<=r
        cs=candidates(f,Obj(int(E[0])-r,int(E[1])-r,m),LREF[k],topk=30)
        cands[f]=[(s,h,c,t_) for s,h,c,t_,Lc in cs]
        sc[f]=max([c[0] for c in cands[f]]+[-1])
    good=[f for f in fr if sc[f]>=smin and sum(1 for g in range(f-3,f+4) if sc.get(g,1 if g in (a,b) else -1)>=0.25)>=4]
    if not good and L<=15 and np.linalg.norm(pa[1]-pb[1])<=15:
        for f in fr:
            t=(f-a)/(b-a); qb=pb if np.linalg.norm(pb[0]-pa[0])<=np.linalg.norm(pb[2]-pa[0]) else pb[::-1]
            X[k,f]=(1-t)*pa+t*qb; SRC[k,f]='gapinterp'
        return f'short gap, larva faint and nearly still: interpolated {L}'
    if not good: return f'not visible (0/{len(fr)} frames with a larva-like shape)'
    # DP from a to b over good frames, endpoints fixed
    seq=[a]+good+[b]
    opts={a:[(0,pa[0],pa[1],pa[2])],b:[(0,pb[0],pb[1],pb[2])]}
    for f in good: opts[f]=[c for c in cands[f] if c[0]>=smin]
    cost={a:np.zeros(1)}; back={}
    for u,v in zip(seq[:-1],seq[1:]):
        g=v-u; ou=opts[u]; H=np.array([o[1] for o in ou]); Bc=np.array([o[2] for o in ou]); T=np.array([o[3] for o in ou])
        nb=[];bk=[]
        for s,h,bb,t_ in opts[v]:
            d1=(np.linalg.norm(H-h,axis=1)+np.linalg.norm(T-t_,axis=1))/2; d2=(np.linalg.norm(H-t_,axis=1)+np.linalg.norm(T-h,axis=1))/2
            disp=np.minimum(d1,d2)*0.67+np.linalg.norm(Bc-bb,axis=1)*0.33
            tc=cost[u]+0.4*np.maximum(0,disp-1.0*g)
            i=int(np.argmin(tc)); nb.append(tc[i]-10*s); bk.append(i)
        cost[v]=np.array(nb); back[v]=bk
    j=0; pose={}
    for f in reversed(seq):
        o=opts[f][j]; pose[f]=np.array([o[1],o[2],o[3]])
        if f in back: j=back[f][j]
    # keep only accepted fits that move plausibly from the previous kept pose
    kept=[]; prevf=a; prevb=pa[1]
    for f in good:
        if np.linalg.norm(pose[f][1]-prevb)<=8+3.0*(f-prevf): kept.append(f); prevf=f; prevb=pose[f][1]
    if kept and np.linalg.norm(pose[kept[-1]][1]-pb[1])>8+3.0*(b-kept[-1]): kept=kept[:-1]
    good=kept
    prev=pa
    for f in good:
        q=pose[f]
        if np.linalg.norm(q[0]-prev[0])+np.linalg.norm(q[2]-prev[2])>np.linalg.norm(q[2]-prev[0])+np.linalg.norm(q[0]-prev[2]): q=q[::-1].copy()
        X[k,f]=q; SRC[k,f]='gapfit'; prev=q
    have=[a]+good+[b]; ninterp=0
    for u,v in zip(have[:-1],have[1:]):
        if v-u-1<=0 or v-u-1>maxsub: continue
        qu=X[k,u]; qv=X[k,v]
        if np.linalg.norm(qv[0]-qu[0])>np.linalg.norm(qv[2]-qu[0]): qv=qv[::-1]
        for f in range(u+1,v):
            t=(f-u)/(v-u); X[k,f]=(1-t)*qu+t*qv; SRC[k,f]='gapinterp'; ninterp+=1
    empty=len(fr)-len(good)-ninterp
    return f'filled ({len(good)} fitted on the larva, {ninterp} interpolated, {empty} left empty - not visible)'
for k in (0,1):
    has=~np.isnan(X[k,:,1,0])
    gaps=[(a-1,b+1) for a,b in runs(~has) if a>0 and b<N-1]
    for a,b in gaps:
        if b-a-1>400: LOG.append(('skip-long',k,a+1,b-1)); continue
        r=fill(k,a,b); LOG.append(('gap',k,a+1,b-1,r))
d['X']=X; d['SRC']=SRC
pickle.dump(d,open(WD+'/final.pkl','wb')); pickle.dump(LOG,open(WD+'/gaplog.pkl','wb'))
for l in LOG: print(l)
