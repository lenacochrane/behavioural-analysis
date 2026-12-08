import sys, json, pickle, numpy as np, cv2
sys.path.insert(0,'/home/claude/oct13')
from paths import P
from blob2 import find_blob, find_blobs, pose_from_blob
def runs(mask):
    out=[];s=None
    for k,m in enumerate(mask):
        if m and s is None: s=k
        if not m and s is not None: out.append((s,k-1)); s=None
    if s is not None: out.append((s,len(mask)-1))
    return out
def posed(p,q):
    return min(np.nanmean(np.linalg.norm(p-q,axis=1)),np.nanmean(np.linalg.norm(p-q[::-1],axis=1)))
def align(q,ref):  # orient q like ref (used ONLY for filled poses, never for model predictions)
    return q if np.nansum(np.linalg.norm(q-ref,axis=1))<=np.nansum(np.linalg.norm(q[::-1]-ref,axis=1)) else q[::-1]
v=sys.argv[1]
import sys; sys.path.insert(0,'/home/claude/oct13'); import arenaload; A=arenaload.load(); cx,cy,R=A[v]; C=np.array([cx,cy])
T=pickle.load(open(f'/home/claude/oct13/{v}_trk.pkl','rb')); N=T['X'].shape[1]; X0=T['X']; S=T['S']; U=T['U']; OT=T['OT']; assign=T['assign']; dets=T['dets']
NID=X0.shape[0]; X=X0.copy()
rad=lambda p: float(np.linalg.norm(p-C))
src=np.full((NID,N),'',object); detref=np.full((NID,N),-1,int)
for k in range(NID):
    for f in range(N):
        if assign[f,k]>=0: src[k,f]='user' if U[k,f] else 'model'; detref[k,f]=assign[f,k]
bg=np.load(f'/home/claude/oct13/{v}_bg.npy').astype(np.float32)
# typical larva blob area on the floor
areas=[]
cap=cv2.VideoCapture(P[v]['mp4'])
first=[int(np.argmax(~np.isnan(X0[k,:,1,0]))) for k in range(NID)]
last=[int(N-1-np.argmax(~np.isnan(X0[k,::-1,1,0]))) for k in range(NID)]
# gaps to process
gaps=[]
for k in range(NID):
    ok=~np.isnan(X0[k,:,1,0])
    for s,e in runs(~ok):
        if s<first[k]: continue
        gaps.append((k,s,e,e<last[k]))   # interior flag
need={}; gapbox={}; gapspan={}
for gi,(k,s,e,interior) in enumerate(gaps):
    pts=[X0[k,s-1,1]]+([X0[k,e+1,1]] if interior else [])
    lo=np.min(pts,0)-160; hi=np.max(pts,0)+160
    if not interior: lo=X0[k,s-1,1]-260; hi=X0[k,s-1,1]+260
    lo=np.clip(lo,0,1399).astype(int); hi=np.clip(hi,0,1399).astype(int)
    gapbox[gi]=(lo,hi); gapspan[gi]=(max(0,s-40),min(N-1,e+40))
    for f in range(max(0,s-55),min(N,e+56)): need.setdefault(f,[]).append((gi,lo,hi))
jpg={}   # compressed grayscale frames (memory-light random access)
from functools import lru_cache
@lru_cache(maxsize=120)
def frame(f): return cv2.imdecode(jpg[f],cv2.IMREAD_GRAYSCALE)
class _Crops:
    def __contains__(self,key):
        gi,f=key; a,b=gapspan[gi]; return a<=f<=b and f in jpg
    def __getitem__(self,key):
        gi,f=key; lo,hi=gapbox[gi]; return (frame(f)[lo[1]:hi[1],lo[0]:hi[0]],lo)
crops=_Crops()
for f in range(N):
    ok,im=cap.read()
    if not ok: break
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)
    if f%15==0:   # sample floor larva areas for blob plausibility
        d=cv2.GaussianBlur(bg-g,(0,0),1.0)
        for k in range(NID):
            p=X0[k,f]
            if not np.isnan(p).any() and S[k,f]>0.9 and rad(p[1])<R-40:
                bl=find_blob(d,p[1],rad=25)
                if bl: areas.append(bl['area'])
    if f in need:
        jpg[f]=cv2.imencode('.jpg',g.astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,97])[1]
Amed=float(np.median(areas)); amin,amax=0.35*Amed,2.2*Amed
def other_pose(k,f):
    return [X[o,f] for o in range(NID) if o!=k and not np.isnan(X[o,f,1,0])]
# ---- movement / size limits learned from this video's own predictions ----
plen=lambda p: np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2])
steps=[]
for k in range(NID):
    for f in range(1,N):
        if S[k,f]>0.8 and S[k,f-1]>0.8 and not np.isnan(X0[k,f,1,0]) and not np.isnan(X0[k,f-1,1,0]): steps.append(np.linalg.norm(X0[k,f,1]-X0[k,f-1,1]))
VMAX=max(8.0,1.15*float(np.percentile(steps,99))) if steps else 15.0      # px per frame a larva actually moves
LK=[]
for k in range(NID):
    ls=[plen(X0[k,f]) for f in range(N) if S[k,f]>0.6 and not np.isnan(X0[k,f]).any() and rad(X0[k,f,1])<R-15]
    if len(ls)<20: ls=[plen(X0[o,f]) for o in range(NID) for f in range(N) if S[o,f]>0.6 and not np.isnan(X0[o,f]).any()]
    LK.append(float(np.median(ls)))
LMIN,LMAX=0.6,1.35
def plausible(k,q,cur,miss):
    """an added pose must be the larva's size, move no further than a larva can, and not jump outward into the wall (reflection)"""
    if np.isnan(q).any(): return False
    l=plen(q)
    if not (LMIN*LK[k]<=l<=LMAX*LK[k]): return False
    if np.linalg.norm(q[1]-cur[1])>VMAX*(miss+1): return False
    if rad(cur[1])>R-30 and rad(q[1])-rad(cur[1])>0.25*LK[k]+2.0*miss: return False   # outward jump = reflection in the wall
    return True
def candidate(k,f,gi,cur,miss):
    """1) an unused model prediction on the animal, else 2) the larva found in the image."""
    gate=min(18+10*miss,VMAX*(miss+1))
    oth=other_pose(k,f); used={detref[o,f] for o in range(NID)}
    best=None;bd=gate
    for j,d in enumerate(dets[f]):
        if j in used or d.get('junkspot'): continue
        if any(np.linalg.norm(d['body']-q[1])<15 or posed(d['pts'],q)<12 for q in oth): continue
        if not plausible(k,d['pts'],cur,miss): continue
        dist=np.linalg.norm(d['body']-cur[1])
        if dist<bd: bd=dist; best=('pred',j,d['pts'])
    if best: return best
    raw,lo=crops[(gi,f)]; raw=raw.astype(np.float32)
    if rad(cur[1])<R-15:   # open agar: global background works well
        ref=bg[lo[1]:lo[1]+raw.shape[0],lo[0]:lo[0]+raw.shape[1]]
    else:                  # wall zone: static wall structure must cancel, so use the same spot ~1-1.6 s earlier/later
        nb=[crops[(gi,f+o)][0] for o in (-40,-25,25,40) if (gi,f+o) in crops]
        if len(nb)<2: return None
        ref=np.median(np.stack(nb).astype(np.float32),0)
    sub=cv2.GaussianBlur(ref-raw,(0,0),1.0)
    good=[]
    for bl in find_blobs(sub,cur[1]-lo,rad=int(gate)+int(LK[k]),thr=14,minarea=int(amin)):
        if not (amin<=bl['area']<=amax): continue
        q=pose_from_blob(bl)
        if q is None: continue
        q=q+lo
        if any(np.linalg.norm(bl['cen']+lo-o[1])<30 or posed(q,o)<14 for o in oth): continue   # merged with the other larva
        if not plausible(k,q,cur,miss): continue
        if rad(cur[1])>R-30:   # in the wall: small steps only and no sudden swing of the body axis
            if np.linalg.norm(q[1]-cur[1])>0.5*LK[k]*(miss+1): continue
            a1=q[0]-q[2]; a0=cur[0]-cur[2]
            if np.linalg.norm(a1)>0 and np.linalg.norm(a0)>0 and abs(np.dot(a1,a0))/(np.linalg.norm(a1)*np.linalg.norm(a0))<np.cos(np.radians(50)): continue
        good.append(q)
    if not good: return None
    if rad(cur[1])>R-30: q=min(good,key=lambda q: rad(q[1]))      # at the wall the real larva is the innermost one; outer ones are reflections
    else: q=min(good,key=lambda q: np.linalg.norm(q[1]-cur[1]))
    return ('image',-1,align(q,cur))
def chain(k,gi,frames,start):
    out={}; cur=start; miss=0
    for f in frames:
        c=candidate(k,f,gi,cur,miss)
        if c is None:
            miss+=1
            if miss>8: break
            continue
        out[f]=c; cur=c[2] if c[0]=='image' else align(c[2],cur); miss=0
    return out
def interp_fill(k,a,b):
    """fill frames a+1..b-1 between two known poses; follows the rim near the wall, keeps the larva's size"""
    pa=X[k,a]; pb=align(X[k,b],pa); la,lb=plen(pa),plen(pb)
    wall=rad(pa[1])>R-60 and rad(pb[1])>R-60
    for f in range(a+1,b):
        w=(f-a)/(b-a)
        if wall:   # follow the rim (polar interpolation) instead of cutting across the dish
            ra=np.linalg.norm(pa-C,axis=1); rb=np.linalg.norm(pb-C,axis=1)
            ta=np.arctan2(pa[:,1]-C[1],pa[:,0]-C[0]); tb=np.arctan2(pb[:,1]-C[1],pb[:,0]-C[0])
            dtt=(tb-ta+np.pi)%(2*np.pi)-np.pi; r=(1-w)*ra+w*rb; t=ta+w*dtt
            q=np.c_[C[0]+r*np.cos(t),C[1]+r*np.sin(t)]
        else: q=(1-w)*pa+w*pb
        tl=(1-w)*la+w*lb; cl=plen(q)
        if cl>1e-3: q=q[1]+(q-q[1])*(tl/cl)          # keep body length = interpolated length of the two anchors
        X[k,f]=q; src[k,f]='interp'

# ---- larva crawling along the rim (faint in the wall): follow its HEAD SPOT before ever calling it "left" ----
def _ang(p): return float(np.arctan2(p[1]-C[1],p[0]-C[0]))
def _to_rim(p,h): th=_ang(h); rh=rad(h); d=(_ang(p)-th+np.pi)%(2*np.pi)-np.pi; return np.array([d*rh, rad(p)-rh])
def _from_rim(u,h): th=_ang(h); rh=rad(h); t=th+u[0]/rh; r=rh+u[1]; return np.array([C[0]+r*np.cos(t),C[1]+r*np.sin(t)])
def _pav(y):   # non-decreasing fit (larva keeps crawling forward; single bad detections are averaged out)
    out=[]
    for v in map(float,y):
        out.append([v,1.0,1])
        while len(out)>1 and out[-2][0]>out[-1][0]:
            v2,w2,n2=out.pop(); v1,w1,n1=out.pop(); out.append([(v1*w1+v2*w2)/(w1+w2),w1+w2,n1+n2])
    res=[]
    for v,w_,n in out: res+=[v]*n
    return np.array(res)
def _gray(f): return cv2.GaussianBlur(frame(f).astype(np.float32),(0,0),1.1) if f in jpg else None
rimlog=[]
def rim_fill(k,a,b):
    """Fill frames a+1..b-1 for a larva crawling along the rim. Returns True if it could be followed."""
    g=b-a
    if g<5: return False
    pa,pb=X[k,a],X[k,b]
    if np.isnan(pa).any() or np.isnan(pb).any(): return False
    # not during contacts: the head spot could belong to the other larva (Lena edits interactions herself)
    for f in range(a,b+1):
        if any(not np.isnan(X[o,f,1,0]) and min(np.linalg.norm(X[o,f,1]-pa[1]),np.linalg.norm(X[o,f,1]-pb[1]))<2.5*LK[k] for o in range(NID) if o!=k):
            rimlog.append((k,a+1,b-1,None,'skipped: other larva close')); return False
    rm=0.5*(rad(pa[1])+rad(pb[1])); dth=(_ang(pb[1])-_ang(pa[1])+np.pi)%(2*np.pi)-np.pi; arc=abs(dth)*rm
    if arc<0.5*LK[k] or arc/g>0.8*VMAX: return False            # stationary (interpolation is fine) or too far to have crawled
    sg=1.0 if dth>0 else -1.0
    lead=lambda p: p[0] if sg*_to_rim(p[0],p[1])[0]>=sg*_to_rim(p[2],p[1])[0] else p[2]   # the end in front = head when crawling
    ha,hb=lead(pa),lead(pb)
    # only for a larva inside the rim groove at both ends; on/over the outer lip it is climbing out of the dish
    if max(rad(pa[1]),rad(pb[1]))-R>42 or max(rad(ha),rad(hb))-R>48:
        rimlog.append((k,a+1,b-1,None,'on the outer lip: treated as leaving')); return False
    # body shape: the larva's own model predictions just before the gap (oriented head-first)
    tm=[]
    for f in range(a,max(a-40,-1),-1):
        if src[k,f]=='model' and not np.isnan(X[k,f]).any() and LMIN*LK[k]<=plen(X[k,f])<=LMAX*LK[k] and np.linalg.norm(X[k,f][0]-X[k,f][2])>=0.8*plen(X[k,f]):   # straight, crawling pose only
            q=X[k,f] if sg*_to_rim(X[k,f][0],X[k,f][1])[0]>=sg*_to_rim(X[k,f][2],X[k,f][1])[0] else X[k,f][::-1]
            tm.append([_to_rim(q[i],q[0]) for i in range(3)])
            if len(tm)==3: break
    if not tm: return False
    tmpl=np.mean(tm,axis=0)
    rh_lo,rh_hi=min(rad(ha),rad(hb))-3,max(rad(ha),rad(hb))+3
    oth=lambda f: [X[o,f] for o in range(NID) if o!=k and not np.isnan(X[o,f,1,0])]
    obs={}; prev=ha; prevf=a
    def lin(f):
        w=(f-a)/g; t=_ang(ha)+w*((_ang(hb)-_ang(ha)+np.pi)%(2*np.pi)-np.pi); r=(1-w)*rad(ha)+w*rad(hb)
        return np.array([C[0]+r*np.cos(t),C[1]+r*np.sin(t)])
    for f in range(a+1,b):
        ex=lin(f)
        pred=prev+(lin(f)-lin(prevf)) if prevf>a else ex      # where the head should be next, from its last sighting
        gf=_gray(f); refs=[_gray(f+o) for o in (-50,-35,35,50)]; refs=[x for x in refs if x is not None]
        if gf is None or len(refs)<2: continue
        dd=cv2.GaussianBlur(np.median(np.stack(refs),0)-gf,(0,0),0.5)
        best=None
        for bl in find_blobs(dd,pred,rad=int(min(30,0.5*arc+LK[k])),thr=10,minarea=8):
            c=bl['cen']
            if not (rh_lo<=rad(c)<=rh_hi) or bl['area']>0.5*Amed: continue
            if any(np.linalg.norm(c-q[1])<1.2*LK[k] for q in oth(f)): continue
            dpr=np.linalg.norm(c-pred)
            if dpr>VMAX*(f-prevf): continue                     # cannot have moved that far
            if best is None or dpr<best[0]: best=(dpr,c)        # nearest to where the head should be
        if best is not None: obs[f]=best[1]; prev=best[1]; prevf=f; continue
        # paused larva: not visible in the movement image -> darkest NEW spot (not there 40 frames earlier) in the head band
        old=_gray(f-40)
        if old is None: continue
        rr_=14; ex=pred; x0,y0=int(ex[0])-rr_,int(ex[1])-rr_
        if x0<0 or y0<0 or y0+2*rr_+1>gf.shape[0] or x0+2*rr_+1>gf.shape[1]: continue
        win=gf[y0:y0+2*rr_+1,x0:x0+2*rr_+1]; yy_,xx_=np.mgrid[y0:y0+2*rr_+1,x0:x0+2*rr_+1]; RRw=np.hypot(xx_-C[0],yy_-C[1])
        m=(np.hypot(xx_-ex[0],yy_-ex[1])<=rr_)&(RRw>=rh_lo)&(RRw<=rh_hi)
        if m.sum()==0: continue
        w2=np.where(m,win,1e9); iy,ix=np.unravel_index(np.argmin(w2),w2.shape); q=np.array([x0+ix,y0+iy],float)
        contrast=float(np.median(win[m])-w2[iy,ix]); newdark=float(old[y0+iy-1:y0+iy+2,x0+ix-1:x0+ix+2].mean()-gf[y0+iy-1:y0+iy+2,x0+ix-1:x0+ix+2].mean())
        if contrast>=18 and newdark>=10 and np.linalg.norm(q-pred)<=VMAX*(f-prevf) and not any(np.linalg.norm(q-o[1])<1.2*LK[k] for o in oth(f)): obs[f]=q; prev=q; prevf=f
    frac=len(obs)/(g-1)
    if frac<0.3:
        rimlog.append((k,a+1,b-1,round(frac,2),'not enough evidence')); return False
    fr=[a]+sorted(obs)+[b]; pts=[ha]+[obs[f] for f in sorted(obs)]+[hb]
    th=np.unwrap([_ang(p) for p in pts]); rr=np.array([rad(p) for p in pts])
    allf=np.arange(a,b+1); thi=np.interp(allf,fr,th); rri=np.interp(allf,fr,rr)
    ths=sg*_pav(sg*thi); ths[0]=thi[0]; ths[-1]=thi[-1]
    for i in range(1,len(ths)):                                 # cap per-frame movement along the rim
        mx=VMAX/max(rm,1.0)
        if abs(ths[i]-ths[i-1])>mx: ths[i]=ths[i-1]+np.sign(ths[i]-ths[i-1])*mx
    from scipy.ndimage import uniform_filter1d
    rri=uniform_filter1d(rri,3,mode='nearest')
    for f,t,r in zip(allf,ths,rri):
        if a<f<b:
            h=np.array([C[0]+r*np.cos(t),C[1]+r*np.sin(t)]); X[k,f]=np.array([_from_rim(tmpl[i],h) for i in range(3)]); src[k,f]='rim'
    rimlog.append((k,a+1,b-1,round(frac,2),'filled'))
    return True

def visible_on_path(k,a,b,u0,u1):
    """For a long gap: is a larva actually visible where an interpolation would put it on the open agar?
       Returns None if the path is (almost) all in the wall (can't tell), else the fraction of checked frames with a larva there."""
    pa=X[k,a]; pb=align(X[k,b],pa); n_ag=0; n_vis=0
    for f in range(u0,u1+1,max(1,(u1-u0)//12)):
        w=(f-a)/(b-a); q=(1-w)*pa[1]+w*pb[1]
        if rad(q)>=R-15 or f not in jpg: continue
        n_ag+=1
        dd=cv2.GaussianBlur(bg-frame(f).astype(np.float32),(0,0),1.0)
        if any(amin<=bl['area']<=amax for bl in find_blobs(dd,q,rad=int(1.2*LK[k]),thr=14,minarea=int(amin))): n_vis+=1
    if n_ag<3: return None
    return n_vis/n_ag
left=np.zeros((NID,N),bool); wallseen=np.zeros((NID,N),bool)
for gi,(k,s,e,interior) in enumerate(gaps):
    fw=chain(k,gi,range(s,e+1),X0[k,s-1])
    bw=chain(k,gi,range(e,s-1,-1),X0[k,e+1]) if interior else {}
    for f in range(s,e+1):
        c=None
        if f in fw and f in bw: c=fw[f] if (f-s)<=(e-f) else bw[f]
        else: c=fw.get(f) or bw.get(f)
        if c is None: continue
        typ,j,q=c
        if typ=='pred': X[k,f]=dets[f][j]['pts']; src[k,f]='model'; detref[k,f]=j
        else: X[k,f]=q; src[k,f]='image'
    # remaining holes in this gap
    ok=~np.isnan(X[k,:,1,0])
    for a0,b0 in runs(~ok[s:e+1]):
        u0,u1=s+a0,s+b0; a=u0-1; b=u1+1 if u1<N-1 and ok[u1+1] else None
        L=u1-u0+1
        if (b is None or L>25) and rad(X[k,a,1])>R+25:
            # before calling it "left": can the larva be followed crawling along the rim to where it reappears? then it never left the dish
            if b is not None and rim_fill(k,a,b): continue
            left[k,u0:u1+1]=True; continue
        if b is None and L>25:   # vanished for good and not findable in the image for >1 s: it has left
            left[k,u0:u1+1]=True; continue
        if b is None:   # brief disappearance right at the end of the video: hold last pose
            for f in range(u0,u1+1): X[k,f]=X[k,a]; src[k,f]='interp'
            continue
        if L>25:
            vis=visible_on_path(k,a,b,u0,u1)
            if vis is not None and vis<0.3:      # nothing there on the agar where it would have to be -> it went into the wall / out
                if rim_fill(k,a,b): continue
                left[k,u0:u1+1]=True; continue
        interp_fill(k,a,b)
# a larva that left only counts as back once it is on the agar again
for k in range(NID):
    for s,e in runs(left[k]):
        nxt=e+1
        while nxt<N and not left[k,nxt]: nxt+=1
        seg=range(e+1,nxt)
        if len(seg) and not any(not np.isnan(X[k,f,1,0]) and rad(X[k,f,1])<R-5 for f in seg):
            for f in seg: X[k,f]=np.nan; src[k,f]=''; detref[k,f]=-1; left[k,f]=True

# ---- post-check: no added frame may jump or be the wrong size; offending ones are re-interpolated ----
def postcheck(k):
    for it in range(20):
        ok=~np.isnan(X[k,:,1,0]); bad=[]
        for f in np.where(src[k]=='image')[0]:
            l=plen(X[k,f])
            nb=[g for g in (f-1,f+1) if 0<=g<N and ok[g]]
            if not (LMIN*LK[k]<=l<=LMAX*LK[k]) or any(np.linalg.norm(X[k,f,1]-X[k,g,1])>VMAX for g in nb): bad.append(f)
        if not bad: return it
        for f in bad: X[k,f]=np.nan; src[k,f]=''
        ok=~np.isnan(X[k,:,1,0])
        for s0,e0 in runs(~ok):
            if s0==0 or e0==N-1 or left[k,s0:e0+1].any(): continue
            interp_fill(k,s0-1,e0+1)
    return 20
pc=[postcheck(k) for k in range(NID)]

# ---- head/tail of ADDED instances only: larvae crawl head-first, so use sustained movement over many frames ----
def orient_fills(Xk, fill, Lm, W=6, lam=150.0):
    n=len(Xk); ok=~np.isnan(Xk[:,:,0]).any(1); body=Xk[:,1]; U=np.zeros((n,2)); moving=np.zeros(n,bool)
    for f in np.where(ok&fill)[0]:
        a,b=f-W,f+W
        if a<0 or b>=n or not (ok[a] and ok[b]): continue
        v1=body[f]-body[a]; v2=body[b]-body[f]; n1=np.linalg.norm(v1); n2=np.linalg.norm(v2)
        if n1<0.15*Lm or n2<0.15*Lm: continue                      # not clearly moving on both sides
        if np.dot(v1,v2)/(n1*n2)<0.5: continue                       # direction not sustained (turning/wiggling)
        vv=body[b]-body[a]; ax=Xk[f,0]-Xk[f,2]; na=np.linalg.norm(ax)
        if na<1: continue
        c=np.dot(vv,ax)/(np.linalg.norm(vv)*na); U[f,0]=lam*max(0,-c); U[f,1]=lam*max(0,c); moving[f]=True
    U[ok&~fill,1]=1e9                                                # model predictions / Lena's labels can never be flipped
    idx=np.where(ok)[0]; K=len(idx)
    if K==0: return np.zeros(n,bool),moving
    cost=np.zeros((K,2)); bp=np.zeros((K,2),int); cost[0]=U[idx[0]]
    for i in range(1,K):
        f0,f1=idx[i-1],idx[i]; p,q=Xk[f0],Xk[f1]
        same=np.linalg.norm(q[0]-p[0])+np.linalg.norm(q[2]-p[2]); swap=np.linalg.norm(q[0]-p[2])+np.linalg.norm(q[2]-p[0])
        g=f1-f0; sc=(1.0 if g<=15 else 0.0)/max(1,np.sqrt(g)); T=np.array([[same,swap],[swap,same]])*sc
        for s_ in (0,1):
            c=cost[i-1]+T[:,s_]; bp[i,s_]=np.argmin(c); cost[i,s_]=c.min()+U[f1,s_]
    st=np.zeros(K,int); st[-1]=np.argmin(cost[-1])
    for i in range(K-1,0,-1): st[i-1]=bp[i,st[i]]
    fl=np.zeros(n,bool); fl[idx]=st.astype(bool); return fl,moving
lens=[np.linalg.norm(X[k,f,0]-X[k,f,1])+np.linalg.norm(X[k,f,1]-X[k,f,2]) for k in range(NID) for f in range(N) if src[k,f]=='model' and not np.isnan(X[k,f]).any()]
Lm=float(np.median(lens)); orient_stats=[]
for k in range(NID):
    fill=(src[k]=='image')|(src[k]=='interp')
    def agree(Xk,moving):
        ok=[f for f in np.where(moving)[0]]; good=0
        for f in ok:
            vv=Xk[f+6,1]-Xk[f-6,1]; ax=Xk[f,0]-Xk[f,2]; good+=np.dot(vv,ax)>0
        return good,len(ok)
    fl,moving=orient_fills(X[k],fill,Lm)
    before=agree(X[k],moving)
    assert not (fl & ~fill).any()
    X[k,fl]=X[k,fl][:,::-1]
    after=agree(X[k],moving)
    orient_stats.append((k,int(fl.sum()),before,after))
contact=np.zeros(N,bool)
if NID==2: contact=np.nan_to_num(np.linalg.norm(X[0,:,1]-X[1,:,1],axis=1),nan=999)<45
pickle.dump(dict(X=X,src=src,detref=detref,left=left,contact=contact,first=first,dets=dets,OT=OT,U=U,C=C,R=R),open(f'/home/claude/oct13/{v}_fix3.pkl','wb'))
from collections import Counter
print("   rim-crawl checks:",rimlog)
print(f"== {v}  (larva blob area ~{Amed:.0f}px, body length ~{Lm:.0f}px, max step {VMAX:.1f}px/frame, larva lengths {[round(x) for x in LK]})")
for k,nf,b,a in orient_stats: print(f"   larva {k}: added instances re-oriented {nf}; moving added frames head-first: before {b[0]}/{b[1]}, after {a[0]}/{a[1]}")
for k in range(NID):
    c=Counter(src[k].tolist()); lr=runs(left[k])
    print(f"   larva {k}: model {c['model']} | user {c['user']} | found in image {c['image']} | interpolated {c['interp']} | left-dish frames {left[k].sum()} {lr} | other empty {(~left[k] & (src[k]=='')).sum() - first[k]}")
print("   contact bouts:",runs(contact))
