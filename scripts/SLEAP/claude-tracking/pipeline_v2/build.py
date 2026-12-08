import sys,pickle,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from vit import G
from trk import M, Obj
from pose import midline, pose_from_midline, FRAC
A=pickle.load(open(WD+'/pred2group.pkl','rb'))
P=pickle.load(open(WD+'/paths.pkl','rb'))
PS=pickle.load(open(WD+'/poses1.pkl','rb'))
pass
OVR=pickle.load(open(WD+'/overrides.pkl','rb')) if __import__('os').path.exists(WD+'/overrides.pkl') else {}
def plen(p): return float(np.linalg.norm(p[0]-p[1])+np.linalg.norm(p[1]-p[2]))
def rad(p): return float(np.hypot(*(np.asarray(p)-C))-R)
def straight(c,a,L):
    a=a/np.linalg.norm(a); return np.array([c+a*L*FRAC, c, c-a*L*(1-FRAC)])
def mask_dist(o,pts):
    """distance (px) of each point to the mask"""
    m=o.m.astype(np.uint8); dt=cv2.distanceTransform(1-np.pad(m,40),cv2.DIST_L2,3)
    out=[]
    for p in pts:
        x,y=int(round(p[0]))-o.x0+40,int(round(p[1]))-o.y0+40
        out.append(float(dt[y,x]) if 0<=y<dt.shape[0] and 0<=x<dt.shape[1] else 99.0)
    return np.array(out)
def clip_to(o,ref_pose,r=7):
    """keep mask pixels within r px of the reference pose polyline"""
    m=np.zeros(o.m.shape,np.uint8)
    p=[(int(round(x-o.x0)),int(round(y-o.y0))) for x,y in ref_pose]
    for a,b in zip(p[:-1],p[1:]): cv2.line(m,a,b,1,2*r+1)
    return Obj(o.x0,o.y0,(o.m&(m>0)))
from common import diff as _diff, bg as _bg, frame as _frame
def on_larva_strict(f,pts):
    x0,y0=int(pts[:,0].min())-4,int(pts[:,1].min())-4; w=int(pts[:,0].max())-x0+5; h=int(pts[:,1].max())-y0+5
    dd=np.abs(_diff(f,x0,y0,w,h)); b=_bg(f,x0,y0,w,h); I=_frame(f,x0,y0,w,h)
    fg=cv2.dilate(((dd>6)|((b<25)&(I>13))).astype(np.uint8),np.ones((3,3),np.uint8))>0
    return int(sum(fg[int(round(p[1]))-y0,int(round(p[0]))-x0] for p in pts))
def bend(q):
    a=q[0]-q[1]; b=q[2]-q[1]; na,nb=np.linalg.norm(a),np.linalg.norm(b)
    if na<1e-6 or nb<1e-6: return 0.0
    return 180-np.degrees(np.arccos(np.clip(a@b/(na*nb),-1,1)))
def pca_pose(o,q):
    """in the wall: replace sharply bent / irregular skeleton poses by the straight principal-axis pose of the mask"""
    ys,xs=np.nonzero(o.m)
    if len(xs)<10: return None,None
    Pt=np.c_[xs+o.x0,ys+o.y0].astype(float); c=Pt.mean(0)
    u,s,vt=np.linalg.svd(Pt-c,full_matrices=False); ax=vt[0]; pr=(Pt-c)@ax
    lo,hi=np.percentile(pr,2),np.percentile(pr,98)
    a=3.0; h=c+ax*(hi-a); t=c+ax*(lo+a)
    if np.linalg.norm(h-q[0])+np.linalg.norm(t-q[2])>np.linalg.norm(t-q[0])+np.linalg.norm(h-q[2]): h,t=t,h
    b=h+(t-h)*FRAC
    return np.array([h,b,t]),float(np.linalg.norm(h-t))
def build(k):
    Lr=LREF[k]; path=P['p%d'%k]
    pj={f:j for f,j,s in path if j is not None}
    rec={}
    for f,j in sorted(pj.items()):
        g=G[f][j]; o=g['obj']
        # model prediction on this group?
        mod=None
        for jj,d in enumerate(M.get(f,[])):
            if A[(f,jj)]==j:
                if mod is None or d['score']>M[f][mod]['score']: mod=jj
        r=dict(j=j,area=g['area'],c=g['c'])
        if mod is not None:
            d=M[f][mod]; Lm=plen(d['pts']); md=mask_dist(o,d['pts'])
            r['model']=mod; r['Lm']=Lm; r['md']=md
            collapsed = Lm<0.45*Lr and rad(d['pts'][1])>-14     # degenerate (dot-like) prediction at the rim
            offmask = (md>6).sum()>=3          # all three nodes clearly off the larva
            if not offmask and not collapsed:
                r['kind']='model'; r['pose']=d['pts'].copy(); rec[f]=r; continue
            r['replace']=True; r['why']='collapsed' if collapsed else 'off'
        # mask pose
        if f in PS[k]:
            q=PS[k][f]['pose']; L=PS[k][f]['L']
        else: q=None; L=0
        r['Lmask']=L
        oc=PS[k][f]['obj'] if f in PS[k] else o
        if q is not None and rad(q[1])>-16:
            q2,L2=pca_pose(oc,q)
            if q2 is not None: q,L=q2,L2
        r['Lmask']=L
        if q is not None and 0.4*Lr<=L<=1.3*Lr: r['kind']='mask'; r['pose']=q
        else: r['kind']='weak' if L<0.4*Lr else 'long'; r['pose']=q
        rec[f]=r
    # second pass: fix long and weak using neighbours
    fs=sorted(rec)
    strong=[f for f in fs if rec[f]['kind'] in ('model','mask') and plen(rec[f]['pose'])>=0.6*Lr]
    sarr=np.array(strong)
    def nearest_strong(f,maxd=60):
        if len(sarr)==0: return None
        i=np.searchsorted(sarr,f); cands=[sarr[x] for x in (i-1,i) if 0<=x<len(sarr)]
        cands=[c for c in cands if abs(c-f)<=maxd]
        return min(cands,key=lambda c:abs(c-f)) if cands else None
    for f in fs:
        r=rec[f]
        if r['kind']=='long':
            ns=nearest_strong(f,10)
            if ns is not None:
                o=G[f][r['j']]['obj']; ref=rec[ns]['pose']
                # shift reference by centroid displacement then clip
                o2=clip_to(o,ref+(r['c']-rec[ns]['c'])*0.0,8)
                ml=midline(o2.m)
                if ml is not None:
                    q,L=pose_from_midline(ml+[o2.x0,o2.y0],3.5)
                    if 0.4*Lr<=L<=1.3*Lr: r['kind']='clip'; r['pose']=q; r['Lmask']=L; continue
            r['kind']='weak'
        if r['kind']=='weak':
            o=PS[k][f]['obj'] if f in PS[k] else G[f][r['j']]['obj']; ys,xs=np.nonzero(o.m); Pt=np.c_[xs+o.x0,ys+o.y0].astype(float); c=Pt.mean(0)
            u,s,vt=np.linalg.svd(Pt-c,full_matrices=False); ax=vt[0]
            elong=(s[0]/(s[1]+1e-6)) if len(s)>1 else 1
            ns=nearest_strong(f,60)
            if not (elong>=2.5 and r['Lmask']>=0.3*Lr):
                if ns is not None: ax=rec[ns]['pose'][0]-rec[ns]['pose'][2]
                elif rad(c)>-12: v=c-C; ax=np.array([-v[1],v[0]])
            near=[plen(rec[g]['pose']) for g in strong if abs(g-f)<=60]
            Lt=float(np.clip(np.median(near) if near else 0.75*Lr,0.6*Lr,0.8*Lr))
            axn=ax/np.linalg.norm(ax); pr=(Pt-c)@axn; ext=float(pr.max()-pr.min())
            Lt=min(Lt,max(ext+4,0.45*Lr))
            r['pose']=straight(c,ax,Lt); r['kind']='template'
    return rec
if __name__=='__main__':
    out={k:build(k) for k in (0,1)}
    pickle.dump(out,open(WD+'/build.pkl','wb'))
    for k in (0,1):
        kinds={}
        for r in out[k].values(): kinds[r['kind']]=kinds.get(r['kind'],0)+1
        print(k,kinds,'replaced model preds:',sum(1 for r in out[k].values() if r.get('replace')))
