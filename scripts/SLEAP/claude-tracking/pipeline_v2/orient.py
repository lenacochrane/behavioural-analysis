import sys,pickle,numpy as np; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from build import *
from pose import midline, pose_from_midline
B2=pickle.load(open(WD+'/build2.pkl','rb'))
def alt_poses(k,f,r):
    """returns (pose_as_is, pose_flipped)"""
    q=r['pose']
    if r['kind'] in ('mask','clip'):
        if r['kind']=='mask': ml=PS[k][f]['ml']
        else:
            ml=None
        if ml is not None:
            a,_=pose_from_midline(ml,3.5); b,_=pose_from_midline(ml[::-1],3.5)
            # make 'a' the one matching q
            if np.linalg.norm(a-q)>np.linalg.norm(b-q): a,b=b,a
            return a,b
    if r['kind']=='template':
        c=q[1]; return q, np.array([2*c-q[0],c,2*c-q[2]])
    if r['kind'] in ('fit','lip'):
        return q, q[::-1].copy()
    return q, q[::-1].copy()
WM=2.5
MFLIP={}
def orient(k,W=4.0):
    rec=B2[k]; fs=sorted(rec)
    alts={f:alt_poses(k,f,rec[f]) for f in fs}
    body={f:alts[f][0][1] for f in fs}
    # segments
    segs=[[fs[0]]]
    for a,b in zip(fs[:-1],fs[1:]):
        if b-a>12: segs.append([b])
        else: segs[-1].append(b)
    choice={}
    for seg in segs:
        n=len(seg); cost=np.zeros((n,2)); back=np.zeros((n,2),int)
        def unary(i):
            f=seg[i]; u=np.zeros(2)
            if rec[f]['kind']=='model': u[1]=1e9
            elif rec[f].get('replace') and 'model' in rec[f]:
                mh=M[f][rec[f]['model']]['pts'][0]
                for s_ in (0,1):
                    q=alts[f][s_]
                    if np.linalg.norm(q[0]-mh)>np.linalg.norm(q[2]-mh): u[s_]+=WM
            # motion: short and long windows, use the stronger sustained-motion evidence
            best=None
            for hw_,thr in ((6,5.0),(15,6.0)):
                lo=[g for g in seg if f-hw_<=g<f-1]; hi=[g for g in seg if f+1<g<=f+hw_]
                if not lo or not hi: continue
                v=np.mean([body[g] for g in hi],0)-np.mean([body[g] for g in lo],0)
                nv=np.linalg.norm(v)
                if nv<thr: continue
                a=alts[f][0][0]-alts[f][0][2]; na=np.linalg.norm(a)
                if na<1e-6: continue
                m=float(v@a/(nv*na)); w=W*min(1.0,(nv-thr+2)/10.0)
                if best is None or w>best[1]: best=(m,w)
            if best is not None:
                m,w=best; u[0]+=w*(1-m)/2; u[1]+=w*(1+m)/2
            return u
        # model frames that move clearly tail-first do not constrain the orientation of neighbouring added frames
        mflip=set()
        for i,f in enumerate(seg):
            if rec[f]['kind']!='model': continue
            lo=[g for g in seg if f-6<=g<f-1]; hi=[g for g in seg if f+1<g<=f+6]
            if not lo or not hi: continue
            v=np.mean([body[g] for g in hi],0)-np.mean([body[g] for g in lo],0)
            a=alts[f][0][0]-alts[f][0][2]
            if np.linalg.norm(v)>=10 and v@a<0: mflip.add(f)
        for f in seg:
            if rec[f]['kind']=='model' and rec[f].get('collapsed'): mflip.add(f)
        MFLIP[k]=mflip
        cost[0]=unary(0)
        for i in range(1,n):
            f0,f1=seg[i-1],seg[i]; u=unary(i)
            for s1 in (0,1):
                p1=alts[f1][s1]; best=None
                for s0 in (0,1):
                    p0=alts[f0][s0]
                    pc=0.5*(np.linalg.norm(p1[0]-p0[0])+np.linalg.norm(p1[2]-p0[2]))
                    if f0 in mflip or f1 in mflip:
                        q0=alts[f0][0]; pc=0.5*min(np.linalg.norm(p1[0]-q0[0])+np.linalg.norm(p1[2]-q0[2]),np.linalg.norm(p1[0]-q0[2])+np.linalg.norm(p1[2]-q0[0]))
                    c=cost[i-1,s0]+pc
                    if best is None or c<best[0]: best=(c,s0)
                cost[i,s1]=best[0]+u[s1]; back[i,s1]=best[1]
        s=int(np.argmin(cost[-1]))
        for i in range(n-1,-1,-1):
            choice[seg[i]]=s; s=back[i,s]
    out={}
    for f in fs:
        out[f]=alts[f][choice[f]]
    return out,segs
if __name__=='__main__':
    res={}
    for k in (0,1):
        o,segs=orient(k); res[k]=o
        print(k,'segments',len(segs),[(s[0],s[-1]) for s in segs][:20])
    pickle.dump(res,open(WD+'/oriented.pkl','wb'))
    pickle.dump(MFLIP,open(WD+'/mflip.pkl','wb'))
    print('model frames moving tail-first:',{k:len(v) for k,v in MFLIP.items()})
