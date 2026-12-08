import sys,pickle,numpy as np; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from segfit2 import candidates
from vit import G
B2=pickle.load(open(WD+'/build.pkl','rb'))
PS=pickle.load(open(WD+'/poses1.pkl','rb'))
FR=0.53
def rad(p): return float(np.hypot(*(np.asarray(p)-C))-R)
def run(k):
    rec=B2[k]; fs=sorted(rec); Lr=LREF[k]
    cands={}
    for f in fs:
        r=rec[f]
        fixed = (r['kind']=='model' and not r.get('collapsed')) or (r['kind'] in ('mask','clip') and rad(r['pose'][1])<-16)
        if fixed:
            cands[f]=[(0.0,r['pose'][0],r['pose'][1],r['pose'][2],'fixed')]
        else:
            o=PS[k][f]['obj'] if f in PS[k] else G[f][r['j']]['obj']
            cs=candidates(f,o,Lr)
            if not cs: cands[f]=[(0.0,r['pose'][0],r['pose'][1],r['pose'][2],'fallback')]
            else: cands[f]=[(s,h,c,t,'fit') for s,h,c,t,L in cs]
    # DP
    cost={fs[0]:np.array([-10*c[0] for c in cands[fs[0]]])}; back={}
    for a,b in zip(fs[:-1],fs[1:]):
        g=b-a; ca=cands[a]; cb=cands[b]
        Ha=np.array([c[1] for c in ca]); Ba=np.array([c[2] for c in ca]); Ta=np.array([c[3] for c in ca])
        nb=np.zeros(len(cb)); bk=np.zeros(len(cb),int)
        for j,(s,h,bb,t,_) in enumerate(cb):
            d1=(np.linalg.norm(Ha-h,axis=1)+np.linalg.norm(Ta-t,axis=1))/2
            d2=(np.linalg.norm(Ha-t,axis=1)+np.linalg.norm(Ta-h,axis=1))/2
            disp=np.minimum(d1,d2)*0.67+np.linalg.norm(Ba-bb,axis=1)*0.33
            tc=cost[a]+0.4*np.maximum(0,disp-1.0*g)
            i=int(np.argmin(tc)); nb[j]=tc[i]-10*s; bk[j]=i
        cost[b]=nb; back[b]=bk
    j=int(np.argmin(cost[fs[-1]])); out={}
    for f in reversed(fs):
        out[f]=cands[f][j]
        if f in back: j=back[f][j]
    return out
if __name__=='__main__':
    res={}
    for k in (0,1):
        out=run(k); res[k]=out
        print(k,'fit frames',sum(1 for v in out.values() if v[4]=='fit'))
    pickle.dump(res,open(WD+'/fitdp.pkl','wb'))
