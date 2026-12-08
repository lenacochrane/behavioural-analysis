import sys, json, pickle, glob, numpy as np
sys.path.insert(0,'/home/claude/oct13'); from track2 import *
from collections import Counter
import sys; sys.path.insert(0,'/home/claude/oct13'); import arenaload; A=arenaload.load()
def runs(mask):
    out=[];s=None
    for k,m in enumerate(mask):
        if m and s is None: s=k
        if not m and s is not None: out.append((s,k-1)); s=None
    if s is not None: out.append((s,len(mask)-1))
    return out
for v in sys.argv[1:]:
    cx,cy,R=A[v]; C=np.array([cx,cy])
    dets=pickle.load(open(f'/home/claude/oct13/{v}_dets.pkl','rb'))
    from spots import find_spots
    js=[s for s in find_spots(dets) if s['fg']<12]
    for D in dets:
        for d in D: d['junkspot']=any(np.linalg.norm(d['body']-s['body'])<15 for s in js)
    import os
    if os.environ.get('JUNKHARD'):   # static wall mark with no foreground contrast: never a larva, drop it entirely (not even for continuation)
        nb=sum(len(D) for D in dets)
        for f in range(len(dets)): dets[f]=[d for d in dets[f] if d['user'] or not (d['junkspot'] and d.get('fg',99)<float(os.environ['JUNKHARD']))]
        print(v,'JUNKHARD dropped',nb-sum(len(D) for D in dets),'detections on static spots')
    print(v,"static debris spots:",[np.round(s['body']).tolist() for s in js])
    assign,fd=track(dets,nframes=len(dets),C=C,R=R); X,S,U,OT=to_arrays(fd,assign,nframes=len(dets))
    print("=====",v,"dets",sum(len(d) for d in dets),"after junk filter",sum(len(d) for d in fd),"assigned",(assign>=0).sum())
    for k in range(2):
        ok=~np.isnan(X[k,:,1,0]); print(" id",k,"frames",ok.sum(),"first",np.argmax(ok),"last",3599-np.argmax(ok[::-1]),"orig",Counter(OT[k][ok]).most_common(4))
    dd=np.linalg.norm(X[0,:,1]-X[1,:,1],axis=1); print(" close(<35) runs:",runs(np.nan_to_num(dd,nan=999)<35))
    pickle.dump(dict(X=X,S=S,U=U,OT=OT,assign=assign,C=C,R=R,dets=fd),open(f'/home/claude/oct13/{v}_trk.pkl','wb'))
    if v=='td15':
        # compare with Lena's user labels
        agree=dis=0
        for f in range(len(dets)):
            for k in range(2):
                if U[k,f]: 
                    print("  user frame",f,"my id",k,"her track",OT[k,f])
