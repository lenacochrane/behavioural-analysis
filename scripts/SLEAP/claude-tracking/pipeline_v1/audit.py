import sys, pickle, numpy as np
from collections import Counter
sys.path.insert(0,'/home/claude/oct13'); from paths import P
import sleap_io as sio
def posed(p,q): return min(np.nanmean(np.linalg.norm(p-q,axis=1)),np.nanmean(np.linalg.norm(p-q[::-1],axis=1)))
for v in sys.argv[1:]:
    d=pickle.load(open(f'/home/claude/oct13/{v}_fix3.pkl','rb')); X=d['X']; detref=d['detref']; dets=d['dets']; left=d['left']; C=d['C']; R=d['R']
    L=sio.load_slp(P[v]['slp'],open_videos=False); total=sum(len(lf.instances) for lf in L.labeled_frames)
    cat=Counter(); suspicious=[]
    for f in range(len(dets)):
        used={detref[k,f] for k in range(X.shape[0])}
        for j,dd in enumerate(dets[f]):
            if j in used: continue
            if f==0: cat['frame 0 (brush)']+=1; continue
            if dd.get('junkspot'): cat['static debris']+=1; continue
            near=[k for k in range(X.shape[0]) if not np.isnan(X[k,f,1,0]) and (np.linalg.norm(X[k,f,1]-dd['body'])<25 or posed(X[k,f],dd['pts'])<15)]
            if near: cat['2nd detection on same larva']+=1; continue
            lk=[k for k in range(X.shape[0]) if left[k,f]]
            if lk and np.linalg.norm(dd['body']-C)>R-5: cat['larva after it left (in wall)']+=1; continue
            cat['other']+=1; suspicious.append((f,round(dd['score'],2),round(dd.get('fg',0),1),int(np.linalg.norm(dd['body']-C)-R),dd['otrack']))
    dups=total-sum(len(D) for D in dets)
    print(f"== {v}: original instances {total}; merged exact duplicates/outside dish {dups}; removed:",dict(cat))
    if suspicious: print("   'other' examples:",suspicious[:15])
