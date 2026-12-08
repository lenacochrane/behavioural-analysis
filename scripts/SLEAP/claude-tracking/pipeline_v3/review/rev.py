# rev.py VID : compact summary of v1 result for review
import sys,pickle,numpy as np
from collections import Counter
v=sys.argv[1]; pk=sys.argv[2] if len(sys.argv)>2 else 'fix3'
d=pickle.load(open(f'/home/claude/oct13/{v}_{pk}.pkl','rb')); X=d['X']; src=d['src']; C=d['C']; R=d['R']; left=d['left']; N=X.shape[1]
def runs(m):
    o=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: o.append((s,i-1)); s=None
    if s is not None: o.append((s,len(m)-1))
    return o
def merge(rs,g):
    o=[]
    for s,e in rs:
        if o and s-o[-1][1]<=g: o[-1]=(o[-1][0],e)
        else: o.append((s,e))
    return o
print(f'== {v} N={N} R={R:.0f}')
for k in range(2):
    c=Counter(src[k].tolist()); ok=~np.isnan(X[k,:,1,0])
    rb=np.linalg.norm(X[k,:,1]-C,axis=1)-R; rmax=np.nanmax(np.linalg.norm(X[k]-C,axis=2),1)-R
    print(f' L{k}: '+', '.join(f'{a or "empty"} {b}' for a,b in c.most_common()))
    print(f'   left {runs(left[k])}  empty-not-left {[r for r in runs(~ok&~left[k])]}')
    fl=[(s,e,e-s+1) for s,e in runs(np.isin(src[k],['image','interp','rim']))]
    print(f'   fills n={len(fl)} long(>=5): {[f for f in fl if f[2]>=5]}')
    print(f'   body>R+46 (outside lip?): {merge(runs(rb>46),5)}')
    print(f'   any node>R+42 (on lip): {[r for r in merge(runs(rmax>42),10) if r[1]-r[0]>=2]}')
    st=np.linalg.norm(np.diff(X[k,:,1],axis=0),axis=1); big=np.where(st>25)[0]
    print(f'   steps>25: {[(int(f),int(st[f])) for f in big][:15]}')
    # stationary stretches (possible wall mark): body within 6 px of its position 100 frames earlier for >=150 frames
    B=X[k,:,1]; st=np.zeros(N,bool)
    for f in range(100,N): st[f]=np.linalg.norm(B[f]-B[f-100])<6
    print(f'   stationary>=150: {[(s-100,e) for s,e in runs(st) if e-s>=50]}')
print(' contacts',runs(d['contact']))
