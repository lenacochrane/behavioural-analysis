import sys,pickle,numpy as np
def runs(m):
    o=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: o.append((s,i-1)); s=None
    if s is not None: o.append((s,len(m)-1))
    return o
for v in sys.argv[1:]:
    d=pickle.load(open(f'{v}_fix3.pkl','rb')); X=d['X']; C=d['C']; R=d['R']
    for k in range(2):
        rb=np.linalg.norm(X[k,:,1]-C,axis=1)-R
        rr=[(s,e) for s,e in runs(rb>46)]
        if rr: print(v[-4:],k,rr)
