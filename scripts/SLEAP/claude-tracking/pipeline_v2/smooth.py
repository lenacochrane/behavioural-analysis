import sys,pickle,numpy as np; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
pass
Y=X.copy()
for k in (0,1):
    for f in range(N):
        s=SRC[k,f]
        if s in ('','model','manual'): continue
        if np.hypot(*(X[k,f,1]-C))-R<-16: continue          # only smooth in the wall zone
        win=[g for g in range(f-3,f+4) if 0<=g<N and SRC[k,g] not in ('','model') and not np.isnan(X[k,g,1,0])]
        if len(win)<4: continue
        P=np.stack([X[k,g] for g in win])
        Y[k,f]=np.median(P,0)
d['X']=Y; pickle.dump(d,open(WD+'/final.pkl','wb')); print('smoothed')
