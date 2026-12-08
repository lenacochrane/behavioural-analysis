import pickle,numpy as np
from cfg import *
from contrast import pose_contrast
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
nd=0; ni=0
for k in (0,1):
    for f in range(N):
        if SRC[k,f]=='gapfit' and pose_contrast(f,X[k,f])<2.3: X[k,f]=np.nan; SRC[k,f]=''; nd+=1
    # gapinterp frames must now lie between two real frames no more than 6 apart, otherwise drop
    for f in range(N):
        if SRC[k,f]!='gapinterp': continue
        lo=[g for g in range(f-1,max(-1,f-8),-1) if SRC[k,g] not in ('','gapinterp')]
        hi=[g for g in range(f+1,min(N,f+8)) if SRC[k,g] not in ('','gapinterp')]
        if not lo or not hi: X[k,f]=np.nan; SRC[k,f]=''; nd+=1
    # re-interpolate short holes (<=5) between real frames
    has=np.array([SRC[k,f] not in ('',) for f in range(N)])
    fs=np.where(has)[0]
    for a,b in zip(fs[:-1],fs[1:]):
        if 1<b-a<=6:
            qa,qb=X[k,a],X[k,b]
            if np.linalg.norm(qb[0]-qa[0])>np.linalg.norm(qb[2]-qa[0]): qb=qb[::-1]
            for f in range(a+1,b):
                t=(f-a)/(b-a); X[k,f]=(1-t)*qa+t*qb; SRC[k,f]='gapinterp'; ni+=1
pickle.dump(d,open(WD+'/final.pkl','wb'))
print('dropped',nd,'re-interpolated',ni)
