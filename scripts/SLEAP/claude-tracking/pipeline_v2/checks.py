import sys,pickle,numpy as np; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
pass
for k in (0,1):
    added=np.array([s not in ('','model') for s in SRC[k]])
    has=~np.isnan(X[k,:,1,0])
    L=np.linalg.norm(X[k,:,0]-X[k,:,1],axis=2 if X.ndim>3 else 1) if False else np.linalg.norm(X[k,:,0]-X[k,:,1],axis=1)+np.linalg.norm(X[k,:,1]-X[k,:,2],axis=1)
    big=np.where(added&(L>1.3*LREF[k]))[0]; small=np.where(added&(L<0.6*LREF[k]))[0]
    step=np.linalg.norm(np.diff(X[k,:,1],axis=0),axis=1)
    jumps=[(f,round(step[f],1),SRC[k][f],SRC[k][f+1]) for f in range(N-1) if has[f] and has[f+1] and step[f]>12 and (added[f] or added[f+1])]
    # head-first among moving added frames
    hf=[];
    for f in np.where(added)[0]:
        if f<4 or f>3595 or not (has[f-4] and has[f+4]): continue
        v=X[k,f+4,1]-X[k,f-4,1]
        if np.linalg.norm(v)<6: continue
        a=X[k,f,0]-X[k,f,2]; hf.append(v@a>0)
    print(f'larva {k}: added {added.sum()}  oversize {len(big)}  undersize {len(small)}  body jumps>12px {len(jumps)}  head-first moving {np.mean(hf):.3f} of {len(hf)}')
    print('   jumps:',jumps[:30])
