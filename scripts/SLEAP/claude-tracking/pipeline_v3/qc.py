import sys,pickle,numpy as np
def runs(m):
    out=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: out.append((s,i-1)); s=None
    if s is not None: out.append((s,len(m)-1))
    return out
for v in sys.argv[1:]:
    d=pickle.load(open(f'{v}_fix3.pkl','rb')); X=d['X']; src=d['src']; C=d['C']; R=d['R']
    print('==',v)
    for k in range(2):
        L=np.nansum(np.linalg.norm(np.diff(X[k],axis=1),axis=2),1); L[np.isnan(X[k,:,1,0])]=np.nan
        rb=np.linalg.norm(X[k,:,1]-C,axis=1)-R
        st=np.linalg.norm(np.diff(X[k,:,1],axis=0),axis=1)
        med=np.nanmedian(L)
        short=runs((L<0.4*med)); 
        print(f' L{k} len med {med:.0f}; short(<40%) runs {[(s,e) for s,e in short][:20]} n={np.nansum(L<0.4*med)}')
        print(f'   beyond R+40 runs: {[(s,e) for s,e in runs(rb>40)][:20]}')
        big=np.where(st>25)[0]; print(f'   steps>25px at {big[:20].tolist()} {np.round(st[big[:20]]).tolist()}')
        long=np.where(L>1.8*med)[0]; print(f'   long(>180%) n={len(long)} {long[:15].tolist()}')
