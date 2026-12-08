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
    print('==',v,'R',round(R))
    for k in range(X.shape[0]):
        r=np.linalg.norm(X[k,:,:,:]-C,axis=2)-R  # N,3
        rb=r[:,1]; rmax=np.nanmax(r,1)
        print(f' L{k}: body rad-R max {np.nanmax(rb):.0f}; frames any node >R-10: {(rmax>-10).sum()}; >R+10: {(rmax>10).sum()}; empty {np.isnan(rb).sum()}')
        print('   near-wall runs (any node > R-10):',[(s,e) for s,e in runs(rmax>-10) if e-s>=0][:30])
        for s,e in runs(np.isnan(rb)): print('   empty',s,e)
        for kind in ['image','interp','rim']:
            rr=runs(src[k]==kind)
            if rr: print(f'   {kind}:',rr[:40], 'n',len(rr))
