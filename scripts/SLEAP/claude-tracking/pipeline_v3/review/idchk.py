# idchk.py VID : contact bouts with real overlap (min body distance) - those need a look for identity
import sys,pickle,numpy as np
v=sys.argv[1]; pk=sys.argv[2] if len(sys.argv)>2 else 'fix3'
d=pickle.load(open(f'/home/claude/oct13/{v}_{pk}.pkl','rb')); X=d['X']; N=X.shape[1]; src=d['src']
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
dd=np.linalg.norm(X[0,:,1]-X[1,:,1],axis=1)
# min distance between any nodes
nd=np.nanmin(np.linalg.norm(X[0][:,:,None,:]-X[1][:,None,:,:],axis=3).reshape(N,-1),1)
out=[]
for s,e in merge(runs(d['contact']),10):
    nfill=int(np.isin(src[:,s:e+1],['image','interp','rim']).sum())
    out.append((s,e,int(np.nanmin(dd[s:e+1])),int(np.nanmin(nd[s:e+1])),nfill))
close=[o for o in out if o[2]<25 or o[3]<8 or o[4]>0]
print(f' contacts {len(out)}; overlapping/filled (s,e,minbody,minnode,nfill): {close}')
