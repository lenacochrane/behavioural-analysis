# fin.py VID [--drop "k:a-b,..."] [--note "k:a-b:text;..."]  -> writes proofread slp + review rows into /mnt/user-data/outputs/<root>/<folder>/
import sys,pickle,numpy as np,csv,os,subprocess,argparse,shutil
sys.path.insert(0,'/home/claude/oct13'); from paths import P
ap=argparse.ArgumentParser(); ap.add_argument('v'); ap.add_argument('--drop',default=''); ap.add_argument('--note',default=''); ap.add_argument('--cut',default=''); ap.add_argument('--unassign',default='')
a=ap.parse_args(); v=a.v
fn=f'/home/claude/oct13/{v}_fix3.pkl'
if not os.path.exists(fn+'.orig'): shutil.copy(fn,fn+'.orig')
d=pickle.load(open(fn+'.orig','rb')) if not os.environ.get('FINBASE') else pickle.load(open(f'/home/claude/oct13/{v}_'+os.environ['FINBASE']+'.pkl','rb')); X=d['X']; src=d['src']; C=d['C']; R=d['R']
def merge(rs,g):
    o=[]
    for s,e in rs:
        if o and s-o[-1][1]<=g: o[-1]=(o[-1][0],e)
        else: o.append((s,e))
    return o
def runs(m):
    o=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: o.append((s,i-1)); s=None
    if s is not None: o.append((s,len(m)-1))
    return o
dropped=[]
if a.drop:
    for tok in a.drop.split(','):
        k,r=tok.split(':'); s,e=map(int,r.split('-')); k=int(k)
        for f in range(s,e+1):
            if src[k,f] in ('image','interp','rim'): X[k,f]=np.nan; src[k,f]=''; d['detref'][k,f]=-1
        dropped.append((k,s,e))
cuts=[]
if a.cut:
    for tok in a.cut.split(','):
        k,r=tok.split(':'); s_,e_=map(int,r.split('-')); k=int(k)
        n=int((~np.isnan(X[k,s_:e_+1,1,0])).sum())
        X[k,s_:e_+1]=np.nan; src[k,s_:e_+1]=''; d['detref'][k,s_:e_+1]=-1; d['left'][k,s_:e_+1]=True; cuts.append((k,s_,e_,n))
unas=[]
if a.unassign:   # model poses NOT on this larva (wall mark / reflection / other larva): remove; the no-holes step re-interpolates them
    for tok in a.unassign.split(','):
        k,r=tok.split(':'); s_,e_=map(int,r.split('-')); k=int(k)
        X[k,s_:e_+1]=np.nan; src[k,s_:e_+1]=''; d['detref'][k,s_:e_+1]=-1; unas.append((k,s_,e_))
# ---- no holes: interpolate every gap that is not a leave (polar interpolation around the dish centre)
def pol(p): q=p-C; return np.arctan2(q[:,1],q[:,0]), np.hypot(q[:,0],q[:,1])
edgegaps=[]; nfilled=0
for k in range(X.shape[0]):
    gap=np.isnan(X[k,:,1,0])&~d['left'][k]
    for s_,e_ in runs(gap):
        if s_==0 or e_==X.shape[1]-1 or np.isnan(X[k,s_-1,1,0]) or np.isnan(X[k,e_+1,1,0]):
            edgegaps.append((k,s_,e_)); continue
        A=X[k,s_-1].copy(); B=X[k,e_+1].copy()
        if np.isnan(A).any() or np.isnan(B).any():
            A=np.where(np.isnan(A),A[1],A); B=np.where(np.isnan(B),B[1],B)
        if np.linalg.norm(A[0]-B[2])+np.linalg.norm(A[2]-B[0])<np.linalg.norm(A[0]-B[0])+np.linalg.norm(A[2]-B[2]): B=B[::-1]
        ta,ra=pol(A); tb,rb=pol(B); dt=(tb-ta+np.pi)%(2*np.pi)-np.pi
        n=e_-s_+2
        for i,f in enumerate(range(s_,e_+1),1):
            al=i/n; t=ta+al*dt; r=ra+al*(rb-ra)
            X[k,f]=np.stack([C[0]+r*np.cos(t),C[1]+r*np.sin(t)],1); src[k,f]='interp'; nfilled+=1
pickle.dump(d,open(fn,'wb'))
od=f"/mnt/user-data/outputs/{P[v]['root']}/{P[v]['folder']}"; os.makedirs(od,exist_ok=True)
print(subprocess.run(['python3','/home/claude/oct13/write3.py',v,od],capture_output=True,text=True).stdout.strip())
rows=pickle.load(open(f'/home/claude/oct13/{v}_rows.pkl','rb'))
for k,s,e in edgegaps: rows.append((v,s,e,f'track_{k}','EMPTY at start/end of video (cannot interpolate) - check'))
for k,s,e in unas: rows.append((v,s,e,f'track_{k}','model pose was not on this larva (wall mark/reflection/other larva) - removed and interpolated - check'))
for k,s,e in dropped: rows.append((v,s,e,f'track_{k}','doubtful added pose (contact/wall) replaced by an interpolated pose - check'))
for k in range(2):
    rr=np.linalg.norm(X[k,:,:,:]-C,axis=2).max(1)-R
    for s,e in merge([x for x in runs(rr>42) if x[1]-x[0]>=2],10):
        if True: rows.append((v,s,e,f'track_{k}','on the outer lip (model prediction kept) - check it did not go over the wall'))
    L=np.nansum(np.linalg.norm(np.diff(X[k],axis=1),axis=2),1); L[np.isnan(X[k,:,1,0])]=np.nan
    m=(L<10)&(src[k]=='model')
    for s,e in merge(runs(m),25):
        n=int(m[s:e+1].sum()); rows.append((v,s,e,f'track_{k}',f'{n} model predictions collapsed to <10 px (kept as is)'))
if a.note:
    for tok in a.note.split(';'):
        k,r,txt=tok.split(':',2); s,e=map(int,r.split('-')); rows.append((v,s,e,'both' if k=='b' else f'track_{k}',txt))
rows.sort(key=lambda r:(r[1],r[3]))
cf=f'{od}/proofread_review.csv'
old=[]
if os.path.exists(cf): old=[r for r in csv.reader(open(cf))][1:]; old=[r for r in old if r[0]!=v]
with open(cf,'w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['video','start','end','track','note'])
    for r in old+[list(map(str,r)) for r in rows]: w.writerow(r)
print(f'interpolated {nfilled} gap frames; edge gaps {edgegaps}'); print(f'{len(rows)} review rows; dropped {dropped}; cut (removed instances after leaving) {cuts}; unassigned {unas}')
