# sheet.py VID out [kind=fills|contacts]  one row per fill run (or contact bout), 8 tiles per row, tile 200px
import os,sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v=sys.argv[1]; out=sys.argv[2]; kind=sys.argv[3] if len(sys.argv)>3 else 'fills'
d=pickle.load(open(f'/home/claude/oct13/{v}_{os.environ.get('PK','fix3')}.pkl','rb')); X=d['X']; src=d['src']; C=d['C']; R=d['R']; N=X.shape[1]
def runs(m):
    o=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: o.append([s,i-1]); s=None
    if s is not None: o.append([s,len(m)-1])
    return o
def merge(rs,g):
    o=[]
    for s,e in rs:
        if o and s-o[-1][1]<=g: o[-1][1]=e
        else: o.append([s,e])
    return o
items=[]
if kind=='fills':
    for k in range(2):
        for s,e in merge(runs(np.array([str(x).startswith(('image','interp','rim','v2')) for x in src[k]])),6): items.append((k,s,e))
else:
    for s,e in merge(runs(d['contact']),20): items.append((-1,s,e))
items.sort(key=lambda x:x[1])
NT=8; hw=45; T=200
need={}
plan=[]
for k,s,e in items:
    a=max(0,s-2); b=min(N-1,e+2); fr=sorted(set(np.linspace(a,b,min(NT,b-a+1)).astype(int).tolist()))
    plan.append((k,s,e,fr))
    for f in fr: need[f]=None
cap=cv2.VideoCapture(P[v]['mp4']); cur=-1
for f in sorted(need):
    if f-cur>30 or f<cur: cap.set(cv2.CAP_PROP_POS_FRAMES,f); cur=f
    while cur<=f: ok,im=cap.read(); cur+=1
    need[f]=im
rows=[]
for k,s,e,fr in plan:
    kk=k if k>=0 else 0
    cen=np.nanmean(X[:,s:e+1,1].reshape(-1,2),0) if k<0 else np.nanmean(X[k,max(0,s-2):e+3,1],0)
    tl=[]
    for f in fr:
        c=(X[k,f,1] if k>=0 and not np.isnan(X[k,f,1,0]) else cen).astype(int)
        im=cv2.copyMakeBorder(need[f],hw,hw,hw,hw,cv2.BORDER_CONSTANT)
        t=im[c[1]:c[1]+2*hw,c[0]:c[0]+2*hw]; S=T/(2*hw); t=cv2.resize(t,(T,T),interpolation=cv2.INTER_CUBIC)
        g=cv2.cvtColor(t,cv2.COLOR_BGR2GRAY); lo,hi=np.percentile(g,1),np.percentile(g,99.5)
        t=cv2.cvtColor(np.clip((g-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
        x0,y0=c-hw
        for dr,col in [(0,(0,200,255)),(44,(255,200,0))]: cv2.circle(t,tuple(((C-[x0,y0])*S).astype(int)),int((R+dr)*S),col,1)
        for o in range(2):
            p=X[o,f]
            if np.isnan(p[1]).any(): continue
            col=(0,0,255) if o==kk else (255,80,0)
            if k<0: col=[(0,0,255),(255,80,0)][o]
            Q=((p-[x0,y0])*S).astype(int); cv2.polylines(t,[Q.reshape(-1,1,2)],False,col,1); cv2.circle(t,tuple(Q[0]),3,col,-1)
        lab=f"{f} {src[kk,f][:3]}" if k>=0 else f"{f}"
        cv2.putText(t,lab,(2,12),0,0.4,(0,0,255),1); tl.append(t)
    while len(tl)<NT: tl.append(np.zeros((T,T,3),np.uint8))
    r=cv2.hconcat(tl); cv2.putText(r,f"L{k} {s}-{e}" if k>=0 else f"contact {s}-{e}",(T*NT-150,T-6),0,0.45,(0,255,0),1); rows.append(r)
for i in range(0,len(rows),5):
    cv2.imwrite(f'{out}_{i//5}.png',cv2.vconcat(rows[i:i+5]))
print(len(rows),'rows', [f'L{k} {s}-{e}' for k,s,e in items])
