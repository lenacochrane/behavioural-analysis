# pick.py VID v1pkl gfpkl out_suffix : per gap frame choose v1 fill vs genfill by image support + continuity
import sys,pickle,numpy as np,os
sys.path.insert(0,'/home/claude/rt/code')
from common import diff
v,p1,pg,suf=sys.argv[1:5]
A=pickle.load(open(p1,'rb')); G=pickle.load(open(pg,'rb'))
X1=A['X']; s1=A['src']; XG=G['X']
def support(f,p,thr=4.0):
    if np.isnan(p).any(): return -1
    pts=np.concatenate([np.linspace(p[0],p[1],8),np.linspace(p[1],p[2],8)]); c=p[1].astype(int); x0,y0=c-50
    D=diff(f,x0,y0,100,100,s=1.2); ij=np.clip((pts-[x0,y0]).round().astype(int),0,99)
    return float((D[ij[:,1],ij[:,0]]>thr).mean())
def ang(p): d=p[0]-p[2]; return np.degrees(np.arctan2(d[1],d[0]))
def cont(p,q):
    if q is None or np.isnan(q).any() or np.isnan(p).any(): return 0
    da=abs((ang(p)-ang(q)+180)%360-180); da=min(da,180-da)
    return 0.01*da+0.02*np.linalg.norm(p[1]-q[1])
X=X1.copy(); src=s1.copy(); nch={0:0,1:0}; out=[]
for k,s,e in G['gaps']:
    for f in range(s,e+1):
        prev=X[k,f-1]
        c1=X1[k,f]; cg=XG[k,f]
        sc1=support(f,c1)-cont(c1,prev) if s1[k,f] in ('image','interp','rim') else -9
        scg=support(f,cg)-cont(cg,prev)
        if scg>sc1: X[k,f]=cg; src[k,f]='image' if G['SRC'][k,f]=='track' else 'interp'; nch[k]+=1
        out.append((k,f,round(sc1,2),round(scg,2)))
A2=dict(A); A2['X']=X; A2['src']=src
pickle.dump(A2,open(f'/home/claude/oct13/{v}_{suf}.pkl','wb'))
print('frames taken from genfill',nch,'of',sum(e-s+1 for k,s,e in G['gaps']))
