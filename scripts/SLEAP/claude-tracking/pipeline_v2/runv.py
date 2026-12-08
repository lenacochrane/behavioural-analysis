import pickle,numpy as np
from cfg import *
from vit import *
M=pickle.load(open(WD+'/model.pkl','rb'))
A=pickle.load(open(WD+'/pred2group.pkl','rb'))
ID=pickle.load(open(WD+'/oldid.pkl','rb'))
anch={0:{},1:{}}
for (f,j),k in ID.items():
    g=A.get((f,j))
    if g is None or M[f][j]['score']<0.5: continue
    anch[k][(f,g)]=20.0
# a group anchored to both larvae (shouldn't happen) -> drop
both=set(anch[0])&set(anch[1])
for k in (0,1):
    for key in both: anch[k].pop(key,None)
p0,c0=run(0,N-1,anch[0],set(anch[1].keys()),start=None)
excl1={(f,j) for f,j,s in p0 if j is not None}
p1,c1=run(0,N-1,anch[1],excl1|set(),start=None)
pickle.dump(dict(p0=p0,p1=p1,anch0=anch[0],anch1=anch[1]),open(WD+'/paths.pkl','wb'))
def runs(p):
    out=[];prev=None
    for f,j,s in p:
        if s!=prev: out.append([s,f,f]); prev=s
        else: out[-1][2]=f
    return out
for k,p in ((0,p0),(1,p1)):
    r=runs(p); print('larva',k,'obs frames',sum(1 for x in p if x[1] is not None))
    print('  non-obs runs:',[(s,a,b) for s,a,b in r if s!='o'])
    on={(f,j) for f,j,s in p if j is not None}
    print('  anchors missed:',len(set(anch[k])-on),'of',len(anch[k]), sorted(set(anch[k])-on)[:20])
