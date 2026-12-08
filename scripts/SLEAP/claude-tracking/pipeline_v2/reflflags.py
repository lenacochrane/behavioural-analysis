import pickle,numpy as np
from cfg import *
from bl import B
G=pickle.load(open(WD+'/groups.pkl','rb'))
def angr(g):
    o=g['obj']; ys,xs=np.nonzero(o.m); X=xs+o.x0-C[0]; Y=ys+o.y0-C[1]
    th=np.arctan2(Y,X); th0=np.arctan2(*(g['c']-C)[::-1])
    d=(th-th0+np.pi)%(2*np.pi)-np.pi; s=R*d
    return s.min(),s.max(),th0
for f in range(N):
    for g in G[f]:
        a,b,th=angr(g); g['arc']=(a,b); g['th']=th
        ar=np.array([B[f][i]['area'] for i in g['blobs']],float); ng=np.array([B[f][i]['neg'] for i in g['blobs']])
        g['neg']=float((ar*ng).sum()/ar.sum())
    for j,g in enumerate(G[f]):
        g['refl2']=False
        if not (-14<=g['rmed']<=50) or g['neg']>0.5: continue
        for i,h in enumerate(G[f]):
            if i==j or h['rmed']>g['rmed']-3 or h['rmed']<-40 or h['neg']<0.5: continue
            dth=((h['th']-g['th']+np.pi)%(2*np.pi)-np.pi)*R
            lo=max(g['arc'][0],h['arc'][0]+dth); hi=min(g['arc'][1],h['arc'][1]+dth)
            span=min(g['arc'][1]-g['arc'][0],h['arc'][1]-h['arc'][0])+1e-6
            if hi-lo>=0.3*span and 0.25<=h['area']/g['area']<=4:
                g['refl2']=True; break
pickle.dump(G,open(WD+'/groups.pkl','wb'))
print('reflection-flagged groups',sum(1 for f in G for g in G[f] if g['refl2']))
