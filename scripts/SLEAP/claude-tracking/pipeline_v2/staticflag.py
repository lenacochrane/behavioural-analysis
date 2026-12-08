import pickle,numpy as np
from cfg import *
G=pickle.load(open(WD+'/groups.pkl','rb'))
cs={f:np.array([g['c'] for g in G[f]]) if G[f] else np.zeros((0,2)) for f in range(N)}
def near(f,c,tol=4.0):
    if f<0 or f>=N or len(cs[f])==0: return False
    return np.min(np.linalg.norm(cs[f]-c,axis=1))<=tol
n=0
for f in range(N):
    for g in G[f]:
        c=g['c']; hits=0; tot=0
        for dt in (-150,-75,75,150):
            if 0<=f+dt<N:
                tot+=1; hits+=near(f+dt,c)
        g['static']= tot>=2 and hits>=min(3,tot)
        n+=g['static']
pickle.dump(G,open(WD+'/groups.pkl','wb'))
print('static groups',n)
