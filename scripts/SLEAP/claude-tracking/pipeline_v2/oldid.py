import pickle,numpy as np
from cfg import *
M=pickle.load(open(WD+'/model.pkl','rb'))
d=pickle.load(open(f'/home/claude/oct13/{VID}_fix3.pkl','rb')); X,src=d['X'],d['src']
ID={}
for k in (0,1):
    for f in range(min(N,X.shape[1])):
        if src[k,f]!='model': continue
        for j,dd in enumerate(M.get(f,[])):
            if np.allclose(dd['pts'],X[k,f],atol=0.01): ID[(f,j)]=k; break
pickle.dump(ID,open(WD+'/oldid.pkl','wb')); print('old identities for',len(ID),'predictions',{k:sum(1 for v in ID.values() if v==k) for k in (0,1)})
