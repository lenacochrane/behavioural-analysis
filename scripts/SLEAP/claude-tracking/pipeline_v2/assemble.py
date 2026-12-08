import sys,pickle,numpy as np; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
B2=pickle.load(open(WD+'/build2.pkl','rb'))
O=pickle.load(open(WD+'/oriented.pkl','rb'))
OVR=pickle.load(open(WD+'/overrides.pkl','rb')) if __import__('os').path.exists(WD+'/overrides.pkl') else {}
X=np.full((2,N,3,2),np.nan); SRC=np.full((2,N),'',dtype=object); MOD=np.full((2,N),-1)
for k in (0,1):
    for f,q in O[k].items():
        X[k,f]=q; r=B2[k][f]
        SRC[k,f]='model' if r['kind']=='model' else r['kind']
        if r['kind']=='model': MOD[k,f]=r['model']
        elif r.get('replace'): SRC[k,f]=r['kind']+'*'      # replaced a collapsed/off model prediction
    fs=sorted(O[k])
    for a,b in zip(fs[:-1],fs[1:]):
        if 1<b-a<=12:
            for f in range(a+1,b):
                t=(f-a)/(b-a); X[k,f]=(1-t)*X[k,a]+t*X[k,b]; SRC[k,f]='interp'
# manual overrides: {(k,f): pose or None}
for (k,f),v in OVR.items():
    if v is None: X[k,f]=np.nan; SRC[k,f]=''
    else: X[k,f]=v; SRC[k,f]='manual'
pickle.dump(dict(X=X,SRC=SRC,MOD=MOD),open(WD+'/final.pkl','wb'))
for k in (0,1):
    s=SRC[k]; print(k,{v:int((s==v).sum()) for v in set(s.tolist())})
