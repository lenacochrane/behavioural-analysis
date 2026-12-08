import sys,pickle,numpy as np; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
B2=pickle.load(open(WD+'/build.pkl','rb'))
FD=pickle.load(open(WD+'/fitdp.pkl','rb'))
for k in (0,1):
    for f,(s,h,c,t,kind) in FD[k].items():
        if kind!='fit' or B2[k][f]['kind']=='model': continue
        r=B2[k][f]; r['pose']=np.array([h,c,t]); r['kind']='fit'; r['fitscore']=s
pickle.dump(B2,open(WD+'/build2.pkl','wb'))
