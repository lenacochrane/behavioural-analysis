import pickle,numpy as np
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC=d['X'],d['SRC']
n=0
for k in (0,1):
    has=~np.isnan(X[k,:,1,0]); fs=np.where(has)[0]
    for a,b in zip(fs[:-1],fs[1:]):
        if 1<b-a<=6:
            for f in range(a+1,b):
                t=(f-a)/(b-a); X[k,f]=(1-t)*X[k,a]+t*X[k,b]; SRC[k,f]='interp'; n+=1
pickle.dump(d,open(WD+'/final.pkl','wb')); print('filled short gaps:',n)
