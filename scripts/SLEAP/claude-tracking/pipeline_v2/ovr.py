import pickle,os,numpy as np,sys
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
P=WD+'/overrides.pkl'
O=pickle.load(open(P,'rb')) if os.path.exists(P) else {}
def ht(h,t,fr=0.53):
    h=np.array(h,float); t=np.array(t,float); return np.array([h,h+(t-h)*fr,t])
def setp(k,f,h,t): O[(k,f)]=ht(h,t)
def save(): pickle.dump(O,open(P,'wb')); print('overrides:',len(O))
def set3(k,f,h,b,t): O[(k,f)]=np.array([h,b,t],float)
