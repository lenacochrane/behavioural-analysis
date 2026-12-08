# shortinterp.py gf.pkl maxlen [extra "k:s-e,..."] : replace gap fills of length<=maxlen (and extras) by polar interpolation between anchors
import sys,pickle,numpy as np
g=pickle.load(open(sys.argv[1],'rb')); X=g['X']; S=g['SRC']; ml=int(sys.argv[2])
ex=set()
if len(sys.argv)>3 and sys.argv[3]:
    for t in sys.argv[3].split(','):
        k,r=t.split(':'); s,e=map(int,r.split('-')); ex.add((int(k),s,e))
import cv2
C=None
for k,s,e in g['gaps']:
    if e-s+1>ml and (k,s,e) not in ex: continue
    A=X[k,s-1]; B=X[k,e+1]
    if np.linalg.norm(A[0]-B[2])+np.linalg.norm(A[2]-B[0])<np.linalg.norm(A[0]-B[0])+np.linalg.norm(A[2]-B[2]): B=B[::-1]
    for i,f in enumerate(range(s,e+1),1):
        a=i/(e-s+2); X[k,f]=A*(1-a)+B*a; S[k,f]='interp'
    print('interp',k,s,e)
pickle.dump(g,open(sys.argv[1],'wb'))
