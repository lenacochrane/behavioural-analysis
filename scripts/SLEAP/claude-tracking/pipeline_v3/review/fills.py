# fills.py VID k minlen -> frame spec of 3 frames (start, mid, end) for each fill run >= minlen
import sys,pickle,numpy as np
v,k,ml=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); pk=sys.argv[4] if len(sys.argv)>4 else 'fix3'
d=pickle.load(open(f'/home/claude/oct13/{v}_{pk}.pkl','rb')); src=d['src']
m=np.isin(src[k],['image','interp','rim']); o=[];s=None
for i,x in enumerate(m):
    if x and s is None: s=i
    if not x and s is not None: o.append((s,i-1)); s=None
fr=[]
for s,e in o:
    if e-s+1>=ml: fr+= [s,(s+e)//2,e]
print(','.join(map(str,sorted(set(fr)))))
