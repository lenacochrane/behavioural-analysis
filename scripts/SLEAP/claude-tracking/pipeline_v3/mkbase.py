# mkbase.py VID out  : v1 model/user only, v1 'left' kept
import sys,pickle,numpy as np
v,out=sys.argv[1:3]
fn=f'/home/claude/oct13/{v}_fix3.pkl'
import os
src_fn=fn+'.orig' if os.path.exists(fn+'.orig') else fn
c=pickle.load(open(src_fn,'rb')); X=c['X'].copy(); src=c['src']
for k in range(2): X[k,~np.isin(src[k],['model','user'])]=np.nan
pickle.dump(dict(X=X,left=c['left'],C=c['C'],lock=-1),open(out,'wb'))
c2=dict(c); c2['X']=c['X'].copy(); pickle.dump(c2,open(f'/home/claude/oct13/{v}_gfb.pkl','wb'))
print('base from',src_fn)
