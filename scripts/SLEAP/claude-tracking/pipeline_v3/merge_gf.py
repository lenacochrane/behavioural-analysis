# merge_gf.py VID combpkl_suffix gf.pkl -> writes {VID}_{suffix}.pkl updated in place
import sys,pickle,numpy as np
v,suf,gf=sys.argv[1:4]
fn=f'/home/claude/oct13/{v}_{suf}.pkl'; c=pickle.load(open(fn,'rb')); g=pickle.load(open(gf,'rb'))
for k,s,e in g['gaps']:
    for f in range(s,e+1):
        c['X'][k,f]=g['X'][k,f]; c['src'][k,f]='image' if g['SRC'][k,f]=='track' else 'interp'
    # orientation of whole gap may have been flipped in g
c['edge']=g['edge']; pickle.dump(c,open(fn,'wb'))
X=c['X']; left=c['left']
print('remaining non-left NaN:',[(k,int(np.sum(np.isnan(X[k,:,1,0])&~left[k]))) for k in range(2)])
