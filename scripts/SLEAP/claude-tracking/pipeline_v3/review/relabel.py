# relabel.py VID a b [in] : move larva 1's poses in frames a..b to larva 0 (or swap with SWAP=1) -> {VID}_rl.pkl ; use FINBASE=rl with fin.py
import sys,pickle,numpy as np,os
v=sys.argv[1]; a,b=int(sys.argv[2]),int(sys.argv[3]); pin=sys.argv[4] if len(sys.argv)>4 else 'fix3'
fn=f'/home/claude/oct13/{v}_{pin}.pkl'
d=pickle.load(open(fn+'.orig' if os.path.exists(fn+'.orig') else fn,'rb'))
sl=slice(a,b+1)
for key in ('X','src','detref','left'):
    A=d[key]; t0=A[0,sl].copy(); t1=A[1,sl].copy()
    if os.environ.get('SWAP'): A[0,sl]=t1; A[1,sl]=t0
    else:
        A[0,sl]=t1
        if key=='X': A[1,sl]=np.nan
        elif key=='src': A[1,sl]=''
        elif key=='detref': A[1,sl]=-1
        elif key=='left': A[1,sl]=True
d['contact']=np.nan_to_num(np.linalg.norm(d['X'][0,:,1]-d['X'][1,:,1],axis=1),nan=999)<45
pickle.dump(d,open(f'/home/claude/oct13/{v}_rl.pkl','wb')); print('relabelled',a,b,'swap' if os.environ.get('SWAP') else 'move 1->0')
