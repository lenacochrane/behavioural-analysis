# radplot.py VID out.png : r-R of body (and max node) per larva over time, coloured by source
import sys,pickle,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
v,out=sys.argv[1:3]; pk=sys.argv[3] if len(sys.argv)>3 else 'fix3'
d=pickle.load(open(f'/home/claude/oct13/{v}_{pk}.pkl','rb')); X=d['X']; src=d['src']; C=d['C']; R=d['R']; N=X.shape[1]
fig,ax=plt.subplots(2,1,figsize=(13,4.2),sharex=True)
col={'model':'#444444','user':'k','image':'#1f77b4','interp':'#2ca02c','rim':'#9467bd'}
for k in range(2):
    rb=np.linalg.norm(X[k,:,1]-C,axis=1)-R; rmax=np.nanmax(np.linalg.norm(X[k]-C,axis=2),1)-R
    a=ax[k]; f=np.arange(N)
    for s,c in col.items():
        m=src[k]==s
        if m.any(): a.scatter(f[m],rmax[m],s=1,c=c,label=s)
    m=d['left'][k]; a.scatter(f[m],np.full(m.sum(),60),s=1,c='red',label='left')
    m=np.isnan(rb)&~d['left'][k]; a.scatter(f[m],np.full(m.sum(),65),s=1,c='orange',label='empty')
    for y,c in [(0,'y'),(30,'g'),(44,'c')]: a.axhline(y,c=c,lw=.6)
    a.set_ylim(-120,70); a.set_ylabel(f'L{k} rmax-R'); a.grid(alpha=.3); a.set_xticks(range(0,N,200))
    m=d['contact']; a.scatter(f[m],np.full(m.sum(),-115),s=2,c='m')
ax[0].legend(markerscale=6,fontsize=6,ncol=7,loc='lower left'); ax[0].set_title(v,fontsize=8)
plt.tight_layout(); plt.savefig(out,dpi=70)
