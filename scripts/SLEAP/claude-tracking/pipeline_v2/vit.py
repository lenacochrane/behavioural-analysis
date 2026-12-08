import numpy as np, pickle, sys
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
sys.path.insert(0,'/home/claude/rt/code')
G=pickle.load(open(WD+'/groups.pkl','rb'))
INF=1e18
OBSREW=2.0
SIG=10.0
RIM_LAM=0.35; RIM_MM=900
import os, json
EXZ=json.load(open(WD+'/exclude.json')) if os.path.exists(WD+'/exclude.json') else []   # static marks: [[x,y,rad,f0,f1],...]
def emis(f,j,anch,excl):
    g=G[f][j]
    if (f,j) in excl: return INF
    for x,y,rad,f0,f1 in EXZ:
        if f0<=f<=f1 and np.hypot(g['c'][0]-x,g['c'][1]-y)<rad: return INF
    if g['area']<25 and g['rmed']>45 and (f,j) not in anch: return INF
    e=-OBSREW
    if g['L']>55 or (g['W']<3.5 and g['L']>12): e+=8
    if g['area']<25: e+=2
    if g.get('refl2'): e+=6
    if g.get('static'): e+=5
    if (f,j) in anch: e-=anch[(f,j)]
    return e
def run(f0,f1,anch,excl,start=None,MM=50,lam=2.5,reentry=25.0,gone_cost=0.3,allow_gone=True,end_free=True):
    """Viterbi over frames f0..f1. anch: {(f,j):bonus}. excl: set of (f,j). start: group index at f0 (forced) or None.
    returns list of (f, j or None)"""
    frames=list(range(f0,f1+1))
    # state keys: ('o',j) ('m',g,i) ('x',)  (gone)
    cost={}; back=[]
    f=f0
    for j in range(len(G[f])):
        if start is not None and j!=start: continue
        e=emis(f,j,anch,excl)
        if e<INF: cost[('o',j)]=e
    if start is None and allow_gone: cost[('x',)]=0.0
    back.append({k:None for k in cost})
    for f in frames[1:]:
        new={}; bk={}
        obs=G[f]; nobs=len(obs)
        E=[emis(f,j,anch,excl) for j in range(nobs)]
        def relax(k,c,p):
            if c<new.get(k,INF): new[k]=c; bk[k]=p
        for k,c in cost.items():
            if k[0]=='o':
                i=k[1]; gi=G[f-1][i]
                for j in range(nobs):
                    if E[j]>=INF: continue
                    d=np.linalg.norm(obs[j]['c']-gi['c'])
                    if d>30: continue
                    tc=(d/SIG)**2+1.5*abs(np.log(obs[j]['area']/gi['area']))
                    relax(('o',j),c+tc+E[j],k)
                relax(('m',f-1,i),c+lam,k)
            elif k[0]=='m':
                g,i=k[1],k[2]; dt=f-g; gi=G[g][i]
                rim=gi['rmed']>-20
                for j in range(nobs):
                    if E[j]>=INF: continue
                    d=np.linalg.norm(obs[j]['c']-gi['c'])
                    gate=min(200,15+10*dt) if dt<=10 else (min(250,60+1.0*dt) if rim else min(200,15+10*dt))
                    if d>gate: continue
                    if rim and dt>10 and E[j]>-1-OBSREW and (obs[j]['rmed']<-20 or obs[j].get('static') or obs[j]['area']<30): continue   # long-gap pick-up of an un-anchored blob only along the rim
                    tc=0.5*(d/(SIG*np.sqrt(dt)))**2+1.5*abs(np.log(obs[j]['area']/gi['area']))
                    relax(('o',j),c+tc+E[j],k)
                if rim and dt<RIM_MM: relax(k,c+RIM_LAM,k)
                elif dt<MM: relax(k,c+lam,k)
                elif allow_gone: relax(('x',),c,k)
            else:
                relax(('x',),c+gone_cost,k)
                for j in range(nobs):
                    if E[j]>=INF: continue
                    if E[j]>-1-OBSREW: continue   # re-entry only onto a model-anchored observation
                    relax(('o',j),c+reentry+E[j],k)
        # prune: keep best 400 states
        if len(new)>400:
            ks=sorted(new,key=new.get)[:400]; new={k:new[k] for k in ks}; bk={k:bk[k] for k in ks}
        cost=new; back.append(bk)
    # end
    if end_free: k=min(cost,key=cost.get)
    else: k=min((kk for kk in cost if kk[0]=='o'),key=cost.get)
    total=cost[k]; path=[]
    for t in range(len(frames)-1,-1,-1):
        path.append((frames[t],k[1] if k[0]=='o' else None, k[0]))
        k=back[t][k]
        if k is None and t>0: raise RuntimeError('broken backtrack at %d'%frames[t])
    return path[::-1],total
