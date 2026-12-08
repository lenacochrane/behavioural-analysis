import sleap_io as sio, numpy as np, json
from scipy.optimize import linear_sum_assignment
N_ID=2
def posed(p,q):
    a=np.nanmean(np.linalg.norm(p-q,axis=1)); b=np.nanmean(np.linalg.norm(p-q[::-1],axis=1)); return min(a,b)
def load_dets(fn, C, R, nframes=3600):
    L=sio.load_slp(fn, open_videos=False)
    dets=[[] for _ in range(nframes)]
    for lf in L.labeled_frames:
        raw=[]
        for i in lf.instances:
            p=i.numpy()
            if np.isnan(p[1]).any(): 
                if np.isnan(p).all(): continue
            user=type(i).__name__=='Instance'
            body=p[1] if not np.isnan(p[1]).any() else np.nanmean(p,0)
            if np.linalg.norm(body-C)>R+60: continue
            raw.append(dict(pts=p,body=body,score=1.0 if user else float(i.score),user=user,otrack=i.track.name if i.track else None,inst=i))
        # dedup: user first, then by score
        raw.sort(key=lambda d:(not d['user'],-d['score']))
        keep=[]
        for d in raw:
            if any((not (d['user'] and k['user'])) and (np.linalg.norm(d['body']-k['body'])<10 or posed(d['pts'],k['pts'])<8) for k in keep): continue  # never drop Lena's own labels
            keep.append(d)
        dets[lf.frame_idx]=keep
    return L,dets
def is_junk(d):
    return (not d['user']) and (d.get('junkspot',False) or (d.get('fg',99)<10 and d['score']<0.6))
def track(dets, nframes=3600, C=None, R=None):
    # junk (debris/brush: low score and no foreground contrast) is never used to start or re-acquire a track,
    # but is allowed for frame-to-frame continuation so real low-contrast predictions on a larva are kept
    ids=[None]*N_ID   # state dicts
    assign=np.full((nframes,N_ID),-1,int)
    for f in range(nframes):
        D=dets[f]
        if not D: continue
        act=[k for k in range(N_ID) if ids[k] is not None]
        used=set()
        if act:
            cost=np.full((len(act),len(D)),1e6)
            for a,k in enumerate(act):
                s=ids[k]; dt=f-s['f']; pred=s['pts']+s['vel']*min(dt,3)
                if dt<=25: gate=25+12*(dt-1); smin=0.0
                elif dt<=100: gate=min(25+12*(dt-1),400); smin=0.4
                else: gate=1e9; smin=0.6
                for j,d in enumerate(D):
                    if dt>5 and is_junk(d): continue
                    if d['score']<smin and not d['user']: continue
                    if dt>5 and any(o!=k and ids[o] is not None and f-ids[o]['f']<=2 and np.linalg.norm(ids[o]['pts'][1]-d['body'])<35 for o in range(N_ID)): continue
                    c=posed(pred,d['pts'])
                    cb=np.linalg.norm(pred[1]-d['body'])
                    if cb>gate: continue
                    cost[a,j]=c+(1-d['score'])*8 + (0 if dt<=1 else 0.5*min(dt,60))
            # user instances: prefer original track identity consistency handled later
            r,c=linear_sum_assignment(cost)
            for a,j in zip(r,c):
                if cost[a,j]>=1e6: continue
                k=act[a]; d=D[j]; s=ids[k]; dt=f-s['f']
                v=(d['pts']-s['pts'])/dt if dt<=3 else np.zeros((3,2))
                v=np.nan_to_num(v)
                s['vel']=0.5*s['vel']+0.5*np.mean(v,0)[None,:].repeat(3,0) if dt<=3 else np.zeros((3,2))
                s['pts']=np.where(np.isnan(d['pts']),s['pts'],d['pts']); s['f']=f
                assign[f,k]=j; used.add(j)
        # initialise empty identities with confident, well-separated detections
        for k in range(N_ID):
            if ids[k] is not None: continue
            cands=[j for j,d in enumerate(D) if j not in used and (d['score']>0.8 or d['user']) and not is_junk(d)
                   and all(ids[o] is None or np.linalg.norm(d['body']-ids[o]['pts'][1])>40 for o in range(N_ID))]
            if cands:
                j=max(cands,key=lambda j:D[j]['score']); d=D[j]
                ids[k]=dict(pts=np.nan_to_num(d['pts'],nan=0)+0*d['pts'] if False else d['pts'].copy(),vel=np.zeros((3,2)),f=f)
                if np.isnan(ids[k]['pts']).any(): ids[k]['pts']=np.where(np.isnan(d['pts']),d['body'],d['pts'])
                assign[f,k]=j; used.add(j)
    return assign, dets
def to_arrays(dets,assign,nframes=3600):
    X=np.full((N_ID,nframes,3,2),np.nan); S=np.full((N_ID,nframes),np.nan); U=np.zeros((N_ID,nframes),bool); OT=np.full((N_ID,nframes),None,object)
    for f in range(nframes):
        for k in range(N_ID):
            j=assign[f,k]
            if j<0: continue
            d=dets[f][j]; X[k,f]=d['pts']; S[k,f]=d['score']; U[k,f]=d['user']; OT[k,f]=d['otrack']
    return X,S,U,OT
