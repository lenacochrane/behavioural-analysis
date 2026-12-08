import sleap_io as sio, numpy as np, pickle, sys, os, csv
sys.path.insert(0,'/home/claude/oct13'); from paths import P
from cfg import *
v=VID
d=pickle.load(open(WD+'/final.pkl','rb')); X,SRC,MOD=d['X'],d['SRC'],d['MOD']
B2=pickle.load(open(WD+'/build.pkl','rb'))
M=pickle.load(open(WD+'/model.pkl','rb'))
HER='/mnt/user-data/uploads/f-s/2026-10-13_12-13-54_td14.tracks.proofread.slp'
H=sio.load_slp(HER); O=sio.load_slp(P[v]['slp'])
vid=H.videos[0]; sk=H.skeletons[0]
NAME={0:'track_1',1:'track_0'}          # her naming: track_1 = main larva, track_0 = second larva
tracks={nm:sio.Track(name=nm) for nm in ('track_0','track_1')}
ob={lf.frame_idx:lf for lf in O.labeled_frames}; hb={lf.frame_idx:lf for lf in H.labeled_frames}
KEEP=[0,1,2]                             # frames she edited: kept exactly as she left them
lfs=[]; nk=nadd=0
for f in range(N):
    if f in KEEP and f in hb:
        ins=[]
        for i in hb[f].instances:
            i.track=tracks[i.track.name]; ins.append(i)
        lfs.append(sio.LabeledFrame(video=vid,frame_idx=f,instances=ins)); continue
    ins=[]
    for k in (0,1):
        s=SRC[k,f]
        if s=='' or np.isnan(X[k,f,1,0]): continue
        if s=='model':
            pts=M[f][MOD[k,f]]['pts']
            c=[i for i in ob[f].instances if isinstance(i,sio.PredictedInstance) and np.allclose(i.numpy(),pts)]
            assert len(c)>=1,(f,k)
            i=c[0]; i.track=tracks[NAME[k]]; ins.append(i); nk+=1
        else:
            ins.append(sio.Instance.from_numpy(np.asarray(X[k,f],float),skeleton=sk,track=tracks[NAME[k]])); nadd+=1
    if ins: lfs.append(sio.LabeledFrame(video=vid,frame_idx=f,instances=ins))
def runs(mask):
    out=[];s=None
    for i,m in enumerate(mask):
        if m and s is None: s=i
        if not m and s is not None: out.append((s,i-1)); s=None
    if s is not None: out.append((s,len(mask)-1))
    return out
def merge(rs,gap):
    out=[]
    for s,e in rs:
        if out and s-out[-1][1]<=gap: out[-1]=(out[-1][0],e)
        else: out.append((s,e))
    return out
rows=[]; sug=set()
for k in (0,1):
    nm=NAME[k]
    rr=np.array([np.hypot(*(X[k,f,1]-C))-R if not np.isnan(X[k,f,1,0]) else np.nan for f in range(N)])
    added=np.array([s not in ('','model') for s in SRC[k]]); added[KEEP]=False
    faint=np.array([s.startswith('gap') for s in SRC[k]])
    for s,e in merge(runs(added&~faint),10):
        n=int(added[s:e+1].sum()); where='in the rim/wall' if np.nanmedian(rr[s:e+1])>-16 else 'on the agar'
        rows.append((v,s,e,nm,f'added {n} instances on the larva ({where}) - check head position')); sug.add(s)
    for s,e in merge(runs(faint),10):
        rows.append((v,s,e,nm,f'larva very faint in the groove - added {int(faint[s:e+1].sum())} instances where it can still be seen; check position/head')); sug.add(s)
    rep=[f for f in range(N) if f in B2[k] and B2[k][f].get('replace') and SRC[k,f] not in ('model','')]
    for s,e in merge([(f,f) for f in rep],5):
        Ls=[B2[k][f]['Lm'] for f in range(s,e+1) if f in B2[k] and 'Lm' in B2[k][f]]
        rows.append((v,s,e,nm,f'model prediction was collapsed to a dot ({min(Ls):.0f}-{max(Ls):.0f} px long) at the rim - replaced by a full-length instance on the larva')); sug.add(s)
    empty=np.isnan(X[k,:,1,0]); empty[KEEP]=False
    for s,e in runs(empty):
        if s<=2 and e<=2: continue
        rows.append((v,s,e,nm,'larva not visible (left the dish / hidden in the groove) - no instances' + (f' - seen again at {e+1}' if e<N-1 else ''))); sug.add(s)
        if e<N-1: sug.add(e+1)
rows.sort(key=lambda r:(r[1],r[3]))
vid.replace_filename(P[v]['devmp4'],open=False)
out=sio.Labels(labeled_frames=lfs,videos=[vid],skeletons=[sk],tracks=[tracks['track_0'],tracks['track_1']],
               suggestions=[sio.SuggestionFrame(video=vid,frame_idx=int(f)) for f in sorted(sug)],provenance=H.provenance)
os.makedirs('/mnt/user-data/outputs/fix/f-s',exist_ok=True)
fn='/mnt/user-data/outputs/fix/f-s/2026-10-13_12-13-54_td14.tracks.proofread.slp'
sio.save_slp(out,fn,verbose=False)
pickle.dump(rows,open(WD+'/rows.pkl','wb'))
print('kept',nk,'model predictions unchanged, added',nadd,'instances; her frames 0-2 kept; suggestions',len(sug),'->',fn)
for r in rows: print(r[1:])
