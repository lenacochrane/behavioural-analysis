import sleap_io as sio, numpy as np, pickle, sys, os, csv
sys.path.insert(0,'/home/claude/oct13'); from paths import P
from cfg import *
v=VID
d=pickle.load(open(WD+'/final_return_only.pkl','rb')); X,SRC,MOD=d['X'],d['SRC'],d['MOD']
M=pickle.load(open(WD+'/model.pkl','rb'))
HER='/mnt/user-data/uploads/si/f-s/2026-10-13_11-54-26_td5.tracks.proofread.slp'
H=sio.load_slp(HER); O=sio.load_slp(P[v]['slp'])
NAME={0:'track_1',1:'track_0'}      # her naming in this file
tr={t.name:t for t in H.tracks}; sk=H.skeletons[0]
ob={lf.frame_idx:lf for lf in O.labeled_frames}; hb={lf.frame_idx:lf for lf in H.labeled_frames}
added={0:[],1:[]}; kinds={}
for f in range(N):
    for k in (0,1):
        s=SRC[k,f]
        if s=='' or np.isnan(X[k,f,1,0]): continue
        lf=hb.get(f)
        if lf is not None and any(i.track is not None and i.track.name==NAME[k] for i in lf.instances): continue   # she has this larva here: untouched
        # never put a second instance on the other larva
        if f not in (1768,1769) and lf is not None and any(np.linalg.norm(i.numpy()[1]-X[k,f,1])<15 for i in lf.instances): continue
        if s=='model':
            pts=M[f][MOD[k,f]]['pts']
            c=[i for i in ob[f].instances if isinstance(i,sio.PredictedInstance) and np.allclose(i.numpy(),pts)]
            assert c,(f,k)
            src=c[0]
            new=sio.PredictedInstance.from_numpy(src.numpy(),skeleton=sk,point_scores=np.asarray(src.point_scores) if getattr(src,'point_scores',None) is not None else None,score=src.score,track=tr[NAME[k]])
        else:
            new=sio.Instance.from_numpy(np.asarray(X[k,f],float),skeleton=sk,track=tr[NAME[k]])
        if lf is None:
            lf=sio.LabeledFrame(video=H.videos[0],frame_idx=f,instances=[]); H.labeled_frames.append(lf); hb[f]=lf
        lf.instances.append(new); added[k].append(f); kinds[s]=kinds.get(s,0)+1
H.labeled_frames.sort(key=lambda l:l.frame_idx)
def runs(fs):
    out=[]
    for f in sorted(fs):
        if out and f-out[-1][1]<=1: out[-1][1]=f
        else: out.append([f,f])
    return out
def merge(rs,gap):
    out=[]
    for s,e in rs:
        if out and s-out[-1][1]<=gap: out[-1]=[out[-1][0],e]
        else: out.append([s,e])
    return out
rows=[]; sug={x.frame_idx for x in H.suggestions}
fr=added[0]; nmod=sum(1 for f in fr if SRC[0,f]=='model')
rows.append([v,504,1495,'track_1','left the dish: went over the wall at 504 (only seen faintly through the wall after that) - no instances'])
rows.append([v,min(fr),max(fr),'track_1',f'ADDED (was missing): comes back over the wall at {min(fr)} and crawls along the rim - {len(fr)} instances ({nmod} model predictions, {len(fr)-nmod} added on the larva) - check head position'])
sug.add(min(fr))
rows.append([v,1764,1773,'both','close contact: the two larvae pass each other on the rim - check identities and poses']); sug.add(1764)
H.suggestions=[sio.SuggestionFrame(video=H.videos[0],frame_idx=int(f)) for f in sorted(sug)]
os.makedirs('/mnt/user-data/outputs/fix/si-f-s',exist_ok=True)
fn='/mnt/user-data/outputs/fix/si-f-s/2026-10-13_11-54-26_td5.tracks.proofread.slp'
H.videos[0].replace_filename(P[v]['devmp4'],open=False)
sio.save_slp(H,fn,verbose=False)
pickle.dump(rows,open(WD+'/rows.pkl','wb'))
print('added',{NAME[k]:len(added[k]) for k in (0,1)},kinds,'->',fn)
for r in rows: print(r[1:])
