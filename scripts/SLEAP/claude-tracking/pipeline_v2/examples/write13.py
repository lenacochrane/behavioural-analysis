import sleap_io as sio, numpy as np, pickle, csv, os, sys
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v='2026-10-13_12-08-05_td13'; WD='/home/claude/rt/td13'
R=pickle.load(open(WD+'/fix13.pkl','rb')); fin=R['final']
M=pickle.load(open(WD+'/model.pkl','rb'))
H=sio.load_slp('/mnt/user-data/uploads/f-f/2026-10-13_12-08-05_td13.tracks.proofread.slp')
O=sio.load_slp(P[v]['slp'])
sk=H.skeletons[0]; t1=[t for t in H.tracks if t.name=='track_1'][0]
ob={lf.frame_idx:lf for lf in O.labeled_frames}
hb={lf.frame_idx:lf for lf in H.labeled_frames}
nk=0; na=0; nr=0; kinds={}
for f,(k,j,p) in sorted(fin.items()):
    lf=hb[f]
    old=[i for i in lf.instances if i.track is t1]
    for i in old: lf.instances.remove(i); nr+=1
    if k=='model':
        src=[i for i in ob[f].instances if isinstance(i,sio.PredictedInstance) and np.allclose(i.numpy(),M[f][j]['pts'])]
        assert len(src)==1,(f,len(src))
        s=src[0]
        new=sio.PredictedInstance.from_numpy(s.numpy(),skeleton=sk,point_scores=np.asarray(s.point_scores) if hasattr(s,'point_scores') else None,score=s.score,track=t1)
        nk+=1
    else:
        new=sio.Instance.from_numpy(np.asarray(p,float),skeleton=sk,track=t1); na+=1
    kinds[k]=kinds.get(k,0)+1
    lf.instances.append(new)
os.makedirs('/mnt/user-data/outputs/fix/f-f',exist_ok=True)
fn='/mnt/user-data/outputs/fix/f-f/2026-10-13_12-08-05_td13.tracks.proofread.slp'
H.videos[0].replace_filename(P[v]['devmp4'],open=False)
sio.save_slp(H,fn,verbose=False)
print('removed',nr,'old track_1 instances; inserted model',nk,'added',na,kinds,'->',fn)
