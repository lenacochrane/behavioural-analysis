import sleap_io as sio, numpy as np, pickle
from cfg import *
L=sio.load_slp(PATHS[VID]['slp'])
M={}
for lf in L.labeled_frames:
    for ins in lf.instances:
        if not isinstance(ins,sio.PredictedInstance): continue
        M.setdefault(lf.frame_idx,[]).append(dict(pts=ins.numpy(),score=float(ins.score),track=ins.track.name if ins.track else None))
pickle.dump(M,open(WD+'/model.pkl','wb'))
print('model predictions',sum(len(v) for v in M.values()),'in',len(M),'frames')
