import sys,sleap_io as sio,numpy as np
from collections import Counter
for fn in sys.argv[1:]:
    L=sio.load_slp(fn,open_videos=False); c=Counter(); u=Counter(); multi=0
    for lf in L.labeled_frames:
        names=[i.track.name for i in lf.instances]
        if len(names)!=len(set(names)): multi+=1
        for i in lf.instances:
            c[i.track.name]+=1
            if type(i).__name__=='Instance': u[i.track.name]+=1
    print(fn.split('/')[-1], dict(c),'added(user):',dict(u),'dup-track frames',multi,'video',L.videos[0].filename)
