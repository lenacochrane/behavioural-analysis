import sys,sleap_io as sio,numpy as np
for fn in sys.argv[1:]:
    L=sio.load_slp(fn,open_videos=False); N=3600
    have={t.name:np.zeros(4000,bool) for t in L.tracks}
    for lf in L.labeled_frames:
        for i in lf.instances: have[i.track.name][lf.frame_idx]=True
    out=[]
    for t,h in have.items():
        idx=np.where(h)[0]
        if len(idx)==0: out.append((t,'empty')); continue
        a,b=idx[0],idx[-1]; gaps=[]
        g=np.where(~h[a:b+1])[0]+a
        if len(g):
            s=g[0];p=g[0]
            for x in g[1:]:
                if x!=p+1: gaps.append((int(s),int(p))); s=x
                p=x
            gaps.append((int(s),int(p)))
        out.append((t,int(a),int(b),gaps))
    print(fn.split('/')[-1][:25],out, 'video:',L.videos[0].filename)
