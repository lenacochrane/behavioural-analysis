import pickle, numpy as np, sys
from collections import defaultdict
def find_spots(dets, min_frames=150):
    cells=defaultdict(list)
    for f,D in enumerate(dets):
        for d in D: cells[tuple((d['body']//8).astype(int))].append((f,d))
    spots=[]
    for c,lst in cells.items():
        # merge 3x3 neighbourhood
        allv=[]
        for dx in(-1,0,1):
            for dy in(-1,0,1): allv+=cells.get((c[0]+dx,c[1]+dy),[])
        frames={f for f,_ in allv}
        if len(frames)<min_frames: continue
        fg=np.median([d.get('fg',99) for _,d in allv]); sc=np.median([d['score'] for _,d in allv])
        body=np.median([d['body'] for _,d in allv],0)
        if any(np.linalg.norm(body-s['body'])<12 for s in spots): continue
        spots.append(dict(body=body,n=len(frames),fg=float(fg),score=float(sc),fmin=min(frames),fmax=max(frames)))
    return spots
if __name__=="__main__":
    for v in sys.argv[1:]:
        dets=pickle.load(open(f'/home/claude/oct13/{v}_dets.pkl','rb'))
        print("==",v)
        for s in find_spots(dets): print("   ",np.round(s['body']).tolist(),s['n'],round(s['fg'],1),round(s['score'],2),s['fmin'],s['fmax'])
