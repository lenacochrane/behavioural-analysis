import sys, json, pickle, glob, numpy as np, cv2
sys.path.insert(0,'/home/claude/oct13'); from track2 import load_dets
import sys; sys.path.insert(0,'/home/claude/oct13'); import arenaload; A=arenaload.load()
v=sys.argv[1]; from paths import P; fn=P[v]["slp"]; mp4=P[v]["mp4"]
cx,cy,R=A[v]; C=np.array([cx,cy]); NF=int(cv2.VideoCapture(mp4).get(cv2.CAP_PROP_FRAME_COUNT)); L,dets=load_dets(fn,C,R,nframes=NF)
bg=np.load(f'/home/claude/oct13/{v}_bg.npy').astype(np.float32)
cap=cv2.VideoCapture(mp4)
def linepix(p,n=12):
    pts=[]
    for a,b in [(0,1),(1,2)]:
        if np.isnan(p[a]).any() or np.isnan(p[b]).any(): continue
        for t in np.linspace(0,1,n): pts.append(p[a]*(1-t)+p[b]*t)
    if not pts: pts=[np.nanmean(p,0)]
    return np.array(pts)
for f in range(NF):
    ok,im=cap.read()
    if not dets[f]: continue
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),1.0)
    d=bg-g
    for det in dets[f]:
        P=linepix(det['pts']); xs=np.clip(P[:,0].round().astype(int),0,d.shape[1]-1); ys=np.clip(P[:,1].round().astype(int),0,d.shape[0]-1)
        vals=d[ys,xs]; det['fg']=float(np.median(vals)); det['fgmax']=float(np.percentile(vals,90))
        for k in ('inst',): det.pop(k,None)
pickle.dump(dets,open(f'/home/claude/oct13/{v}_dets.pkl','wb'))
fg=np.array([x['fg'] for D in dets for x in D]); sc=np.array([x['score'] for D in dets for x in D])
for lo,hi in [(0,.4),(.4,.8),(.8,1.1)]:
    m=(sc>=lo)&(sc<hi); print(v,f"score {lo}-{hi} n={m.sum()} fg pct", np.percentile(fg[m],[5,25,50,75,95]).round(1) if m.sum() else '')
