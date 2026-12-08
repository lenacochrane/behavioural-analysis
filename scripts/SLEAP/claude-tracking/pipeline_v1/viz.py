# usage: viz.py VID frames(comma) half out [cx,cy]
import sys, pickle, numpy as np, cv2, glob
v=sys.argv[1]; frames=[int(x) for x in sys.argv[2].split(',')]; half=int(sys.argv[3]); out=sys.argv[4]
d=pickle.load(open(f'/home/claude/oct13/{v}_{sys.argv[6] if len(sys.argv)>6 else "trk"}.pkl','rb')); X=d['X']
sys.path.insert(0,"/home/claude/oct13"); from paths import P; cap=cv2.VideoCapture(P[v]["mp4"])
fixed=None
follow=None
if len(sys.argv)>5 and sys.argv[5].startswith('id'): follow=int(sys.argv[5][2:])
elif len(sys.argv)>5 and sys.argv[5]!='-': fixed=np.array([int(x) for x in sys.argv[5].split(',')])
S=max(2,min(8,int(300/(2*half)))); COL=[(0,0,255),(255,120,0)]
tiles=[]
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,im=cap.read()
    c=fixed if fixed is not None else (X[follow,f,1] if follow is not None else np.nanmean(X[:,f,1],0))
    if np.isnan(c).any(): c=np.nanmean(X[:,max(0,f-50):f+50,1].reshape(-1,2),0)
    c=c.astype(int); x0,y0=c-half
    pad=cv2.copyMakeBorder(im,half,half,half,half,cv2.BORDER_CONSTANT)
    t=cv2.resize(pad[y0+half:y0+3*half,x0+half:x0+3*half],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
    for k in range(X.shape[0]):
        p=X[k,f]
        if np.isnan(p[1]).any(): continue
        P=((np.nan_to_num(p,nan=-999)-[x0,y0]+0.5)*S).astype(int)
        cv2.polylines(t,[P.reshape(-1,1,2)],False,COL[k],2)
        if not np.isnan(p[0]).any(): cv2.circle(t,tuple(P[0]),5,COL[k],-1)
    cv2.putText(t,str(f),(4,20),0,0.6,(0,0,0),2); tiles.append(t)
nc=min(len(tiles),5)
while len(tiles)%nc: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out,np.vstack([np.hstack(tiles[k:k+nc]) for k in range(0,len(tiles),nc)]))
