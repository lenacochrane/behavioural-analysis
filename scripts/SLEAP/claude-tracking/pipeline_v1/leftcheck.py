import sys, pickle, json, numpy as np, cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P; from blob2 import find_blobs
v=sys.argv[1]
d=pickle.load(open(f'/home/claude/oct13/{v}_fix3.pkl','rb')); X=d['X']; left=d['left']; C=d['C']; R=d['R']; N=X.shape[1]
bg=np.load(f'/home/claude/oct13/{v}_bg.npy').astype(np.float32)
log=open(f'/home/claude/oct13/log_p3_{v}.txt').read(); A=float(log.split('larva blob area ~')[1].split('px')[0])
nleft=left.sum(0)
frames=[f for f in range(0,N,60) if nleft[f]>0]
cap=cv2.VideoCapture(P[v]['mp4']); found=[]
yy,xx=np.mgrid[0:1400,0:1400]; floor=np.hypot(xx-C[0],yy-C[1])<R-20
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,im=cap.read()
    dd=cv2.GaussianBlur(bg-cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),1.0); dd[~floor]=0
    m=(dd>14).astype(np.uint8); n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    blobs=[cen[i] for i in range(1,n) if 0.4*A<=st[i,4]<=2.5*A]
    present=[X[k,f,1] for k in range(X.shape[0]) if not np.isnan(X[k,f,1,0])]
    extra=[b for b in blobs if all(np.linalg.norm(b-p)>40 for p in present)]
    if extra: found.append((f,int(nleft[f]),[np.round(b).astype(int).tolist() for b in extra]))
print(f"{v}: checked {len(frames)} frames with a larva marked 'left'; frames with an unexplained larva-sized blob on the agar: {len(found)}", found[:6])
