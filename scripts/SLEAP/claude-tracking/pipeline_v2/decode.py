import numpy as np, cv2, sys
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v=sys.argv[1]; wd=sys.argv[2]
cap=cv2.VideoCapture(P[v]['mp4']); N=int(cap.get(7)); W=int(cap.get(3)); H=int(cap.get(4))
F=np.lib.format.open_memmap(f'{wd}/full.npy',mode='w+',dtype=np.uint8,shape=(N,H,W))
n=0
for f in range(N):
    ok,im=cap.read()
    if not ok: break
    F[f]=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); n+=1
F.flush(); print(v,'decoded',n,'of',N,W,H)
# registration
half=lambda f: cv2.resize(np.ascontiguousarray(F[f]),(W//2,H//2),interpolation=cv2.INTER_AREA).astype(np.float32)
ref=np.median(np.stack([half(f) for f in range(0,n,25)]),0); win=cv2.createHanningWindow((W//2,H//2),cv2.CV_32F)
sh=np.array([cv2.phaseCorrelate(ref,half(f),win)[0] for f in range(n)])*2
np.save(f'{wd}/shift.npy',sh); print('shift abs max',np.abs(sh).max(0).round(2),'frames |shift|>0.5:',int((np.abs(sh).max(1)>0.5).sum()))
