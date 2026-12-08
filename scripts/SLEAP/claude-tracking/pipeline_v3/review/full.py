# full.py VID frames out [size] : whole-frame thumbnails with both tracks (red L0, blue L1)
import sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v=sys.argv[1]; fr=[int(x) for x in sys.argv[2].split(',')]; out=sys.argv[3]; S=int(sys.argv[4]) if len(sys.argv)>4 else 320
pk=sys.argv[5] if len(sys.argv)>5 else 'fix3'
d=pickle.load(open(f'/home/claude/oct13/{v}_{pk}.pkl','rb')); X=d['X']; C=d['C']; R=d['R']
cap=cv2.VideoCapture(P[v]['mp4']); tl=[]
for f in fr:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,im=cap.read()
    for dr,col in [(0,(0,200,255)),(44,(255,200,0))]: cv2.circle(im,tuple(C.astype(int)),int(R+dr),col,2)
    for k,col in [(0,(0,0,255)),(1,(255,80,0))]:
        p=X[k,f]
        if np.isnan(p[1]).any(): continue
        cv2.circle(im,tuple(p[1].astype(int)),22,col,3)
    t=cv2.resize(im,(S,S),interpolation=cv2.INTER_AREA); cv2.putText(t,str(f),(4,16),0,0.5,(0,0,255),1); tl.append(t)
nc=min(len(tl),6)
while len(tl)%nc: tl.append(np.zeros_like(tl[0]))
cv2.imwrite(out,np.vstack([np.hstack(tl[i:i+nc]) for i in range(0,len(tl),nc)]),[cv2.IMWRITE_JPEG_QUALITY,80])
