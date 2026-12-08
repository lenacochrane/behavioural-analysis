# strip.py VID a0 a1 f0 f1 step out [r0 r1] : unwrapped rim strips (angle horizontal, radius vertical R+r0..R+r1, outward = down); lines at R, R+30, R+44; track marks
import sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v=sys.argv[1]; a0,a1=float(sys.argv[2]),float(sys.argv[3]); f0,f1,st=int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]); out=sys.argv[7]
r0=int(sys.argv[8]) if len(sys.argv)>8 else -20; r1=int(sys.argv[9]) if len(sys.argv)>9 else 80
d=pickle.load(open(f'/home/claude/oct13/{v}_fix3.pkl','rb')); X=d['X']; C=d['C']; R=d['R']
th=np.radians(np.arange(a0,a1,0.12)); rr=np.arange(r0,r1,1.0)
MX=(C[0]+(R+rr[:,None])*np.cos(th)[None]).astype(np.float32); MY=(C[1]+(R+rr[:,None])*np.sin(th)[None]).astype(np.float32)
cap=cv2.VideoCapture(P[v]['mp4']); cap.set(cv2.CAP_PROP_POS_FRAMES,f0); f=f0; rows=[]
while f<=f1:
    ok,im=cap.read()
    if (f-f0)%st==0:
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); s=cv2.remap(g,MX,MY,cv2.INTER_LINEAR)
        lo,hi=np.percentile(s,1),np.percentile(s,99); s=np.clip((s.astype(float)-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8)
        s=cv2.cvtColor(s,cv2.COLOR_GRAY2BGR)
        for dr,col in [(0,(0,200,255)),(30,(0,200,0)),(44,(255,200,0))]:
            y=dr-r0; s[y,::4]=col
        for k,col in [(0,(0,0,255)),(1,(255,80,0))]:
            p=X[k,f]
            if np.isnan(p[1]).any(): continue
            ang=np.degrees(np.arctan2(p[1,1]-C[1],p[1,0]-C[0]))%360; rad=np.linalg.norm(p[1]-C)-R
            xa=(ang-a0%360)%360/0.12; ya=rad-r0
            if 0<=xa<s.shape[1]: cv2.circle(s,(int(xa),int(ya)),4,col,1)
        cv2.putText(s,str(f),(2,12),0,0.4,(0,0,255),1); rows.append(s); rows.append(np.full((2,s.shape[1],3),80,np.uint8))
    f+=1
cv2.imwrite(out,np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,80]); print(np.vstack(rows).shape)
