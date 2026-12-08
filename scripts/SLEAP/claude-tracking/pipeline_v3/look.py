# look.py VID k frames(out a-b:step or comma) out [hw] [pkl]  -- crops on larva k, rings R/R+30/R+44
import os,sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v=sys.argv[1]; k=int(sys.argv[2]); spec=sys.argv[3]; out=sys.argv[4]; hw=int(sys.argv[5]) if len(sys.argv)>5 else 50
pk=sys.argv[6] if len(sys.argv)>6 else 'fix3'
d=pickle.load(open(f'/home/claude/oct13/{v}_{pk}.pkl','rb')); X=d['X']; src=d.get('src'); C=d['C']; R=d['R']
fr=[]
for part in spec.split(','):
    if '-' in part:
        a,b=part.split('-'); st=1
        if ':' in b: b,st=b.split(':'); st=int(st)
        fr+=list(range(int(a),int(b)+1,st))
    else: fr.append(int(part))
want=sorted(set(fr)); cap=cv2.VideoCapture(P[v]['mp4']); S=max(2,int(330/(2*hw))); tiles=[]; ims={}
f0=want[0]; cap.set(cv2.CAP_PROP_POS_FRAMES,f0); f=f0
for w in want:
    if w-f>40: cap.set(cv2.CAP_PROP_POS_FRAMES,w); f=w
    while f<=w:
        ok,im=cap.read(); f+=1
    ims[w]=im
last=None
for w in want:
    im=ims[w]; c=X[k,w,1] if not os.environ.get("CEN") else np.array([float(x) for x in os.environ["CEN"].split(",")])
    if np.isnan(c).any(): c=last if last is not None else np.nanmean(X[k,:,1],0)
    last=c; c=c.astype(int); x0,y0=c-hw
    pad=cv2.copyMakeBorder(im,hw,hw,hw,hw,cv2.BORDER_CONSTANT)
    t=cv2.resize(pad[y0+hw:y0+3*hw,x0+hw:x0+3*hw],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
    g=cv2.cvtColor(t,cv2.COLOR_BGR2GRAY); lo,hi=np.percentile(g,1),np.percentile(g,99.5)
    t=cv2.cvtColor(np.clip((g-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    for dr,col in [(0,(0,200,255)),(30,(0,200,0)),(44,(255,200,0))]:
        cv2.circle(t,tuple(((C-[x0,y0]+0.5)*S).astype(int)),int((R+dr)*S),col,1)
    for o in range(X.shape[0]):
        p=X[o,w]
        if np.isnan(p[1]).any(): continue
        col=(0,0,255) if o==k else (255,80,0)
        Q=((np.nan_to_num(p,nan=-999)-[x0,y0]+0.5)*S).astype(int); cv2.polylines(t,[Q.reshape(-1,1,2)],False,col,1)
        if not np.isnan(p[0]).any(): cv2.circle(t,tuple(Q[0]),4,col,-1)
    lab=f'{w} {src[k,w] if src is not None else ""}'
    cv2.putText(t,lab,(3,15),0,0.5,(0,0,255),1); tiles.append(t)
nc=min(len(tiles),8)
while len(tiles)%nc: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+nc]) for i in range(0,len(tiles),nc)])); print(len(want),'frames ->',out)
