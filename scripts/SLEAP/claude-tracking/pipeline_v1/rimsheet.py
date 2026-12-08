import sys, pickle, numpy as np, cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P
def runs(m):
    out=[];s=None
    for i,x in enumerate(m):
        if x and s is None: s=i
        if not x and s is not None: out.append((s,i-1)); s=None
    if s is not None: out.append((s,len(m)-1))
    return out
tiles=[]; out=sys.argv[1]
for v in sys.argv[2:]:
    d=pickle.load(open(f'/home/claude/oct13/{v}_fix3.pkl','rb')); X=d['X']; src=d['src']
    cap=cv2.VideoCapture(P[v]['mp4'])
    for k in range(2):
        for s,e in runs(src[k]=='rim'):
            fr=[s-1]+list(np.linspace(s,e,4).astype(int))+[e+1]
            for f in fr:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(f)); ok,im=cap.read()
                if np.isnan(X[k,f,1,0]): continue
                c=X[k,f,1].astype(int); half,S=32,4; x0,y0=c-half
                g=cv2.cvtColor(cv2.resize(im[y0:y0+2*half,x0:x0+2*half],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2GRAY).astype(np.float32)
                g=np.clip((g-np.percentile(g,2))/(np.percentile(g,98)-np.percentile(g,2)+1e-6)*255,0,255).astype(np.uint8); t=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
                col=(0,0,255) if src[k,f]=='rim' else (0,170,0)
                Q=((X[k,f]-[x0,y0]+0.5)*S).astype(int); cv2.polylines(t,[Q.reshape(-1,1,2)],False,col,1); cv2.circle(t,tuple(Q[0]),5,col,1); cv2.circle(t,tuple(Q[2]),3,(255,0,0),-1)
                cv2.putText(t,f"{v[-4:]} L{k} {f} {src[k,f]}",(3,14),0,0.42,(0,0,255),1); tiles.append(t)
while len(tiles)%6: tiles.append(np.zeros((256,256,3),np.uint8))
cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)])); print(len(tiles))
