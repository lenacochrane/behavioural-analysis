import sys, pickle, numpy as np, cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v=sys.argv[1]; kind=sys.argv[2]; n=int(sys.argv[3]); out=sys.argv[4]; seed=int(sys.argv[5]) if len(sys.argv)>5 else 0
d=pickle.load(open(f'/home/claude/oct13/{v}_fix3.pkl','rb')); X=d['X']; src=d['src']
items=[(k,f) for k in range(X.shape[0]) for f in range(X.shape[1]) if src[k,f]==kind]
rng=np.random.default_rng(seed); sel=sorted([items[i] for i in rng.choice(len(items),min(n,len(items)),replace=False)],key=lambda x:x[1])
want={}
for k,f in sel: want.setdefault(f,[]).append(k)
cap=cv2.VideoCapture(P[v]['mp4']); half,S=28,4; tiles=[]
for f in range(max(want)+1):
    ok,im=cap.read()
    if f not in want: continue
    for k in want[f]:
        c=X[k,f,1].astype(int); pad=cv2.copyMakeBorder(im,half,half,half,half,cv2.BORDER_CONSTANT)
        t=cv2.resize(pad[c[1]:c[1]+2*half,c[0]:c[0]+2*half],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
        for o in range(X.shape[0]):
            p=X[o,f]
            if np.isnan(p).any(): continue
            col=(0,0,255) if o==k else (255,120,0)
            Pp=((p-c+half+0.5)*S).astype(int); cv2.polylines(t,[Pp.reshape(-1,1,2)],False,col,1); cv2.circle(t,tuple(Pp[0]),4,col,-1)
        if 6<=f<X.shape[1]-6 and not np.isnan(X[k,f-6,1,0]) and not np.isnan(X[k,f+6,1,0]):
            a=((X[k,f-2,1]-c+half+0.5)*S).astype(int); b=((X[k,f+2,1]-c+half+0.5)*S).astype(int)
            cv2.arrowedLine(t,tuple(a),tuple(b),(0,170,0),2,tipLength=0.4)
        cv2.putText(t,f"{v[-4:]} L{k} {f}",(3,14),0,0.45,(0,0,0),1); tiles.append(t)
while len(tiles)%8: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out,np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))
print(len(items))
