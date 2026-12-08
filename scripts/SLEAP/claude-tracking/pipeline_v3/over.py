# over.py VID pkl x0,y0,w,h frames out
import sys,pickle,numpy as np,cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P
v,pk,box,spec,out=sys.argv[1:6]
c=pickle.load(open(f'/home/claude/oct13/{v}_{pk}.pkl','rb')); X=c['X']; src=c['src']
x0,y0,w,h=map(int,box.split(','))
a,b=spec.split('-'); b,st=b.split(':'); fr=list(range(int(a),int(b)+1,int(st)))
cap=cv2.VideoCapture(P[v]['mp4']); t=[]; S=min(3,400/max(w,h))
cap.set(1,fr[0]); f=fr[0]
for w_ in fr:
    while f<=w_: ok,im=cap.read(); f+=1
    g=cv2.cvtColor(im[y0:y0+h,x0:x0+w],cv2.COLOR_BGR2GRAY); lo,hi=np.percentile(g,1),np.percentile(g,99.5)
    g=cv2.resize(np.clip((g-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); t_=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
    for k,col in [(0,(0,0,255)),(1,(255,80,0))]:
        p=X[k,w_]
        if np.isnan(p[1,0]): continue
        q=((p-[x0,y0])*S).astype(int); cv2.polylines(t_,[q.reshape(-1,1,2)],False,col,1); cv2.circle(t_,tuple(q[0]),3,col,-1)
    cv2.putText(t_,f'{w_} {src[0,w_][:5]}|{src[1,w_][:5]}',(3,14),0,0.45,(0,0,255),1); t.append(t_)
nc=6
while len(t)%nc: t.append(np.zeros_like(t[0]))
cv2.imwrite(out,cv2.vconcat([cv2.hconcat(t[i:i+nc]) for i in range(0,len(t),nc)])); print(len(fr))
