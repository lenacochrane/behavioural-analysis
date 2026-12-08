import numpy as np, cv2, pickle, sys
from common import *
a0,a1=int(sys.argv[1]),int(sys.argv[2])
thr=np.load(WD+'/thr_r.npy')
yy,xx=np.mgrid[0:1400,0:1400].astype(np.float32)
out={}
for f in range(a0,a1):
    c=center(f); rr=np.hypot(xx-c[0],yy-c[1])-R
    d=diff(f)
    ri=np.clip(np.round(rr).astype(int)+40,0,len(thr)-1)
    T=thr[ri]
    if period(f)=='T' and np.abs(SH[f]-SHREF).max()>1.0: T=np.maximum(T,16)*(rr>-40)+T*(rr<=-40)
    ad=np.abs(d)
    m=((ad>T)&(rr>-14)&(rr<85)) | ((d>10)&(rr<=-14))
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    bl=[]
    for i in range(1,n):
        x,y,w,h,a=st[i]
        if a<12: continue
        mk=lab[y:y+h,x:x+w]==i
        dv=d[y:y+h,x:x+w][mk]; r=rr[y:y+h,x:x+w][mk]
        bl.append(dict(bbox=(int(x),int(y),int(w),int(h)),area=int(a),c=cen[i].copy(),
                       mask=np.packbits(mk,axis=None),shape=mk.shape,
                       sabs=float(np.abs(dv).sum()),dmax=float(np.abs(dv).max()),
                       rmin=float(r.min()),rmax=float(r.max()),rmed=float(np.median(r)),
                       neg=float((dv<0).mean())))
    out[f]=bl
    if f%300==0: print(f,len(bl),flush=True)
pickle.dump(out,open(WD+f'/blobs_{a0}.pkl','wb'))
