import sys,numpy as np,cv2; sys.path.insert(0,'/home/claude/rt/code')
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
from common import diff
pass
DIRS=np.radians(np.arange(0,360,10)); U=np.c_[np.cos(DIRS),np.sin(DIRS)]
def candidates(f,obj,Lref,topk=40,win=28,maxbend=40):
    cx,cy=obj.c; x0,y0=int(cx)-win,int(cy)-win; W=2*win
    d=np.minimum(np.abs(diff(f,x0,y0,W,W,s=1.0)),25.0).astype(np.float32)
    d=cv2.morphologyEx(d,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    yy,xx=np.mgrid[0:W,0:W]; rr=np.hypot(xx+x0-C[0],yy+y0-C[1])-R
    m=np.zeros((W,W),np.uint8); H,Wo=obj.m.shape; ox,oy=obj.x0-x0,obj.y0-y0
    sx,sy=max(0,-ox),max(0,-oy); ex,ey=min(Wo,W-ox),min(H,W-oy)
    if ex>sx and ey>sy: m[oy+sy:oy+ey,ox+sx:ox+ex]=obj.m[sy:ey,sx:ex]
    md=cv2.dilate(m,np.ones((5,5),np.uint8))
    d=d*(cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0)
    cys,cxs=np.nonzero(md[::2,::2]); cys=cys*2; cxs=cxs*2
    keep=d[cys,cxs]>5; cxs,cys=cxs[keep],cys[keep]
    if len(cxs)==0: return []
    t=np.linspace(0,1,11)[1:]
    out=[]
    nb=maxbend//10
    for L in np.array([0.55,0.7,0.85,1.0,1.15])*Lref:
        l=L/2
        # half-segment samples: [centre, dir, t]
        px=cxs[:,None,None]+U[None,:,0,None]*t[None,None,:]*l
        py=cys[:,None,None]+U[None,:,1,None]*t[None,None,:]*l
        ok=(px>=0)&(px<W-1)&(py>=0)&(py<W-1)
        v=d[np.clip(np.round(py).astype(int),0,W-1),np.clip(np.round(px).astype(int),0,W-1)]*ok
        rm=rr[np.clip(np.round(py).astype(int),0,W-1),np.clip(np.round(px).astype(int),0,W-1)].mean(2)
        sumv=v.sum(2); onc=(v>6).sum(2); endc=(v[:,:,-3:]>5).sum(2)
        dc=d[cys,cxs]
        for off in range(-nb,nb+1):
            j=(np.arange(36)+18+off)%36   # tail direction for each head direction
            S=sumv+sumv[:,j]+dc[:,None]; n=2*len(t)+1
            on=(onc+onc[:,j]+1)/n; mv=S/n/25.0
            endok=(endc+endc[:,j])/6.0
            rmean=(rm+rm[:,j])/2
            sc=mv*on**2*(0.6+0.4*endok)*np.sqrt(L/Lref)-0.004*np.clip(rmean,-20,60)-0.06*abs(off)/nb
            flat=np.argsort(-sc,axis=None)[:10]
            for idx in flat:
                ci,hi=np.unravel_index(idx,sc.shape)
                c=np.array([cxs[ci]+x0,cys[ci]+y0],float)
                h=c+U[hi]*l; tl=c+U[j[hi]]*l
                s_=float(sc[ci,hi])
                rc=np.hypot(*(c-C))-R
                if 12<rc<42:   # in the groove: mild prior for lying along the groove
                    ax=h-tl; rv=(c-C)/np.linalg.norm(c-C)
                    s_-=0.05*abs(ax@rv)/(np.linalg.norm(ax)+1e-9)
                out.append((s_,h,c,tl,float(L)))
    out.sort(key=lambda z:-z[0])
    sel=[]
    for s,h,c,tl,L in out:
        dup=False
        for s2,h2,c2,t2,_ in sel:
            dd=min(np.linalg.norm(h-h2)+np.linalg.norm(tl-t2),np.linalg.norm(h-t2)+np.linalg.norm(tl-h2))+np.linalg.norm(c-c2)
            if dd<5: dup=True; break
        if not dup: sel.append((s,h,c,tl,L))
        if len(sel)>=topk: break
    return sel
