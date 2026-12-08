import numpy as np, pickle, cv2, sys
import sys as _s; _s.path.insert(0,'/home/claude/rt/code'); from cfg import *
sys.path.insert(0,'/home/claude/rt/code')
from bl import B, mask, C, R
M=pickle.load(open(WD+'/model.pkl','rb'))
class Obj:
    """merged larva mask in global coords"""
    def __init__(s,x0,y0,m): s.x0,s.y0,s.m=x0,y0,m
    @staticmethod
    def from_blobs(bs):
        x0=min(b['bbox'][0] for b in bs); y0=min(b['bbox'][1] for b in bs)
        x1=max(b['bbox'][0]+b['bbox'][2] for b in bs); y1=max(b['bbox'][1]+b['bbox'][3] for b in bs)
        m=np.zeros((y1-y0,x1-x0),bool)
        for b in bs:
            x,y,w,h=b['bbox']; m[y-y0:y-y0+h,x-x0:x-x0+w]|=mask(b)
        return Obj(x0,y0,m)
    def dil(s,r):
        r=int(r); m=np.pad(s.m,r).astype(np.uint8)
        return Obj(s.x0-r,s.y0-r,cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0)
    def overlap_blob(s,b):
        x,y,w,h=b['bbox']; H,W=s.m.shape
        ax0,ay0=max(s.x0,x),max(s.y0,y); ax1,ay1=min(s.x0+W,x+w),min(s.y0+H,y+h)
        if ax1<=ax0 or ay1<=ay0: return 0
        return int((s.m[ay0-s.y0:ay1-s.y0,ax0-s.x0:ax1-s.x0] & mask(b)[ay0-y:ay1-y,ax0-x:ax1-x]).sum())
    def contains(s,p):
        xi,yi=int(round(p[0]))-s.x0,int(round(p[1]))-s.y0
        return 0<=yi<s.m.shape[0] and 0<=xi<s.m.shape[1] and s.m[yi,xi]
    @property
    def area(s): return int(s.m.sum())
    @property
    def c(s):
        ys,xs=np.nonzero(s.m); return np.array([xs.mean()+s.x0,ys.mean()+s.y0])
def blobs_of_pred(f,pts,dil=2):
    """indices of blobs that contain >=2 nodes of a prediction (after small dilation)"""
    out=[]
    for i,b in enumerate(B[f]):
        x,y,w,h=b['bbox']
        if not (x-6<=pts[1,0]<=x+w+6 and y-6<=pts[1,1]<=y+h+6): 
            if not any(x-6<=p[0]<=x+w+6 and y-6<=p[1]<=y+h+6 for p in pts): continue
        o=Obj.from_blobs([b]).dil(dil)
        n=sum(o.contains(p) for p in pts)
        if n>=1: out.append((i,n))
    return out

def corridor_clip(obj,prev,r):
    """keep only pixels of obj inside prev dilated by r"""
    D=prev.dil(r); H,W=obj.m.shape
    out=np.zeros_like(obj.m)
    ax0,ay0=max(obj.x0,D.x0),max(obj.y0,D.y0); ax1,ay1=min(obj.x0+W,D.x0+D.m.shape[1]),min(obj.y0+H,D.y0+D.m.shape[0])
    if ax1>ax0 and ay1>ay0:
        out[ay0-obj.y0:ay1-obj.y0,ax0-obj.x0:ax1-obj.x0]=obj.m[ay0-obj.y0:ay1-obj.y0,ax0-obj.x0:ax1-obj.x0]&D.m[ay0-D.y0:ay1-D.y0,ax0-D.x0:ax1-D.x0]
    return Obj(obj.x0,obj.y0,out)
def largest_cc(obj):
    n,lab,st,_=cv2.connectedComponentsWithStats(obj.m.astype(np.uint8),8)
    if n<=2: return obj
    i=1+np.argmax(st[1:,4]); return Obj(obj.x0,obj.y0,lab==i)
def track(order,init,MAXMISS=12,log=None):
    """init: dict k->Obj at frame order[0]. returns dict k-> {f: Obj}"""
    out={k:{} for k in init}; st={k:dict(obj=o,last=order[0],areas=[o.area]) for k,o in init.items()}
    for k,o in init.items(): out[k][order[0]]=o
    for f in order[1:]:
        claims={}
        for k,s in st.items():
            if s['obj'] is None: continue
            gap=abs(f-s['last'])-1
            if gap>MAXMISS: s['obj']=None; 
            if s['obj'] is None:
                if log is not None: log.append((f,k,'lost'))
                continue
            D=s['obj'].dil(5+3*min(gap,5))
            for i,b in enumerate(B[f]):
                if b['area']<12: continue
                ov=D.overlap_blob(b)
                if ov>=3: claims.setdefault(i,[]).append((ov,k))
        sel={k:[] for k in st}
        for i,cl in claims.items():
            ov,k=max(cl); sel[k].append(i)
        for k,s in st.items():
            if s['obj'] is None or not sel[k]: continue
            obj=Obj.from_blobs([B[f][i] for i in sel[k]])
            ref=float(np.median(s['areas'][-15:]))
            if obj.area>1.5*ref+30:
                obj=corridor_clip(obj,s['obj'],8+3*min(abs(f-s['last'])-1,5))
                obj=largest_cc(obj)
                if log is not None: log.append((f,k,'clipped'))
            if obj.area<6: continue
            s['obj']=obj; s['last']=f; s['areas'].append(obj.area); out[k][f]=obj
    return out
