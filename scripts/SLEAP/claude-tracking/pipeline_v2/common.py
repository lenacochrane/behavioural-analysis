import numpy as np, cv2, os, pickle
from cfg import *
F=np.load(WD+'/full.npy',mmap_mode='r')
SH=np.load(WD+'/shift.npy')
C0=C.copy()
SHREF=np.median(SH,0)
REFF=np.all(np.abs(SH-SHREF)<0.6,axis=1)
KN=np.arange(0,N+600,600); KN[-1]=min(KN[-1],N)
_BG=None; _PB={}
_PER=pickle.load(open(WD+'/periods.pkl','rb')) if os.path.exists(WD+'/periods.pkl') else None
def period(f):
    if REFF[f]: return 'C'
    if _PER is not None:
        for i,(a,b) in enumerate(_PER):
            if a<=f<=b: return ('P',i)
    return 'T'
def center(f): return C0+(SH[f]-SHREF)
def _crop(img,x0,y0,w,h):
    out=np.zeros((h,w),np.float32)
    xs0,ys0=max(0,x0),max(0,y0); xs1,ys1=min(img.shape[1],x0+w),min(img.shape[0],y0+h)
    if xs1>xs0 and ys1>ys0: out[ys0-y0:ys1-y0,xs0-x0:xs1-x0]=img[ys0:ys1,xs0:xs1]
    return out
def frame(f,x0=0,y0=0,w=1400,h=1400):
    return _crop(F[f],x0,y0,w,h)
def _seg(f,x0,y0,w,h):
    global _BG
    if _BG is None: _BG=np.load(WD+'/segbg.npy',mmap_mode='r')
    i=min(len(KN)-2,f//600); a=(f-KN[i])/float(KN[i+1]-KN[i])
    return (1-a)*_crop(_BG[i],x0,y0,w,h)+a*_crop(_BG[i+1],x0,y0,w,h)
def bg(f,x0=0,y0=0,w=1400,h=1400):
    p=period(f)
    if p=='C': return _seg(f,x0,y0,w,h)
    if isinstance(p,tuple):
        i=p[1]
        if i not in _PB: _PB[i]=np.load(WD+f'/bgP{i}.npy')
        return _crop(_PB[i],x0,y0,w,h)
    s=SH[f]-SHREF; m=6
    big=_seg(f,x0-m,y0-m,w+2*m,h+2*m)
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    return cv2.remap(big,xx+m-np.float32(s[0]),yy+m-np.float32(s[1]),cv2.INTER_LINEAR)
def diff(f,x0=0,y0=0,w=1400,h=1400,s=1.0):
    return cv2.GaussianBlur(bg(f,x0,y0,w,h)-frame(f,x0,y0,w,h),(0,0),s)
def radius(x,y,f=None):
    c=C0 if f is None else center(f)
    return np.hypot(x-c[0],y-c[1])-R
