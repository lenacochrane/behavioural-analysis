import numpy as np, cv2
import segfit2, common
from cfg import *
_d=common.diff
def fdiff(f,x0=0,y0=0,w=1400,h=1400,s=1.0):
    m=12
    d=_d(f,x0-m,y0-m,w+2*m,h+2*m,s=2.0)
    sig=1.4826*np.median(np.abs(d-np.median(d)))+0.15
    out=np.maximum(d,0)/sig*3.0      # larva in the groove is darker than the background; brighter streaks ignored
    return out[m:m+h,m:m+w]
def faint_candidates(f,obj,Lref,topk=30):
    old=segfit2.diff; segfit2.diff=fdiff
    try: return segfit2.candidates(f,obj,Lref,topk=topk)
    finally: segfit2.diff=old
