import cv2, numpy as np, sys, json
def compute(mp4, out):
    cap=cv2.VideoCapture(mp4); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want=set(np.linspace(5,n-1,180).astype(int).tolist()); fr=[]
    for f in range(n):
        ok,im=cap.read()
        if not ok: break
        if f in want: fr.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    bg=np.median(np.stack(fr),0).astype(np.uint8)
    c=cv2.HoughCircles(cv2.GaussianBlur(bg,(0,0),2),cv2.HOUGH_GRADIENT,dp=1,minDist=5,param1=60,param2=40,minRadius=430,maxRadius=500)
    np.save(out+"_bg.npy",bg)
    return n, (c[0][:5].tolist() if c is not None else None)
if __name__=="__main__":
    print(compute(sys.argv[1],sys.argv[2]))
