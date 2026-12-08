import cv2,numpy as np,sys
out=sys.argv[1]; sc=float(sys.argv[2]); fs=sys.argv[3:]
ims=[cv2.imread(f) for f in fs]; w=max(i.shape[1] for i in ims)
ims=[cv2.copyMakeBorder(i,0,0,0,w-i.shape[1],cv2.BORDER_CONSTANT) for i in ims]
cv2.imwrite(out,cv2.resize(np.vstack(ims),None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA))
