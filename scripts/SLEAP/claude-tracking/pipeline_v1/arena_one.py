import sys, json, os, numpy as np, cv2
sys.path.insert(0,'/home/claude/oct13'); from paths import P; from bgarena import compute
v=sys.argv[1]; compute(P[v]['mp4'],f'/home/claude/oct13/{v}')
bg=np.load(f'/home/claude/oct13/{v}_bg.npy')
c=cv2.HoughCircles(cv2.GaussianBlur(bg,(0,0),2),cv2.HOUGH_GRADIENT,dp=1,minDist=3,param1=60,param2=30,minRadius=455,maxRadius=490)[0]
cx,cy,r=np.median(c[:5],0)
json.dump([float(cx),float(cy),float(r)],open(f'/home/claude/oct13/{v}_arena.json','w'))
im=cv2.cvtColor(bg,cv2.COLOR_GRAY2BGR); cv2.circle(im,(int(cx),int(cy)),int(r),(0,0,255),3)
cv2.putText(im,v[-4:],(30,80),0,2.5,(0,0,255),5); cv2.imwrite(f'/home/claude/oct13/{v}_arena.png',cv2.resize(im,(350,350)))
print(v,[round(x) for x in (cx,cy,r)])
