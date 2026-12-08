#!/bin/bash
# lk.sh VID k spec out [hw] [scale] -> jpg
python3 /home/claude/v3/look.py $1 $2 $3 /tmp/lk.png ${5:-45} ${7:-fix3} >/dev/null && python3 -c "
import cv2; im=cv2.imread('/tmp/lk.png'); cv2.imwrite('$4',cv2.resize(im,None,fx=${6:-0.6},fy=${6:-0.6}),[cv2.IMWRITE_JPEG_QUALITY,80])"
