#!/bin/bash
# sh.sh VID kind out_prefix [scale] -> jpgs
rm -f /tmp/sh_*.png; cd /home/claude/oct13 && python3 /home/claude/v3/sheet.py $1 /tmp/sh $2 | cut -c1-600 && python3 -c "
import cv2,glob
for fn in sorted(glob.glob('/tmp/sh_*.png')):
    im=cv2.imread(fn); o='$3'+fn.split('_')[-1].replace('.png','.jpg'); cv2.imwrite(o,cv2.resize(im,None,fx=${4:-0.5},fy=${4:-0.5}),[cv2.IMWRITE_JPEG_QUALITY,80]); print(o)"
