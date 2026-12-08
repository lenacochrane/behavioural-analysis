#!/bin/bash
# Full v2 run for one video. Needs pipeline_v1 run first (run_one.sh) for the arena and identity anchors.
#   VID=<stem> WD=/home/claude/rt/<short name> nohup sh run_v2.sh > $WD/run.log 2>&1 &
# Takes ~20 min. Run in the background (bash calls time out after 10 min).
set -e
cd /home/claude/rt/code
mkdir -p $WD
python3 decode.py $VID $WD                 # full-res frame cache (~7 GB) + frame registration
python3 mkmodel.py                          # model predictions from the original .tracks.slp
python3 oldid.py                            # identities from the v1 run (anchors)
python3 mkbg.py                             # rolling backgrounds
python3 noise.py > /dev/null
NF=$(python3 -c "import numpy as np;print(np.load('$WD/full.npy',mmap_mode='r').shape[0])")
python3 detfull.py 0 1800 > $WD/det0.log 2>&1 & python3 detfull.py 1800 $NF > $WD/det1.log 2>&1 & wait
python3 mergeblobs.py; python3 groups.py > /dev/null; python3 anchors.py; python3 reflflags.py; python3 staticflag.py; python3 refs.py
python3 runv.py                             # first identity paths
# second pass with a larva-free background (paths used to mask the larvae out)
python3 mkbg2.py; python3 noise.py > /dev/null
mkdir -p $WD/pass1 && mv $WD/blobs_*.pkl $WD/pass1/ 2>/dev/null || true
python3 detfull.py 0 1800 > $WD/det0.log 2>&1 & python3 detfull.py 1800 $NF > $WD/det1.log 2>&1 & wait
python3 mergeblobs.py; python3 groups.py > /dev/null; python3 anchors.py; python3 reflflags.py; python3 staticflag.py; python3 refs.py
python3 runv.py
python3 poses1.py; python3 build.py; python3 fitdp.py
sh post.sh                                  # orientation, smoothing, trimming, checks -> $WD/final.pkl
# NOTE: gapfill.py / gapclean.py (faint detections) are NOT run: they filled larvae seen through the wall.
echo ALLDONE
