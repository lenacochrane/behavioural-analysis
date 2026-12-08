#!/bin/bash
v=$1; cd /home/claude/oct13   # setup.sh copies pipeline_v1 here
python3 arena_one.py $v > log_ar_$v.txt 2>&1 && python3 fgscore.py $v > log_fg_$v.txt 2>&1 && python3 run_track.py $v > log_trk_$v.txt 2>&1 && python3 pipeline3.py $v > log_p3_$v.txt 2>&1
echo "$v exit $?"
