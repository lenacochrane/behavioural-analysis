set -e
cd /home/claude/rt/code
python3 applyfit.py && python3 lip.py && python3 orient.py && python3 assemble.py && python3 smooth.py && python3 trim.py && python3 clipvis.py && python3 fillgaps.py && python3 usemodel.py && python3 edgefix.py && python3 checks.py | grep larva && python3 onscore.py
