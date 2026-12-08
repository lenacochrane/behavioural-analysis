"""Register videos: python3 register.py <device folder> <stem> [<stem> ...]
e.g. python3 register.py /Users/cochral/Desktop/SLAEP/gh/f-s 2026-10-13_12-13-54_td14"""
import sys, json, os
from paths import REG, _load_reg
devdir = sys.argv[1].rstrip('/')
reg = _load_reg()
for st in sys.argv[2:]:
    reg[st] = devdir
json.dump(reg, open(REG, 'w'), indent=1, sort_keys=True)
print(f'registered {len(sys.argv) - 2} video(s) in {devdir}; {len(reg)} total')
