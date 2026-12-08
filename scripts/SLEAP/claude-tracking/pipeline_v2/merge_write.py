"""Write v2 results into a .slp WITHOUT touching anything already there.

Adds an instance for larva k in frame f only if the base file has no instance of that
track in f. Model predictions are copied exactly; everything else becomes a user Instance.

  VID=<stem> WD=/home/claude/rt/<name> python3 merge_write.py \
      --base <staged .slp: Lena's edited proofread file, or the original .tracks.slp> \
      --out  /mnt/user-data/outputs/<...>/<stem>.tracks.proofread.slp \
      --names track_0,track_1          # base-file track names for larva 0 and larva 1 (she sometimes swaps them)
      [--ranges "0:1496-1852,1:2355-2393"]   # only add inside these frame ranges (default: everywhere)
      [--final final.pkl]

Prints what it added. Decide leave/return events BEFORE running (see README) and pass --ranges
so nothing is added while a larva is over the wall.
"""
import argparse, sys, pickle, numpy as np
import sleap_io as sio
from cfg import *

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--names', default='track_0,track_1'); ap.add_argument('--ranges', default='')
ap.add_argument('--final', default='final.pkl'); ap.add_argument('--min-sep', type=float, default=15.0)
a = ap.parse_args()
NAME = dict(enumerate(a.names.split(',')))
allowed = {0: None, 1: None}
if a.ranges:
    allowed = {0: set(), 1: set()}
    for tok in a.ranges.split(','):
        k, r = tok.split(':'); s, e = map(int, r.split('-')); allowed[int(k)].update(range(s, e + 1))

d = pickle.load(open(WD + '/' + a.final, 'rb')); X, SRC, MOD = d['X'], d['SRC'], d['MOD']
M = pickle.load(open(WD + '/model.pkl', 'rb'))
H = sio.load_slp(a.base); O = sio.load_slp(PATHS[VID]['slp'])
sk = H.skeletons[0]
tr = {t.name: t for t in H.tracks}
for nm in NAME.values():
    if nm not in tr:
        t = sio.Track(name=nm); H.tracks.append(t); tr[nm] = t
ob = {lf.frame_idx: lf for lf in O.labeled_frames}; hb = {lf.frame_idx: lf for lf in H.labeled_frames}
added = {0: [], 1: []}; skipped_close = []
for f in range(N):
    for k in (0, 1):
        if allowed[k] is not None and f not in allowed[k]: continue
        s = SRC[k, f]
        if s == '' or np.isnan(X[k, f, 1, 0]): continue
        lf = hb.get(f)
        if lf is not None and any(i.track is not None and i.track.name == NAME[k] for i in lf.instances): continue
        if lf is not None and any(np.linalg.norm(i.numpy()[1] - X[k, f, 1]) < a.min_sep for i in lf.instances):
            skipped_close.append((k, f)); continue
        if s == 'model':
            pts = M[f][MOD[k, f]]['pts']
            c = [i for i in ob[f].instances if isinstance(i, sio.PredictedInstance) and np.allclose(i.numpy(), pts)]
            src = c[0]
            ps = getattr(src, 'point_scores', None)
            new = sio.PredictedInstance.from_numpy(src.numpy(), skeleton=sk, point_scores=None if ps is None else np.asarray(ps),
                                                   score=src.score, track=tr[NAME[k]])
        else:
            new = sio.Instance.from_numpy(np.asarray(X[k, f], float), skeleton=sk, track=tr[NAME[k]])
        if lf is None:
            lf = sio.LabeledFrame(video=H.videos[0], frame_idx=f, instances=[]); H.labeled_frames.append(lf); hb[f] = lf
        lf.instances.append(new); added[k].append(f)
H.labeled_frames.sort(key=lambda l: l.frame_idx)
sug = {x.frame_idx for x in H.suggestions}
for k in (0, 1):
    fs = sorted(added[k])
    for i, f in enumerate(fs):
        if i == 0 or f - fs[i - 1] > 12: sug.add(f)
H.suggestions = [sio.SuggestionFrame(video=H.videos[0], frame_idx=int(f)) for f in sorted(sug)]
H.videos[0].replace_filename(PATHS[VID]['devmp4'], open=False)
sio.save_slp(H, a.out, verbose=False)
def runs(fs):
    out = []
    for f in sorted(fs):
        if out and f - out[-1][1] <= 1: out[-1][1] = f
        else: out.append([f, f])
    return out
for k in (0, 1):
    print(NAME[k], 'added', len(added[k]), 'in', runs(added[k]))
if skipped_close: print('skipped (another instance within', a.min_sep, 'px - check by eye, contact?):', skipped_close[:40])
print('->', a.out)
