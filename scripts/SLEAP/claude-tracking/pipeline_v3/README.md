# pipeline_v3 (Oct 21 2026 session) - gap filling without holes

Rule added by Lena: NO holes inside a track unless the larva has left (over the lip).

Per video (after v1 run_one.sh):
1. `python3 radsum.py / outside_chk.py <stem>` - wall excursions; `look.py <stem> k a-b:step out.png` to check every leave/return by eye.
2. `sheet.py <stem> out fills|contacts` (env PK=<pkl suffix>) - contact sheets of every fill / contact.
3. Dark wall/groove gaps (model misses larvae in the darker part of the wall):
   decode.py + mkbg.py (v2) into WD, then
   `mkbase.py <stem> base.pkl` -> `genfill.py base.pkl gf.pkl` (VID, WD env; optional RMAX="k:a-b:dr" to ignore the reflection beyond R+dr)
   -> `shortinterp.py gf.pkl 3` (1-3 frame / contact gaps: interpolate) -> `gsheet2.py gf.pkl 10 out` to view
   -> merge into a fix3-style pkl and `FINBASE=<suffix> fin.py <stem> --note ...`.
   `pick.py` chooses v1 vs genfill per frame by image support.
4. `fin.py <stem> [--drop k:a-b] [--cut k:a-b] [--note "k:a-b:text;..."]` writes the proofread slp + review CSV into
   /mnt/user-data/outputs/<root>/<folder>/; it now interpolates every non-left gap (no holes) and flags start/end gaps.
   Notes: no ';' inside a note's text.
5. Lena's edited file (td20 example): load her slp, keep frames she edited, only add instances where her track is missing.

## Nov 26 2026 additions (39 videos of Nov 24/25)
- `run_track.py`: env `JUNKHARD=8` drops detections on static spots (fg < 8) entirely, also for continuation.
  Use when a track sits still on a wall mark for hundreds of frames (2026-11-25_15-21-40_td10: dark mark at 470,1142).
- `fin.py --unassign "k:a-b"`: removes model poses that are NOT on this larva (mark/reflection) and re-interpolates them (no holes).
- `review/` (run from anywhere; they read /home/claude/oct13/<stem>_fix3.pkl):
  `rev.py <stem>` text summary (left runs, fills, body beyond R+46, steps, stationary stretches);
  `radplot.py <stem> out.png` rmax-R over time per larva; `lk.sh <stem> k frames out.jpg [hw] [scale] [pkl]` small look.py sheet;
  `full.py <stem> f1,f2,.. out.jpg` whole-dish thumbnails; `strip.py` unwrapped rim strips (where did it go along the lip);
  `fills.py <stem> k minlen` frames to view for long fills; `relabel.py <stem> a b` move track_1 a..b to track_0 (then FINBASE=rl fin.py);
  `holes.py *.slp` check no holes in written files.
