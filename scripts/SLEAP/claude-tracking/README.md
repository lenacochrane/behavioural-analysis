# claude-tracking

Code, rules and a to-do log so Claude can proofread SLEAP two-larva tracks without rebuilding everything in chat.

## For Lena: how to use it

1. Open a Cowork session with these folders connected: the SLAEP data folder(s) you want worked on, and this `claude-tracking` folder.
2. Put what you want done in `proofreading_log.csv` (one row per video or problem). Example: `si/f-s, 2026-10-13_11-54-26_td5, track_1, 1496-1852, todo, larva comes back ~1502 but is missing`.
3. Say: **"Use claude-tracking: work through the open rows in the log."**
4. Claude fixes those, writes the `.tracks.proofread.slp` next to the video (merging into your version if you've edited it), updates `proofread_review.csv` in that folder, and sets the row to `done-check`.
5. You check in SLEAP. Mark the row `ok`, or write what's wrong and set it back to `todo`.

Short, fresh chats per batch work better than one long chat.

## For Claude: start of every session

1. Read `RULES.md` (Lena's rules; they override the code) and `proofreading_log.csv`.
2. Stage this folder into the workspace and run `sh setup.sh <staged path>`. It copies the code to `/home/claude/oct13` (v1) and `/home/claude/rt/code` (v2) and checks packages.
3. Register and stage each video:
   `python3 /home/claude/oct13/register.py /Users/cochral/Desktop/SLAEP/<root>/<folder> <stem>`,
   then stage `<stem>.tracks.slp`, `<stem>.mp4`, and her `<stem>.tracks.proofread.slp` if it exists.
4. Choose the smallest fix that answers the log row. Don't re-run whole videos for a single problem.

## Pipeline

**v1 (`pipeline_v1/`, fast, whole-video first pass).** `sh run_one.sh <stem>` runs, in order:
- arena (dish centre/radius),
- foreground scores,
- identity tracking (`run_track.py`),
- gap filling (`pipeline3.py`).

Then `python3 write3.py <stem> <outdir>` writes the proofread `.slp` plus review rows.

Known weakness: the rim/wall. It treats larvae on the outer lip as gone, and it can latch onto static marks.

**v2 (`pipeline_v2/`, dense, for problem videos).** It runs after v1, because it uses v1's arena and identities as anchors:
- dense blob detection against larva-free backgrounds,
- Viterbi identity paths over the whole video (`vit.py`, `runv.py`),
- poses fitted to the actual larva (`segfit2.py`, `fitdp.py`),
- head-first orientation (`orient.py`),
- cleanup (`post.sh`).

Run: `VID=<stem> WD=/home/claude/rt/<name> nohup sh run_v2.sh > $WD/run.log 2>&1 &` (about 20 min, about 7 GB of frame cache; delete `$WD/full.npy` afterwards).

Results are in `$WD/final.pkl`: `X[2,N,3,2]` poses (head, body, tail) and `SRC` (where each pose came from):
- `model` = model prediction
- `fit`, `mask`, `edge`, `lip`, `interp` = added on the larva
- `*` = replaced a collapsed prediction

**Leave/return is not automatic in v2.** v2 will follow a larva along the rim even after it has gone over the wall. Before writing, decide each larva's leave/return events by eye:
- use `kymo2.py` (rim kymograph) and `fixview.py` / `movview.py` (frame strips),
- the larva goes over the outer lip, then is only seen through the wall = left.

Then write only the in-dish ranges:
`python3 merge_write.py --base <her file or original> --out <file> --names <her track names> --ranges "0:a-b,1:c-d"`.

This never touches existing instances. `gapfill.py` / `gapclean.py` (faint detections) are kept for reference only; they filled larvae seen through the wall. Don't use them.

**Viewing.** Look at the actual frames before saving anything:
- `review.py` (contact sheets),
- `movview.py` / `fixview.py` (raw + difference strips),
- `kymo2.py` (rim kymograph),
- `gridview.py` (zoom with a pixel grid, for manual poses via `ovr.py`).

`pipeline_v2/examples/` has the one-off scripts used for td13 (track stuck on a wall mark), td14 and td5.

## Geometry notes

- R = inner agar edge, fitted per video (Hough on the median background).
- The groove is at about R+30..40; the outer lip is at about R+44 (black beyond).
- Reflections appear as the darker, outer shape in the wall.

## Known issues / history

- Blue-lit videos (Oct 13 td17 in gh/f-s; Oct 5 td3 in si/f-s): the model found no larvae. They need re-tracking in SLEAP first.
- The model collapses to dots on larvae at the rim. Adding rim/groove frames to the SLEAP training set would cut most of this proofreading.
