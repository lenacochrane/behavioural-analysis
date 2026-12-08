# Proofreading rules (from Lena)

These override anything the code does. Read before every session.

## Leaving the dish

- A track may only have missing frames when the larva has **left the dish**.
- Leaving = the larva goes **over the wall** (out over the outer lip of the dish). Watch for that event and ask: *did it actually go over or not?*
- A larva moving along the edge in the narrow outer gap (just inside the black) and visibly crawling is still tracked - Lena, td5 1590-1620. Do not call it "left" unless it is really gone.
- Once it has gone over the wall, **stop tracking it**, even if it can still be faintly seen *through* the wall or in the groove behind the wall. Seeing it through the wall is not being in the dish.
- Resume only when it clearly **comes back over the wall** into the dish (e.g. it reappears on the outer edge and crawls back onto the rim).
- A larva still in the dish but on the inner wall, climbing into the groove, crawling along the rim, or straddling/crossing the edge **is in the dish** and must be tracked, on the real larva.
- If unsure whether it is in or out: add nothing, flag the range in the review CSV.

## Don't add random or unhelpful instances

- **No holes in a track.** Inside a track there must be NO missing frames unless the larva has actually left the dish (over the wall). If an added/model pose is doubtful (contact, wall), replace it with an interpolated pose on the larva and flag it - never leave the frame empty. (Lena, 2026-10-21)

- Every added instance sits on the actual larva at its real size. Not beside it on empty agar, not 10-15 px off, not on a streak or mark on the wall.
- Never on a reflection (the reflection is the darker *outer* shape in the wall; take the inner, real larva).
- No jumps between consecutive frames. No instances much bigger than the animal, especially at the edge.
- Weak evidence: leave empty and flag, don't guess.

## Model predictions

- Never edit predictions that are on the animal, even if they could be better (this caused head/tail swaps). Lena fixes interactions herself.
- Only add instances to fill genuine gaps: broken tracks, or frames where the larva is in the dish and has no prediction.
- Link broken tracks into two consistent identities; check identities when the larvae pass each other.
- Predictions that collapsed to a dot (a few px long) at the rim have been replaced with a full-length instance on the larva, and listed in the CSV.

## Head and tail (added instances)

- A moving larva moves head-first: orient using sustained movement over many sequential frames.
- Keep head position continuous with neighbouring frames.

## Her files

- Before changing a file, check whether she edited it (compare with the last version written). If yes: merge into **her** version, change only what's needed, never overwrite her edits.
- She sometimes swaps track names (track_0/track_1) in her edited file: keep her naming.
- If she says not to edit a file again, don't.
- Checked files get moved out of the SLAEP folders; ask where a file is rather than assuming.

## Checking and reporting

- Before saving, look at every added stretch on the video (actual frames), especially wall crossings, leave/return events and contacts.
- Report briefly: what was added, what was left empty and why, what to check.
