# testing_methods

Test-set collection and model evaluation. Self-contained: everything here is
code and manifests, no media. The media it refers to is regenerable from these
manifests (see **Regenerating**), or lives in Box.

---

## Why this exists

The metrics saved with each model (`models/*/results.csv`, `per_class.csv`, the `test_*` folders)
are **validation** scores. The final model trains on every real frame, and its `data.yaml` has no
separate `test:` split (Ultralytics then reuses `val`), so those numbers say nothing about new
footage. This folder supplies the missing piece:

1. **A way to collect footage the model has never seen** (`discover/`, see Pipeline).
2. **A way to score the model on it** (`eval/`), with ground truth drawn by hand in CVAT
   (`annotations/`).

How the final model's training data was split, and why cross-validation by video was used
instead of a fixed test set, is written up in the dataset notes (`data_classification_fall26.md`,
in the dataset zip on Box).

## Held-out evaluation (12 clips)

12 clips collected from Telegram and YouTube *after* the original model was trained, annotated by
hand in CVAT: 3,399 frames, 1,752 shahed instances, 1,647 frames annotated empty. No shared frames
or source clips with training.

| metric | result |
|---|---|
| shahed mAP50 | 0.091 |
| shahed mAP50-95 | 0.030 |
| precision | 0.275 |
| recall @ IoU 0.5 | 0.235 |
| recall @ IoU 0.1 | 0.506 |
| false boxes on empty frames | 604 / 1,647 (36.7%) |

**Read this before quoting it:**

- It was measured on the earlier **YOLOv8s** model (`final_v7i_1280_e60`), which is no longer in
  the repo. The shipped model is the nano model `models/shahed_n_fall26/`, and it has **not** been
  re-measured on this set. `eval/evaluate.py` does that (point `W` at
  `models/shahed_n_fall26/weights/shahed_n_fall26.pt`).
- Annotation quality is uneven. Recall doubles (0.235 to 0.506) when IoU is loosened from 0.5 to
  0.1, so some boxes are loose labels, not missed targets. Treat recall as a range of 0.09-0.5.
- The false-alarm rate does not depend on box tightness.
- Negative control (`k48`, a fighter-jet clip with no shahed, 263 frames): the model called the
  aircraft `not` in 82% of frames and gave only 3 shahed false positives.

An earlier version of this README also claimed that the shahed class was 99% synthetic and that
validation leaked into train. Those statistics came from an older Roboflow export
(`shahed-y4fsd`) and **do not describe the final training set**, which is mostly real frames
(1,806 real, 600 pasted cutouts and 150 synthetic images of the shahed class). The claims were removed.

---

## Pipeline

### discover/ — find candidate footage (metadata only, no downloads)

Discovery walks *channels*, never dates: enumerating a channel's whole history
is lag-immune, so footage of a March raid posted in September is still found.
Dates are a coverage ledger, not a query.

| module | role |
|---|---|
| `manifest.py` | CSV schema + atomic upserts (existing values win, so re-runs never clobber scores) |
| `channels.py` | channel registry, reachability probe, sweep driver |
| `telegram.py` | `t.me/s/<channel>` HTML enumeration. Preview is opt-in per channel: 15/22 reachable |
| `youtube.py` | yt-dlp channel sweeps + search; `--hydrate` fills the thin flat-playlist metadata |
| `x.py` | **resolver only** — single statuses work without auth, timeline enumeration is auth-walled |
| `news.py` | RSS / WordPress REST adapters. Low yield: 1 of 3 outlets serves a readable feed |
| `events.py` | raid ledger from the Air Force Command channel (`kpszsu`), minute resolution |
| `prefilter.py` | free text scoring. `--rescore` re-evaluates rows scored under older rules |
| `triage.py` | fetch 360p proxies + contact sheets |
| `segment.py` | **shot detection + per-window target scoring** |
| `cut_segments.py` | cut the flagged windows into watchable clips |

### segment.py — the part that saves the most time

Turns "a 5-minute news package with 10 good seconds" into rows pointing at
`02:14-02:26`. Three things it does that the obvious approach does not:

- **Spatial saliency, not frame differencing.** Most of this footage is
  camera-*tracked*; the target barely moves in frame, so a temporal median
  absorbs it into the background. Measured: a clip with a visible Shahed in
  every sampled thumbnail scored `moving_frac` 0.0005 and was rejected.
- **Short windows, not whole shots.** Persistence averaged over a 47s shot
  buries a signal present for 10s of it.
- **Static-overlay suppression.** A burnt-in watermark is a bright isolated
  pixel-locked peak that wins argmax on every frame and masks the real target.
  Subtracting the temporal median of the saliency map removes it.

Known limit: the score **localizes** well but **ranks** poorly. On the first
review pass, 11 of 12 human-selected clips scored 0.20-0.25 and only one came
from the top of the ranking. Review the whole range; do not trust the ordering.

### eval/ — measure the model

| module | role |
|---|---|
| `evaluate.py` | ultralytics metrics + per-video recall + false alarms on empty frames |
| `overlay.py` | burns ground truth (green) and predictions (orange) into the same frame; sweeps recall vs IoU |
| `negtest.py` | pure-negative clip: every detection is wrong by construction |

---

## Current state

| | |
|---|---|
| candidates discovered | 4,379 |
| after prefilter | 94 keep + 391 maybe |
| clips downloaded | 371 |
| windows scored | 14,211 across 361 videos |
| cut for review | 237 (31 min) |
| annotated so far | 12 |

Yield notes for planning: the Telegram leg loses ~30% of posts to
`telegram:embed` extraction failures — **not** link rot, the rate is flat
across every month from 2025-06 to 2026-11. Human pick rate on cut segments
was ~14%.

---

## Regenerating what is not in git

No media is committed. `triage/clips` alone is 2.9 GB and every file in it is
reproducible from `manifests/candidates.csv`:

```bash
# re-fetch proxies for everything the prefilter kept
python discover/triage.py --out manifests --dest $SCRATCH/triage \
    --verdict keep,maybe --limit 500 --max-duration 1200

# score shots and windows
python discover/segment.py --clips $SCRATCH/triage/clips --out $SCRATCH/segments

# cut the flagged windows into watchable clips
python discover/cut_segments.py --segments $SCRATCH/segments/segments.csv \
    --clips $SCRATCH/triage/clips --out $SCRATCH/segments/cuts \
    --min-score 0.15 --best-per-video
```

Curated clips, review cuts, overlay videos and evidence sheets are in Box.

**Why media is not in git:** this repository is public, and the footage is
third-party news and OSINT video. The rule is to ship a manifest plus a fetch
script. The current repo shows why: the 13
original evaluation videos in `result_videos/` were committed *without* a
manifest, and all 13 source tweets now return HTTP 404. The media survived;
the provenance did not, and it cannot be reconstructed.

---

## Dependencies

`yt-dlp`, `imageio-ffmpeg`, `numpy`, `Pillow` for discovery and segmentation;
`ultralytics` for evaluation. No scipy (not available on M3), so the blur,
connected-component and line-fit code is numpy by hand.
