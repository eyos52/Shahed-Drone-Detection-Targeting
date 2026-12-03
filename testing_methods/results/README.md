# Results

> **Scope note.** `evaluation_overlays/` and `eval_shahed_n_fall26.txt` are for the shipped nano
> model (`models/shahed_n_fall26/`). `training_data_evidence/` and the "numbers" table at the bottom
> describe the *earlier* Roboflow export and the YOLOv8s model, not the final training set.
> Current numbers are in `../README.md`.

Exhibits for the held-out evaluation. Small and self-contained; the full media
set is in Box under `Senior Design TI Drone/Test Video Set/`.

## evaluation_overlays/

The 12 annotated test clips with **ground truth in green** and **model
predictions in orange** burned into the same frame. Confidence is printed on
each prediction, IoU whenever both boxes appear, and frames are tagged `MISS`
or `FALSE ALARM`.

Watching these answers the question aggregate metrics cannot: when the model
fails, is it missing the target, or is the label in the wrong place?

`k48_negative_overlay.mp4` is the control — a fighter jet, no Shahed present,
so every orange box is wrong by construction. The model called the aircraft
`not` in 82% of frames and produced 3 Shahed false positives in 263 frames.

## training_data_evidence/

**`convention_night.jpg`** — the 24 darkest Shahed-annotated images in the
training set, each with its annotation drawn and a 3x crop around it. Every one
is a 3D render: CGI airframes on procedural cloud backdrops, several showing
the backdrop geometry's hard quadrilateral edge in frame. This is the single
clearest picture of why the reported metrics do not transfer — the model's
night-time training data is synthetic, and night is the primary operational
case.

**`convention_day.jpg`** — the brightest frames, for comparison.

**`leakage_sheet_*.jpg`** — frames from the original 13 evaluation videos
paired with their nearest training images by perceptual hash, sorted most
similar first. 142 of 430 sampled frames matched a training image at Hamming
distance <= 8, against a measured chance-collision floor of 8.9%.

## The numbers these support

| | held-out set | repository reports |
|---|---|---|
| shahed mAP50 | 0.091 | 0.845 |
| shahed mAP50-95 | 0.030 | 0.700 |
| precision | 0.275 | 0.993 |
| recall @ IoU 0.5 | 0.235 | 0.844 |
| recall @ IoU 0.1 | 0.506 | — |
| false alarms on empty frames | 604 / 1,647 (36.7%) | never measured |

Annotation quality on the held-out set is uneven — recall more than doubles
when IoU is loosened from 0.5 to 0.1, which means some boxes are loose rather
than the detections being absent. Treat recall as a **0.09-0.5 range**, not a
point estimate. The false-alarm rate does not depend on box tightness.

Measured against `models/final_v7i_1280_e60/weights/last.pt` (YOLOv8s). The
team has since moved to the nano model in `models/shahed_n_fall26/`;
these detection numbers should be re-measured against it before being quoted.
The dataset findings are properties of the data and apply to any model trained
on it.
