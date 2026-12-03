#!/usr/bin/env python3
"""Build the held-out test set that evaluate.py, overlay.py and negtest.py read.

Inputs are committed in this repository: annotations/clips/*.mp4 and annotations/labels.csv
(frame numbers index those exact files). Output goes to testing_methods/testset/ (git-ignored):

  ds/images/test/<clip>_<frame>.jpg   every frame of the 11 positive clips
  ds/labels/test/<clip>_<frame>.txt   YOLO labels, class 1 = shahed (empty file = annotated empty)
  ds/data.yaml                        names 0 not, 1 shahed
  frames_neg/frame_%06d.jpg           k48, the fighter-jet clip with no shahed (negtest.py)

Usage: python eval/build_testset.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent.parent
CLIPS = HERE / "annotations" / "clips"
LABELS = HERE / "annotations" / "labels.csv"
OUT = HERE / "testset"
NEG = "k48"

boxes = defaultdict(list)
for r in csv.DictReader(LABELS.open()):
    if r["cls"]:
        boxes[(r["clip"], int(r["frame"]))].append((r["cx"], r["cy"], r["w"], r["h"]))

(OUT / "ds/images/test").mkdir(parents=True, exist_ok=True)
(OUT / "ds/labels/test").mkdir(parents=True, exist_ok=True)
(OUT / "frames_neg").mkdir(parents=True, exist_ok=True)
(OUT / "ds/data.yaml").write_text(
    f"path: {OUT / 'ds'}\ntrain: images/test\nval: images/test\ntest: images/test\n"
    "names:\n  0: not\n  1: shahed\n")

total = 0
for clip in sorted(CLIPS.glob("k*.mp4")):
    tag = clip.name.split("_")[0]
    cap = cv2.VideoCapture(str(clip))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if tag == NEG:
            cv2.imwrite(str(OUT / "frames_neg" / f"frame_{i + 1:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            stem = f"{tag}_{i:05d}"
            cv2.imwrite(str(OUT / "ds/images/test" / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / "ds/labels/test" / f"{stem}.txt").write_text(
                "".join(f"1 {cx} {cy} {w} {h}\n" for cx, cy, w, h in boxes.get((tag, i), [])))
            total += 1
        i += 1
    print(f"{tag}: {i} frames")
print(f"test images: {total}")
