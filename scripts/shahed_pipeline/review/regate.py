#!/usr/bin/env python3
"""Rebuild the review buckets with polygon-aware labels.

Membership only needs the label file and the image dimensions, both already
on hand, so this re-gates without re-reading a single image. The expensive
features (bg_edge_den, noise_ratio) are also wrong for the polygon sources
because they blank the box region -- but those only affect ORDER inside a
bucket, and every bucket here is being reviewed end to end, so order is moot.

Writes master.csv: one row per scored image, with the corrected size, the
bucket it truly belongs in, and whether Andy has already seen it.
"""
import csv, glob, json, math, sys
from pathlib import Path

sys.path.insert(0, "pipeline/scripts/shahed_pipeline")
from labels import parse_file

POOL = Path("shahed_pool")
cmap = json.loads(Path("pipeline/scripts/shahed_pipeline/class_map.json").read_text())
DROPPED = {k for k, v in cmap.items() if isinstance(v, dict) and v.get("_all") == "drop"}


def shahed_idxs(src):
    v = cmap.get(src)
    return {int(k) for k, t in v.items() if k.isdigit() and t == "shahed"} if isinstance(v, dict) else set()


def label_path(rel):
    p = list(Path(rel).parts)
    if "images" not in p:
        return None
    i = len(p) - 1 - p[::-1].index("images")
    return Path(POOL, *p[:i], "labels", *p[i + 1:]).with_suffix(".txt")


seen = {r["path"] for r in csv.DictReader(open("review/rejects/ranked_rejects.csv"))}
seen |= {r["path"] for r in csv.DictReader(open("review/split/split_cells.csv"))}

rows = []
for f in sorted(glob.glob("scores/features_*.csv")):
    rows += [r for r in csv.DictReader(open(f)) if not r.get("err")]
print("scored rows: %d" % len(rows), flush=True)

out = []
for n, r in enumerate(rows):
    if n % 5000 == 0:
        print("  %d/%d" % (n, len(rows)), flush=True)
    src = r["source"]
    if src in DROPPED:
        out.append(dict(path=r["path"], source=src, sqrt_in="", bucket="A_wrong_subject",
                        seen="0", img_w=r["img_w"], img_h=r["img_h"]))
        continue
    lp = label_path(r["path"])
    boxes = [(cx, cy, w, h) for c, cx, cy, w, h in (parse_file(lp) if lp else [])
             if c in shahed_idxs(src)]
    if not boxes:
        out.append(dict(path=r["path"], source=src, sqrt_in="", bucket="B_no_shahed_box",
                        seen="1" if r["path"] in seen else "0",
                        img_w=r["img_w"], img_h=r["img_h"]))
        continue
    W0, H0 = float(r["img_w"]), float(r["img_h"])
    big = max(boxes, key=lambda b: b[2] * b[3])
    sq = math.sqrt(big[2] * W0 * big[3] * H0) * (640 / max(W0, H0))
    bucket = ("C1_under16" if sq < 16 else
              "C2_over256" if sq > 256 else "C4_in_band")
    out.append(dict(path=r["path"], source=src, sqrt_in=round(sq, 2), bucket=bucket,
                    seen="1" if r["path"] in seen else "0",
                    img_w=r["img_w"], img_h=r["img_h"]))

with open("review/master.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader(); w.writerows(out)

import collections
c = collections.Counter(r["bucket"] for r in out)
s = collections.Counter(r["bucket"] for r in out if r["seen"] == "1")
print("\n%-18s %7s %9s %9s" % ("bucket", "total", "seen", "TO REVIEW"))
for k in ("A_wrong_subject", "B_no_shahed_box", "C1_under16", "C2_over256", "C4_in_band"):
    print("%-18s %7d %9d %9d" % (k, c[k], s[k], c[k] - s[k]))
print("%-18s %7d %9d %9d" % ("TOTAL", sum(c.values()), sum(s.values()),
                             sum(c.values()) - sum(s.values())))
