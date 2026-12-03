#!/usr/bin/env python3
"""Render a whole review bucket to contact sheets, ordered by source.

Ordered by source, not by score: every bucket here is reviewed end to end, so
ranking buys nothing, while keeping same-source frames contiguous means a run
of near-identical images can be judged in one glance instead of a hundred.

No boxes are drawn. Two of these buckets are being read precisely to find
what the annotation MISSED, and an overlay would steer the eye to whatever
the original annotator already found.

Usage:  bucket_sheets.py B_no_shahed_box [more buckets...]
"""
import csv, os, sys, collections
from pathlib import Path
from PIL import Image, ImageDraw

S = Path(os.environ["SCRATCH"])
POOL = S / "shahed_pool"
COLS, CELL, PER = 10, 165, 100

master = list(csv.DictReader(open(S / "review/master.csv")))

for bucket in sys.argv[1:]:
    rows = [r for r in master if r["bucket"] == bucket and r["seen"] == "0"]
    # biggest source first, not alphabetical: the bulk of a bucket is where
    # its value is, and alphabetical order buried 5,014 bird-bearing frames
    # behind 224 empty CCTV stills from a source already rejected by clip
    n = collections.Counter(r["source"] for r in rows)
    rows.sort(key=lambda r: (-n[r["source"]], r["source"], r["path"]))
    out = S / "review" / bucket
    out.mkdir(parents=True, exist_ok=True)
    n_sheets = (len(rows) + PER - 1) // PER
    print("%s: %d images -> %d sheets" % (bucket, len(rows), n_sheets), flush=True)

    man = []
    for si in range(n_sheets):
        chunk = rows[si * PER:(si + 1) * PER]
        rn = (len(chunk) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * (CELL + 2), rn * (CELL + 2) + 16), (18, 18, 20))
        d = ImageDraw.Draw(sheet)
        srcs = collections.Counter(c["source"].split("__")[0] for c in chunk)
        d.text((4, 3), "%s  sheet %d/%d   %s" % (bucket, si, n_sheets - 1,
               ", ".join("%s(%d)" % (k, v) for k, v in srcs.most_common(4))),
               fill=(255, 220, 90))
        for ci, m in enumerate(chunk):
            x, y = (ci % COLS) * (CELL + 2), (ci // COLS) * (CELL + 2) + 16
            try:
                with Image.open(POOL / m["path"]) as im:
                    th = im.convert("RGB")
                    th.thumbnail((CELL, CELL), Image.LANCZOS)
                    sheet.paste(th, (x + (CELL - th.width) // 2, y + (CELL - th.height) // 2))
            except Exception:
                d.rectangle([x, y, x + CELL, y + CELL], fill=(80, 20, 20))
            t = str(ci)
            d.rectangle([x, y, x + 7 + 7 * len(t), y + 13], fill=(0, 0, 0))
            d.text((x + 3, y + 2), t, fill=(255, 220, 90))
            man.append({"sheet": "sheet_%03d.jpg" % si, "cell": ci, "source": m["source"],
                        "path": m["path"], "sqrt_in": m["sqrt_in"],
                        "score": "", "cluster_bg_size": ""})
        sheet.save(out / ("sheet_%03d.jpg" % si), quality=87)
        if si % 10 == 0:
            print("   sheet %d" % si, flush=True)

    with open(out / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader(); w.writerows(man)
    print("   -> %s" % (out / "cells.csv"), flush=True)
