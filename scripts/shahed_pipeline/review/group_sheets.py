#!/usr/bin/env python3
"""One ROW per clip group, N representatives spread evenly through the group.

Evenly spaced, not top-scoring: the point is to see whether a group is
homogeneous. Taking the best members would hide exactly the mixing we need
to detect, and a mixed group gets split for individual review rather than
decided in bulk.
"""
import csv, os, re, sys, collections
from pathlib import Path
from PIL import Image, ImageDraw

S = Path(os.environ["SCRATCH"])
POOL = S / "shahed_pool"
rf = re.compile(r"\.rf\.[0-9a-f]+$", re.I)


def clip(path):
    s = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    s = rf.sub("", s)
    s = re.sub(r"_(jpg|png|jpeg|mp4)$", "", s, flags=re.I)
    s = re.sub(r"[-_ ]?\(?\d{1,6}\)?$", "", s)
    return s[:46] or "(nostruct)"


MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 20
REPS, CELL, LBL = 12, 190, 132

rows = list(csv.DictReader(open(S / "review/candidates/ranked_candidates.csv")))
g = collections.defaultdict(list)
for r in rows:
    g[(r["source"], clip(r["path"]))].append(r)
big = sorted(((k, v) for k, v in g.items() if len(v) >= MIN), key=lambda x: -len(x[1]))
print("%d groups >= %d images, %d images total" % (len(big), MIN, sum(len(v) for _, v in big)))

out = S / "review" / "groups"
out.mkdir(parents=True, exist_ok=True)
PER = 12
man = []
for si in range((len(big) + PER - 1) // PER):
    chunk = big[si * PER:(si + 1) * PER]
    sheet = Image.new("RGB", (LBL + REPS * (CELL + 2), len(chunk) * (CELL + 2)), (18, 18, 20))
    d = ImageDraw.Draw(sheet)
    for ri, ((src, cl), members) in enumerate(chunk):
        gi = si * PER + ri
        y = ri * (CELL + 2)
        d.rectangle([0, y, LBL - 2, y + CELL], fill=(32, 32, 38))
        d.text((4, y + 6), "G%d" % gi, fill=(120, 220, 255))
        d.text((4, y + 22), "%d img" % len(members), fill=(255, 220, 90))
        d.text((4, y + 38), src.split("__")[0][:17], fill=(200, 200, 200))
        d.text((4, y + 52), cl[:17], fill=(160, 160, 160))
        sq = [float(m["sqrt_in"]) for m in members]
        d.text((4, y + 70), "%.0f-%.0fpx" % (min(sq), max(sq)), fill=(160, 220, 160))
        # evenly spaced through the group, in rank order
        step = max(len(members) // REPS, 1)
        picks = members[::step][:REPS]
        for ci, m in enumerate(picks):
            x = LBL + ci * (CELL + 2)
            try:
                with Image.open(POOL / m["path"]) as im:
                    th = im.convert("RGB")
                    th.thumbnail((CELL, CELL), Image.LANCZOS)
                    sheet.paste(th, (x + (CELL - th.width) // 2, y + (CELL - th.height) // 2))
            except Exception:
                d.rectangle([x, y, x + CELL, y + CELL], fill=(80, 20, 20))
            d.rectangle([x, y, x + 20, y + 12], fill=(0, 0, 0))
            d.text((x + 3, y + 1), str(ci), fill=(255, 220, 90))
            man.append({"group": gi, "rep": ci, "source": src, "clip": cl,
                        "group_size": len(members), "path": m["path"]})
    sheet.save(out / ("groups_%02d.jpg" % si), quality=88)
    print("  groups_%02d.jpg  rows %d-%d" % (si, si * PER, si * PER + len(chunk) - 1))

with open(out / "group_reps.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
    w.writeheader(); w.writerows(man)
print("-> %s" % (out / "group_reps.csv"))
