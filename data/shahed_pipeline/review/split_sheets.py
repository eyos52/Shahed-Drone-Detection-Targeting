#!/usr/bin/env python3
"""Render every image of a MIXED clip group as individual review cells.

A group lands here when its representatives disagree -- part real footage,
part composite -- so a single verdict would be wrong either way. Cells are in
rank order and numbered per sheet, same shorthand as every other review pass:
"S3:12,40,77".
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


COLS, CELL, PER = 10, 165, 100
rows = list(csv.DictReader(open(S / "review/candidates/ranked_candidates.csv")))
g = collections.defaultdict(list)
for r in rows:
    g[(r["source"], clip(r["path"]))].append(r)
order = sorted(g.items(), key=lambda x: -len(x[1]))

out = S / "review" / "split"
out.mkdir(parents=True, exist_ok=True)
man = []
for gi_s in sys.argv[1:]:
    gi = int(gi_s.lstrip("Gg"))
    (src, cl), members = order[gi]
    print("G%d  %s / %s  -> %d images, %d sheets"
          % (gi, src, cl, len(members), (len(members) + PER - 1) // PER))
    for si in range((len(members) + PER - 1) // PER):
        chunk = members[si * PER:(si + 1) * PER]
        rn = (len(chunk) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * (CELL + 2), rn * (CELL + 2) + 16), (18, 18, 20))
        d = ImageDraw.Draw(sheet)
        d.text((4, 3), "G%d  %s / %s   sheet %d   cells %d-%d of %d"
               % (gi, src.split("__")[0], cl, si, si * PER, si * PER + len(chunk) - 1, len(members)),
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
            man.append({"group": "G%d" % gi, "sheet": si, "cell": ci,
                        "source": src, "path": m["path"], "sqrt_in": m["sqrt_in"]})
        sheet.save(out / ("G%d_s%02d.jpg" % (gi, si)), quality=87)

mf = out / "split_cells.csv"
with open(mf, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
    w.writeheader(); w.writerows(man)
print("-> %s  (%d cells)" % (mf, len(man)))
