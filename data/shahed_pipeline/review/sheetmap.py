#!/usr/bin/env python3
"""Print cell -> source/clip for one review sheet, so a verdict can name what
it is rejecting instead of 'the grey ones'. Groups cells by clip so a sheet
that is really 3 screen recordings reads as 3 decisions, not 100."""
import csv, os, re, sys, collections
from pathlib import Path

rf = re.compile(r"\.rf\.[0-9a-f]+$", re.I)
S = Path(os.environ["SCRATCH"])


def clip(path):
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    stem = rf.sub("", stem)
    stem = re.sub(r"_(jpg|png|jpeg|mp4)$", "", stem, flags=re.I)
    stem = re.sub(r"[-_ ]?\(?\d{1,6}\)?$", "", stem)
    return stem[:46] or "(no filename structure)"


which = sys.argv[1] if len(sys.argv) > 1 else "candidates"
csv_name = "ranked_%s.csv" % which
rows = list(csv.DictReader(open(S / "review" / which / csv_name)))
by_sheet = collections.defaultdict(list)
for r in rows:
    by_sheet[r["sheet"]].append(r)

for sn in sys.argv[2:]:
    key = "sheet_%03d.jpg" % int(sn)
    g = collections.defaultdict(list)
    for r in by_sheet[key]:
        g[(r["source"], clip(r["path"]))].append(int(r["cell"]))
    print("=== %s  (%d cells, %d clip-groups)" % (key, len(by_sheet[key]), len(g)))
    for (src, cl), cells in sorted(g.items(), key=lambda x: -len(x[1])):
        cells.sort()
        sq = [float(r["sqrt_in"]) for r in by_sheet[key]
              if r["source"] == src and clip(r["path"]) == cl]
        rng = "%.0f-%.0fpx" % (min(sq), max(sq))
        cs = ",".join(str(c) for c in cells)
        if len(cs) > 96:
            cs = cs[:93] + "..."
        print("  %2d cells  %-30s %-34s %-10s %s"
              % (len(cells), src.split("__")[0][:30], cl[:34], rng, cs))
    print()
