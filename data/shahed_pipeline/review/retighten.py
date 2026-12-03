#!/usr/bin/env python3
"""Recompute a tight box for a dark airframe on a plain light background.

Only valid for studio/wall shots -- it assumes one dominant dark object.
Otsu split, one erosion to break off suspension wires, largest connected
component, then the erosion is given back on each side.
"""
import csv, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

N = 240  # working resolution


def otsu(g):
    hist, _ = np.histogram(g, bins=256, range=(0, 256))
    tot = hist.sum()
    w0 = np.cumsum(hist)
    w1 = tot - w0
    lv = np.arange(256)
    s0 = np.cumsum(hist * lv)
    s1 = s0[-1] - s0
    ok = (w0 > 0) & (w1 > 0)
    var = np.zeros(256)
    var[ok] = w0[ok] * w1[ok] * (s0[ok] / w0[ok] - s1[ok] / w1[ok]) ** 2
    return int(var.argmax())


def erode(m):
    p = np.pad(m, 1, constant_values=False)
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out &= p[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]
    return out


def largest_component(m):
    lab = np.zeros(m.shape, np.int32)
    cur, best, best_n = 0, None, 0
    H, W = m.shape
    for y in range(H):
        for x in range(W):
            if not m[y, x] or lab[y, x]:
                continue
            cur += 1
            stack, n = [(y, x)], 0
            lab[y, x] = cur
            ys, xs = [], []
            while stack:
                cy, cx = stack.pop()
                n += 1; ys.append(cy); xs.append(cx)
                for ny, nx in ((cy-1, cx), (cy+1, cx), (cy, cx-1), (cy, cx+1)):
                    if 0 <= ny < H and 0 <= nx < W and m[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = cur
                        stack.append((ny, nx))
            if n > best_n:
                best_n, best = n, (min(ys), max(ys), min(xs), max(xs))
    return best, best_n


def tight_box(path, roi=None):
    """roi = (x0,y0,x1,y1) normalised. Needed when the frame holds a dark
    region larger than the aircraft -- a wooden floor, a doorway, a shadow --
    which would otherwise win the largest-component test."""
    im = Image.open(path).convert("L").resize((N, N), Image.LANCZOS)
    g = np.asarray(im, np.uint8)
    rx0 = ry0 = 0
    if roi:
        rx0, ry0 = int(roi[0] * N), int(roi[1] * N)
        rx1, ry1 = int(roi[2] * N), int(roi[3] * N)
        g = g[ry0:ry1, rx0:rx1]
    t = otsu(g)
    dark = g < t
    if dark.mean() > 0.5:          # object must be the minority class
        dark = ~dark
    e = erode(dark)
    if not e.any():
        e = dark
    (y0, y1, x0, x1), n = largest_component(e)
    y0, x0 = max(y0 - 1, 0), max(x0 - 1, 0)      # give back the erosion
    y1 = min(y1 + 1, g.shape[0] - 1)
    x1 = min(x1 + 1, g.shape[1] - 1)
    cx = (x0 + x1 + 1 + 2 * rx0) / 2 / N
    cy = (y0 + y1 + 1 + 2 * ry0) / 2 / N
    w = (x1 - x0 + 1) / N
    h = (y1 - y0 + 1) / N
    return cx, cy, w, h, n / (N * N)


if __name__ == "__main__":
    out = Path(os.environ["SCRATCH"]) / "dataset_v1"
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    for arg in sys.argv[1:]:
        ci, _, roi_s = arg.partition("@")
        ci = int(ci)
        roi = tuple(float(v) for v in roi_s.split(",")) if roi_s else None
        r = rows[ci]
        ip = out / "images" / r["new_name"]
        lp = (out / "labels" / r["new_name"]).with_suffix(".txt")
        old = lp.read_text().split()
        cx, cy, w, h, frac = tight_box(ip, roi)
        print("cell %-3d %s %s:%s" % (ci, r["source"].split("__")[0], r["review_sheet"], r["review_cell"]))
        print("   old  %s" % " ".join(old[1:5]))
        print("   new  %.6f %.6f %.6f %.6f   (object = %.1f%% of frame)" % (cx, cy, w, h, frac * 100))
