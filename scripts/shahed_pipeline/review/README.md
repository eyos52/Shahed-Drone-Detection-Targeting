# review tooling

Contact-sheet review used to build Training Set v1 from a 21,046-image
candidate pool. The workflow was: score and cluster the pool, render it to
sheets, judge whole clip groups from a few representatives, and split any
group that turned out to be mixed.

| script | role |
|---|---|
| `bucket_sheets.py` | render a whole review bucket to sheets, biggest source first |
| `group_sheets.py` | one row per clip group, N representatives spread evenly |
| `split_sheets.py` | render every image of a mixed group individually |
| `sheetmap.py` | map a sheet cell back to its source dataset and clip |
| `regate.py` | rebuild the buckets with polygon-aware label parsing |
| `retighten.py` | recompute a tight box for a dark airframe on plain sky (Otsu + erosion + connected components, numpy only -- no scipy on M3) |

`regate.py` exists because 10 of the 29 source datasets export segmentation
polygons rather than boxes. Reading those as 5-field rows yields a sliver box
at the left edge and raises no error, so the buckets had to be rebuilt once
`labels.py` was fixed.
