#!/usr/bin/env python3
"""Pair frames of the 13 annotated eval videos with their nearest Roboflow
training images, and render contact sheets for human review.

The videos are Ultralytics renders with boxes burned in, so the overlay adds
noise to the hash. dHash on an 8x8 grayscale is fairly tolerant of thin
overlays, but a match is a lead to eyeball, never a verdict on its own.
"""
import os, re, subprocess, csv, json
import numpy as np
from PIL import Image, ImageOps, ImageDraw

SCR   = '/lustre/scratch/client/users/muxing'
VIDS  = f'{SCR}/shahed_repo/result_videos/tracking2_v7i'
POOL  = f'{SCR}/shahed_pool/e-yjnj4__shahed-y4fsd'
OUT   = f'{SCR}/vidleak'
FRAMES= f'{OUT}/frames'
SHEETS= f'{OUT}/sheets'
FPS   = 2
TOPK  = 3
ROWS  = 8
CELL  = (320, 240)

def dbits(im, s=8):
    a = np.asarray(im.convert('L').resize((s+1, s), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten().astype(np.int8)

def variants(im):
    return np.stack([dbits(im), dbits(ImageOps.mirror(im))])

# ---- 1. extract frames -------------------------------------------------
def extract():
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(FRAMES, exist_ok=True)
    for v in sorted(f for f in os.listdir(VIDS) if f.endswith('.mp4')):
        vid = v[:-4]; d = f'{FRAMES}/{vid}'
        if os.path.isdir(d) and os.listdir(d): continue
        os.makedirs(d, exist_ok=True)
        subprocess.run([ff, '-y', '-loglevel', 'error', '-i', f'{VIDS}/{v}',
                        '-vf', f'fps={FPS}', '-q:v', '3', f'{d}/f%04d.jpg'], check=True)
    tot = sum(len(os.listdir(f'{FRAMES}/{d}')) for d in os.listdir(FRAMES))
    print(f'extracted {tot} frames from {len(os.listdir(FRAMES))} videos', flush=True)

# ---- 2. hash the Roboflow pool ----------------------------------------
def hash_pool():
    cache = f'{OUT}/pool_hash.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z['H'], list(z['paths']), list(z['splits'])
    paths, splits = [], []
    for s in ('train', 'valid', 'test'):
        d = f'{POOL}/{s}/images'
        for fn in sorted(os.listdir(d)):
            paths.append(f'{d}/{fn}'); splits.append(s)
    H = np.zeros((len(paths), 2, 64), dtype=np.int8)
    for i, p in enumerate(paths):
        try: H[i] = variants(Image.open(p))
        except Exception: pass
        if (i+1) % 2000 == 0: print(f'  hashed {i+1}/{len(paths)}', flush=True)
    np.savez_compressed(cache, H=H, paths=np.array(paths), splits=np.array(splits))
    print(f'hashed pool: {len(paths)} images', flush=True)
    return H, paths, splits

# ---- 3. match ----------------------------------------------------------
def match(H, paths, splits):
    P = H.reshape(-1, 64)
    rows = []
    for vid in sorted(os.listdir(FRAMES)):
        for fn in sorted(os.listdir(f'{FRAMES}/{vid}')):
            fp = f'{FRAMES}/{vid}/{fn}'
            try: q = variants(Image.open(fp))
            except Exception: continue
            d = (q[:, None, :] ^ P[None, :, :]).sum(axis=2).min(axis=0)  # (2*N,)
            d = d.reshape(-1, 2).min(axis=1)                              # per pool image
            idx = np.argsort(d)[:TOPK]
            t = (int(re.search(r'(\d+)', fn).group(1)) - 1) / FPS
            rows.append({'video': vid, 'frame': fn, 'time_s': round(t, 1), 'path': fp,
                         'best': int(d[idx[0]]),
                         'matches': [(paths[i], splits[i], int(d[i])) for i in idx]})
    rows.sort(key=lambda r: r['best'])
    with open(f'{OUT}/matches.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['video','frame','time_s','best_dist','match_split','match_file'])
        for r in rows:
            w.writerow([r['video'], r['frame'], r['time_s'], r['best'],
                        r['matches'][0][1], os.path.basename(r['matches'][0][0])])
    print(f'matched {len(rows)} frames -> {OUT}/matches.csv', flush=True)
    return rows

# ---- 4. contact sheets -------------------------------------------------
def thumb(p):
    try:
        im = Image.open(p).convert('RGB'); im.thumbnail(CELL)
        c = Image.new('RGB', CELL, (24, 24, 24))
        c.paste(im, ((CELL[0]-im.width)//2, (CELL[1]-im.height)//2)); return c
    except Exception:
        return Image.new('RGB', CELL, (60, 0, 0))

def sheets(rows):
    os.makedirs(SHEETS, exist_ok=True)
    CAP, GAP = 26, 6
    W = (TOPK+1)*CELL[0] + (TOPK+2)*GAP
    RH = CELL[1] + CAP + GAP
    for s0 in range(0, len(rows), ROWS):
        chunk = rows[s0:s0+ROWS]
        sh = Image.new('RGB', (W, RH*len(chunk) + 34), (12, 12, 12))
        dr = ImageDraw.Draw(sh)
        n = s0 // ROWS
        dr.text((GAP, 8), f'sheet {n}  |  rows {s0}-{s0+len(chunk)-1} of {len(rows)}  '
                          f'|  LEFT = video frame, RIGHT = nearest Roboflow images  '
                          f'|  lower d = more similar', fill=(230, 230, 230))
        for r_i, r in enumerate(chunk):
            y = 34 + r_i*RH
            sh.paste(thumb(r['path']), (GAP, y))
            dr.text((GAP, y+CELL[1]+6),
                    f"{r['video'][:14]} t={r['time_s']}s  best d={r['best']}", fill=(120, 220, 255))
            for k, (mp, msp, md) in enumerate(r['matches']):
                x = GAP + (k+1)*(CELL[0]+GAP)
                sh.paste(thumb(mp), (x, y))
                col = (255,110,110) if md <= 8 else (235,200,120) if md <= 12 else (150,150,150)
                dr.text((x, y+CELL[1]+6),
                        f"d={md}  [{msp}]  {os.path.basename(mp)[:30]}", fill=col)
        sh.save(f'{SHEETS}/sheet_{n:03d}.jpg', quality=82)
    print(f'wrote {len(range(0, len(rows), ROWS))} sheets to {SHEETS}', flush=True)

if __name__ == '__main__':
    extract()
    H, paths, splits = hash_pool()
    rows = match(H, paths, splits)
    sheets(rows)
    hit = sum(1 for r in rows if r['best'] <= 8)
    print(f'\nframes with a pool image at d<=8: {hit}/{len(rows)} ({100*hit/max(len(rows),1):.1f}%)')
