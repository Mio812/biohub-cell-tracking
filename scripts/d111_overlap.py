#!/usr/bin/env python
"""D111: do the training videos overlap each other?

The hidden 199 videos come from the same two embryos as the 199 training videos. If training videos are
overlapping crops of one acquisition (same region at shifted time windows, or shifted regions at the same
time), the hidden ones likely overlap training ones too, and training GT would transfer. The zarr metadata
carries no embryo-level origin, so this is tested on content:

  1. temporal overlap: an entire (t, z) plane byte-identical in two different videos;
  2. spatial overlap at the same time: a 32 x 32 tile of one video's plane byte-identical to a tile at the
     same (t, z) in another video (tiles hashed at every offset of a 32-px grid).

Both are exact-match tests, so a hit is proof of shared pixels, not a similarity guess.
"""
from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parent.parent
Z = 32
TILE = 32


def planes(name):
    arr = zarr.open_group(str(ROOT / f"data/train/{name}.zarr"), mode="r")["0"]
    T = arr.shape[0]
    whole, tiles = [], []
    for t in range(0, T, 5):                      # every 5th frame keeps this to minutes
        f = np.ascontiguousarray(arr[t, Z])
        whole.append((hashlib.md5(f.tobytes()).hexdigest(), name, t))
        for y in range(0, f.shape[0] - TILE + 1, TILE):
            for x in range(0, f.shape[1] - TILE + 1, TILE):
                blk = np.ascontiguousarray(f[y:y + TILE, x:x + TILE])
                if blk.std() < 5: continue           # skip empty background tiles (identical by accident)
                tiles.append((hashlib.md5(blk.tobytes()).hexdigest(), name, t, y, x))
    return whole, tiles


def main() -> None:
    names = sorted(p.name[:-5] for p in (ROOT / "data/train").glob("*.zarr"))
    with Pool(8) as pool:
        res = pool.map(planes, names)
    wh = defaultdict(list); th = defaultdict(list)
    for whole, tiles in res:
        for h, n, t in whole: wh[h].append((n, t))
        for h, n, t, y, x in tiles: th[h].append((n, t, y, x))
    wdup = {h: v for h, v in wh.items() if len({n for n, _ in v}) > 1}
    tdup = {h: v for h, v in th.items() if len({n for n, *_ in v}) > 1}
    print(f"{len(names)} training videos, {sum(len(v) for v in wh.values()):,} sampled planes, {sum(len(v) for v in th.values()):,} textured tiles")
    print(f"planes shared by two or more videos (temporal overlap): {len(wdup)}")
    for h, v in list(wdup.items())[:5]: print("   ", v)
    pairs = defaultdict(int)
    for v in tdup.values():
        vids = sorted({n for n, *_ in v})
        for i in range(len(vids)):
            for j in range(i + 1, len(vids)): pairs[(vids[i], vids[j])] += 1
    print(f"textured tiles shared by two or more videos (spatial overlap): {len(tdup)}, video pairs involved: {len(pairs)}")
    for (a, b), k in sorted(pairs.items(), key=lambda kv: -kv[1])[:8]: print(f"    {a} ~ {b}: {k} shared tiles")


if __name__ == "__main__":
    main()
