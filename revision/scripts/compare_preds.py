"""Pixel-level comparison of two runs' saved predictions (preds/<seq>/<frame>.png).

usage: python scripts/compare_preds.py RUN_A RUN_B
Prints, per sequence, the number of frames compared, frames that differ and
differing pixels, then the totals; exit code 0 only if every shared frame is identical.
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def main(a: str, b: str) -> int:
    pa, pb = Path(a) / "preds", Path(b) / "preds"
    seqs = sorted({p.name for p in pa.iterdir()} | {p.name for p in pb.iterdir()})
    tot_frames = tot_diff_frames = tot_diff_px = missing = 0
    for s in seqs:
        fa = {p.name for p in (pa / s).glob("*.png")} if (pa / s).exists() else set()
        fb = {p.name for p in (pb / s).glob("*.png")} if (pb / s).exists() else set()
        missing += len(fa ^ fb)
        n = df = dp = 0
        for f in sorted(fa & fb):
            x = cv2.imread(str(pa / s / f), cv2.IMREAD_UNCHANGED)
            y = cv2.imread(str(pb / s / f), cv2.IMREAD_UNCHANGED)
            d = int(np.count_nonzero(x != y))
            n += 1
            df += d > 0
            dp += d
        print(f"{s}: {n} frames, {df} differ, {dp} px, only-in-one {len(fa ^ fb)}")
        tot_frames += n
        tot_diff_frames += df
        tot_diff_px += dp
    print(f"TOTAL: {tot_frames} frames, {tot_diff_frames} differ, {tot_diff_px} px, only-in-one {missing}")
    return 0 if tot_diff_frames == 0 and missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
