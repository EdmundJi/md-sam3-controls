"""Paired bootstrap over source videos of per-frame presence macro F1 (docs/council_20261218/prereg_gate.md):
Gate2c minus the best of the three controls (base, Priorc, ObjGatec), the best being the one with the highest point
macro F1 on the whole set.
usage: python presence_boot.py DATASET DATA_ROOT BASE PRIOR OBJGATE GATE2
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from absent_eval import R, object_rows
from multimetric_offline import sequence_index, source_video

REPS = 2000


def counts(rows):
    out = {}
    for tag, _, c, _, shown, present in rows:
        d = out.setdefault((source_video(DATASET, tag), c), np.zeros(3))
        d += (shown and present, shown and not present, present and not shown)
    return out


def macro_f1(table, videos):
    per_class = {}
    for v in videos:
        for (vv, c), d in table.items():
            if vv == v:
                per_class[c] = per_class.get(c, np.zeros(3)) + d
    f1 = [2 * tp / (2 * tp + fp + fn) for tp, fp, fn in per_class.values() if tp + fn]
    return float(np.mean(f1)) if f1 else float("nan")


def main():
    global DATASET
    DATASET, root, *runs = sys.argv[1:]
    tags = list(sequence_index(DATASET, root))
    with Pool(16) as pool:
        tables = {r: counts([x for rs in pool.imap(object_rows, [(DATASET, root, str(R / r), t) for t in tags])
                             for x in rs]) for r in runs}
    videos = sorted({v for v, _ in tables[runs[0]]})
    point = {r: macro_f1(tables[r], videos) for r in runs}
    gate, controls = runs[-1], runs[:-1]
    best = max(controls, key=point.get)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(REPS):
        sample = list(rng.choice(videos, len(videos)))
        diffs.append(macro_f1(tables[gate], sample) - macro_f1(tables[best], sample))
    report = {"point_macro_f1": point, "best_control": best, "diff": point[gate] - point[best],
              "ci95": [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))], "videos": len(videos)}
    Path(f"/workspace/sprint2/presence_boot_{DATASET}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
