"""Per-class readings of finished runs: IoU over the frames where the ground truth or the run shows the class, so that a mask drawn for an absent instrument scores 0, plus sensitivity and specificity of presence.
usage: python per_class_iou.py DATASET NAME=RUN[,RUN...] [NAME=RUN ...]     (several runs of one NAME are averaged; env EVAL_WORKERS; the first NAME sets the scored classes; writes /workspace/initexp/controls/per_class_<DATASET>.json)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import absent_gate as G
import presence_ba as P
from multimetric_offline import sequence_index
from remedi_score import union_ious
from score_batch_b import SOURCES

TEST_SETS = ("grasptest", "ct20test")


def class_ious(dataset, root, run, tags, scored, pool):
    ious, index = {}, sequence_index(dataset, root)
    for rows in pool.imap(union_ious, [(dataset, root, run, t) for t in tags]):
        for tag, li, c, iou in rows:
            if (tag, int(index[tag][0][li]), c) in scored:
                ious.setdefault(c, []).append(iou)
    return {c: 100 * float(np.mean(v)) for c, v in ious.items()}


def readings(dataset, root, run, tags, pool):
    rows = P.rows_of(dataset, root, run, tags, pool)
    tally = P.tally_of(rows, sorted({k[2] for k in rows}))
    ious = class_ious(dataset, root, run, tags, set(rows), pool)
    return {c: {"present": tp + fn, "absent": tn + fp, "iou": ious.get(c, float("nan")),
                "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
                "specificity": tn / (tn + fp) if tn + fp else float("nan")} for c, (tp, fn, tn, fp) in tally.items()}


def averaged(per_run):
    return {c: {k: round(float(np.mean([r[c][k] for r in per_run])), 4) for k in per_run[0][c]} for c in per_run[0]}


def main():
    dataset, arms = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    assert dataset not in TEST_SETS, "test sets are sealed"
    root = G.SETS[dataset][0]
    tags = list(sequence_index(dataset, root))[::SOURCES[dataset][1]]
    with Pool(int(os.environ.get("EVAL_WORKERS", 6))) as pool:
        report = {name: averaged([readings(dataset, root, r, tags, pool) for r in runs.split(",")]) for name, runs in arms.items()}
    Path(f"/workspace/initexp/controls/per_class_{dataset}.json").write_text(json.dumps(report, indent=1))
    for name, table in report.items():
        print(dataset, name, json.dumps(table), flush=True)


if __name__ == "__main__":
    main()
