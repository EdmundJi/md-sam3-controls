"""Descriptive tables the reviewers asked for; nothing is chosen from them.
usage: python reader_tables.py classes DATASET SUFFIX ...   per-class readings of <prefix>_<SUFFIX>, first suffix = P1 baseline
       python reader_tables.py calibration DATASET          class-head probability against SAM3's object score, development sets
(env EVAL_WORKERS, POOL; writes /workspace/initexp/controls/<classes|calibration>_<DATASET>.json)
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import absent_gate as G
import gate_controls as C
import presence_ba as P
from multimetric_offline import sequence_index

BINS = 10


def class_table(dataset, suffixes):
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][-1]
    tags = list(sequence_index(dataset, root))
    with Pool(int(os.environ.get("EVAL_WORKERS", 4))) as pool:
        rows = {s: P.rows_of(dataset, root, f"{prefix}_{s}", tags, pool) for s in suffixes}
    base = rows[suffixes[0]]
    scored = P.eligible(base)
    report = {}
    for suffix, found in rows.items():
        for c in sorted({k[2] for k in base}):
            mine = {k: r for k, r in found.items() if k[2] == c}
            present = [r for r in mine.values() if r[5]]
            absent = [r for r in mine.values() if not r[5]]
            shown = np.mean([r[4] for r in present]) if present else None
            quiet = np.mean([not r[4] for r in absent]) if absent else None
            report.setdefault(int(c), {"in_mean_ba": c in scored, "present": len(present), "absent": len(absent)})[suffix] = {
                "sensitivity": shown, "specificity": quiet, "ba": (shown + quiet) / 2 if present and absent else None,
                "segmented_when_present": np.mean([not r[3] for r in present]) if present else None,
                "false_withdrawal": P.false_withdrawal({k: r for k, r in base.items() if k[2] == c}, mine)}
    return report


def auroc(score, positive):
    values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n, m = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * m)) if n and m else None


def reliability(p, positive):
    bins = np.minimum((p * BINS).astype(int), BINS - 1)
    curve = [(int((bins == b).sum()), float(p[bins == b].mean()), float(positive[bins == b].mean())) for b in range(BINS) if (bins == b).any()]
    return {"ece": sum(n * abs(q - y) for n, q, y in curve) / len(p), "brier": float(np.mean((p - positive) ** 2)), "bins": curve}


def calibration(dataset):
    tags = list(sequence_index(dataset, G.SETS[dataset][0]))
    workers = int(os.environ.get("POOL", 4))
    with Pool(workers) as pool:
        seqs = pool.map(C.load, [(dataset, t) for t in tags], chunksize=1)
    videos = sorted({s["video"] for s in seqs})
    with Pool(workers, C.start_worker, (seqs,)) as pool:
        folds = pool.map(C.score_fold, [("ClassHead", tuple(o for o in videos if o != v), v) for v in videos], chunksize=1)
    tracks = [(t["obj"], p, not t["absent"], v) for v, fold in zip(videos, folds) for seq in fold for t, p in seq]
    logit, head, present = (np.array([t[i] for t in tracks]) for i in range(3))
    owner = np.array([t[3] for t in tracks])
    # SAM3's object score is a logit; the sigmoid gives the probability it assigns to "the object is in this frame".
    scores = {"sam3_object_score": 1 / (1 + np.exp(-logit.astype(float))), "class_head": head.astype(float)}
    return {"tracks": len(tracks), "present": int(present.sum()), "object_logit_range": [float(logit.min()), float(logit.max())],
            **{k: {"auroc": auroc(s, present), "auroc_by_video": {v: auroc(s[owner == v], present[owner == v]) for v in videos},
                   **reliability(s, present)} for k, s in scores.items()}}


if __name__ == "__main__":
    kind, dataset, *suffixes = sys.argv[1:]
    report = class_table(dataset, suffixes) if kind == "classes" else calibration(dataset)
    (C.OUT / f"{kind}_{dataset}.json").write_text(json.dumps(report, indent=1, default=float))
    print("DONE", kind, dataset, flush=True)
