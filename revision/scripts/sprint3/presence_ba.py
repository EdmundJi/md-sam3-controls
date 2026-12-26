"""Presence readings that neither "always draw" nor "never draw a class" can game, per run (P1 scoring as in
absent_eval.py: a class is scored on the frames after its first non-empty ground-truth mask):
- per-class balanced accuracy BA_c = (recall on frames where c is present + specificity on frames where it is absent) / 2,
  averaged over the classes with at least MIN_SUPPORT present and MIN_SUPPORT absent scored frames (a ground-truth-only
  filter); a run that always draws c, or never draws it, gets BA_c = 0.5;
- false-withdrawal rate against BASE: of the object-frames BASE gets right (present, IoU >= 0.5), the share the run no
  longer draws;
- paired bootstrap over source videos (2000 reps, seed 0) of BA(LAST run) minus BA(each other run).
usage: python presence_ba.py DATASET DATA_ROOT BASE RUN [RUN ...]
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from absent_eval import R, object_rows
from multimetric_offline import sequence_index, source_video

MIN_SUPPORT = 20
REPS = 2000


def rows_of(dataset, root, run, tags, pool):
    return {(r[0], r[1], r[2]): r for rs in pool.imap(object_rows, [(dataset, root, str(R / run), t) for t in tags])
            for r in rs}


def eligible(rows):
    present, absent = {}, {}
    for tag, _, c, _, _, p in rows.values():
        (present if p else absent)[c] = (present if p else absent).get(c, 0) + 1
    return sorted(c for c in present if present[c] >= MIN_SUPPORT and absent.get(c, 0) >= MIN_SUPPORT)


def tally_of(rows, classes, weight=lambda tag: 1):
    tally = {c: [0, 0, 0, 0] for c in classes}
    for (tag, _, c), (*_, shown, present) in rows.items():
        w = weight(tag)
        if c in tally and w:
            tally[c][(0 if present else 2) + (0 if shown == present else 1)] += w
    return tally


def mean_ba(tally):
    bas = [(t[0] / (t[0] + t[1]) + t[2] / (t[2] + t[3])) / 2 for t in tally.values() if t[0] + t[1] and t[2] + t[3]]
    return float(np.mean(bas)) if bas else float("nan")


def ba_of(t):
    with np.errstate(invalid="ignore", divide="ignore"):
        ba = (t[:, 0] / (t[:, 0] + t[:, 1]) + t[:, 2] / (t[:, 2] + t[:, 3])) / 2
    return float(np.nanmean(ba)) if np.isfinite(ba).any() else float("nan")


def false_withdrawal(base_rows, rows):
    right = [k for k, r in base_rows.items() if r[5] and not r[3]]
    return sum(not rows[k][4] for k in right) / len(right) if right else float("nan")


def main():
    dataset, root, base, *runs = sys.argv[1:]
    tags = list(sequence_index(dataset, root))
    with Pool(int(os.environ.get("EVAL_WORKERS", 16))) as pool:
        table = {r: rows_of(dataset, root, r, tags, pool) for r in [base, *runs]}
    classes = eligible(table[base])
    report = {"classes": classes}
    for run, rows in table.items():
        tally = tally_of(rows, classes)
        report[run] = {"ba": round(mean_ba(tally), 4), "false_withdrawal": round(false_withdrawal(table[base], rows), 4),
                       "tally_tp_fn_tn_fp": tally}
    names = sorted({source_video(dataset, t) for t in tags})
    per_video = {r: np.array([[tally_of(rows, classes, lambda tag, v=v: int(source_video(dataset, tag) == v))[c]
                               for c in classes] for v in names], float) for r, rows in table.items()}
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.choice(len(names), len(names)), minlength=len(names)) for _ in range(REPS)]
    last = [base, *runs][-1]
    for run in [base, *runs][:-1]:
        diffs = np.array([ba_of(np.tensordot(w, per_video[last], 1)) - ba_of(np.tensordot(w, per_video[run], 1))
                          for w in draws])
        report[f"{last}_minus_{run}"] = [round(report[last]["ba"] - report[run]["ba"], 4),
                                         round(float(np.nanpercentile(diffs, 2.5)), 4),
                                         round(float(np.nanpercentile(diffs, 97.5)), 4)]
    Path(f"/workspace/sprint2/presence_ba_{dataset}_{last}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {"ba": v["ba"], "fwr": v["false_withdrawal"]})
                      for k, v in report.items()}), flush=True)


if __name__ == "__main__":
    main()
