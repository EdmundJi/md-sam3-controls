"""Readings of docs/council_20261218/prereg_confirm.md: P1 Challenge IoU gain of each arm over the P1 base with
a 95% sequence bootstrap interval (10000 resamples, seed 0), per-sequence gains, the gain without the sequence whose removal lowers it most, and the pooled gain on
the EV17 test procedures absent from the training release (ds9, ds10).
usage: python confirm_eval.py DATASET DATA_ROOT BASE RUN [RUN ...]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from multimetric_offline import evaluate_runs

R = Path("/workspace/results/ipcai")
RESAMPLES = 10000
UNSEEN = {"ds9", "ds10"}


def challenge_iou(tables, tags):
    values = np.concatenate([tables[t].challenge for t in tags])
    return 100 * np.nanmean(values)


def main():
    dataset, root, base, *runs = sys.argv[1:]
    with Pool(16) as pool:
        tables = evaluate_runs(dataset, root, {r: R / r for r in [base, *runs]}, pool)
    tags = list(tables[base])
    rng = np.random.default_rng(0)
    draws = [rng.choice(tags, len(tags)) for _ in range(RESAMPLES)]
    report = {}
    for run in runs:
        gain = challenge_iou(tables[run], tags) - challenge_iou(tables[base], tags)
        boot = [challenge_iou(tables[run], d) - challenge_iou(tables[base], d) for d in draws]
        per_seq = {t: round(challenge_iou(tables[run], [t]) - challenge_iou(tables[base], [t]), 2) for t in tags}
        without = {u: challenge_iou(tables[run], [t for t in tags if t != u])
                   - challenge_iou(tables[base], [t for t in tags if t != u]) for u in tags}
        top = max(tags, key=lambda u: gain - without[u])
        rest = [t for t in tags if t != top]
        report[run] = {"gain": round(gain, 2), "ci95": [round(float(np.percentile(boot, 2.5)), 2),
                                                        round(float(np.percentile(boot, 97.5)), 2)],
                       "per_sequence": per_seq, "without_top": round(challenge_iou(tables[run], rest)
                                                                     - challenge_iou(tables[base], rest), 2),
                       "top": top}
        unseen = [t for t in tags if t in UNSEEN]
        if unseen:
            report[run]["unseen_gain"] = round(challenge_iou(tables[run], unseen) - challenge_iou(tables[base], unseen), 2)
            report[run]["unseen"] = unseen
        print(run, json.dumps(report[run]), flush=True)
    Path(f"/workspace/sprint2/confirm_eval_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
