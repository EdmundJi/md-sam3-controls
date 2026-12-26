"""Batch 26 (docs/council_20261218/sprint3_lines.md): SAM3 masks (P1), each class hidden on the frames where the per-frame head does not draw it.
usage: python head_gate.py DATASET NAME=PREDS_DIR [NAME=PREDS_DIR ...]     (env POOL, default 3; needs the GateCurve_P1 run of gate_curve.py; writes controls/head_gate_<DATASET>.json, merging earlier names)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import absent_gate as G
import absent_gate2  # noqa: F401  (makes G.withdrawn read a gate as (h, o))
import assign_p1 as A
import presence_ba as P
from gate_curve import CONTROLS, FIXED_GATE, WORKERS, load
from multimetric_offline import evaluate_runs, sequence_index
from score_batch_b import SOURCES

DRAWN_SHARE = 0.001


def drawn_classes(path):
    label = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if label is None:
        raise FileNotFoundError(path)
    areas = np.bincount(label.ravel(), minlength=256)
    return set(np.flatnonzero(areas > DRAWN_SHARE * label.size).tolist())


def render(task):
    tag, base_run, plan = task
    s = next(s for s in SEQS if s["tag"] == tag)
    s["gate"] = FIXED_GATE
    for run, folder in plan:
        for f in s["frames"]:
            drawn = drawn_classes(Path(folder) / tag / f"{f['fid']:05d}.png") if f["regions"] else set()
            for t in f["regions"]:
                t["final"] = {t["c"]: float(t["c"] in drawn)}
        G.write([s], base_run, run)


def main():
    global SEQS
    dataset, heads = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][4]
    scored = list(sequence_index(dataset, root))[::SOURCES[dataset][1]]
    base = f"{prefix}_GateCurve_P1"
    runs = {name: f"{prefix}_HeadGate_{name}" for name in heads}
    with Pool(WORKERS) as pool:
        SEQS = pool.map(load, [(dataset, t, True) for t in scored], chunksize=1)
    with Pool(WORKERS) as pool:
        pool.map(render, [(t, G.SETS[dataset][3], [(runs[n], heads[n]) for n in heads]) for t in scored], chunksize=1)
        names = [base, *runs.values()]
        rows = {r: P.rows_of(dataset, root, r, scored, pool) for r in names}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in names}, pool)
    classes = P.eligible(rows[base])
    out = CONTROLS / f"head_gate_{dataset}.json"
    report = json.loads(out.read_text()) if out.exists() else {}
    for name, r in {"P1": base, **runs}.items():
        report[name] = {"ba": round(P.mean_ba(P.tally_of(rows[r], classes)), 4),
                        "fwr": round(P.false_withdrawal(rows[base], rows[r]), 4),
                        "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in scored]))), 2)}
        print(dataset, name, json.dumps(report[name]), flush=True)
    out.write_text(json.dumps(report, indent=1))
    print("HEADGATE", dataset, flush=True)


if __name__ == "__main__":
    main()
