"""Batch 21 (docs/council_20261218/sprint3_lines.md): renders the P1 output gate (fixed h = 0.1) trained on the drawn annotated surgeries and scores it on the partner's evaluation segments.
usage: python gate_curve.py DATASET     (env POOL, default 4; needs controls/surgery_draws.json; writes controls/gate_curve_<DATASET>.json)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import absent_gate as G
import absent_gate2  # noqa: F401  (makes G.withdrawn read a gate as (h, o))
import assign_p1 as A
import presence_ba as P
from multimetric_offline import evaluate_runs, sequence_index
from score_batch_b import SOURCES

CONTROLS = Path("/workspace/initexp/controls")
WORKERS = int(os.environ.get("POOL", 4))
FIXED_GATE = (0.1, None)


def load(task):
    dataset, tag, scored = task
    root, probe, feat_run, base_run, _ = G.SETS[dataset]
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    s = A.load_sequence(dataset, root, probe, feat_run, base_run, tag, frame_ids, load_gt, H, W)
    if scored:
        G.attach_tracks(s, dataset, root, feat_run, base_run)
        fids = {f["fid"] for f in s["frames"]}
        s["masks"] = {fid: m for fid, m in s["masks"].items() if fid in fids}
    for f in s["frames"]:
        f["dets"] = [{k: d[k] for k in ("desc", "label")} for d in f["dets"]]
    return s


def render(task):
    dataset, run, held, train = task
    torch.set_num_threads(1)
    torch.manual_seed(0)
    n_classes = 1 + max(c for s in SEQS for c in s["first"])
    base_xy = A.training_set(SEQS, {s["video"] for s in SEQS} - set(train)) if train else None
    chosen = [s for s in SEQS if s["video"] == held and "masks" in s]
    for s in chosen:
        if train:
            A.score_sequence(base_xy, s, n_classes, "final")
        else:
            for f in s["frames"]:
                for t in f["regions"]:
                    t["final"] = None
        s["gate"] = FIXED_GATE
    G.write(chosen, G.SETS[dataset][3], run)


def main():
    global SEQS
    dataset = sys.argv[1]
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][4]
    tags = list(sequence_index(dataset, root))
    scored = tags[::SOURCES[dataset][1]]
    with Pool(WORKERS) as pool:
        SEQS = pool.map(load, [(dataset, t, t in set(scored)) for t in tags], chunksize=1)
    draws = json.load(open(CONTROLS / "surgery_draws.json"))[dataset]
    counts = [n for n in draws if n in ("1", "3") or n == max(draws, key=int)]
    plan = {(n, d): draws[n][d] for n in counts for d in draws[n]}
    videos = sorted({s["video"] for s in SEQS if "masks" in s})
    names = {key: f"{prefix}_GateCurve_k{key[0]}d{key[1]}" for key in plan}
    base = f"{prefix}_GateCurve_P1"
    tasks = [(dataset, base, v, None) for v in videos] + [(dataset, names[key], v, plan[key][v]) for key in plan for v in videos]
    with Pool(WORKERS) as pool:
        pool.map(render, tasks, chunksize=1)
        runs = [base, *names.values()]
        rows = {r: P.rows_of(dataset, root, r, scored, pool) for r in runs}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in runs}, pool)
    classes = P.eligible(rows[base])
    report = {r: {"ba": round(P.mean_ba(P.tally_of(rows[r], classes)), 4),
                  "fwr": round(P.false_withdrawal(rows[base], rows[r]), 4),
                  "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in scored]))), 2)}
              for r in runs}
    (CONTROLS / f"gate_curve_{dataset}.json").write_text(json.dumps({"segments": len(scored), "classes": classes, "runs": report}, indent=1))
    for r in runs:
        print(dataset, r, json.dumps(report[r]), flush=True)
    print("CURVE", dataset, flush=True)


if __name__ == "__main__":
    main()
