"""Batch 27 (docs/council_20261218/sprint3_lines.md): the output gates applied to the label maps of another run (ReMeDI memory with fusion) instead of the P1 tracks.
usage: python gate_over_run.py DATASET RUN_SUFFIX [HEAD_NAME=PREDS_DIR ...]     (env POOL, default 3; needs the GateCurve_P1 run of gate_curve.py; writes controls/gate_over_<RUN_SUFFIX>_<DATASET>.json)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

import absent_gate as G
import absent_gate2  # noqa: F401  (makes G.withdrawn read a gate as (h, o))
import assign_p1 as A
import presence_ba as P
from gate_curve import CONTROLS, FIXED_GATE, WORKERS, load
from head_gate import drawn_classes
from multimetric_offline import evaluate_runs, sequence_index
from score_batch_b import SOURCES


def load_over(task):
    dataset, tag, run = task
    s = load((dataset, tag, run is not None))
    if run is None:
        return s
    root, feat_run = G.SETS[dataset][0], G.SETS[dataset][2]
    (H, W), load_gt = s["mask_shape"], sequence_index(dataset, root)[tag][1]
    feats = np.load(A.R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    s["masks"] = {}
    for f in s["frames"]:
        label = cv2.imread(str(A.R / run / "preds" / tag / f"{f['fid']:05d}.png"), cv2.IMREAD_GRAYSCALE)
        s["masks"][f["fid"]] = {int(c): np.packbits(label == c) for c in np.unique(label[label > 0])}
        f["regions"] = G.frame_tracks(maps[f["fid"]].astype(np.float32), load_gt(f["fid"]), s["masks"][f["fid"]], f["li"], s["first"], H, W)
    return s


def render(task):
    base_run, run, held, train, folder = task
    torch.set_num_threads(1)
    torch.manual_seed(0)
    chosen = [s for s in SEQS if s["video"] == held and "masks" in s]
    n_classes = 1 + max(c for s in SEQS for c in s["first"])
    base_xy = A.training_set(SEQS, {s["video"] for s in SEQS} - set(train)) if train else None
    for s in chosen:
        s["gate"] = FIXED_GATE
        if train:
            A.score_sequence(base_xy, s, n_classes, "final")
            continue
        for f in s["frames"]:
            drawn = drawn_classes(Path(folder) / s["tag"] / f"{f['fid']:05d}.png") if f["regions"] else set()
            for t in f["regions"]:
                t["final"] = {t["c"]: float(t["c"] in drawn)}
    G.write(chosen, base_run, run)


def main():
    global SEQS
    dataset, suffix, heads = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][4]
    source, p1 = f"{prefix}_{suffix}", f"{prefix}_GateCurve_P1"
    tags = list(sequence_index(dataset, root))
    scored = tags[::SOURCES[dataset][1]]
    with Pool(WORKERS) as pool:
        SEQS = pool.map(load_over, [(dataset, t, source if t in set(scored) else None) for t in tags], chunksize=1)
    draws = json.load(open(CONTROLS / "surgery_draws.json"))[dataset]
    levels = {"1": "1", "all": max(draws, key=int)}
    videos = sorted({s["video"] for s in SEQS if "masks" in s})
    plans = {f"linear{n}_d{d}": draws[k][d] for n, k in levels.items() for d in draws[k]}
    runs = {name: f"{source}_{name}" for name in (*plans, *heads)}
    tasks = [(source, runs[n], v, plans[n][v] if n in plans else None, heads.get(n)) for n in runs for v in videos]
    with Pool(WORKERS) as pool:
        pool.map(render, tasks, chunksize=1)
        names = [p1, source, *runs.values()]
        rows = {r: P.rows_of(dataset, root, r, scored, pool) for r in names}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in names}, pool)
    classes, report = P.eligible(rows[p1]), {}
    for name, r in {"P1": p1, "ungated": source, **runs}.items():
        report[name] = {"ba": round(P.mean_ba(P.tally_of(rows[r], classes)), 4),
                        "fwr": round(P.false_withdrawal(rows[p1], rows[r]), 4),
                        "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in scored]))), 2)}
        print(dataset, name, json.dumps(report[name]), flush=True)
    (CONTROLS / f"gate_over_{suffix}_{dataset}.json").write_text(json.dumps(report, indent=1))
    print("GATEOVER", dataset, flush=True)


if __name__ == "__main__":
    main()
