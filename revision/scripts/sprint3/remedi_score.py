"""Score the ReMeDI replication: re-identification for each memory run, then the usual readings against SAM3.
iou and mciou also charge false positives: a class counts on every frame where the ground truth or the run has it.
usage: python remedi_score.py DATASET
env EVAL_WORKERS, REMEDI_NAME (run prefix, default REMEDI); writes /workspace/initexp/controls/<remedi_name>_<DATASET>.json
"""
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import absent_gate as G
import assign_p1 as A
import presence_ba as P
from gate_partner import FOLDERS
from multimetric_offline import METRICS, class_ids_of, evaluate_runs, paired_difference, resampling_weights, sequence_index, source_video, summarize

NAME = os.environ.get("REMEDI_NAME", "REMEDI")
MEMORIES = tuple(os.environ.get("REMEDI_MEMORIES", "rm7,rm_om7,rm_om15").split(","))
REID = tuple(bool(int(v)) for v in os.environ.get("REMEDI_REID", "0,1").split(","))


def fused(prefix, memory, reid):
    source = A.R / f"{prefix}_{NAME}-{memory}"
    out = A.R / f"{source.name}_{'reid' if reid else 'fused'}"
    if not out.exists():
        script = Path(__file__).with_name("remedi_identity.py")
        subprocess.run([sys.executable, str(script), str(source), str(out), *([] if reid else ["--no-reid"])], check=True)
    return out.name


def union_ious(task):
    dataset, root, run, tag = task
    frame_ids, load_gt, *_ = sequence_index(dataset, root)[tag]
    rows = []
    for li, fid in enumerate(frame_ids[1:], 1):
        gt = load_gt(fid)
        if gt is None:
            continue
        pred = cv2.imread(str(A.R / run / "preds" / tag / f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE)
        for c in np.union1d(gt[gt > 0], pred[pred > 0]):
            rows.append((tag, li, int(c), (((pred == c) & (gt == c)).sum() / ((pred == c) | (gt == c)).sum())))
    return rows


def with_false_positives(dataset, root, run, tags, pool):
    frames, classes = {}, {}
    for rows in pool.imap(union_ious, [(dataset, root, run, t) for t in tags]):
        for tag, li, c, iou in rows:
            frames.setdefault((tag, li), []).append(iou)
            classes.setdefault(c, []).append(iou)
    return {"iou": round(100 * float(np.mean([np.mean(v) for v in frames.values()])), 2),
            "mciou": round(100 * float(np.mean([np.mean(v) for v in classes.values()])), 2)}


def main():
    dataset = sys.argv[1]
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][-1]
    os.environ["SEQ_EVERY"] = str(FOLDERS[dataset][1])
    tags = list(sequence_index(dataset, root))
    base = f"{prefix}_P1_Igt"
    with Pool(int(os.environ.get("EVAL_WORKERS", 6))) as pool:
        plans = [(prefix, m, reid) for m in MEMORIES for reid in REID]
        names = [base, *(f"{prefix}_{NAME}-{m}" for m in MEMORIES), *pool.starmap(fused, plans, chunksize=1)]
        rows = {n: P.rows_of(dataset, root, n, tags, pool) for n in names}
        tables = evaluate_runs(dataset, root, {n: A.R / n for n in names}, pool)
        union = {n: with_false_positives(dataset, root, n, tags, pool) for n in names}
    classes = P.eligible(rows[base])
    videos = sorted({source_video(dataset, t) for t in tags})
    weights = resampling_weights(len(videos), 10000, 0)
    column, class_ids, report = METRICS.index("challenge_iou"), class_ids_of(dataset), {}
    for n in names:
        s = summarize(tables[n], class_ids, {c: str(c) for c in class_ids})
        point, draws = paired_difference(tables[n], tables[base], dataset, weights, videos)
        report[n] = {"challenge_iou": round(s["challenge_iou"], 2), "mciou_star": round(s["mciou_star"], 2), "biou": round(s["biou"], 2), **union[n],
                     "challenge_gain": round(float(point[column]), 2),
                     "ci95": [round(float(v), 2) for v in np.percentile(draws[:, column], [2.5, 97.5])],
                     "ba": round(P.mean_ba(P.tally_of(rows[n], classes)), 4),
                     "fwr": round(P.false_withdrawal(rows[base], rows[n]), 4)}
        print(n, json.dumps(report[n]), flush=True)
    Path(f"/workspace/initexp/controls/{NAME.lower()}_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
