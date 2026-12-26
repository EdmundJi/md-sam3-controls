"""Batch 14 readings: withdraws tracks of init_tracking.py with the class-head gate (thresholds of batch 12 / 13, not
chosen again) and scores every prompt variant.
P1 scoring: a class counts on the frames after its true first appearance; false withdrawal is measured against P1 with
the same prompt. Open scoring: every class of the dataset counts on every annotated frame of every sequence, so late,
missed and spurious starts all cost.
usage: python init_eval.py gate DATASET VARIANT ...  |  python init_eval.py score DATASET VARIANT ...   (env INIT_EVERY)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
import init_prompts as I
import presence_ba as P
from correction_schedules import FALSE_ALARM_SHARE
from export_heads import score_with_saved_heads
from multimetric_offline import evaluate_runs, sequence_index, source_video

ARMS = ("P1", "VM50Q")
SAVED_GATES = Path("/workspace/sprint2")
WORKERS = int(os.environ.get("EVAL_WORKERS", 8))


def saved_gates(prefix, arm):
    names = [f"{prefix}_P1cm_Gate3c8h.json", f"{prefix}_P1_Gate3c8h.json"] if arm == "P1" else [f"{prefix}_{arm}_Gate3c8h.json"]
    path = next(SAVED_GATES / n for n in names if (SAVED_GATES / n).exists())
    return {v: tuple(g) for v, g in json.load(open(path))["chosen"].items()}


def gate_sequence(task):
    dataset, tag, arm, variant = task
    root, _, feat_run, _, prefix = G.SETS[dataset]
    run = f"{prefix}_{arm}_I{variant}"
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    first = {c: (li, None) for c, (li, _) in I.read_starts(dataset, tag, variant).items()}
    frames = [dict(li=li, fid=int(fid), dets=[]) for li, fid in enumerate(frame_ids) if load_gt(fid) is not None]
    s = dict(tag=tag, video=source_video(dataset, tag), frames=frames, first=first, H=H, W=W)
    G.attach_tracks(s, dataset, root, feat_run, run)
    G2.attach_scores(s, json.load(open(A.R / run / "object_logs.json")))
    score_with_saved_heads(np.load(I.ROOT / dataset / f"heads_{variant}.npz"), s, "final")
    s["gate"] = saved_gates(prefix, arm)[s["video"]]
    G.write([s], run, f"{run}_Gate3c8h")


def open_rows(task):
    dataset, root, run_dir, tag, classes, start_of = task
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    rows = []
    for li, fid in enumerate(frame_ids):
        gt = load_gt(fid)
        if gt is None:
            continue
        path = Path(run_dir) / "preds" / tag / f"{fid:05d}.png"
        pred = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        for c in classes:
            shown = bool((pred == c).sum() > FALSE_ALARM_SHARE * H * W) and li >= start_of.get(c, 10**9)
            rows.append((tag, int(fid), c, False, shown, bool((gt == c).any())))
    return rows


def visible_errors(rows):
    return sum(r[3] and r[5] for r in rows.values()), sum(r[3] and not r[5] for r in rows.values())


def score(dataset, variants, pool):
    root, *_, prefix = G.SETS[dataset]
    tags = I.chosen_tags(dataset)
    videos = sorted({source_video(dataset, t) for t in tags})
    classes_everywhere = sorted({c for v in ("gt",) for t in tags for c in I.read_starts(dataset, t, v)})
    runs = {f"{arm}_I{v}{g}": A.R / f"{prefix}_{arm}_I{v}{g}" for v in variants for arm in ARMS for g in ("", "_Gate3c8h")}
    rows = {r: P.rows_of(dataset, root, str(d), tags, pool) for r, d in runs.items()}
    tables = evaluate_runs(dataset, root, runs, pool)
    eligible = P.eligible(rows[f"P1_I{variants[0]}"])
    report = {"dataset": dataset, "sequences": len(tags), "videos": len(videos), "classes": eligible, "runs": {}}
    for r in runs:
        variant = r.split("_I")[1].split("_")[0]
        started = [(dataset, root, str(runs[r]), t, classes_everywhere,
                    {c: li for c, (li, _) in I.read_starts(dataset, t, variant).items()}) for t in tags]
        everywhere = {x[:3]: x for xs in pool.imap(open_rows, started) for x in xs}
        in_view, absent = visible_errors(rows[r])
        report["runs"][r] = {
            "ba": round(P.mean_ba(P.tally_of(rows[r], eligible)), 4),
            "fwr": round(P.false_withdrawal(rows[f"P1_I{variant}"], rows[r]), 4),
            "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in tags]))), 2),
            "false_presence": absent, "visible_errors": in_view,
            "open_ba": round(P.mean_ba(P.tally_of(everywhere, P.eligible(everywhere))), 4)}
    (I.ROOT / dataset / "scores.json").write_text(json.dumps(report, indent=1))
    for r, v in report["runs"].items():
        print(dataset, r, json.dumps(v), flush=True)


def main():
    step, dataset, *variants = sys.argv[1:]
    with Pool(WORKERS) as pool:
        if step == "gate":
            pool.map(gate_sequence, [(dataset, t, a, v) for v in variants for a in ARMS for t in I.chosen_tags(dataset)])
        else:
            score(dataset, variants, pool)
    print(step.upper(), "DONE", dataset, flush=True)


if __name__ == "__main__":
    main()
