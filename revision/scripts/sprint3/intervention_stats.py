"""What the output gate changes, object-frame by object-frame, on the development sets (P1 scoring, as in absent_eval.py).
Withdrawn masks are split by what the tracker had drawn: a mask of an absent class, a wrong mask (IoU < 0.5) or a right one.
Each run is also split into p0 (absent and not drawn), p1 (present and drawn) and s (mean IoU of drawn masks of present
classes), after "When Predicting Nothing Beats SAM 3" (arXiv 2610.02946); framewise J is then
(1 - presence) * p0 + presence * p1 * s, so drawing nothing scores 1 - presence. Volumetric J pools intersection and
union over the frames of one class in one sequence, where drawing nothing scores 0.
usage: python intervention_stats.py DATASET   (env EVAL_WORKERS)   writes controls/intervention_<DATASET>.json
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import absent_gate as G
from correction_schedules import FALSE_ALARM_SHARE
from multimetric_offline import sequence_index, source_video

R = Path("/workspace/results/ipcai")
STRIDE = {"grasptrain": 5, "ct20train": 3}
ARMS = ("P1_Igt", "VM50Q_Igt", "PARTNER-dam4sam_faithful", "PARTNER-sam2long_p3", "PARTNER-pods_abs0",
        "PARTNER-safe_pods_noq", "PARTNER-safe_pods_pm")
FIELDS = ("present", "shown", "intersection", "union")


def sequence_rows(task):
    dataset, root, runs, tag = task
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    seen, rows = set(), []
    for position, fid in enumerate(frame_ids):
        gt = load_gt(fid)
        if gt is None:
            continue
        if seen and position:
            preds = [cv2.imread(str(R / r / "preds" / tag / f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE) for r in runs]
            for c in sorted(seen):
                g = gt == c
                for i, pred in enumerate(preds):
                    p = pred == c
                    rows.append((i, source_video(dataset, tag), tag, c, g.any(), p.sum() > FALSE_ALARM_SHARE * H * W,
                                 (p & g).sum(), (p | g).sum()))
        seen |= set(np.unique(gt[gt > 0]).tolist())
    return rows


def columns(rows, i):
    mine = [r for r in rows if r[0] == i]
    return {"video": np.array([r[1] for r in mine]), "object": np.array([f"{r[2]}/{r[3]}" for r in mine]),
            **{f: np.array([r[4 + k] for r in mine]) for k, f in enumerate(FIELDS)}}


def iou(run):
    return run["intersection"] / np.maximum(run["union"], 1)


def wrong(run):
    return np.where(run["present"], iou(run) < 0.5, run["shown"])


def split(run):
    present, shown = run["present"].astype(bool), run["shown"].astype(bool)
    drawn, presence = present & shown, present.mean()
    p0 = (~shown[~present]).mean() if (~present).any() else float("nan")
    p1, s = shown[present].mean(), iou(run)[drawn].mean()
    volumes = [run["intersection"][m].sum() / max(run["union"][m].sum(), 1) for m in
               (run["object"] == o for o in np.unique(run["object"]))]
    return {"p0": round(float(p0), 4), "p1": round(float(p1), 4), "s": round(float(s), 4), "presence": round(float(presence), 4),
            "framewise_j": round(float((1 - presence) * np.nan_to_num(p0) + presence * p1 * s), 4),
            "volumetric_j": round(float(np.mean(volumes)), 4), "errors": int(wrong(run).sum())}


def intervention(base, gated):
    present = base["present"].astype(bool)
    withdrawn = base["shown"].astype(bool) & ~gated["shown"].astype(bool)
    was_wrong, now_wrong = wrong(base).astype(bool), wrong(gated).astype(bool)
    saved = {v: int((was_wrong & ~now_wrong)[base["video"] == v].sum() - (~was_wrong & now_wrong)[base["video"] == v].sum())
             for v in np.unique(base["video"])}
    return {"object_frames": len(present), "drawn": int(base["shown"].sum()), "withdrawn": int(withdrawn.sum()),
            "absent": int((withdrawn & ~present).sum()), "wrong_mask": int((withdrawn & present & was_wrong).sum()),
            "right_mask": int((withdrawn & present & ~was_wrong).sum()), "errors_fixed": int((was_wrong & ~now_wrong).sum()),
            "errors_made": int((~was_wrong & now_wrong).sum()), "videos_better": sum(v > 0 for v in saved.values()),
            "videos_worse": sum(v < 0 for v in saved.values()), "videos": len(saved)}


def main():
    dataset = sys.argv[1]
    os.environ["SEQ_EVERY"] = str(STRIDE.get(dataset, 1))
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][-1]
    bases = [f"{prefix}_{a}" for a in ARMS]
    runs = [r for b in bases for r in (b, f"{b}_Gate3c8h")]
    with Pool(int(os.environ.get("EVAL_WORKERS", 6))) as pool:
        rows = [r for rs in pool.imap(sequence_rows, [(dataset, root, runs, t) for t in sequence_index(dataset, root)]) for r in rs]
    table = {r: columns(rows, i) for i, r in enumerate(runs)}
    report = {}
    for base in bases:
        gated = f"{base}_Gate3c8h"
        report[base] = {"ungated": split(table[base]), "gated": split(table[gated]), "gate": intervention(table[base], table[gated])}
        report[base]["nothing_framewise_j"] = round(1 - report[base]["ungated"]["presence"], 4)
        print(base, json.dumps(report[base]), flush=True)
    Path(f"/workspace/initexp/controls/intervention_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
