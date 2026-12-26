"""Readings for direction 2 (tracks drawn after their instrument left), per run:
- P1 error object-frames split into false presence (class absent from the frame but drawn on more than 0.1% of it)
  and visible errors (IoU < 0.5), per source video as well;
- per-frame instrument presence: a class counts as shown when drawn on more than 0.1% of the frame and as present
  when the ground truth has any pixel of it; per class precision / recall / F1 and their macro mean;
- Challenge IoU.
Under P1 a class is scored on the frames after its first non-empty ground-truth mask.
usage: python absent_eval.py DATASET DATA_ROOT BASE RUN [RUN ...]
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from correction_schedules import FALSE_ALARM_SHARE
from multimetric_offline import evaluate_runs, sequence_index, source_video

R = Path("/workspace/results/ipcai")


def object_rows(task):
    dataset, root, run_dir, tag = task
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    gts = {fid: load_gt(fid) for fid in frame_ids}
    first = {}
    for li, fid in enumerate(frame_ids):
        if gts[fid] is not None:
            for c in np.unique(gts[fid][gts[fid] > 0]):
                first.setdefault(int(c), li)
    rows = []
    for li in range(1, len(frame_ids)):
        gt = gts[frame_ids[li]]
        if gt is None:
            continue
        pred = cv2.imread(str(Path(run_dir) / "preds" / tag / f"{frame_ids[li]:05d}.png"), cv2.IMREAD_GRAYSCALE)
        for c, start in first.items():
            if start >= li:
                continue
            p, g = pred == c, gt == c
            shown, present = bool(p.sum() > FALSE_ALARM_SHARE * H * W), bool(g.any())
            error = (p & g).sum() / (p | g).sum() < 0.5 if present else shown
            rows.append((tag, int(frame_ids[li]), c, bool(error), shown, present))
    return rows


def presence(rows):
    per_class = {}
    for *_, c, _, shown, present in rows:
        d = per_class.setdefault(c, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        d["tp" if shown and present else "fp" if shown else "fn" if present else "tn"] += 1
    f1s = []
    for d in per_class.values():
        d["precision"] = round(d["tp"] / (d["tp"] + d["fp"]), 4) if d["tp"] + d["fp"] else None
        d["recall"] = round(d["tp"] / (d["tp"] + d["fn"]), 4) if d["tp"] + d["fn"] else None
        d["f1"] = round(2 * d["tp"] / (2 * d["tp"] + d["fp"] + d["fn"]), 4) if d["tp"] + d["fp"] + d["fn"] else None
        if d["f1"] is not None and d["tp"] + d["fn"]:
            f1s.append(d["f1"])
    return {"macro_f1": round(float(np.mean(f1s)), 4) if f1s else None, "per_class": per_class}


def run_report(dataset, root, run, tags, pool):
    rows = [r for rs in pool.imap(object_rows, [(dataset, root, str(R / run), t) for t in tags]) for r in rs]
    errors = [r for r in rows if r[3]]
    absent = sum(not r[5] for r in errors)
    per_video = {}
    for tag, *_ in errors:
        v = source_video(dataset, tag)
        per_video[v] = per_video.get(v, 0) + 1
    frames = len({(r[0], r[1]) for r in rows})
    return {"errors": len(errors), "false_presence": absent, "visible_errors": len(errors) - absent,
            "false_presence_per_frame": round(absent / frames, 4) if frames else None,
            "presence": presence(rows), "per_video": per_video}


def main():
    dataset, root, base, *runs = sys.argv[1:]
    with Pool(int(os.environ.get("EVAL_WORKERS", 16))) as pool:
        tables = evaluate_runs(dataset, root, {r: R / r for r in [base, *runs]}, pool)
        tags = list(tables[base])
        report = {}
        for run in [base, *runs]:
            values = np.concatenate([tables[run][t].challenge for t in tags])
            report[run] = {"challenge_iou": round(100 * float(np.nanmean(values)), 2),
                           **run_report(dataset, root, run, tags, pool)}
            short = {k: v for k, v in report[run].items() if k not in ("per_video", "presence")}
            short["presence_macro_f1"] = report[run]["presence"]["macro_f1"]
            short["recall_by_class"] = {c: d["recall"] for c, d in sorted(report[run]["presence"]["per_class"].items())}
            short["precision_by_class"] = {c: d["precision"] for c, d in sorted(report[run]["presence"]["per_class"].items())}
            print(run, json.dumps(short), flush=True)
    Path(f"/workspace/sprint2/absent_eval_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
