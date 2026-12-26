"""Whole development surgeries (batch 17) with overlaps given to the most reliable class instead of the highest class number.
Tracks, class probabilities and gates are read back; the published masks of both runs must be reproduced first.
usage: python whole_surgery_fair.py     (CPU; env EVAL_WORKERS; writes /workspace/initexp/controls/whole_surgery_fair.json)
"""
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

import absent_gate as G
import assign_p1 as A
import gate_controls as C
import presence_ba as P
import whole_surgery as W
from gate_then_fuse import fuse_frame
from init_eval import saved_gates
from multimetric_offline import evaluate_runs, sequence_index, source_video

BASE, GATED = f"{W.PREFIX}_WHOLE-P1", f"{W.PREFIX}_WHOLE-P1_Gate3c8h"
PARTS, REPS = 6, 2000


def by_class_number(masks, hidden, shape):
    label = np.zeros(shape, np.uint8)
    for c, bits in sorted(masks.items()):
        if c not in hidden:
            label[G.unpack(bits, *shape)] = c
    return label


def render(task):
    tag, part = task
    W.cut_surgeries(True)
    classes = json.loads((A.R / BASE / "logs" / f"{tag}.json").read_text())["classes"]
    h, o = saved_gates(W.PREFIX, "P1")[source_video(W.DATASET, tag)]
    reliability, withdrawn = {}, {}
    for c, v in classes.items():
        for li, obj, p in v["log"]:
            reliability[int(c), li] = 1.0 if li == v["start"] else 2 / (1 + np.exp(-obj)) - 1
            if p is not None and (p < h or (o is not None and obj < o)):
                withdrawn.setdefault(li, set()).add(int(c))
    at_fid = {int(fid): li for li, fid in enumerate(sequence_index(W.DATASET, W.ROOT)[tag][0])}
    masks, shape = G.class_masks(BASE, tag)
    paths = sorted((A.R / BASE / "preds" / tag).glob("*.png"))[part::PARTS]
    for path in paths:
        fid = int(path.stem)
        li, held = at_fid[fid], masks.get(fid, {})
        s = {"mask_shape": shape, "candidates": {fid: {c: (bits, reliability[c, li]) for c, bits in held.items()}}}
        for run, hidden in ((BASE, set()), (GATED, withdrawn.get(li, set()))):
            published = cv2.imread(str(A.R / run / "preds" / tag / path.name), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(published, by_class_number(held, hidden, shape)), (run, tag, fid)
            out = A.R / f"{run}_Fused" / "preds" / tag
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / path.name), fuse_frame(s, {"fid": fid}, hidden))
    return len(paths)


def by_time(rows, prompted):
    bins = {}
    for (v, fid, c), r in rows.items():
        b = bins.setdefault(int((fid - prompted[v, c]) / W.FPS_ID // W.BIN_SECONDS), {"present": 0, "absent": 0, "false_presence": 0, "visible_errors": 0})
        b["present" if r[5] else "absent"] += 1
        if r[3]:
            b["visible_errors" if r[5] else "false_presence"] += 1
    return {str(10 * k): bins[k] for k in sorted(bins)}


def ba_gain_interval(rows, main_run, other, classes, videos):
    tallies = {r: np.array([[P.tally_of(rows[r], classes, lambda x, v=v: int(x == v))[c] for c in classes] for v in videos], float) for r in (main_run, other)}
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.choice(len(videos), len(videos)), minlength=len(videos)) for _ in range(REPS)]
    gains = [P.ba_of(np.tensordot(w, tallies[main_run], 1)) - P.ba_of(np.tensordot(w, tallies[other], 1)) for w in draws]
    return np.percentile(gains, [2.5, 97.5]).round(4).tolist()


def main():
    W.cut_surgeries(True)
    tags, workers = list(sequence_index(W.DATASET, W.ROOT)), int(os.environ.get("EVAL_WORKERS", 24))
    runs = [BASE, GATED, f"{BASE}_Fused", f"{GATED}_Fused"]
    with Pool(workers) as pool:
        frames = sum(pool.imap_unordered(render, [(t, k) for t in tags for k in range(PARTS)]))
        rows = {r: W.by_video(P.rows_of(W.DATASET, W.ROOT, r, tags, pool)) for r in runs}
        tables = evaluate_runs(W.DATASET, W.ROOT, {r: A.R / r for r in runs}, pool)
    logs = {t: json.loads((A.R / BASE / "logs" / f"{t}.json").read_text()) for t in tags}
    videos = [source_video(W.DATASET, t) for t in tags]
    prompted = {(v, int(c)): sequence_index(W.DATASET, W.ROOT)[t][0][x["start"]] for t, v in zip(tags, videos) for c, x in logs[t]["classes"].items()}
    classes = P.eligible(rows[BASE])
    report = {"surgeries": len(tags), "frames_reproduced": frames, "runs": {},
              "ba_gain_ci95": ba_gain_interval(rows, runs[3], runs[2], classes, videos)}
    for r in runs:
        report["runs"][r] = {"ba": P.mean_ba(P.tally_of(rows[r], classes)), "fwr": P.false_withdrawal(rows[BASE], rows[r]),
                             "challenge_iou": 100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in tags]))),
                             "longest_false_presence_s": W.longest_false_run(rows[r]), "by_minutes_since_prompt": by_time(rows[r], prompted),
                             "ba_by_surgery": {v: P.mean_ba(P.tally_of(rows[r], classes, lambda x, v=v: int(x == v))) for v in videos}}
        print(r, json.dumps({k: round(v, 4) for k, v in report["runs"][r].items() if not isinstance(v, dict)}), flush=True)
    (C.OUT / "whole_surgery_fair.json").write_text(json.dumps(report, indent=1, default=float))
    print("WHOLE_FAIR", frames, report["ba_gain_ci95"], flush=True)


if __name__ == "__main__":
    main()
