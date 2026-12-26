"""Where to spend K ground-truth corrections per source video, under several strategies.

usage: python scripts/correction_schedules.py RUN_DIR DATASET DATA_ROOT OUT_DIR [--k 1 2] [--window 30]
DATASET is ev17train or cholecdev. Writes OUT_DIR/<strategy>_k<K>.json ({seq_tag: [[frame_id, class_id]]},
the format of --corrections) and OUT_DIR/errors.json.

A correction gives one prompted object its ground-truth mask (empty when the object is absent) on one
frame. An object-frame is an error when the object is visible and its IoU is below 0.5, or when it is
absent and the prediction still covers more than 0.1% of the image.
  oracle   greedy: the correction that covers the most not-yet-covered error frames of its object
           in the next WINDOW frames of the baseline run; none once nothing is left to cover
  uniform  evenly spaced in time over the source video, objects taken in turn
  random   uniform over (frame, object), seeds 0-4
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multimetric_offline import sequence_index, source_video  # noqa: E402

FALSE_ALARM_SHARE = 0.001


def object_errors(task):
    dataset, root, run_dir, tag = task
    frame_ids, load_gt, prompted, (H, W) = sequence_index(dataset, root)[tag]
    rows = []
    for t in range(1, len(frame_ids)):
        gt = load_gt(frame_ids[t])
        if gt is None:
            continue
        pred = cv2.imread(str(Path(run_dir) / "preds" / tag / f"{frame_ids[t]:05d}.png"), cv2.IMREAD_GRAYSCALE)
        for c in prompted:
            p, g = pred == c, gt == c
            if g.any():
                error = (p & g).sum() / (p | g).sum() < 0.5
            else:
                error = p.sum() > FALSE_ALARM_SHARE * H * W
            rows.append((tag, int(frame_ids[t]), int(c), bool(error)))
    return rows


def oracle(rows, k, window):
    errors = {(tag, c): {} for tag, _, c, _ in rows}
    order = {}
    for tag, fid, c, err in rows:
        errors[(tag, c)][fid] = err
        order.setdefault(tag, []).append(fid)
    frames = {tag: sorted(set(f)) for tag, f in order.items()}
    covered, picks = set(), []
    for _ in range(k):
        best, gain = None, -1
        for (tag, c), per_frame in errors.items():
            seq_frames = frames[tag]
            for i, fid in enumerate(seq_frames):
                span = seq_frames[i:i + window]
                g = sum(per_frame.get(f, False) and (tag, c, f) not in covered for f in span)
                if g > gain:
                    best, gain = (tag, fid, c, span), g
        if gain <= 0:
            break
        tag, fid, c, span = best
        covered.update((tag, c, f) for f in span)
        picks.append([tag, fid, c])
    return picks


def evenly(rows, k, rng=None):
    objects = sorted({(tag, c) for tag, _, c, _ in rows})
    timeline = sorted({(tag, fid) for tag, fid, _, _ in rows})
    if rng is not None:
        return [[*timeline[i], objects_of(objects, timeline[i][0])[rng.integers(len(objects_of(objects, timeline[i][0])))]]
                for i in rng.choice(len(timeline), size=k, replace=False)]
    picks = []
    for j in range(k):
        tag, fid = timeline[int(round((j + 1) * len(timeline) / (k + 1)))]
        options = objects_of(objects, tag)
        picks.append([tag, fid, options[j % len(options)]])
    return picks


def objects_of(objects, tag):
    return [c for t, c in objects if t == tag]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("dataset", choices=["ev17train", "cholecdev"])
    ap.add_argument("data_root")
    ap.add_argument("out_dir")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--window", type=int, default=30)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tags = [t for t in sequence_index(args.dataset, args.data_root) if (Path(args.run_dir) / "preds" / t).is_dir()]
    with Pool(8) as pool:
        rows = [r for rs in pool.imap_unordered(object_errors, [(args.dataset, args.data_root, args.run_dir, t) for t in tags])
                for r in rs]
    (out / "errors.json").write_text(json.dumps(rows))
    groups = {}
    for r in rows:
        groups.setdefault(source_video(args.dataset, r[0]), []).append(r)
    for k in args.k:
        strategies = {"oracle": lambda g: oracle(g, k, args.window), "uniform": lambda g: evenly(g, k)}
        for seed in range(5):
            strategies[f"random{seed}"] = (lambda s: lambda g: evenly(g, k, np.random.default_rng([s, k, hash_group(g)])))(seed)
        for name, pick in strategies.items():
            schedule = {}
            for group_rows in groups.values():
                for tag, fid, c in pick(group_rows):
                    schedule.setdefault(tag, []).append([int(fid), int(c)])
            (out / f"{name}_k{k}.json").write_text(json.dumps(schedule, sort_keys=True))
        print(f"k={k}: {len(groups)} source videos, {sum(e for *_, e in rows)} error object-frames")


def hash_group(group_rows):
    return sum(ord(ch) for ch in group_rows[0][0])


if __name__ == "__main__":
    main()
