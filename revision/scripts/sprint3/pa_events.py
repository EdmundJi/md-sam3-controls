"""P-A1 event-level reading: error events of the base P1 run (consecutive error frames of one prompted object; under P1
a class counts as prompted on the frames after its first non-empty ground-truth mask) and
the share the discovery run repairs on at least half of their frames; added false alarms per frame = connected
regions the discovery run paints over base background with at least half of their pixels on ground-truth background.
usage: python pa_events.py DATASET DATA_ROOT BASE_RUN DISC_RUN
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from correction_schedules import FALSE_ALARM_SHARE
from multimetric_offline import sequence_index

R = Path("/workspace/results/ipcai")


def p1_object_errors(task):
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
            error = (p & g).sum() / (p | g).sum() < 0.5 if g.any() else p.sum() > FALSE_ALARM_SHARE * H * W
            rows.append((tag, int(frame_ids[li]), c, bool(error)))
    return rows


def events(rows):
    by_object = {}
    for tag, fid, c, err in rows:
        by_object.setdefault((tag, c), []).append((fid, err))
    out = []
    for key, seq in by_object.items():
        run = []
        for fid, err in sorted(seq):
            if err:
                run.append(fid)
            elif run:
                out.append((key, run))
                run = []
        if run:
            out.append((key, run))
    return out


def false_alarms(task):
    dataset, root, base, disc, tag = task
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    count = frames = 0
    for fid in frame_ids[1:]:
        gt = load_gt(fid)
        a = cv2.imread(str(R / base / "preds" / tag / f"{fid:05d}.png"), 0)
        b = cv2.imread(str(R / disc / "preds" / tag / f"{fid:05d}.png"), 0)
        if gt is None or a is None or b is None:
            continue
        frames += 1
        added = ((a == 0) & (b > 0)).astype(np.uint8)
        n, lab = cv2.connectedComponents(added)
        for i in range(1, n):
            m = lab == i
            if m.sum() > 0.001 * H * W and (gt[m] == 0).sum() >= 0.5 * m.sum():
                count += 1
    return count, frames


def main():
    dataset, root, base, disc = sys.argv[1:5]
    tags = list(sequence_index(dataset, root))
    with Pool(16) as pool:
        rows = {run: [r for rs in pool.imap(p1_object_errors, [(dataset, root, str(R / run), t) for t in tags]) for r in rs]
                for run in (base, disc)}
        fa = pool.map(false_alarms, [(dataset, root, base, disc, t) for t in tags])
    after = {(tag, fid, c): err for tag, fid, c, err in rows[disc]}
    evs = events(rows[base])
    repaired = [ev for ev in evs if sum(not after[(ev[0][0], f, ev[0][1])] for f in ev[1]) >= 0.5 * len(ev[1])]
    frames = sum(f for _, f in fa)
    report = {"p1_errors_base": sum(e for *_, e in rows[base]), "p1_errors_disc": sum(e for *_, e in rows[disc]),
              "events": len(evs), "repaired": len(repaired),
              "event_recall": round(len(repaired) / len(evs), 3) if evs else None,
              "added_false_alarms": sum(c for c, _ in fa), "frames": frames,
              "false_alarms_per_frame": round(sum(c for c, _ in fa) / frames, 4) if frames else None}
    print(dataset, json.dumps(report))


if __name__ == "__main__":
    main()
