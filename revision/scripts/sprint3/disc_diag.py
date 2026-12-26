"""Where detection gap-filling stops: each P1 error object-frame of the base run is put in the first bucket that applies.
  absent     the class is not in the ground truth (a false alarm; adding detections cannot help)
  no_det     no detection (score >= 0.1, any prompt) covers the object with IoU >= 0.5
  blocked    the best detection is mostly painted by the base already (the novelty rule skips it);
             split by what the base painted there: the right class (under-segmented) or another class (hijacked)
  available  a detection passes the novelty rule; fixed or not in the gap-filling run
usage: python disc_diag.py DATASET DATA_ROOT PROBE BASE_RUN DISC_RUN
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from assign_p1 import R, detection_masks, reduced
from multimetric_offline import sequence_index, source_video
from pa_events import p1_object_errors


def classify(task):
    dataset, root, probe, base_run, tag, rows = task
    frame_ids, load_gt, _, _ = sequence_index(dataset, root)[tag]
    z = np.load(R / probe / f"{tag}.npz")
    masks = detection_masks(probe, tag)
    shape = masks.shape[1:]
    local = {int(f): li for li, f in enumerate(frame_ids)}
    out = []
    for fid, c, fixed in rows:
        gt = reduced(load_gt(fid), shape)
        base = reduced(cv2.imread(str(R / base_run / "preds" / tag / f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE), shape)
        g = gt == c
        if not g.any():
            out.append(("absent", fixed))
            continue
        sel = np.where((z["frame"] == local[fid]) & (z["score"] >= 0.1))[0]
        ious = [((masks[k] & g).sum() / (masks[k] | g).sum(), k) for k in sel]
        best = max(ious, default=(0.0, None))
        if best[0] < 0.5:
            out.append(("no_det", fixed))
            continue
        d = masks[best[1]]
        if (d & (base == 0)).sum() < 0.5 * d.sum():
            painted = Counter(base[d & (base > 0)].tolist())
            out.append(("blocked_under" if painted.most_common(1)[0][0] == c else "blocked_hijack", fixed))
            continue
        out.append(("available", fixed))
    return tag, out


def main():
    dataset, root, probe, base_run, disc_run = sys.argv[1:6]
    tags = list(sequence_index(dataset, root))
    with Pool(8) as pool:
        base_rows = [r for rs in pool.imap(p1_object_errors, [(dataset, root, str(R / base_run), t) for t in tags]) for r in rs]
        disc_rows = {r[:3]: r[3] for rs in pool.imap(p1_object_errors, [(dataset, root, str(R / disc_run), t) for t in tags])
                     for r in rs}
        tasks = [(dataset, root, probe, base_run, t,
                  [(fid, c, not disc_rows[(t, fid, c)]) for tt, fid, c, e in base_rows if tt == t and e]) for t in tags]
        results = pool.map(classify, tasks)
    total, by_video = Counter(), {}
    for tag, out in results:
        v = by_video.setdefault(source_video(dataset, tag), Counter())
        for bucket, fixed in out:
            key = f"{bucket}{'_fixed' if fixed else ''}"
            total[key] += 1
            v[key] += 1
    report = {"total": dict(total), "by_video": {v: dict(c) for v, c in by_video.items()}}
    Path(f"/workspace/sprint2/disc_diag_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["total"]), flush=True)
    for v, c in sorted(by_video.items()):
        print(v, dict(c), flush=True)


if __name__ == "__main__":
    main()
