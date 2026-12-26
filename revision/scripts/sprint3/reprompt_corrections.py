"""Corrections that feed accepted gap-filling detections back into SAM3's memory (exploratory, development sets).

The pixels a gap-filling run added (class k painted where the base run had background, > 0.1% of the frame) become a
correction for class k at that frame; inference_extra.py --corrections then adds them to the class's tracked mask
(union) and conditions the tracker on the result. Policy "all" keeps every such frame, "start" only frames where the
class was not added in the previous frame.
usage: python reprompt_corrections.py DATASET DATA_ROOT BASE_RUN DISC_RUN OUT_DIR
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from assign_p1 import R
from multimetric_offline import sequence_index

MIN_SHARE = 0.001


def added_masks(base_run, disc_run, tag, frame_ids, H, W):
    added = {}
    for fid in frame_ids:
        path = R / disc_run / "preds" / tag / f"{fid:05d}.png"
        if not path.exists():
            continue
        base = cv2.imread(str(R / base_run / "preds" / tag / f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE)
        disc = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        for k in np.unique(disc[(disc > 0) & (base == 0)]):
            m = (disc == k) & (base == 0)
            if m.sum() > MIN_SHARE * H * W:
                added[(int(fid), int(k))] = m
    return added


def main():
    dataset, root, base_run, disc_run, out_dir = sys.argv[1:6]
    out = Path(out_dir)
    policies = {"all": {}, "start": {}}
    for tag, (frame_ids, _, _, (H, W)) in sequence_index(dataset, root).items():
        added = added_masks(base_run, disc_run, tag, frame_ids, H, W)
        previous = {int(f): int(p) for p, f in zip(frame_ids, frame_ids[1:])}
        for (fid, k), m in sorted(added.items()):
            path = out / "masks" / tag / f"{fid:05d}_{k}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), m.astype(np.uint8) * 255)
            entry = [fid, k, str(path)]
            policies["all"].setdefault(tag, []).append(entry)
            if (previous.get(fid), k) not in added:
                policies["start"].setdefault(tag, []).append(entry)
    for name, corrections in policies.items():
        (out / f"{name}.json").write_text(json.dumps(corrections))
        print(name, sum(len(v) for v in corrections.values()), "corrections in", len(corrections), "sequences")


if __name__ == "__main__":
    main()
