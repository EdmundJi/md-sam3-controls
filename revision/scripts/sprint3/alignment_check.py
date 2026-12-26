"""Do the annotations of a prepared CholecTrack20 video belong to its images? Per video and per segment: the share of labelled class
regions of which at least half is covered by zero-shot "surgical instrument" detections. Uses no tracking output.
Exits with an error when a video or a segment lies below LIMIT, the midpoint between the lowest aligned training video (0.883) and
the misplaced release of VID31 (0.153).
usage: python alignment_check.py PROBE_DIR SPLIT_GT [DATA_ROOT]
"""
import sys
from pathlib import Path

import numpy as np

import assign_p1 as A
from src.data.extra_datasets import cholectrack_sequences

MIN_SCORE = 0.3
LIMIT = 0.518


def main():
    probe, split, *root = sys.argv[1:]
    found = {}
    for s in cholectrack_sequences(root[0] if root else "/workspace/data/CT20", split):
        if not (Path(probe) / f"{s['seq_tag']}.npz").exists():
            continue
        z, masks = np.load(Path(probe) / f"{s['seq_tag']}.npz"), A.detection_masks(probe, s["seq_tag"])
        usable = (z["prompt"] == 0) & (z["score"] >= MIN_SCORE)
        for li, fid in enumerate(s["frame_ids"]):
            label = A.reduced(s["gt"](fid, 480, 854), masks.shape[1:])
            tools = masks[usable & (z["frame"] == li)].any(0)
            hits = [bool(tools[label == c].mean() >= 0.5) for c in np.unique(label[label > 0])]
            for unit in (s["seq_tag"].split("_")[0], s["seq_tag"]):
                found.setdefault(unit, []).extend(hits)
    covered = {unit: float(np.mean(hits)) for unit, hits in found.items()}
    for unit, hits in found.items():
        print(unit, "regions", len(hits), "covered", round(covered[unit], 3))
    misaligned = [unit for unit, share in covered.items() if share < LIMIT]
    segments = sum("_s" in unit for unit in covered)
    print("videos", len(covered) - segments, "segments", segments, "MISALIGNED" if misaligned else "ALIGNED", misaligned)
    sys.exit(bool(misaligned) or not covered)


if __name__ == "__main__":
    main()
