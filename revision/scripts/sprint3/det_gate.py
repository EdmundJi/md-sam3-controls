"""Zero-shot detector control for absent_gate3.py: withdraw a track of class c when no detection of the text prompt
naming c overlaps it (IoU >= 0.5) with a score of at least d. d is chosen like the object-score threshold of
simple_gates.py. Prompt index equals class id in the supported sets.
PROBE is a detector_probe.py output made with --presence-once. Writes <BASE_RUN>_DetGate3c8 and prints how well the
detector score separates absent from correct tracks (AUC).
usage: python det_gate.py ev17train|grasptrain BASE_RUN PROBE
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import absent_gate as G
import assign_p1 as A
import simple_gates as S
from multimetric_offline import sequence_index

SUPPORTED = ("ev17train", "grasptrain", "ct20train")
DET = (0.06, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MIN_IOU = 0.5


def with_detector_score(task):
    dataset, root, base_run, tag, probe = task
    tracks = S.tracks_of(task[:4])
    z = np.load(A.R / probe / f"{tag}.npz")
    det_masks = A.detection_masks(probe, tag)
    det_fid = z["frame_ids"][z["frame"]] if len(z["frame"]) else np.array([], int)
    masks, (H, W) = G.class_masks(base_run, tag)
    for t in tracks:
        small = A.reduced(G.unpack(masks[t["fid"]][t["c"]], H, W), det_masks.shape[1:])
        same_class = np.where((det_fid == t["fid"]) & (z["prompt"] == t["c"]))[0]
        overlaps = [k for k in same_class if (det_masks[k] & small).sum() >= MIN_IOU * (det_masks[k] | small).sum()]
        t["det"] = float(max((z["score"][k] for k in overlaps), default=0.0))
    return tracks


def auc(tracks, cue):
    correct = np.array([t[cue] for t in tracks if t["correct"]])[:, None]
    absent = np.array([t[cue] for t in tracks if t["absent"]])[None]
    return float(np.mean((correct > absent) + 0.5 * (correct == absent)))


def named_by_class(tracks):
    return {c: round(float(np.mean([t["det"] > 0 for t in tracks if t["c"] == c and t["correct"]])), 3)
            for c in sorted({t["c"] for t in tracks if t["correct"]})}


def main():
    dataset, base_run, probe = sys.argv[1:]
    assert dataset in SUPPORTED
    root = G.SETS[dataset][0]
    tags = list(sequence_index(dataset, root))
    with Pool(int(os.environ.get("EVAL_WORKERS", 4))) as pool:
        tracks = [t for ts in pool.imap(with_detector_score, [(dataset, root, base_run, t, probe) for t in tags]) for t in ts]
        chosen = {v: S.choose_threshold([t for t in tracks if t["video"] != v], "det", DET)
                  for v in sorted({t["video"] for t in tracks})}
        out = [t for t in tracks if chosen[t["video"]] is not None and t["det"] < chosen[t["video"]]]
        drop = {tag: {} for tag in tags}
        for t in out:
            drop[t["tag"]].setdefault(t["fid"], set()).add(t["c"])
        pool.map(S.render, [(base_run, f"{base_run}_DetGate3c8", tag, drop[tag]) for tag in tags])
    print(json.dumps({"chosen": chosen, "withdrawn": len(out), "absent": sum(t["absent"] for t in out),
                      "correct": sum(t["correct"] for t in out), "absent_tracks": sum(t["absent"] for t in tracks),
                      "auc_det": auc(tracks, "det"), "auc_obj": auc(tracks, "obj"),
                      "correct_tracks_with_named_detection": named_by_class(tracks)}))


if __name__ == "__main__":
    main()
