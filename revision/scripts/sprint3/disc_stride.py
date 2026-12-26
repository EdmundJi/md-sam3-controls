"""Exploratory cost/benefit of sparser gap-filling detection (development sets only): the Gate2 + DiscLow arm of
disc_on.py with its per-fold thresholds frozen (disc_on_<prefix>_P1Gate2Disc.json), keeping only detections from
every k-th frame and, optionally, only the first prompt ("surgical instrument"), so the detector runs one prompt.
Detections are painted on their own frame only (nothing is carried to the frames in between).
Writes <prefix>_P1G2D_k<k> and <prefix>_P1G2D1p_k<k>.
usage: python disc_stride.py ev17train|cholecdev|sardev
"""
import json
import sys

import numpy as np

import assign_p1 as A
from absent_gate import SETS
from multimetric_offline import sequence_index

A.SCORES = (0.05, 0.1, 0.2, 0.3, 0.5)
STRIDES = (1, 2, 4, 8)


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, _, prefix = SETS[dataset]
    base_run = f"{prefix}_P1Gate2"
    chosen = json.load(open(f"/workspace/sprint2/disc_on_{prefix}_P1Gate2Disc.json"))["chosen"]
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    for outer in sorted({s["video"] for s in seqs}):
        base_xy = A.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                A.score_sequence(base_xy, s, n_classes, "final")
                s.update(t=chosen[outer]["score"], p_det=chosen[outer]["p_det"])
    for s in seqs:
        prompt = np.load(A.R / probe / f"{s['tag']}.npz")["prompt"]
        for f in s["frames"]:
            f["all_dets"] = f["dets"]
            for d in f["all_dets"]:
                d["prompt"] = int(prompt[d["k"]])
    for k in STRIDES:
        for one_prompt in (False, True):
            for s in seqs:
                for f in s["frames"]:
                    f["dets"] = [d for d in f["all_dets"]
                                 if f["li"] % k == 0 and (not one_prompt or d["prompt"] == 0)]
            out = f"{prefix}_P1G2D{'1p' if one_prompt else ''}_k{k}"
            A.write(seqs, base_run, probe, out, A.add_detections)
            print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
