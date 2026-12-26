"""Exploratory: the DiscLow gap-filling of disc_low.py (detection scores from 0.05, nested leave-one-video-out
thresholds, causal head) applied on top of another P1 run, e.g. a gated one, so that detections fill what that run
leaves empty. Writes OUT_RUN.
usage: python disc_on.py ev17train|cholecdev|sardev BASE_RUN OUT_RUN
"""
import json
import sys
from pathlib import Path

import assign_p1 as A
from absent_gate import SETS
from multimetric_offline import sequence_index

A.SCORES = (0.05, 0.1, 0.2, 0.3, 0.5)


def main():
    dataset, base_run, out_run = sys.argv[1:]
    root, probe, feat_run, _, _ = SETS[dataset]
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        (t, p_det), _ = A.choose_thresholds(seqs, outer, n_classes)
        base_xy = A.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                A.score_sequence(base_xy, s, n_classes, "final")
                s.update(t=t, p_det=p_det)
        chosen[outer] = {"score": t, "p_det": p_det}
        print(outer, chosen[outer], flush=True)
    A.write(seqs, base_run, probe, out_run, A.add_detections)
    Path(f"/workspace/sprint2/disc_on_{out_run}.json").write_text(json.dumps({"chosen": chosen}, indent=1))


if __name__ == "__main__":
    main()
