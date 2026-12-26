"""Exploratory: P-A1 gap-filling with the detection score grid extended down to the probe's floor (0.05), everything
else as assign_p1.py (nested leave-one-video-out thresholds, causal head). Writes <prefix>_P1DiscLow.
usage: python disc_low.py ev17train|cholecdev
"""
import json
import sys
from pathlib import Path

import assign_p1
from multimetric_offline import sequence_index

assign_p1.SCORES = (0.05, 0.1, 0.2, 0.3, 0.5)


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = assign_p1.SETS[dataset]
    seqs = [assign_p1.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, load, H, W)
            for tag, (fids, load, _, (H, W)) in sequence_index(dataset, root).items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        (t, p_det), p_reg = assign_p1.choose_thresholds(seqs, outer, n_classes)
        base_xy = assign_p1.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                assign_p1.score_sequence(base_xy, s, n_classes, "final")
                s.update(t=t, p_det=p_det, p_reg=p_reg)
        chosen[outer] = {"score": t, "p_det": p_det}
        print(outer, chosen[outer], flush=True)
    assign_p1.write(seqs, base_run, probe, f"{prefix}_P1DiscLow", assign_p1.add_detections)
    Path(f"/workspace/sprint2/disc_low_{dataset}.json").write_text(json.dumps({"chosen": chosen}, indent=1))


if __name__ == "__main__":
    main()
