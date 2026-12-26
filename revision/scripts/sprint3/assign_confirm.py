"""Confirmatory run of docs/council_20261218/prereg_confirm.md: one global threshold set is chosen by
leave-one-video-out on the whole development set; the head is trained on all development videos and, within
each test sequence, refitted at each first appearance with the prompts given so far (as in assign_p1.py).
usage: python assign_confirm.py ev17|cholec
"""
import json
import sys
from pathlib import Path

from assign_p1 import SETS, choose_thresholds, load_sequence, score_sequence, training_set, write_arms
from multimetric_offline import sequence_index

TEST = {"ev17": ("ev17train", "/workspace/data/endovis_2017", "PROBE_ev17test", "TESTev17_keepFeat",
                 "TESTev17_P1keep", "TESTev17"),
        "cholec": ("cholecdev", "/workspace/data/CholecSeg8k", "PROBE_cholectest", "TESTcholecL_keepFeat",
                   "TESTcholecL_P1keep", "TESTcholecL")}


def load_all(dataset, root, probe, feat_run, base_run, prefix):
    seqs = [load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, load, H, W)
            for tag, (fids, load, _, (H, W)) in sequence_index(dataset, root).items()]
    for s in seqs:
        s["video"] = f"{prefix}:{s['video']}"
    return seqs


def main():
    test_name = sys.argv[1]
    dev_name, root, probe, feat_run, base_run, prefix = TEST[test_name]
    dev_root, dev_probe, dev_feat, dev_base, _ = SETS[dev_name]
    dev = load_all(dev_name, dev_root, dev_probe, dev_feat, dev_base, "dev")
    test = load_all(test_name, root, probe, feat_run, base_run, "test:" + test_name)
    n_classes = 1 + max(c for s in dev + test for c in s["first"])
    (t, p_det), p_reg = choose_thresholds(dev, None, n_classes)
    base_xy = training_set(dev, set())
    for s in test:
        score_sequence(base_xy, s, n_classes, "final")
        s["t"], s["p_det"], s["p_reg"] = t, p_det, p_reg

    write_arms(test, base_run, probe, prefix)
    report = {"thresholds": {"score": t, "p_det": p_det, "p_reg": p_reg}, "test_sequences": len(test)}
    Path(f"/workspace/sprint2/assign_confirm_{test_name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
