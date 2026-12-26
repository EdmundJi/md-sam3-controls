"""Confirmatory run of docs/council_20261218/prereg_sar.md on SAR-RARP50: the gap-filling arm of assign_p1.py with
the head trained on the labelled pool (train videos 4, 8, ..., 40) and one global threshold pair chosen there by
leave-one-video-out, applied to the official test release with causal refits at each first appearance.
Writes TESTsar_P1DiscLow (scores from 0.05, primary) and TESTsar_P1Disc (scores from 0.1, as preregistered first).
usage: python sar_confirm.py
"""
import json
from pathlib import Path

import assign_p1
from multimetric_offline import sequence_index

ROOT = "/workspace/data/SAR-RARP50"
DEV = ("sardev", "PROBE_sardev", "SARdev_keepFeat", "SARdev_P1keep")
TEST = ("sartest", "PROBE_sartest", "TESTsar_keepFeat", "TESTsar_P1keep")
ARMS = {"P1DiscLow": (0.05, 0.1, 0.2, 0.3, 0.5), "P1Disc": (0.1, 0.2, 0.3, 0.5)}


def load(dataset, probe, feat_run, base_run):
    return [assign_p1.load_sequence(dataset, ROOT, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, ROOT).items()]


def main():
    report = {}
    for arm, scores in ARMS.items():
        assign_p1.SCORES = scores
        dev, test = load(*DEV), load(*TEST)
        n_classes = 1 + max(c for s in dev + test for c in s["first"])
        (t, p_det), _ = assign_p1.choose_thresholds(dev, None, n_classes)
        base_xy = assign_p1.training_set(dev, set())
        for s in test:
            assign_p1.score_sequence(base_xy, s, n_classes, "final")
            s.update(t=t, p_det=p_det)
        assign_p1.write(test, TEST[3], TEST[1], f"TESTsar_{arm}", assign_p1.add_detections)
        report[arm] = {"score": t, "p_det": p_det, "test_sequences": len(test), "dev_sequences": len(dev)}
        print(arm, report[arm], flush=True)
    Path("/workspace/sprint2/sar_confirm.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
