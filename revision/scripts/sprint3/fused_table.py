"""Batch 28 (docs/council_20261218/sprint3_lines.md): every tracker with confidence-based fusion, alone and with each gate, from the saved readings.
usage: python fused_table.py READINGS_DIR
"""
import json
import sys
from pathlib import Path
from statistics import mean

SETS = ("cholecdev", "ev17train", "sardev", "grasptrain", "ct20train")
TRACKERS = ("P1", "PARTNER-sam3", "PARTNER-dam4sam_faithful_v2", "PARTNER-sam2long_p3", "PARTNER-pods_abs0", "PARTNER-safe_pods_noq",
            "PARTNER-safe_pods_pm", "REMEDI2-rm_om7")
ARMS = {"fusion": "ungated", "gate1": "linear1", "gateall": "linearall", "headall": "headall"}


def main():
    for tracker in TRACKERS:
        tables = [json.loads((Path(sys.argv[1]) / f"gate_then_fuse_{tracker}_{d}.json").read_text()) for d in SETS]
        for arm, start in ARMS.items():
            cells = [[mean(v[k] for n, v in t.items() if n.startswith(start)) for k in ("ba", "challenge_iou", "fwr")] for t in tables]
            show = lambda c: f"{c[0]:.3f}/{c[1]:.1f}/{100 * c[2]:.1f}"
            print(f"{tracker.removeprefix('PARTNER-'):20}{arm:8}", " | ".join(map(show, cells)), " MEAN", show([mean(c[i] for c in cells) for i in range(3)]))


if __name__ == "__main__":
    main()
