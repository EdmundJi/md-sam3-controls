"""Batch 27 (docs/council_20261218/sprint3_lines.md): compares ReMeDI + gate with each part alone, from the saved readings.
usage: python judge_stacked.py READINGS_DIR [gate_over_REMEDI2-rm_om7_fused | gate_then_fuse_REMEDI2-rm_om7]     (the second is batch 27b)
"""
import json
import re
import sys
from pathlib import Path
from statistics import mean

SETS = ("cholecdev", "ev17train", "sardev", "grasptrain", "ct20train")
KEYS = ("ba", "challenge_iou", "fwr")


def average(rows):
    return [mean(r[k] for r in rows) for k in KEYS]


def arms_of(folder, dataset, stacked):
    over, curve, head = (json.loads((folder / name).read_text()) for name in (
        f"{stacked}_{dataset}.json", f"gate_curve_{dataset}.json", f"head_gate_{dataset}.json"))
    runs = curve["runs"]
    most = max(int(m.group(1)) for k in runs if (m := re.search(r"_k(\d+)d", k)))
    return {"remedi": average([over["ungated"]]),
            "linear1": average([v for k, v in runs.items() if "_k1d" in k]),
            "remedi+linear1": average([v for k, v in over.items() if k.startswith("linear1")]),
            "linearall": average([v for k, v in runs.items() if f"_k{most}d" in k]),
            "remedi+linearall": average([over["linearall_d0"]]),
            "headall": average([head["labelsall"]]),
            "remedi+headall": average([over["headall"]])}


def main():
    stacked = sys.argv[2] if len(sys.argv) > 2 else "gate_over_REMEDI2-rm_om7_fused"
    tables = [arms_of(Path(sys.argv[1]), d, stacked) for d in SETS]
    means = {a: [mean(t[a][i] for t in tables) for i in range(3)] for a in tables[0]}
    for a in means:
        print(f"{a:18}", " | ".join(f"{t[a][0]:.3f}/{t[a][1]:.1f}/{100 * t[a][2]:.1f}" for t in tables), " MEAN {:.3f}/{:.1f}/".format(*means[a]) + f"{100 * means[a][2]:.1f}")
    for gate in ("linear1", "linearall", "headall"):
        both = means[f"remedi+{gate}"]
        print(gate, "dBA", round(both[0] - max(means[gate][0], means["remedi"][0]), 4),
              "sets not lower", sum(t[f"remedi+{gate}"][0] >= max(t[gate][0], t["remedi"][0]) for t in tables),
              "dIoU", round(both[1] - max(means[gate][1], means["remedi"][1]), 2), "fwr", round(both[2], 4))


if __name__ == "__main__":
    main()
