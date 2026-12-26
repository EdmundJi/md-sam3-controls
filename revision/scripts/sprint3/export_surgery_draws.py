"""Writes the annotated surgeries drawn for the gate's label curve (gate_controls.py, seed 0), so that other methods can train on the same ones.
usage: python export_surgery_draws.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

import absent_gate as G
from gate_controls import COUNTS, DRAWS
from multimetric_offline import sequence_index, source_video

DATASETS = ("cholecdev", "ev17train", "sardev", "grasptrain", "ct20train")


def draws(videos):
    rng, last, chosen = np.random.default_rng(0), len(videos) - 1, {}
    for n in (*[n for n in COUNTS if n < last], last):
        for draw in range(DRAWS if n < last else 1):
            for v in videos:
                others = tuple(o for o in videos if o != v)
                chosen.setdefault(str(n), {}).setdefault(str(draw), {})[v] = [str(o) for o in rng.choice(others, n, replace=False)]
    return chosen


if __name__ == "__main__":
    report = {d: draws(sorted({source_video(d, t) for t in sequence_index(d, G.SETS[d][0])})) for d in DATASETS}
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1))
    print({d: (list(r), list(r["1"]["0"])) for d, r in report.items()})
