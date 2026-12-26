"""Where the gated tracker's error events come from: each ungated event is removed, kept as one, or split by the gate;
gated events that touch no ungated event are new. Events are runs of consecutive annotated frames of one class and segment.
usage: python event_origins.py DATASET
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import absent_gate as G
import gate_controls as C
import presence_ba as P
from event_readings import FPS, runs_of, tracks_of
from multimetric_offline import sequence_index

KINDS = {"false_drawing": lambda t: (t[1] == 1) & (t[3] == 0), "wrong_while_present": lambda t: (t[1] == 1) & (t[3] == 1)}


def origins(before, after):
    counts = dict.fromkeys(("before", "removed", "kept_as_one", "split", "pieces_of_split", "new", "after"), 0)
    for key in before:
        found = {}
        for name, track in (("before", before[key]), ("after", after[key])):
            found[name] = runs_of(track)
            counts[name] += len(found[name])
        touched, from_split = set(), set()
        for a, b in found["before"]:
            inside = [i for i, (c, d) in enumerate(found["after"]) if c <= b and d >= a]
            touched.update(inside)
            counts["removed" if not inside else "kept_as_one" if len(inside) == 1 else "split"] += 1
            from_split.update(inside if len(inside) > 1 else [])
        counts["pieces_of_split"] += len(from_split)
        counts["new"] += len(found["after"]) - len(touched)
    return counts


def main():
    got = origins({0: np.array([1, 1, 1, 0, 1, 0, 0])}, {0: np.array([1, 0, 1, 0, 0, 0, 1])})
    assert got == {"before": 2, "removed": 1, "kept_as_one": 0, "split": 1, "pieces_of_split": 2, "new": 1, "after": 3}, got
    shared = origins({0: np.array([1, 1, 1, 0, 1, 1, 1])}, {0: np.array([1, 0, 1, 1, 1, 0, 1])})
    assert shared["pieces_of_split"] == shared["after"] == 3, shared
    dataset = sys.argv[1]
    root, *_, base, prefix = G.SETS[dataset]
    gated = next(n for n in (f"{prefix}_P1cm_Gate3c8h", f"{prefix}_P1_Gate3c8h") if (P.R / n / "preds").is_dir())
    tags = list(sequence_index(dataset, root))
    with Pool(3) as pool:
        before, after = (tracks_of(P.rows_of(dataset, root, n, tags, pool), FPS[dataset]) for n in (base, gated))
    report = {k: origins({t: f(v) for t, v in before.items()}, {t: f(v) for t, v in after.items()}) for k, f in KINDS.items()}
    print(dataset, json.dumps(report), flush=True)
    (C.OUT / f"event_origins_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
