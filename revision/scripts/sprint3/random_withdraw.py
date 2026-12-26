"""Rate-matched random control for an output gate: per source video and class, withdraw as many drawn object-frames of
UNGATED at random as GATED withdrew, 20 seeds. Prints balanced accuracy and false-withdrawal rate (against BASE) of
the gate and of the random draws.
usage: python random_withdraw.py DATASET DATA_ROOT BASE UNGATED GATED
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import presence_ba as P
from multimetric_offline import sequence_index, source_video

SEEDS = 20
SHOWN = 4


def random_report(gated):
    return f"/workspace/sprint2/random_{gated}.json"


def main():
    dataset, root, base, ungated, gated = sys.argv[1:]
    tags = list(sequence_index(dataset, root))
    with Pool(int(os.environ.get("EVAL_WORKERS", 4))) as pool:
        base_rows, before, after = (P.rows_of(dataset, root, r, tags, pool) for r in (base, ungated, gated))
    classes = P.eligible(base_rows)
    drawn, withdrawn = {}, {}
    for key, row in before.items():
        if row[SHOWN]:
            stratum = (source_video(dataset, key[0]), key[2])
            drawn.setdefault(stratum, []).append(key)
            withdrawn[stratum] = withdrawn.get(stratum, 0) + (not after[key][SHOWN])

    def reading(rows):
        return P.mean_ba(P.tally_of(rows, classes)), P.false_withdrawal(base_rows, rows)

    draws = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        rows = dict(before)
        for stratum, keys in sorted(drawn.items()):
            for i in rng.choice(len(keys), withdrawn[stratum], replace=False):
                row = list(rows[keys[i]])
                row[SHOWN] = type(row[SHOWN])(0)
                rows[keys[i]] = tuple(row)
        draws.append(reading(rows))
    ba, fwr = np.array(draws).T
    report = json.dumps({"withdrawn": sum(withdrawn.values()), "ungated": reading(before), "gated": reading(after),
                      "random_ba_mean": ba.mean(), "random_ba_range": [ba.min(), ba.max()],
                      "random_fwr_mean": fwr.mean()})
    Path(random_report(gated)).write_text(report)
    print(report)


if __name__ == "__main__":
    main()
