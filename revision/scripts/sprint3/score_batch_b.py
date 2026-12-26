"""Recompute the partner's batch B readings from its saved masks.
usage: python score_batch_b.py DATASET     (env EVAL_WORKERS; writes /workspace/initexp/controls/batch_b_<DATASET>.json)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import absent_gate as G
import assign_p1 as A
import gate_partner as GP
import presence_ba as P
from multimetric_offline import evaluate_runs, sequence_index

RESULTS = Path("/root/autodl-tmp/gemini_ipcai/results/for_claude")
SOURCES = {"cholecdev": ("batch_b/cholec_dev", 1), "ev17train": ("batch_b/ev17_train", 1),
           "sardev": ("batch_b/sarrarp_dev", 1), "grasptrain": ("batch_b/grasp_train", 5),
           "ct20train": ("batch_b_ct20/ct20_train", 3)}
ARMS = ("sam3_p1", "dense_s_only", "s_vm50_gate", "s_output_fallback_only",
        "bidir_twopath_p1", "bidir_twopath_box", "bidir_twopath_auto")


def main():
    dataset = sys.argv[1]
    root = G.SETS[dataset][0]
    GP.PARTNER, GP.FOLDERS = RESULTS, SOURCES
    os.environ["SEQ_EVERY"] = str(SOURCES[dataset][1])
    tags = list(sequence_index(dataset, root))
    with Pool(int(os.environ.get("EVAL_WORKERS", 4))) as pool:
        names = dict(zip(ARMS, pool.starmap(GP.import_run, [(dataset, a, tags) for a in ARMS])))
        rows = {a: P.rows_of(dataset, root, n, tags, pool) for a, n in names.items()}
        tables = evaluate_runs(dataset, root, {n: A.R / n for n in names.values()}, pool)
    classes = P.eligible(rows["sam3_p1"])
    report = {}
    for a, n in names.items():
        report[a] = {"ba": round(P.mean_ba(P.tally_of(rows[a], classes)), 4),
                     "fwr_vs_p1": round(P.false_withdrawal(rows["sam3_p1"], rows[a]), 4),
                     "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[n][t].challenge for t in tags]))), 2),
                     "false_presence": sum(r[3] and not r[5] for r in rows[a].values()),
                     "visible_errors": sum(r[3] and r[5] for r in rows[a].values())}
        print(dataset, a, json.dumps(report[a]), flush=True)
    Path(f"/workspace/initexp/controls/batch_b_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
