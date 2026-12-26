"""Batches 24 and 25 (docs/council_20261218/sprint3_lines.md): recomputes the partner's readings from its saved masks and compares them with the metrics.json beside them.
usage: python score_partner_arms.py DATASET OUT_NAME RESULT_FOLDER [PREDS=preds METRICS=metrics.json]     (every RESULT_FOLDER/<set>/<arm>/preds is one arm; env EVAL_WORKERS, default 4; writes controls/<OUT_NAME>_<DATASET>.json)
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
from gate_curve import CONTROLS
from multimetric_offline import evaluate_runs, sequence_index
from score_batch_b import SOURCES


def main():
    dataset, out_name, results = sys.argv[1:4]
    preds, metrics = sys.argv[4:6] or ("preds", "metrics.json")
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][-1]
    folder = Path(results) / SOURCES[dataset][0].split("/")[-1]
    os.environ["SEQ_EVERY"] = str(SOURCES[dataset][1])
    tags = list(sequence_index(dataset, root))
    base, runs = f"{prefix}_PARTNER-sam3_p1", {}
    for arm in sorted(p.parent for p in folder.glob(f"*/{metrics}")):
        runs[arm.name] = f"{prefix}_{out_name}-{arm.name}"
        (A.R / runs[arm.name]).mkdir(exist_ok=True)
        GP.link(arm / preds, A.R / runs[arm.name] / "preds")
    names = [base, *runs.values()]
    with Pool(int(os.environ.get("EVAL_WORKERS", 4))) as pool:
        rows = {r: P.rows_of(dataset, root, r, tags, pool) for r in names}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in names}, pool)
    classes, report = P.eligible(rows[base]), {}
    for arm, run in runs.items():
        said = json.loads((folder / arm / metrics).read_text())["summary"]
        got = {"ba": round(P.mean_ba(P.tally_of(rows[run], classes)), 4), "fwr": round(P.false_withdrawal(rows[base], rows[run]), 4),
               "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[run][t].challenge for t in tags]))), 2)}
        got["agrees"] = [got["ba"], round(100 * got["fwr"], 2), got["challenge_iou"]] == [said[k] for k in ("p1_ba", "p1_fwr_pct", "ciou_cls_gt_no0")]
        report[arm] = got
        print(dataset, arm, json.dumps(got), flush=True)
    (CONTROLS / f"{out_name}_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
