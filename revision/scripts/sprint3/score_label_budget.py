"""Batch 21 (docs/council_20261218/sprint3_lines.md): recomputes the partner's label-budget readings of the per-frame head from its saved masks and checks that every checkpoint was trained on the drawn surgeries.
usage: python score_label_budget.py DATASET [eqstep]     (eqstep: batch 22, as many updates as with all surgeries, LEVEL=k1 scores only that level; env EVAL_WORKERS, default 4; writes controls/label_budget[_eqstep]_<DATASET>.json)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import absent_gate as G
import assign_p1 as A
import gate_partner as GP
import presence_ba as P
from multimetric_offline import evaluate_runs, sequence_index
from score_batch_b import RESULTS, SOURCES

CONTROLS = Path("/workspace/initexp/controls")
LEVEL = os.environ.get("LEVEL", "")


def check_training_surgeries(weights, draws):
    checked = 0
    for path in weights.glob("*.pt"):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        count, draw = saved["stage"].split("_")[-2:]
        drawn = draws[count[1:]][draw.removeprefix("draw")][saved["heldout_op"]]
        assert set(saved["sel_ops"]) == set(drawn) and saved["heldout_op"] not in saved["sel_ops"], path
        if "actual_updates" in saved:
            assert abs(saved["actual_updates"] - saved["target_full_updates"]) <= saved["batches_per_epoch"], path
        checked += 1
    return checked


def main():
    dataset = sys.argv[1]
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][-1]
    folder = SOURCES[dataset][0].split("/")[-1]
    equal_steps = sys.argv[2:] == ["eqstep"]
    sources = ([p for p in sorted(RESULTS.glob(f"fewshot_p1_eqstep_{LEVEL}*")) if (p / folder).is_dir()] if equal_steps
               else [RESULTS / ("fewshot_p1_ct20" if dataset == "ct20train" else "fewshot_p1_4sets")])
    os.environ["SEQ_EVERY"] = str(SOURCES[dataset][1])
    tags = list(sequence_index(dataset, root))
    base, runs = f"{prefix}_PARTNER-sam3_p1", {}
    for arm_dir in sorted(d for s in sources for d in (s / folder).glob("dense_s_*_draw*")):
        arm = arm_dir.name
        assert arm not in runs, arm_dir
        runs[arm] = f"{prefix}_LABELS-{arm}"
        (A.R / runs[arm]).mkdir(exist_ok=True)
        GP.link(arm_dir / "preds", A.R / runs[arm] / "preds")
    names = [base, *runs.values()]
    with Pool(int(os.environ.get("EVAL_WORKERS", 4))) as pool:
        rows = {r: P.rows_of(dataset, root, r, tags, pool) for r in names}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in names}, pool)
    classes = P.eligible(rows[base])
    draws = json.load(open(CONTROLS / "surgery_draws.json"))[dataset]
    report, claimed = {"weights_checked": sum(check_training_surgeries(s / "weights" / folder, draws) for s in sources)}, {}
    for s in sources:
        summary = json.load(open(s / ("fewshot_p1_eqstep_summary.json" if equal_steps else "fewshot_p1_summary.json")))
        claimed.update(summary.get(folder, {}).get("levels", {}))
    for arm, run in runs.items():
        level, draw = arm.removeprefix("dense_s_").removeprefix("eqstep_").split("_draw")
        got = {"ba": round(P.mean_ba(P.tally_of(rows[run], classes)), 4),
               "fwr": round(P.false_withdrawal(rows[base], rows[run]), 4),
               "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[run][t].challenge for t in tags]))), 2),
               "false_presence": sum(r[3] and not r[5] for r in rows[run].values()),
               "visible_errors": sum(r[3] and r[5] for r in rows[run].values())}
        said = claimed.get(level, {}).get("draws", {}).get(draw)
        if said:
            got["agrees"] = [got["ba"], round(100 * got["fwr"], 2), got["challenge_iou"], got["false_presence"], got["visible_errors"]] == [
                said[k] for k in ("p1_ba", "p1_fwr_pct", "ciou_cls_gt_no0", "p1_fp", "p1_vis_err")]
        report[arm] = got
        print(dataset, arm, json.dumps(got), flush=True)
    print(dataset, "checkpoints with the drawn surgeries:", report["weights_checked"], flush=True)
    (CONTROLS / f"label_budget_{'eqstep_' if equal_steps else ''}{LEVEL}{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
