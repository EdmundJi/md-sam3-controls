"""Batch 16: the class-head gate, with its P1 heads and thresholds, on the trackers of the partner's batch A.
usage: python gate_partner.py DATASET [ARM ...]
env EVAL_WORKERS, PARTNER_ROOT (another output folder), PARTNER_VERSION (suffix that keeps its runs and readings apart)
writes /workspace/initexp/controls/partner_<DATASET>[_<ARM>...]<VERSION>.json
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
import presence_ba as P
from export_heads import score_with_saved_heads
from init_eval import saved_gates
from multimetric_offline import evaluate_runs, sequence_index

PARTNER = Path(os.environ.get("PARTNER_ROOT", "/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_a"))
VERSION = os.environ.get("PARTNER_VERSION", "")
FOLDERS = {"cholecdev": ("cholec_dev", 1), "ev17train": ("ev17_train", 1), "sardev": ("sarrarp_dev", 1),
           "grasptrain": ("grasp_train25", 5), "ct20train": ("ct20_train12", 3)}
ARMS = ("sam3", "pods_abs0", "dam4sam", "sam2long", "safe_pods_noq", "safe_pods_pm")


def link(target, name):
    if not name.is_symlink():
        name.symlink_to(target)
    if name.readlink() != target:
        raise ValueError(f"{name} already points to {name.readlink()}, not {target}")


def import_run(dataset, arm, tags):
    source, run = PARTNER / FOLDERS[dataset][0] / arm, f"{G.SETS[dataset][-1]}_PARTNER-{arm}{VERSION}"
    out = A.R / run
    (out / "class_masks").mkdir(parents=True, exist_ok=True)
    link(source / "preds", out / "preds")
    link(source / "object_logs.json", out / "object_logs.json")
    index = sequence_index(dataset, G.SETS[dataset][0])
    for tag in tags:
        z, frame_ids = np.load(source / "class_masks" / f"{tag}.npz"), np.array(index[tag][0])
        renamed = {k.replace("_frames", "_frame_ids"): frame_ids[z[k]] if k.endswith("_frames") else z[k] for k in z.files}
        np.savez_compressed(out / "class_masks" / f"{tag}.npz", **renamed)
    return run


def gate_sequence(task):
    dataset, tag, run = task
    root, probe, feat_run, base_run, prefix = G.SETS[dataset]
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    s = A.load_sequence(dataset, root, probe, feat_run, base_run, tag, frame_ids, load_gt, H, W)
    for f in s["frames"]:
        f["dets"] = []
    G.attach_tracks(s, dataset, root, feat_run, run)
    G2.attach_scores(s, json.load(open(A.R / run / "object_logs.json")))
    score_with_saved_heads(np.load(f"/workspace/sprint2/heads_{dataset}.npz"), s, "final")
    s["gate"] = saved_gates(prefix, "P1")[s["video"]]
    G.write([s], run, f"{run}_Gate3c8h")


def main():
    dataset, *arms = sys.argv[1:]
    root = G.SETS[dataset][0]
    os.environ["SEQ_EVERY"] = str(FOLDERS[dataset][1])
    tags = list(sequence_index(dataset, root))
    report = {}
    with Pool(int(os.environ.get("EVAL_WORKERS", 6))) as pool:
        runs = pool.starmap(import_run, [(dataset, a, tags) for a in arms or ARMS])
        pool.map(gate_sequence, [(dataset, t, r) for r in runs for t in tags], chunksize=1)
        mine = [f"{G.SETS[dataset][-1]}_P1_Igt{g}" for g in ("", "_Gate3c8h")]
        names = [n for r in runs for n in (r, f"{r}_Gate3c8h")] + mine
        rows = {n: P.rows_of(dataset, root, n, tags, pool) for n in names}
        tables = evaluate_runs(dataset, root, {n: A.R / n for n in names}, pool)
        classes = P.eligible(rows[mine[0]])
        for n in names:
            base = n.removesuffix("_Gate3c8h")
            report[n] = {"ba": round(P.mean_ba(P.tally_of(rows[n], classes)), 4),
                         "fwr_vs_ungated": round(P.false_withdrawal(rows[base], rows[n]), 4),
                         "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[n][t].challenge for t in tags]))), 2),
                         "false_presence": sum(r[3] and not r[5] for r in rows[n].values()),
                         "visible_errors": sum(r[3] and r[5] for r in rows[n].values())}
            print(dataset, n, json.dumps(report[n]), flush=True)
    Path("/workspace/initexp/controls", "_".join(["partner", dataset, *arms]) + f"{VERSION}.json").write_text(json.dumps(report, indent=1))
    print("PARTNER", dataset, flush=True)


if __name__ == "__main__":
    main()
