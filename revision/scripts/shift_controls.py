"""Rank rule against its two rate-matched controls (20 draws each, no GPU): uniform random positions, and the
rule's own deletion pattern circularly shifted, which also keeps the gaps between retained frames.
Statistics are those of the paper; SAR-RARP50 resamples operations. Two-path runs stored binary IoU only.
Usage: python scripts/shift_controls.py   -> results_ipcai/shift_controls.json
"""
import json

import numpy as np

import ipcai_analysis as ia
import sar_analysis as sar

SETS = {"EV17": ("EV17_Q50_sp", "EV17_FUSE-delall-Q50_seq"), "EV18all": ("EV18all_Q50_sp", "EV18all_FUSE-delall-Q50_seq"),
        "TESTcholecL": ("TESTcholecL_Q50", "TESTcholecL_FUSE-delall-Q50_seq"), "SAR": ("SAR_Q50", "SAR_FUSE-delall-Q50_seq")}
CONTROLS = {"random": ("Q50-perm_s{}", "FUSE-delall-Q50perm_s{}_seq"), "shift": ("Q50-shift_s{}", "FUSE-delall-Q50shift_s{}_seq")}
METRICS = {"rank": {"biou": "challenge_iou", "challenge_iou": "ciou_cls_gt"}, "two_path": {"biou": "challenge_iou"}}


def values(run, metric, keys=None):
    rows = ia.load(run)
    keys = keys or sorted(rows)
    if sorted(rows) != keys:
        raise ValueError(f"{run}: sequences differ")
    return keys, np.array([rows[k][2][metric] for k in keys], float), ia.weights(rows, keys)


def nested_interval(dataset, rule, draws, w, keys):
    ends = sar.cluster_nested(rule, draws, w, keys) if dataset == "SAR" else ia.nested_boot(rule, draws, w)
    return [round(v, 2) for v in ends]


def compare(dataset, rule_run, control, metric):
    keys, rule, w = values(rule_run, metric)
    draws = np.stack([values(f"{dataset}_{control.format(s)}", metric, keys)[1] for s in range(1, 21)])
    gains = np.array([ia.wmean(rule - d, w) for d in draws])
    mean = draws.mean(0)
    return {"rule": round(ia.wmean(rule, w), 2), "control_mean": round(ia.wmean(mean, w), 2), "gain": round(float(gains.mean()), 2),
            "range": [round(float(gains.min()), 2), round(float(gains.max()), 2)], "draws_beaten": int((gains > 0).sum()),
            "ci95": nested_interval(dataset, rule, draws, w, keys), "sequences_won_lost": ia.wl(rule, mean)}


def main():
    report = {}
    for dataset, rules in SETS.items():
        for name, rule_run in zip(("rank", "two_path"), rules):
            for control, patterns in CONTROLS.items():
                for metric, field in METRICS[name].items():
                    r = compare(dataset, rule_run, patterns[name == "two_path"], field)
                    report[f"{dataset}/{name}/{control}/{metric}"] = r
                    print(f"{dataset:12s} {name:8s} {control:6s} {metric:13s}", json.dumps(r))
    (ia.RES / "shift_controls.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
