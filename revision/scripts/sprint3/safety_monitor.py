"""Exploratory (line D5, development sets only): can a drawn track be flagged as wrong without ground truth?

A drawn track (class c after its first appearance, on > 0.1% of the frame) is wrong when c is absent from the frame
or its IoU with c's ground truth is below 0.5. Signals are those of zero_gate.py (SAM3 object score, prototype
margin, overlap with another track, centroid jump) and their mean rank. Reported per signal: AUROC for "wrong", and
the share of wrong tracks caught when the riskiest 10% / 20% of tracks are rejected.
usage: python safety_monitor.py ev17train|cholecdev|sardev
"""
import json
import sys
from pathlib import Path

import numpy as np

import absent_gate as G
from absent_diag import auroc
from multimetric_offline import sequence_index
from zero_gate import SIGNS, sequence_tracks


def risk_scores(tracks):
    out = {k: np.array([s * t[k] for t in tracks]) for k, s in SIGNS.items()}
    ranks = [np.argsort(np.argsort(v)) / max(len(v) - 1, 1) for k, v in out.items() if k != "jump"]
    out["mean_rank"] = np.mean(ranks, 0)
    return out


def caught(risk, wrong, share):
    n = int(round(share * len(risk)))
    top = np.argsort(-risk)[:n]
    return round(float(wrong[top].sum() / max(wrong.sum(), 1)), 3)


def main():
    dataset = sys.argv[1]
    root, _, feat_run, base_run, _ = G.SETS[dataset]
    logs = json.load(open(G.A.R / base_run / "object_logs.json"))
    tracks = [t for tag, (fids, load, _, (H, W)) in sequence_index(dataset, root).items()
              for f in sequence_tracks(dataset, root, feat_run, base_run, logs, tag, fids, load, H, W)["frames"]
              for t in f["regions"]]
    wrong = np.array([not t["correct"] for t in tracks])
    report = {"tracks": len(tracks), "wrong": int(wrong.sum()), "wrong_absent": int(sum(t["absent"] for t in tracks))}
    for k, risk in risk_scores(tracks).items():
        report[k] = {"auroc": round(auroc(risk[wrong], risk[~wrong]), 3),
                     "caught_at_10pct": caught(risk, wrong, 0.1), "caught_at_20pct": caught(risk, wrong, 0.2)}
    Path(f"/workspace/sprint2/safety_monitor_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
