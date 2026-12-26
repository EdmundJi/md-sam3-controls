"""Learned track verifier (docs/council_20261218/sprint3_lines.md, batch 8): a logistic model of "class absent" versus
"track correct" on eight per-track cues, trained on the other source videos and applied by expected gain: a wrong
withdrawal costs WRONG_COST, so a track is withdrawn when P(absent) > WRONG_COST / (1 + WRONG_COST).
Nothing is withdrawn unless the verifier gains on at least MIN_VIDEOS videos, and in total, in an inner leave-one-out.
Writes <BASE_RUN>_Gate4.
usage: python absent_gate4.py ev17train|cholecdev|sardev|grasptrain BASE_RUN
"""
import json
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
from multimetric_offline import sequence_index

WRONG_COST, MIN_VIDEOS = 8, 2
WORKERS = int(os.environ.get("G4_WORKERS", 4))


def geometry(s):
    H, W = s["mask_shape"]
    load_gt = sequence_index(s["dataset"], s["root"])[s["tag"]][1]
    fids = sequence_index(s["dataset"], s["root"])[s["tag"]][0]
    area0 = {c: max(int((load_gt(fids[li]) == c).sum()), 1) for c, (li, _) in s["first"].items()}
    for f in s["frames"]:
        masks = {t["c"]: G.unpack(s["masks"][f["fid"]][t["c"]], H, W) for t in f["regions"]}
        for t in f["regions"]:
            m = masks[t["c"]]
            others = np.zeros_like(m)
            for c, o in masks.items():
                if c != t["c"]:
                    others |= o
            t["log_area_ratio"] = float(np.log(m.sum() / area0[t["c"]]))
            t["covered"] = float((m & others).sum() / m.sum())


def cues(s, f, t, key):
    p = t[key]
    c = t["c"]
    prompts = {k: d for k, (li, d) in s["first"].items() if li <= f["li"] and d is not None}
    own = float(t["desc"] @ prompts[c]) if c in prompts else 0.0
    rival = max((float(t["desc"] @ d) for k, d in prompts.items() if k != c), default=0.0)
    other_p = max((float(q) for k, q in enumerate(p) if k != c), default=0.0)
    q = float(np.clip(p[c], 1e-6, 1 - 1e-6))
    return [np.log(q / (1 - q)), q - other_p, t["obj"], own, own - rival, t["log_area_ratio"], t["covered"],
            np.log1p(f["li"] - s["first"][c][0])]


def rows_of(seqs, key):
    return [dict(tag=s["tag"], video=s["video"], fid=f["fid"], c=t["c"], absent=t["absent"], correct=t["correct"],
                 x=cues(s, f, t, key)) for s in seqs for f in s["frames"] for t in f["regions"] if t[key] is not None]


def out_of_fold(task):
    outer, n_classes = task
    torch.set_num_threads(1)
    table = {"train": [], "test": []}
    for v in sorted({s["video"] for s in SEQS}):
        base_xy = A.training_set(SEQS, {outer, v})
        held = [s for s in SEQS if s["video"] == v]
        for s in held:
            A.score_sequence(base_xy, s, n_classes, "p")
        table["test" if v == outer else "train"] += rows_of(held, "p")
    return outer, table


def fit(rows):
    rows = [r for r in rows if r["absent"] or r["correct"]]
    y = np.array([r["absent"] for r in rows])
    if y.all() or not y.any():
        return None
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit([r["x"] for r in rows], y)


def flagged(model, rows):
    if model is None or not rows:
        return []
    p = model.predict_proba([r["x"] for r in rows])[:, 1]
    return [r for r, q in zip(rows, p) if q > WRONG_COST / (1 + WRONG_COST)]


def gain(rows):
    return sum(1 if r["absent"] else -WRONG_COST if r["correct"] else 0 for r in rows)


def worth_using(rows):
    videos = sorted({r["video"] for r in rows})
    gains = [gain(flagged(fit([r for r in rows if r["video"] != v]), [r for r in rows if r["video"] == v])) for v in videos]
    return sum(g > 0 for g in gains) >= MIN_VIDEOS and sum(gains) > 0


def main():
    global SEQS
    dataset, base_run = sys.argv[1:]
    root, probe, feat_run, _, _ = G.SETS[dataset]
    logs = json.load(open(A.R / base_run / "object_logs.json"))
    SEQS = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    for s in SEQS:
        s.update(dataset=dataset, root=root)
        G.attach_tracks(s, dataset, root, feat_run, base_run)
        G2.attach_scores(s, logs)
        geometry(s)
    n_classes = 1 + max(c for s in SEQS for c in s["first"])
    videos = sorted({s["video"] for s in SEQS})
    with get_context("fork").Pool(WORKERS) as pool:
        tables = dict(pool.imap_unordered(out_of_fold, [(v, n_classes) for v in videos]))
    Path(f"/workspace/sprint2/track_table_{base_run}.pkl").write_bytes(pickle.dumps(tables))
    used, drop, out = {}, set(), []
    for v, table in tables.items():
        used[v] = bool(worth_using(table["train"]))
        if used[v]:
            hits = flagged(fit(table["train"]), table["test"])
            out += hits
            drop |= {(r["tag"], r["fid"], r["c"]) for r in hits}
    for s in SEQS:
        s["gate"] = None
        for f in s["frames"]:
            for t in f["regions"]:
                t["drop"] = (s["tag"], f["fid"], t["c"]) in drop
    G.withdrawn = lambda track, gate, key: track["drop"]
    G.write(SEQS, base_run, f"{base_run}_Gate4")
    report = {"used": used, "withdrawn": len(out), "withdrawn_absent": sum(r["absent"] for r in out),
              "withdrawn_correct": sum(r["correct"] for r in out),
              "absent_tracks": sum(r["absent"] for t in tables.values() for r in t["test"])}
    Path(f"/workspace/sprint2/{base_run}_Gate4.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
