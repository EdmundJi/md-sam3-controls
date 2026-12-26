"""Batch 32 (docs/council_20261218/sprint3_lines.md): the output gate trained on labelled surgeries of other procedures only, or on the prompts of the current video only.
usage: python cross_gate.py DATASET     (sardev merges the robotic instruments and only the grasper of cholecdev has a counterpart in another procedure, so both get the prompts-only arm; env POOL, default 3; needs the GateCurve_P1 and GateFirst runs; writes controls/cross_gate_<DATASET>.json)
"""
import json
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import torch

import absent_gate as G
import assign_p1 as A
import gate_then_fuse as F
import presence_ba as P
from gate_curve import CONTROLS, FIXED_GATE, WORKERS, load
from multimetric_offline import evaluate_runs, sequence_index, source_video
from score_batch_b import SOURCES

KINDS = {"ev17train": {1: "bipolar", 2: "prograsp", 3: "needle driver", 6: "scissors"},
         "grasptrain": {1: "bipolar", 2: "prograsp", 3: "needle driver", 4: "scissors", 5: "suction", 6: "clip applier", 7: "grasper"},
         "ct20train": {1: "grasper", 2: "bipolar", 3: "hook", 4: "scissors", 5: "clip applier", 6: "suction"},
         "cholecdev": {1: "grasper", 2: "hook"}}
OTHER_PROCEDURES = {"ev17train": ("grasptrain", "ct20train", "cholecdev"), "grasptrain": ("ev17train", "ct20train", "cholecdev"),
                    "ct20train": ("ev17train", "grasptrain"), "cholecdev": (), "sardev": ()}
REPS = 2000


def foreign_training_set(target, sources):
    number = {kind: c for c, kind in KINDS.get(target, {}).items()}
    x, y = [], []
    for dataset, seqs in sources.items():
        for desc, c in zip(*A.training_set(seqs, set())):
            kind = KINDS[dataset].get(c)
            if c == 0 or kind in number:
                x.append(desc)
                y.append(number[kind] if c else 0)
    return x, y


def render(task):
    run, tag, arm = task
    torch.set_num_threads(1)
    torch.manual_seed(0)
    s = next(s for s in SEQS if s["tag"] == tag)
    out = A.R / run / "preds" / tag
    out.mkdir(parents=True, exist_ok=True)
    A.score_sequence(FOREIGN if arm == "cross" else ([], []), s, 1 + max(c for q in SEQS for c in q["first"]), "final")
    for f in s["frames"]:
        hidden = {t["c"] for t in f["regions"] if G.withdrawn(t, FIXED_GATE, "final")}
        cv2.imwrite(str(out / f"{f['fid']:05d}.png"), F.fuse_frame(s, f, hidden))


def per_surgery(dataset, rows, classes, videos):
    return np.array([[P.tally_of(rows, classes, lambda tag, v=v: int(source_video(dataset, tag) == v))[c] for c in classes] for v in videos], float)


def gain(ours, base, rng):
    n = len(ours)
    draws = [np.bincount(rng.choice(n, n), minlength=n) for _ in range(REPS)]
    diffs = [P.ba_of(np.tensordot(w, ours, 1)) - P.ba_of(np.tensordot(w, base, 1)) for w in draws]
    return {"interval": [round(float(np.nanpercentile(diffs, q)), 4) for q in (2.5, 97.5)],
            "surgeries_improved": f"{sum(P.ba_of(a) > P.ba_of(b) for a, b in zip(ours, base))}/{n}"}


def main():
    global SEQS, FOREIGN
    dataset = sys.argv[1]
    root, prefix, p1 = G.SETS[dataset][0], G.SETS[dataset][4], f"{G.SETS[dataset][4]}_GateCurve_P1"
    scored = list(sequence_index(dataset, root))[::SOURCES[dataset][1]]
    foreign_tasks = [(d, t, False) for d in OTHER_PROCEDURES[dataset] for t in sequence_index(d, G.SETS[d][0])]
    with Pool(WORKERS) as pool:
        SEQS = pool.map(F.load_tracks, [(dataset, t, G.SETS[dataset][3]) for t in scored], chunksize=1)
        loaded = pool.map(load, foreign_tasks, chunksize=1)
    sources = {d: [s for s, task in zip(loaded, foreign_tasks) if task[0] == d] for d in OTHER_PROCEDURES[dataset]}
    FOREIGN = foreign_training_set(dataset, sources)
    runs = {"P1": p1, "ungated": f"{prefix}_P1_GateFirst_ungated", "own": f"{prefix}_P1_GateFirst_linearall_d0",
            **{arm: f"{prefix}_P1_CrossGate_{arm}" for arm in (("cross", "prompts") if sources else ("prompts",))}}
    with Pool(WORKERS) as pool:
        pool.map(render, [(runs[arm], t, arm) for arm in ("cross", "prompts") if arm in runs for t in scored], chunksize=1)
        rows = {name: P.rows_of(dataset, root, r, scored, pool) for name, r in runs.items()}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in runs.values()}, pool)
    classes = P.eligible(rows["P1"])
    videos = sorted({source_video(dataset, t) for t in scored})
    tallies = {name: per_surgery(dataset, r, classes, videos) for name, r in rows.items()}
    report = {"classes": classes, "matched": sorted({c for c in FOREIGN[1] if c}), "training_examples": np.bincount(np.array(FOREIGN[1], int)).tolist()}
    for name, r in runs.items():
        report[name] = {"ba": round(P.mean_ba(P.tally_of(rows[name], classes)), 4),
                        "fwr": round(P.false_withdrawal(rows["P1"], rows[name]), 4),
                        "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in scored]))), 2),
                        "class_ba": {c: round(P.mean_ba({c: P.tally_of(rows[name], classes)[c]}), 3) for c in classes}}
        for other in ("ungated", "prompts"):
            if name in ("own", "cross", "prompts") and name != other:
                report[name][f"over_{other}"] = gain(tallies[name], tallies[other], np.random.default_rng(0))
        print(dataset, name, json.dumps(report[name]), flush=True)
    (CONTROLS / f"cross_gate_{dataset}.json").write_text(json.dumps(report, indent=1))
    print("CROSSGATE", dataset, flush=True)


if __name__ == "__main__":
    main()
