"""Batch 25 (docs/council_20261218/sprint3_lines.md): automatic labels for the unannotated training surgeries, from the P1 tracks of SAM3 with and without the output gate (fixed h = 0.1) trained on one annotated surgery.
Writes OUT/<DATASET>/raw/<tag>/<frame>.png, OUT/<DATASET>/gated/<annotated surgery>/<tag>/<frame>.png at the annotated frames only, and OUT/<DATASET>/index.json (surgery and prompted frames of every sequence, quality against the unused ground truth).
usage: python render_pseudo_labels.py DATASET OUT     (env POOL, default 4)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

import absent_gate as G
import absent_gate2  # noqa: F401  (makes G.withdrawn read a gate as (h, o))
import assign_p1 as A
from gate_curve import CONTROLS, FIXED_GATE, load
from multimetric_offline import sequence_index

WORKERS = int(os.environ.get("POOL", 4))


def compose(s, frame, dropped):
    H, W = s["mask_shape"]
    label = np.zeros((H, W), np.uint8)
    for c, bits in sorted(s["masks"].get(frame["fid"], {}).items()):
        if c not in dropped:
            label[G.unpack(bits, H, W)] = c
    return label


def tally(label, gt, started):
    drawn, present = set(np.unique(label)) - {0}, set(np.unique(gt)) - {0}
    return np.array([len((drawn & present) & started), len(drawn - present), len((present - drawn) & started)])


def render(task):
    dataset, out, tag, annotated = task
    torch.set_num_threads(1)
    torch.manual_seed(0)
    s = next(s for s in SEQS if s["tag"] == tag)
    load_gt = sequence_index(dataset, G.SETS[dataset][0])[tag][1]
    folder = Path(out) / dataset / ("raw" if annotated is None else f"gated/{annotated}") / tag
    folder.mkdir(parents=True, exist_ok=True)
    if annotated is not None:
        n_classes = 1 + max(c for q in SEQS for c in q["first"])
        A.score_sequence(A.training_set(SEQS, {q["video"] for q in SEQS} - {annotated}), s, n_classes, "final")
    counts = np.zeros(3, int)
    for f in s["frames"]:
        dropped = set() if annotated is None else {t["c"] for t in f["regions"] if G.withdrawn(t, FIXED_GATE, "final")}
        label = compose(s, f, dropped)
        cv2.imwrite(str(folder / f"{f['fid']:05d}.png"), label)
        counts += tally(label, load_gt(f["fid"]), {c for c, (li, _) in s["first"].items() if li <= f["li"]})
    return annotated or "raw", counts


def main():
    global SEQS
    dataset, out = sys.argv[1:3]
    index = sequence_index(dataset, G.SETS[dataset][0])
    with Pool(WORKERS) as pool:
        SEQS = pool.map(load, [(dataset, t, True) for t in index], chunksize=1)
    pairs = {(u, w) for draw in json.load(open(CONTROLS / "surgery_draws.json"))[dataset]["1"].values()
             for v, (u,) in draw.items() for w in {s["video"] for s in SEQS} - {u, v}}
    tasks = [(dataset, out, s["tag"], None) for s in SEQS] + [(dataset, out, s["tag"], u) for u, w in sorted(pairs) for s in SEQS if s["video"] == w]
    quality = {}
    with Pool(WORKERS) as pool:
        for source, counts in pool.imap_unordered(render, tasks, chunksize=1):
            quality[source] = quality.get(source, 0) + counts
    report = {"sequences": {s["tag"]: {"surgery": s["video"], "prompted_frames": sorted({int(index[s["tag"]][0][li]) for li, _ in s["first"].values()}),
                                       "frames": [f["fid"] for f in s["frames"]]} for s in SEQS},
              "drawn_present__drawn_absent__missed": {k: v.tolist() for k, v in sorted(quality.items())}}
    (Path(out) / dataset / "index.json").write_text(json.dumps(report))
    print("PSEUDO", dataset, len(tasks), json.dumps(report["drawn_present__drawn_absent__missed"]), flush=True)


if __name__ == "__main__":
    main()
