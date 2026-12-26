"""Exploratory (line D2 stage 1, development sets only): could the per-class first-frame masks that P1 takes from
the ground truth come from the detector instead?

For each held-out video the class head of assign_p1.py is trained on the other videos only, with no prompt from the
held-out one. Scanning its sequences in order, the first detection (score >= t, after NMS) that the head assigns to
class c with probability >= p initialises c. Per (sequence, class) we report whether the class ever appears, the
frame delay against its ground-truth first appearance, and whether the initialising mask matches the class
(IoU >= 0.5 with its ground-truth mask). Text-prompt labelling is the baseline: a detection initialises the class its
prompt names (prompts naming no class are skipped).
usage: python auto_init.py ev17train|cholecdev|sardev
"""
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import assign_p1 as A
from absent_gate import SETS
from multimetric_offline import sequence_index
from probe_match import nms
from reassign_offline import pooled

A.SCORES = (0.05, 0.1, 0.2, 0.3, 0.5)
SCORE_T = (0.3, 0.5)
PROB_T = (0.5, 0.7, 0.9)
PROMPT_CLASS = {"ev17train": {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7}, "cholecdev": {1: 1, 2: 2},
                "sardev": {1: 1, 2: 2, 3: 3}}


def candidates(dataset, root, probe, feat_run, tag, fids, load_gt, H, W):
    z = np.load(A.R / probe / f"{tag}.npz")
    masks = A.detection_masks(probe, tag)
    feats = np.load(A.R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    first, rows = {}, []
    for li, fid in enumerate(fids):
        gt = load_gt(fid)
        if gt is None:
            continue
        for c in np.unique(gt[gt > 0]):
            first.setdefault(int(c), li)
        sel = np.where((z["frame"] == li) & (z["score"] >= min(SCORE_T)))[0]
        if not len(sel) or int(fid) not in maps:
            continue
        fmap = maps[int(fid)].astype(np.float32)
        for k in sel[nms(masks[sel], z["score"][sel])]:
            full = cv2.resize(masks[k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            d = pooled(fmap, full)
            if d is None:
                continue
            iou = {int(c): float((full & (gt == c)).sum() / (full | (gt == c)).sum()) for c in np.unique(gt[gt > 0])}
            rows.append(dict(li=li, score=float(z["score"][k]), prompt=int(z["prompt"][k]), desc=d, iou=iou))
    return dict(tag=tag, first=first, rows=rows)


def initialise(cands, label_of):
    init = {}
    for r in cands["rows"]:
        c = label_of(r)
        if c and c not in init:
            init[c] = (r["li"], r["iou"].get(c, 0.0) >= 0.5)
    return init


def summarise(per_seq, classes):
    pairs = present = correct = false_init = 0
    delays = []
    for first, init in per_seq:
        for c in classes:
            if c in first:
                present += 1
                if c in init:
                    pairs += 1
                    correct += init[c][1]
                    delays.append(init[c][0] - first[c])
            elif c in init:
                false_init += 1
    return {"present": present, "initialised": pairs, "correct_init": correct,
            "correct_share": round(correct / present, 3) if present else None,
            "median_delay": float(np.median(delays)) if delays else None,
            "early_inits": int(sum(d < 0 for d in delays)), "false_init_absent_class": false_init}


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, _ = SETS[dataset]
    index = sequence_index(dataset, root)
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in index.items()]
    cands = {tag: candidates(dataset, root, probe, feat_run, tag, fids, gt, H, W)
             for tag, (fids, gt, _, (H, W)) in index.items()}
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    classes = list(range(1, n_classes))
    probs = {}
    for outer in sorted({s["video"] for s in seqs}):
        layer = A.fit(*A.training_set(seqs, {outer}), n_classes)
        for s in seqs:
            if s["video"] == outer:
                for r in cands[s["tag"]]["rows"]:
                    probs[id(r)] = A.probabilities(layer, r["desc"], classes)
    report = {}
    for t, p in itertools.product(SCORE_T, PROB_T):
        def head(r):
            if r["score"] < t:
                return None
            q = probs[id(r)]
            k = int(q.argmax())
            return k if k and q[k] >= p else None
        report[f"head_t{t}_p{p}"] = summarise([(c["first"], initialise(c, head)) for c in cands.values()], classes)
    for t in SCORE_T:
        mapping = PROMPT_CLASS[dataset]
        report[f"text_t{t}"] = summarise([(c["first"], initialise(c, lambda r: mapping.get(r["prompt"]) if r["score"] >= t else None))
                                          for c in cands.values()], classes)
    Path(f"/workspace/sprint2/auto_init_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
