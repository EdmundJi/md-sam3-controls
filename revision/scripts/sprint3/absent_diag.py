"""Exploratory diagnosis for tracks still drawn after their instrument left (development sets only).

Per drawn class region of the P1 base run: whether the class is absent from the frame's ground truth, whether the
drawn pixels lie on another instrument (hijack) or on background (phantom), and candidate absence signals:
  head_p     probability of the drawn class under the leave-one-video-out head of assign_p1.py
  det_cover  share of the region covered by any probe detection with score >= 0.1
  area_rel   region area over the median area of the class in its previous 5 drawn frames
AUROC of each signal for absent-drawn versus present regions, per dataset.
usage: python absent_diag.py ev17train cholecdev sardev
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import assign_p1 as A
from multimetric_offline import sequence_index

SETS = {**A.SETS, "sardev": ("/workspace/data/SAR-RARP50", "PROBE_sardev", "SARdev_keepFeat", "SARdev_P1keep", "SARdev")}


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def detection_union(probe, tag, shape):
    z = np.load(A.R / probe / f"{tag}.npz")
    masks = A.detection_masks(probe, tag)
    union = {}
    for k in np.where(z["score"] >= 0.1)[0]:
        li = int(z["frame"][k])
        union[li] = union.get(li, np.zeros(shape, bool)) | masks[k]
    return union


def region_rows(dataset):
    root, probe, feat_run, base_run, _ = SETS[dataset]
    index = sequence_index(dataset, root)
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in index.items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    for outer in sorted({s["video"] for s in seqs}):
        base_xy = A.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                A.score_sequence(base_xy, s, n_classes, "final")
    rows = []
    for s in seqs:
        union = detection_union(probe, s["tag"], s["shape"])
        history = {}
        for f in s["frames"]:
            base = cv2.imread(str(A.R / base_run / "preds" / s["tag"] / f"{f['fid']:05d}.png"), cv2.IMREAD_GRAYSCALE)
            small = A.reduced(base, s["shape"])
            present = set(np.unique(f["gt_small"]).tolist())
            for r in f["regions"]:
                c = r["c"]
                region = small == c
                area = int((base == c).sum())
                past = history.setdefault(c, [])
                cover = float((region & union.get(f["li"], np.zeros_like(region))).sum() / max(region.sum(), 1))
                rows.append(dict(seq=s["tag"], li=f["li"], c=c, absent=c not in present,
                                 hijack=bool(r["label"]) and r["label"] != c,
                                 head_p=None if r["final"] is None else float(r["final"][c]),
                                 det_cover=cover, area_rel=area / np.median(past[-5:]) if past else None))
                past.append(area)
    return rows


def summary(rows):
    absent = [r for r in rows if r["absent"]]
    out = {"regions": len(rows), "absent_drawn": len(absent),
           "absent_on_other_instrument": sum(r["hijack"] for r in absent),
           "absent_on_background": sum(not r["hijack"] for r in absent)}
    for key in ("head_p", "det_cover", "area_rel"):
        pos = [-r[key] for r in absent if r[key] is not None]
        neg = [-r[key] for r in rows if not r["absent"] and r[key] is not None]
        out[f"auroc_low_{key}"] = auroc(np.array(pos), np.array(neg))
    by_class = {}
    for r in rows:
        d = by_class.setdefault(r["c"], {"regions": 0, "absent": 0})
        d["regions"] += 1
        d["absent"] += r["absent"]
    out["by_class"] = by_class
    return out


def main():
    report = {}
    for dataset in sys.argv[1:]:
        rows = region_rows(dataset)
        report[dataset] = summary(rows)
        Path(f"/workspace/sprint2/absent_rows_{dataset}.json").write_text(json.dumps(rows))
        print(dataset, json.dumps(report[dataset]), flush=True)
    Path("/workspace/sprint2/absent_diag.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
