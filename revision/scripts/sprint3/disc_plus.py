"""Exploratory development-set extensions of P-A1 gap-filling (assign_p1.py stays frozen for the confirmatory run).

Verify arm: every connected component of the base P1 prediction (per class, > 0.1% of the frame) is erased when
the share of its pixels covered by detections (any prompt, score >= t_v) is below c_min. The grid includes c_min = 0
(never erase). (t_v, c_min) are chosen per held-out video on the other videos only, maximising wrong-minus-right
erased pixels. Gap-filling uses the assign_p1 outer-fold head and thresholds unchanged.

Runs written: <prefix>_P1Ver (erase only), <prefix>_P1DiscVer (erase, then add detections as in P1Disc).
usage: python disc_plus.py ev17train|cholecdev
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from assign_p1 import (R, SCORES, SETS, add_detections, choose_thresholds, detection_masks, load_sequence,
                       score_sequence, training_set, write)
from multimetric_offline import sequence_index

COVER = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5)
MIN_SHARE = 0.001


def components(base, min_area):
    blobs = []
    for c in np.unique(base[base > 0]):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((base == c).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] > min_area:
                blobs.append((int(c), lab == i))
    return blobs


def detection_cover(z, masks, li, H, W):
    sel = np.where(z["frame"] == li)[0]
    cover = {}
    for t in SCORES:
        keep = sel[z["score"][sel] >= t] if len(sel) else sel
        union = masks[keep].any(0) if len(keep) else np.zeros(masks.shape[1:], bool)
        cover[t] = cv2.resize(union.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    return cover


def add_blobs(s, dataset, root, probe, base_run):
    frame_ids, load_gt, _, _ = sequence_index(dataset, root)[s["tag"]]
    z = np.load(R / probe / f"{s['tag']}.npz")
    masks = detection_masks(probe, s["tag"])
    H, W = s["H"], s["W"]
    for f in s["frames"]:
        base = cv2.imread(str(R / base_run / "preds" / s["tag"] / f"{f['fid']:05d}.png"), cv2.IMREAD_GRAYSCALE)
        gt = load_gt(f["fid"])
        cover = detection_cover(z, masks, f["li"], H, W)
        f["blobs"] = []
        for c, m in components(base, MIN_SHARE * H * W):
            size = int(m.sum())
            f["blobs"].append(dict(c=c, size=size, right=int((gt[m] == c).sum()),
                                   cover={t: (cover[t] & m).sum() / size for t in SCORES}))


def erased(blob, t, c_min):
    return blob["cover"][t] < c_min


def verify_objective(seqs, t, c_min):
    return sum(b["size"] - 2 * b["right"] for s in seqs for f in s["frames"] for b in f["blobs"] if erased(b, t, c_min))


def choose_verify(seqs, outer):
    others = [s for s in seqs if s["video"] != outer]
    grid = {(t, c): verify_objective(others, t, c) for t in SCORES for c in COVER}
    return max(grid, key=lambda k: (grid[k], -k[1]))


def erase(out, f, s, masks):
    if not s["c_min"]:
        return out
    base = out.copy()
    for blob, (c, m) in zip(f["blobs"], components(base, MIN_SHARE * s["H"] * s["W"])):
        assert blob["c"] == c and blob["size"] == int(m.sum())
        if erased(blob, s["t_v"], s["c_min"]):
            out[m] = 0
    return out


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = SETS[dataset]
    index = sequence_index(dataset, root)
    seqs = [load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, load, H, W)
            for tag, (fids, load, _, (H, W)) in index.items()]
    for s in seqs:
        add_blobs(s, dataset, root, probe, base_run)
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        (t, p_det), p_reg = choose_thresholds(seqs, outer, n_classes)
        t_v, c_min = choose_verify(seqs, outer)
        base_xy = training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                score_sequence(base_xy, s, n_classes, "final")
                s.update(t=t, p_det=p_det, p_reg=p_reg, t_v=t_v, c_min=c_min)
        chosen[outer] = {"score": t, "p_det": p_det, "t_v": t_v, "c_min": c_min}
        print(outer, chosen[outer], flush=True)
    write(seqs, base_run, probe, f"{prefix}_P1Ver", erase)
    write(seqs, base_run, probe, f"{prefix}_P1DiscVer", lambda out, f, s, m: add_detections(erase(out, f, s, m), f, s, m))
    Path(f"/workspace/sprint2/disc_plus_{dataset}.json").write_text(json.dumps({"chosen": chosen}, indent=1))


if __name__ == "__main__":
    main()
