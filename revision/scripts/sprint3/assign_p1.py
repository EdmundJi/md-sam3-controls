"""Preregistered P-A1 / P-D runs (20261218-2020_sam3seg prereg.md) under the P1 protocol.

A learned linear head over pooled backbone descriptors, trained leave-one-source-video-out on
(i) ground-truth class masks of the other videos and (ii) their detector false alarms as class 0. Within a
held-out sequence the head is refitted at each first appearance with (iii) the first-appearance masks given so
far (P1 prompts, first non-empty mask), so a frame only sees prompts up to itself. Thresholds are chosen by inner
leave-one-video-out on a pixel objective, never on the held-out video; the detection objective paints the
accepted detections in write order on a reduced canvas so overlapping pixels count once.

Arms written as runs for scripts/pilot_eval.py:
  <prefix>_P1Disc   add detections the base leaves mostly unpainted (A1), labelled by the head or rejected
  <prefix>_P1Relab  relabel base regions the head assigns to another class (D)
  <prefix>_P1Both   both, relabel first
usage: python assign_p1.py ev17train|cholecdev
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from multimetric_offline import source_video
from reassign_offline import pooled, sequence_index
from probe_match import nms

R = Path("/workspace/results/ipcai")
SETS = {"ev17train": ("/workspace/data/endovis_2017", "PROBE_ev17tr", "DEVev17tr_keepFeat", "DEVev17tr_P1keep", "DEVev17tr"),
        "cholecdev": ("/workspace/data/CholecSeg8k", "PROBE_cholecdev", "DEVcholecL_keepFeat", "DEVcholecL_P1keep", "DEVcholecL")}
SCORES = (0.1, 0.2, 0.3, 0.5)
DET_PROBS = (0.1, 0.2, 0.3, 0.5)
REG_PROBS = (0.5, 0.7, 0.9)
MIN_SHARE = 0.001


def class_counts(values):
    counts = np.bincount(values, minlength=256)
    return {int(c): int(counts[c]) for c in np.nonzero(counts)[0] if c}


def detection_masks(probe, tag):
    z = np.load(R / probe / f"{tag}.npz")
    shape = tuple(z["mask_shape"])
    if not len(z["score"]):
        return np.zeros((0, *shape), bool)
    return np.unpackbits(z["mask"], axis=1)[:, :shape[0] * shape[1]].reshape(-1, *shape).astype(bool)


def gt_label(gt, mask):
    counts = np.bincount(gt[mask], minlength=256)
    return int(counts.argmax()) if counts[1:].sum() >= 0.5 * mask.sum() and counts[1:].any() else 0


def reduced(image, shape):
    return image[2::4, 2::4][:shape[0], :shape[1]]


def load_sequence(dataset, root, probe, feat_run, base_run, tag, frame_ids, load_gt, H, W):
    z = np.load(R / probe / f"{tag}.npz")
    masks = detection_masks(probe, tag)
    shape = masks.shape[1:]
    feats = np.load(R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    first, frames = {}, []
    for li, fid in enumerate(frame_ids):
        gt = load_gt(fid)
        if gt is None:
            continue
        fmap = maps[int(fid)].astype(np.float32) if int(fid) in maps else None
        for c in np.unique(gt[gt > 0]):
            if int(c) not in first:
                first[int(c)] = (li, pooled(fmap, gt == c) if fmap is not None else None)
        source = R / base_run / "preds" / tag / f"{fid:05d}.png"
        if fmap is None or not source.exists():
            continue
        base = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        gt_desc = {}
        for c in np.unique(gt[gt > 0]):
            m = gt == c
            if m.sum() > MIN_SHARE * H * W:
                gt_desc[int(c)] = pooled(fmap, m)
        base_small = reduced(base, shape)
        dets = []
        sel = np.where(z["frame_ids"][z["frame"]] == fid)[0] if len(z["frame"]) else np.array([], int)
        if len(sel) and li:
            sel = sel[z["score"][sel] >= min(SCORES)]
            for k in (sel[nms(masks[sel], z["score"][sel])] if len(sel) else []):
                full = cv2.resize(masks[k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                novel = full & (base == 0)
                if novel.sum() < 0.5 * full.sum() or novel.sum() == 0:
                    continue
                d = pooled(fmap, full)
                if d is not None:
                    dets.append(dict(k=int(k), score=float(z["score"][k]), desc=d, label=gt_label(gt, full),
                                     novel_small=np.packbits(masks[k] & (base_small == 0))))
        regions = []
        for c in np.unique(base[base > 0]):
            m = base == c
            if m.sum() > MIN_SHARE * H * W:
                d = pooled(fmap, m)
                if d is not None:
                    regions.append(dict(c=int(c), desc=d, label=gt_label(gt, m), hits=class_counts(gt[m])))
        frames.append(dict(li=li, fid=int(fid), gt_desc=gt_desc, dets=dets, regions=regions,
                           gt_small=reduced(gt, shape)))
    return dict(tag=tag, video=source_video(dataset, tag), frames=frames, first=first, H=H, W=W, shape=shape)


def fit(x, y, n_classes):
    x, y = torch.tensor(np.stack(x), dtype=torch.float32) * 10, torch.tensor(y)
    counts = torch.bincount(y, minlength=n_classes).float()
    weights = torch.where(counts > 0, counts.sum() / (counts.clamp(min=1) * (counts > 0).sum()), torch.zeros_like(counts))
    layer = torch.nn.Linear(x.shape[1], n_classes)
    opt = torch.optim.LBFGS(layer.parameters(), max_iter=300)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(layer(x), y, weight=weights) + 1e-3 * layer.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return layer


def training_set(seqs, excluded):
    x, y = [], []
    for s in seqs:
        if s["video"] in excluded:
            continue
        for f in s["frames"][::2]:
            for c, d in f["gt_desc"].items():
                if d is not None:
                    x.append(d)
                    y.append(c)
            for det in f["dets"]:
                if det["label"] == 0:
                    x.append(det["desc"])
                    y.append(0)
    return x, y


def score_sequence(base_xy, s, n_classes, key):
    starts = sorted({li for li, _ in s["first"].values()})
    for f in s["frames"]:
        for item in f["dets"] + f["regions"]:
            item[key] = None
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else float("inf")
        seen = {c: d for c, (li, d) in s["first"].items() if li <= start}
        x, y = list(base_xy[0]), list(base_xy[1])
        for c, d in seen.items():
            if d is not None:
                x.extend([d] * 20)
                y.extend([c] * 20)
        layer = fit(x, y, n_classes)
        for f in s["frames"]:
            if start <= f["li"] < end:
                for item in f["dets"] + f["regions"]:
                    item[key] = probabilities(layer, item["desc"], list(seen))


def probabilities(layer, desc, allowed):
    with torch.no_grad():
        logits = layer(torch.tensor(desc, dtype=torch.float32) * 10)
    mask = torch.full_like(logits, -1e9)
    mask[[0, *allowed]] = 0
    return torch.softmax(logits + mask, 0).numpy()


def det_choice(det, t, p, key):
    probs = det[key]
    if probs is None or det["score"] < t:
        return None
    k = int(probs.argmax())
    return k if k and probs[k] >= p else None


def region_choice(region, p, key):
    probs = region[key]
    if probs is None:
        return None
    k = int(probs.argmax())
    return k if k and k != region["c"] and probs[k] >= p else None


def detection_objective(seqs, t, p, key):
    total = 0
    for s in seqs:
        size = s["shape"][0] * s["shape"][1]
        for f in s["frames"]:
            canvas = np.zeros(size, bool)
            gt = f["gt_small"].ravel()
            for det in f["dets"]:
                k = det_choice(det, t, p, key)
                if k:
                    new = np.unpackbits(det["novel_small"])[:size].astype(bool) & ~canvas
                    total += 2 * int((gt[new] == k).sum()) - int(new.sum())
                    canvas |= new
    return total


def region_objective(seqs, p, key):
    total = 0
    for s in seqs:
        for f in s["frames"]:
            for r in f["regions"]:
                k = region_choice(r, p, key)
                if k:
                    total += r["hits"].get(k, 0) - r["hits"].get(r["c"], 0)
    return total


def choose_thresholds(seqs, outer, n_classes):
    inner_videos = sorted({s["video"] for s in seqs} - {outer})
    grid_det = {(t, p): 0 for t in SCORES for p in DET_PROBS}
    grid_reg = {p: 0 for p in REG_PROBS}
    for v in inner_videos:
        base_xy = training_set(seqs, {outer, v})
        held = [s for s in seqs if s["video"] == v]
        for s in held:
            score_sequence(base_xy, s, n_classes, "inner")
        for key in grid_det:
            grid_det[key] += detection_objective(held, *key, "inner")
        for key in grid_reg:
            grid_reg[key] += region_objective(held, key, "inner")
    return max(grid_det, key=grid_det.get), max(grid_reg, key=grid_reg.get)


def write(seqs, base_run, probe, out_run, apply):
    for s in seqs:
        masks = detection_masks(probe, s["tag"])
        src = R / base_run / "preds" / s["tag"]
        d = R / out_run / "preds" / s["tag"]
        d.mkdir(parents=True, exist_ok=True)
        by_fid = {f["fid"]: f for f in s["frames"]}
        for path in sorted(src.glob("*.png")):
            out = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            f = by_fid.get(int(path.stem))
            if f is not None:
                out = apply(out, f, s, masks)
            cv2.imwrite(str(d / path.name), out)


def add_detections(out, f, s, masks):
    for det in f["dets"]:
        k = det_choice(det, s["t"], s["p_det"], "final")
        if k:
            full = cv2.resize(masks[det["k"]].astype(np.uint8), (s["W"], s["H"]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
            out[full & (out == 0)] = k
    return out


def relabel_regions(out, f, s, masks):
    new = out.copy()
    for r in f["regions"]:
        k = region_choice(r, s["p_reg"], "final")
        if k:
            new[out == r["c"]] = k
    return new


def write_arms(seqs, base_run, probe, prefix):
    write(seqs, base_run, probe, f"{prefix}_P1Disc", add_detections)
    write(seqs, base_run, probe, f"{prefix}_P1Relab", relabel_regions)
    write(seqs, base_run, probe, f"{prefix}_P1Both",
          lambda out, f, s, m: add_detections(relabel_regions(out, f, s, m), f, s, m))


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = SETS[dataset]
    index = sequence_index(dataset, root)
    seqs = [load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, load, H, W)
            for tag, (fids, load, _, (H, W)) in index.items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        (t, p_det), p_reg = choose_thresholds(seqs, outer, n_classes)
        base_xy = training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                score_sequence(base_xy, s, n_classes, "final")
                s["t"], s["p_det"], s["p_reg"] = t, p_det, p_reg
        chosen[outer] = {"score": t, "p_det": p_det, "p_reg": p_reg}
        print(outer, chosen[outer], flush=True)

    write_arms(seqs, base_run, probe, prefix)
    hijacked = [(int(r["final"].argmax()) == r["label"]) for s in seqs for f in s["frames"] for r in f["regions"]
                if r["label"] and r["label"] != r["c"] and r["final"] is not None]
    det_found = [det for s in seqs for f in s["frames"] for det in f["dets"]
                 if det["label"] and det["score"] >= s["t"] and det["final"] is not None]
    report = {"chosen": chosen,
              "relabel_accuracy_on_hijacked": float(np.mean(hijacked)) if hijacked else None, "hijacked_regions": len(hijacked),
              "detections_on_instruments": len(det_found),
              "detection_label_accuracy": float(np.mean([int(d["final"].argmax()) == d["label"] for d in det_found])) if det_found else None}
    Path(f"/workspace/sprint2/assign_p1_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
