"""Exploratory (direction 2, development sets only): withdraw a class from a frame when the causal head of
assign_p1.py doubts that its own tracked mask shows that class, then re-render the label map from the per-class
masks so that pixels the withdrawn track had painted over go back to the tracks underneath.

The head is the one of assign_p1.py (other videos' ground-truth classes plus detector false alarms as class 0, refitted
at each first appearance with the prompts given so far). A track is withdrawn on a frame after its first appearance
when the head's probability of its class is below the gate. The gate is chosen by nested leave-one-video-out on the
count objective  (+1 for a withdrawn track whose class is absent, -1 for one that was correct, IoU >= 0.5).
Writes <prefix>_P1Gate.
usage: python absent_gate.py ev17train|cholecdev|sardev|grasptrain
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import assign_p1 as A
from multimetric_offline import sequence_index
from reassign_offline import pooled

SETS = {"ev17train": ("/workspace/data/endovis_2017", "PROBE_ev17tr", "DEVev17tr_keepFeat", "DEVev17tr_P1cm", "DEVev17tr"),
        "cholecdev": ("/workspace/data/CholecSeg8k", "PROBE_cholecdev", "DEVcholecL_keepFeat", "DEVcholecL_P1cm", "DEVcholecL"),
        "sardev": ("/workspace/data/SAR-RARP50", "PROBE_sardev", "SARdev_keepFeat", "SARtrain_P1cm", "SARdev"),
        "grasptrain": ("/workspace/data/GraSP", "PROBE_grasptr", "GRASPtr_keepFeat", "GRASPtr_P1cm", "GRASPtr"),
        "graspdry": ("/workspace/data/GraSP", "PROBE_graspdry_once", "GRASPdry_keepFeat", "GRASPdry_P1cm", "GRASPdry"),
        "grasptest": ("/workspace/data/GraSP", "PROBE_graspte_once", "GRASPte_keepFeat", "GRASPte_P1cm", "GRASPte"),
        "ct20train": ("/workspace/data/CT20", "PROBE_ct20tr", "CT20tr_keepFeat", "CT20tr_P1cm", "CT20tr"),
        "ct20dry": ("/workspace/data/CT20", "PROBE_ct20dry_once", "CT20dry_keepFeat", "CT20dry_P1cm", "CT20dry"),
        "ct20test": ("/workspace/data/CT20", "PROBE_ct20te_once", "CT20te_keepFeat", "CT20te_P1cm", "CT20te")}
for _name, _root in (("cis", "CIS"), ("cat", "CAT")):
    for _split, _short in (("train", "tr"), ("dry", "dry"), ("test", "te")):
        _run = f"{_root}{_short}"
        SETS[f"{_name}{_split}"] = (f"/workspace/data/{_root}", f"PROBE_{_run}", f"{_run}_keepFeat", f"{_run}_P1cm", _run)
GATES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def class_masks(run, tag):
    z = np.load(A.R / run / "class_masks" / f"{tag}.npz")
    H, W = (int(v) for v in z["shape"])
    out = {}
    for key in z.files:
        if key.endswith("_bits"):
            c = int(key[1:-5])
            for fid, bits in zip(z[f"c{c}_frame_ids"], z[key]):
                out.setdefault(int(fid), {})[c] = bits
    return out, (H, W)


def unpack(bits, H, W):
    return np.unpackbits(bits)[:H * W].reshape(H, W).astype(bool)


def frame_tracks(fmap, gt, frame_masks, li, first, H, W):
    tracks = []
    for c, bits in sorted(frame_masks.items()):
        if li <= first[c][0]:
            continue
        m = unpack(bits, H, W)
        if m.sum() <= A.MIN_SHARE * H * W:
            continue
        d = pooled(fmap, m)
        if d is None:
            continue
        g = gt == c
        tracks.append(dict(c=c, desc=d, absent=not bool(g.any()),
                           correct=bool(g.any()) and bool((m & g).sum() / (m | g).sum() >= 0.5)))
    return tracks


def attach_tracks(s, dataset, root, feat_run, run):
    masks, (H, W) = class_masks(run, s["tag"])
    feats = np.load(A.R / feat_run / "features" / f"{s['tag']}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    load_gt = sequence_index(dataset, root)[s["tag"]][1]
    s["masks"], s["mask_shape"] = masks, (H, W)
    for f in s["frames"]:
        f["regions"] = frame_tracks(maps[f["fid"]].astype(np.float32), load_gt(f["fid"]), masks.get(f["fid"], {}),
                                    f["li"], s["first"], H, W)


def withdrawn(track, gate, key):
    probs = track[key]
    return probs is not None and probs[track["c"]] < gate


def objective(seqs, gate, key):
    return sum((1 if t["absent"] else -1 if t["correct"] else 0)
               for s in seqs for f in s["frames"] for t in f["regions"] if withdrawn(t, gate, key))


def choose_gate(seqs, outer, n_classes):
    total = dict.fromkeys(GATES, 0)
    for v in sorted({s["video"] for s in seqs} - {outer}):
        base_xy = A.training_set(seqs, {outer, v})
        held = [s for s in seqs if s["video"] == v]
        for s in held:
            A.score_sequence(base_xy, s, n_classes, "inner")
        for g in GATES:
            total[g] += objective(held, g, "inner")
    return max(GATES, key=lambda g: total[g])


def write(seqs, base_run, out_run):
    for s in seqs:
        src, d = A.R / base_run / "preds" / s["tag"], A.R / out_run / "preds" / s["tag"]
        d.mkdir(parents=True, exist_ok=True)
        drop = {f["fid"]: {t["c"] for t in f["regions"] if withdrawn(t, s["gate"], "final")} for f in s["frames"]}
        H, W = s["mask_shape"]
        for path in sorted(src.glob("*.png")):
            fid = int(path.stem)
            if not drop.get(fid):
                shutil.copyfile(path, d / path.name)
                continue
            out = np.zeros((H, W), np.uint8)
            for c, bits in sorted(s["masks"][fid].items()):
                if c not in drop[fid]:
                    out[unpack(bits, H, W)] = c
            cv2.imwrite(str(d / path.name), out)


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = SETS[dataset]
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    for s in seqs:
        attach_tracks(s, dataset, root, feat_run, base_run)
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        gate = choose_gate(seqs, outer, n_classes)
        base_xy = A.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                A.score_sequence(base_xy, s, n_classes, "final")
                s["gate"] = gate
        chosen[outer] = gate
        print(outer, gate, flush=True)
    write(seqs, base_run, f"{prefix}_P1Gate")
    tracks = [t for s in seqs for f in s["frames"] for t in f["regions"] if withdrawn(t, s["gate"], "final")]
    report = {"chosen": chosen, "withdrawn": len(tracks), "withdrawn_absent": sum(t["absent"] for t in tracks),
              "withdrawn_correct": sum(t["correct"] for t in tracks),
              "absent_tracks": sum(t["absent"] for s in seqs for f in s["frames"] for t in f["regions"])}
    Path(f"/workspace/sprint2/absent_gate_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
