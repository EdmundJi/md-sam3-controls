"""Output-level discovery: per frame, add text-prompted SAM3 detections that the keep-all tracker leaves
mostly unpainted, labelled with a prompted class; write the result as a run for scripts/pilot_eval.py.

Labelling arms: 'prompt' = class named by the firing prompt, else the nearest frame-0 prototype;
'proto' = nearest frame-0 prototype; 'oracle' = ground-truth class under most of the detection (ceiling).
usage: python discovery_offline.py  (on the server, from /workspace/sprint2)
"""
import json
from pathlib import Path

import cv2
import numpy as np

from probe_match import iou_of, nms  # noqa: F401
from reassign_offline import pooled, sequence_index

R = Path("/workspace/results/ipcai")
SETS = [("ev17train", "/workspace/data/endovis_2017", "PROBE_ev17tr", "DEVev17tr_keepFeat", "DEVev17tr", (0.1, 0.2, 0.3)),
        ("cholecdev", "/workspace/data/CholecSeg8k", "PROBE_cholecdev", "DEVcholecL_keepFeat", "DEVcholecL", (0.3, 0.5))]
PROMPT_CLASS = {"ev17train": {i: i for i in range(1, 8)}, "cholecdev": {1: 1, 2: 2}}


def label_detection(arm, dataset, prompt, det_full, desc, protos, gt):
    if arm == "oracle":
        counts = np.bincount(gt[det_full], minlength=256)
        counts[0] = 0
        return int(counts.argmax()) if counts.any() else None
    named = PROMPT_CLASS[dataset].get(int(prompt))
    if arm == "prompt" and named in protos:
        return named
    sims = {c: float(desc @ p) for c, p in protos.items() if p is not None and desc is not None}
    return max(sims, key=sims.get) if sims else None


def run(dataset, root, probe, base, prefix, thresholds):
    for t in thresholds:
        for arm in ("prompt", "proto", "oracle"):
            out_run = f"{prefix}_keepDisc-{arm}{int(t * 10)}"
            for tag, (frame_ids, load_gt, prompted, (H, W)) in sequence_index(dataset, root).items():
                z = np.load(R / probe / f"{tag}.npz")
                shape = tuple(z["mask_shape"])
                masks = np.unpackbits(z["mask"], axis=1)[:, :shape[0] * shape[1]].reshape(-1, *shape).astype(bool) \
                    if len(z["score"]) else np.zeros((0, *shape), bool)
                feats = np.load(R / base / "features" / f"{tag}.npz")
                maps = {int(f): m.astype(np.float32) for f, m in zip(feats["frame_ids"], feats["maps"])}
                gt0 = load_gt(frame_ids[0])
                protos = {c: pooled(maps[int(frame_ids[0])], gt0 == c) for c in prompted}
                d = R / out_run / "preds" / tag
                d.mkdir(parents=True, exist_ok=True)
                for li in range(len(frame_ids)):
                    fid = frame_ids[li]
                    source = R / base / "preds" / tag / f"{fid:05d}.png"
                    if not source.exists():
                        continue
                    pred = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
                    out = pred.copy()
                    sel = np.where((z["frame"] == li) & (z["score"] >= t))[0] if li else []
                    if len(sel):
                        kept = sel[nms(masks[sel], z["score"][sel])]
                        gt = load_gt(fid) if arm == "oracle" else None
                        for k in kept:
                            full = cv2.resize(masks[k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                            if (full & (pred > 0)).sum() >= 0.5 * full.sum():
                                continue
                            desc = pooled(maps[int(fid)], full) if int(fid) in maps else None
                            c = label_detection(arm, dataset, z["prompt"][k], full, desc, protos, gt)
                            if c is not None and c in prompted:
                                out[full & (out == 0)] = c
                    cv2.imwrite(str(d / f"{fid:05d}.png"), out)
            print("wrote", out_run, flush=True)


if __name__ == "__main__":
    for s in SETS:
        run(*s)
