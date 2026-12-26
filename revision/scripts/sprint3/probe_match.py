"""Match text-prompted SAM3 detections against instrument regions the keep-all tracker missed.

usage: python probe_match.py OUT_JSON  (run on the server, from /workspace/md-sam3)
"""
import os
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.environ.get("MDSAM3_ROOT", "/workspace/md-sam3") + "/scripts")
sys.path.insert(0, os.environ.get("MDSAM3_ROOT", "/workspace/md-sam3"))
from multimetric_offline import sequence_index  # noqa: E402

R = Path("/workspace/results/ipcai")
SETS = [("ev17train", "/workspace/data/endovis_2017", "PROBE_ev17tr", "DEVev17tr_keepFeat"),
        ("cholecdev", "/workspace/data/CholecSeg8k", "PROBE_cholecdev", "DEVcholecL_keepFeat")]
THRESHOLDS = (0.1, 0.2, 0.3, 0.5)
MIN_SHARE = 0.001


def nms(masks, scores, iou=0.5):
    keep = []
    for i in np.argsort(-scores):
        if all(iou_of(masks[i], masks[j]) <= iou for j in keep):
            keep.append(i)
    return keep


def iou_of(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def components(gt, cls, min_area):
    n, lab = cv2.connectedComponents((gt == cls).astype(np.uint8), connectivity=8)
    return [lab == i for i in range(1, n) if (lab == i).sum() >= min_area]


def match_set(dataset, root, probe, run):
    prompts = json.load(open(R / probe / "prompts.json"))
    stats = {t: defaultdict(int) for t in THRESHOLDS}
    per_video = defaultdict(lambda: defaultdict(int))
    for tag, (frame_ids, load_gt, prompted, (H, W)) in sequence_index(dataset, root).items():
        z = np.load(R / probe / f"{tag}.npz")
        shape = tuple(z["mask_shape"])
        masks = np.unpackbits(z["mask"], axis=1)[:, :shape[0] * shape[1]].reshape(-1, *shape).astype(bool) \
            if len(z["score"]) else np.zeros((0, *shape), bool)
        min_area = MIN_SHARE * shape[0] * shape[1]
        for li in range(1, len(frame_ids)):
            gt = load_gt(frame_ids[li])
            if gt is None:
                continue
            gt = gt[2::4, 2::4][:shape[0], :shape[1]]
            pred = cv2.imread(str(R / run / "preds" / tag / f"{frame_ids[li]:05d}.png"), cv2.IMREAD_GRAYSCALE)
            pred = pred[2::4, 2::4][:shape[0], :shape[1]]
            sel = np.where(z["frame"] == li)[0]
            for t in THRESHOLDS:
                s = stats[t]
                cand = sel[z["score"][sel] >= t]
                kept = cand[nms(masks[cand], z["score"][cand])] if len(cand) else cand
                novel = [k for k in kept if (masks[k] & (pred > 0)).sum() < 0.5 * masks[k].sum()]
                s["frames"] += 1
                s["novel"] += len(novel)
                s["novel_false"] += sum((masks[k] & (gt > 0)).sum() < 0.5 * masks[k].sum() for k in novel)
                for c in np.unique(gt[gt > 0]):
                    for comp in components(gt, c, min_area):
                        missed = (comp & (pred == c)).sum() < 0.5 * comp.sum()
                        if not missed:
                            continue
                        kind = "unprompted" if c not in prompted else "prompted"
                        s[f"missed_{kind}"] += 1
                        hits = [k for k in kept if (masks[k] & comp).sum() >= 0.5 * comp.sum()
                                and (masks[k] & (gt > 0)).sum() >= 0.5 * masks[k].sum()]
                        if hits:
                            s[f"found_{kind}"] += 1
                            best = max(hits, key=lambda k: z["score"][k])
                            s[f"named_{kind}"] += int(dataset == "ev17train" and prompts[z["prompt"][best]] != "surgical instrument"
                                                     and z["prompt"][best] == c)
                        if t == 0.3:
                            per_video[tag][f"missed_{kind}"] += 1
                            per_video[tag][f"found_{kind}"] += int(bool(hits))
    out = {}
    for t, s in stats.items():
        row = dict(s)
        for kind in ("unprompted", "prompted"):
            if s[f"missed_{kind}"]:
                row[f"recall_{kind}"] = round(s[f"found_{kind}"] / s[f"missed_{kind}"], 3)
        row["novel_false_per_frame"] = round(s["novel_false"] / s["frames"], 3)
        out[str(t)] = row
    return {"thresholds": out, "per_video_at_0.3": {k: dict(v) for k, v in per_video.items()}}


def main():
    report = {dataset: match_set(dataset, root, probe, run) for dataset, root, probe, run in SETS}
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1, default=int))
    print(json.dumps({d: r["thresholds"] for d, r in report.items()}, indent=1, default=int))


if __name__ == "__main__":
    main()
