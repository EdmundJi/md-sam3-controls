"""Exploratory (line A3, SAR-RARP50 development pool only): how well does a frozen-SAM3 instrument mask locate the
tool tip, with no training?

Ground truth: SAR-RARP50 labels the robotic tools by part (1 clasper, 2 wrist, 3 shaft). Each connected tool
(parts 1-3) that shows clasper pixels gives one tip, the centroid of its clasper pixels.
Estimates, per connected component of a mask of the robotic-tool class:
  centroid  the component's centroid
  far_end   the component pixel farthest from where it touches the image border (the shaft enters from the border,
            so its far end is the tip); a component that does not touch the border falls back to the centroid
Each ground-truth tip is scored against the nearest estimate of the same kind, as a share of the image diagonal.
The same rule on the ground-truth tool mask separates the rule's own error from the segmentation's.
usage: python sar_tip.py RUN [RUN ...]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from multimetric_offline import sequence_index

R = Path("/workspace/results/ipcai")
ROOT = Path("/workspace/data/SAR-RARP50")
MIN_SHARE = 0.001
BORDER = 0.02


def components(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [lab == k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] > MIN_SHARE * mask.size]


def estimates(mask):
    H, W = mask.shape
    b = max(1, int(BORDER * min(H, W)))
    edge = np.zeros_like(mask)
    edge[:b], edge[-b:], edge[:, :b], edge[:, -b:] = True, True, True, True
    out = {"centroid": [], "far_end": []}
    for comp in components(mask):
        ys, xs = np.nonzero(comp)
        centroid = np.array([ys.mean(), xs.mean()])
        out["centroid"].append(centroid)
        touch = comp & edge
        if touch.any():
            ty, tx = np.nonzero(touch)
            entry = np.array([ty.mean(), tx.mean()])
            k = np.argmax((ys - entry[0]) ** 2 + (xs - entry[1]) ** 2)
            out["far_end"].append(np.array([ys[k], xs[k]], float))
        else:
            out["far_end"].append(centroid)
    return out


def gt_tips(raw):
    tips = []
    for comp in components(np.isin(raw, (1, 2, 3))):
        clasper = comp & (raw == 1)
        if clasper.any():
            ys, xs = np.nonzero(clasper)
            tips.append(np.array([ys.mean(), xs.mean()]))
    return tips


def errors(tips, est, diag):
    return [min((np.linalg.norm(t - e) / diag for e in est), default=None) for t in tips]


def summary(values):
    hit = [v for v in values if v is not None]
    if not hit:
        return {"n": len(values), "missed": len(values)}
    return {"n": len(values), "missed": len(values) - len(hit), "median_pct": round(100 * float(np.median(hit)), 2),
            "p90_pct": round(100 * float(np.percentile(hit, 90)), 2),
            "within_5pct": round(float(np.mean([v < 0.05 for v in hit])), 3)}


def main():
    runs = sys.argv[1:]
    rows = {k: [] for k in ["gt_mask/centroid", "gt_mask/far_end"] + [f"{r}/{e}" for r in runs for e in ("centroid", "far_end")]}
    per_video = {}
    for tag, (fids, _, _, (H, W)) in sequence_index("sardev", str(ROOT)).items():
        diag = float(np.hypot(H, W))
        for fid in fids:
            p = ROOT / tag / "segmentation" / f"{fid:09d}.png"
            if not p.exists():
                continue
            raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if raw.shape != (H, W):
                raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_NEAREST)
            tips = gt_tips(raw)
            if not tips:
                continue
            for e, est in estimates(np.isin(raw, (1, 2, 3))).items():
                rows[f"gt_mask/{e}"] += errors(tips, est, diag)
            for r in runs:
                pred = cv2.imread(str(R / r / "preds" / tag / f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE)
                for e, est in estimates(pred == 1).items():
                    err = errors(tips, est, diag)
                    rows[f"{r}/{e}"] += err
                    if e == "far_end":
                        per_video.setdefault(r, {}).setdefault(tag, []).extend(err)
    report = {k: summary(v) for k, v in rows.items()}
    report["per_video_far_end"] = {r: {t: summary(v) for t, v in d.items()} for r, d in per_video.items()}
    Path("/workspace/sprint2/sar_tip.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_video_far_end"}, indent=1))


if __name__ == "__main__":
    main()
