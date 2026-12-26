"""Exploratory: P-A1 gap-filling (detection scores from 0.05, as disc_low.py) with the class-balanced weight of the
reject class (0) scaled by w, chosen together with the detection thresholds by nested leave-one-video-out.
Writes <prefix>_P1DiscW.
usage: python disc_weight.py ev17train|cholecdev
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import assign_p1
from multimetric_offline import sequence_index

assign_p1.SCORES = (0.05, 0.1, 0.2, 0.3, 0.5)
REJECT_WEIGHTS = (0.25, 0.5, 1.0, 2.0)


def weighted_fit(w):
    def fit(x, y, n_classes):
        x, y = torch.tensor(np.stack(x), dtype=torch.float32) * 10, torch.tensor(y)
        counts = torch.bincount(y, minlength=n_classes).float()
        weights = torch.where(counts > 0, counts.sum() / (counts.clamp(min=1) * (counts > 0).sum()), torch.zeros_like(counts))
        weights[0] *= w
        layer = torch.nn.Linear(x.shape[1], n_classes)
        opt = torch.optim.LBFGS(layer.parameters(), max_iter=300)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(layer(x), y, weight=weights) + 1e-3 * layer.weight.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return layer
    return fit


def inner_grid(seqs, outer, n_classes):
    grid = {}
    for w in REJECT_WEIGHTS:
        assign_p1.fit = weighted_fit(w)
        for v in sorted({s["video"] for s in seqs} - {outer}):
            base_xy = assign_p1.training_set(seqs, {outer, v})
            held = [s for s in seqs if s["video"] == v]
            for s in held:
                assign_p1.score_sequence(base_xy, s, n_classes, "inner")
            for t in assign_p1.SCORES:
                for p in assign_p1.DET_PROBS:
                    grid[(w, t, p)] = grid.get((w, t, p), 0) + assign_p1.detection_objective(held, t, p, "inner")
    return max(grid, key=grid.get)


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = assign_p1.SETS[dataset]
    seqs = [assign_p1.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, load, H, W)
            for tag, (fids, load, _, (H, W)) in sequence_index(dataset, root).items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        w, t, p_det = inner_grid(seqs, outer, n_classes)
        assign_p1.fit = weighted_fit(w)
        base_xy = assign_p1.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                assign_p1.score_sequence(base_xy, s, n_classes, "final")
                s.update(t=t, p_det=p_det)
        chosen[outer] = {"w": w, "score": t, "p_det": p_det}
        print(outer, chosen[outer], flush=True)
    assign_p1.write(seqs, base_run, probe, f"{prefix}_P1DiscW", assign_p1.add_detections)
    Path(f"/workspace/sprint2/disc_weight_{dataset}.json").write_text(json.dumps({"chosen": chosen}, indent=1))


if __name__ == "__main__":
    main()
