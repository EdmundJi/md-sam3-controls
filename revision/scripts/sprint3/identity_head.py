"""Learned identity head, leave-one-source-video-out: a linear classifier on pooled backbone descriptors of
predicted regions, trained on the other videos' regions (label = ground-truth class under most of the region)
plus every video's frame-0 ground-truth masks; at test time it may relabel a region to another prompted class.

usage: python identity_head.py OUT_JSON  (on the server, from /workspace/sprint2)
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/md-sam3/scripts")
from multimetric_offline import source_video  # noqa: E402
from reassign_offline import DATASETS, collect, count_errors  # noqa: E402

PROBS = (0.5, 0.7, 0.9)
TAUS = (float("inf"), 4.0)


def fit(x, y, n_classes, epochs=300, weight_decay=1e-3):
    x, y = torch.tensor(np.stack(x), dtype=torch.float32), torch.tensor(y)
    counts = torch.bincount(y, minlength=n_classes).float()
    weights = torch.where(counts > 0, counts.sum() / (counts * (counts > 0).sum()), torch.zeros_like(counts))
    layer = torch.nn.Linear(x.shape[1], n_classes)
    opt = torch.optim.LBFGS(layer.parameters(), max_iter=epochs)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(layer(x * 10), y, weight=weights) + weight_decay * layer.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return layer


def attach_probabilities(dataset, frames):
    videos = sorted({source_video(dataset, f["tag"]) for f in frames})
    n_classes = 1 + max(c for f in frames for c in f["prompted"])
    first = {f["tag"]: f["protos"] for f in frames}
    for video in videos:
        x, y = [], []
        for f in frames:
            if source_video(dataset, f["tag"]) != video:
                for r in f["regions"]:
                    if r["owner"] > 0:
                        x.append(r["desc"])
                        y.append(r["owner"])
        for protos in first.values():
            for c, d in protos.items():
                if d is not None:
                    x.extend([d] * 20)
                    y.extend([c] * 20)
        layer = fit(x, y, n_classes)
        with torch.no_grad():
            for f in frames:
                if source_video(dataset, f["tag"]) != video:
                    continue
                for r in f["regions"]:
                    logits = layer(torch.tensor(r["desc"], dtype=torch.float32) * 10)
                    allowed = torch.full_like(logits, -1e9)
                    allowed[f["prompted"]] = 0
                    p = torch.softmax(logits + allowed, 0).numpy()
                    r["head"] = {c: float(p[c]) for c in f["prompted"]}


def head_rule(min_prob, tau):
    def choose(r):
        if "head" not in r or r["logit"] >= tau:
            return None
        k = max(r["head"], key=r["head"].get)
        return k if k != r["c"] and r["head"][k] >= min_prob else None
    return choose


def main():
    report = {}
    for dataset, root, run in DATASETS:
        frames = collect(dataset, root, run)
        attach_probabilities(dataset, frames)
        regs = [r for f in frames for r in f["regions"] if "head" in r and len(r["head"]) > 1]
        hijacked = [r for r in regs if r["owner"] in r["head"] and r["owner"] != r["c"]]
        owned = [r for r in regs if r["owner"] == r["c"]]
        row = {"baseline_errors": count_errors(frames, None),
               "hijacked_regions": len(hijacked),
               "accuracy_hijacked": float(np.mean([max(r["head"], key=r["head"].get) == r["owner"] for r in hijacked])) if hijacked else None,
               "keeps_correct_label": float(np.mean([max(r["head"], key=r["head"].get) == r["c"] for r in owned])),
               "rules": {}}
        for p in PROBS:
            for tau in TAUS:
                row["rules"][f"p{p}_tau{tau}"] = count_errors(frames, head_rule(p, tau))
        report[dataset] = row
        print(dataset, json.dumps(row, default=int), flush=True)
    json.dump(report, open(sys.argv[1], "w"), indent=1, default=int)


if __name__ == "__main__":
    main()
