"""Per-sequence causal class heads of assign_p1.py (trained without the sequence's own source video), for use inside
the tracking loop. For each sequence: the frame positions at which the head is refitted and the linear weights that
hold from there on. Writes /workspace/sprint2/heads_<dataset>.npz with <tag>_start, <tag>_w, <tag>_b, <tag>_seen.
usage: python export_heads.py ev17train|cholecdev|sardev|grasptrain
"""
import sys

import numpy as np

import assign_p1 as A
from absent_gate import SETS
from multimetric_offline import sequence_index


class CausalHead:
    """The saved heads of one sequence. The tracking loop and the output gate both read them through this class."""

    def __init__(self, file, tag):
        self.start, self.w, self.b, self.seen = (file[f"{tag}_{k}"] for k in ("start", "w", "b", "seen"))

    def probabilities(self, desc, li):
        i = int(np.searchsorted(self.start, li, side="right")) - 1
        logits = self.w[i] @ (desc * 10) + self.b[i]
        logits = np.where(self.seen[i], logits, -np.inf)
        e = np.exp(logits - logits.max())
        return e / e.sum()


def score_with_saved_heads(file, s, key):
    head = CausalHead(file, s["tag"])
    for f in s["frames"]:
        for item in f["dets"] + f["regions"]:
            item[key] = head.probabilities(item["desc"], f["li"]) if f["li"] >= head.start[0] else None


def causal_heads(base_xy, first, n_classes):
    starts = sorted({li for li, _ in first.values()})
    heads = []
    for start in starts:
        seen = {c: d for c, (li, d) in first.items() if li <= start}
        x, y = list(base_xy[0]), list(base_xy[1])
        for c, d in seen.items():
            if d is not None:
                x.extend([d] * 20)
                y.extend([c] * 20)
        layer = A.fit(x, y, n_classes)
        allowed = np.zeros(n_classes, bool)
        allowed[[0, *seen]] = True
        heads.append((layer.weight.detach().numpy(), layer.bias.detach().numpy(), allowed))
    return starts, heads


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, _ = SETS[dataset]
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    arrays = {}
    for video in sorted({s["video"] for s in seqs}):
        base_xy = A.training_set(seqs, {video})
        for s in seqs:
            if s["video"] == video:
                starts, heads = causal_heads(base_xy, s["first"], n_classes)
                arrays[f"{s['tag']}_start"] = np.array(starts)
                for name, values in zip(("w", "b", "seen"), zip(*heads)):
                    arrays[f"{s['tag']}_{name}"] = np.stack(values)
        print(video, flush=True)
    np.savez(f"/workspace/sprint2/heads_{dataset}.npz", **arrays)


if __name__ == "__main__":
    main()
