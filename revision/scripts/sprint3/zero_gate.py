"""Exploratory (line A1, development sets only): gates that need no head trained on other videos.

Per track (class c on a frame after its first appearance, drawn on > 0.1% of the frame) we compute
  obj      SAM3's own object-score logit for c,
  margin   cos(track, first-appearance prototype of c) - max cos(track, prototype of another class seen so far),
  overlap  largest share of the track covered by another class's tracked mask,
  jump     centroid shift since the class's previous drawn frame, as a fraction of the image diagonal.
Prototypes come only from this sequence's own P1 prompts. Each signal's AUROC for "class absent" is reported, and
two arms are written, their scalar thresholds chosen leave-one-video-out on the count objective of absent_gate.py:
  <prefix>_P1ObjGate   withdraw when obj < o
  <prefix>_P1ZeroGate  withdraw when obj < o, or margin < m, or overlap > v
usage: python zero_gate.py ev17train|cholecdev|sardev
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

import absent_gate as G
from absent_diag import auroc
from multimetric_offline import sequence_index, source_video
from reassign_offline import pooled

OBJ = (None, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
MARGIN = (None, -0.1, -0.05, 0.0, 0.05)
OVERLAP = (None, 0.3, 0.5, 0.7, 0.9)
SIGNS = {"obj": -1, "margin": -1, "overlap": 1, "jump": 1}


def cos(a, b):
    return float(a @ b)


def sequence_tracks(dataset, root, feat_run, base_run, logs, tag, fids, load_gt, H, W):
    masks, _ = G.class_masks(base_run, tag)
    feats = np.load(G.A.R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    obj = {int(c): dict(zip(l["frames"], l["obj_score_logits"])) for c, l in logs[tag].items()}
    diag = float(np.hypot(H, W))
    first, proto, last_centroid, frames = {}, {}, {}, []
    for li, fid in enumerate(fids):
        gt = load_gt(fid)
        if gt is None or int(fid) not in maps:
            continue
        fmap = maps[int(fid)].astype(np.float32)
        for c in np.unique(gt[gt > 0]):
            c = int(c)
            if c not in first:
                first[c] = li
                proto[c] = pooled(fmap, gt == c)
        drawn = {c: G.unpack(b, H, W) for c, b in masks.get(int(fid), {}).items()}
        drawn = {c: m for c, m in drawn.items() if m.sum() > G.A.MIN_SHARE * H * W}
        tracks = []
        for c, m in sorted(drawn.items()):
            ys, xs = np.nonzero(m)
            centroid = np.array([ys.mean(), xs.mean()])
            jump = float(np.linalg.norm(centroid - last_centroid[c]) / diag) if c in last_centroid else 0.0
            last_centroid[c] = centroid
            if c not in first or li <= first[c] or proto.get(c) is None:
                continue
            d = pooled(fmap, m)
            if d is None:
                continue
            others = [cos(d, p) for k, p in proto.items() if k != c and p is not None and first[k] <= li]
            area = m.sum()
            overlap = max([float((m & o).sum() / area) for k, o in drawn.items() if k != c], default=0.0)
            g = gt == c
            tracks.append(dict(c=c, obj=float(obj[c][li]), margin=cos(d, proto[c]) - max(others, default=-1.0),
                               overlap=overlap, jump=jump, absent=not bool(g.any()),
                               correct=bool(g.any()) and bool((m & g).sum() / (m | g).sum() >= 0.5)))
        frames.append(dict(fid=int(fid), regions=tracks))
    return dict(tag=tag, video=source_video(dataset, tag), frames=frames, masks=masks, mask_shape=(H, W))


def withdraw(t, rule):
    o, m, v = rule
    return (o is not None and t["obj"] < o) or (m is not None and t["margin"] < m) or (v is not None and t["overlap"] > v)


def objective(seqs, rule):
    return sum((1 if t["absent"] else -1 if t["correct"] else 0)
               for s in seqs for f in s["frames"] for t in f["regions"] if withdraw(t, rule))


def choose(seqs, outer, rules):
    rest = [s for s in seqs if s["video"] != outer]
    return max(rules, key=lambda r: objective(rest, r))


def signal_aurocs(tracks):
    out = {}
    for key, sign in SIGNS.items():
        pos = [sign * t[key] for t in tracks if t["absent"]]
        neg = [sign * t[key] for t in tracks if not t["absent"]]
        within = [auroc([sign * t[key] for t in tracks if t["absent"] and t["c"] == c],
                        [sign * t[key] for t in tracks if not t["absent"] and t["c"] == c])
                  for c in sorted({t["c"] for t in tracks})]
        within = [a for a in within if a is not None and not np.isnan(a)]
        out[key] = {"auroc": auroc(pos, neg), "within_class_mean": float(np.mean(within)) if within else None}
    return out


def run_arm(seqs, rules, base_run, out_run):
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        rule = choose(seqs, outer, rules)
        chosen[outer] = rule
        for s in seqs:
            if s["video"] == outer:
                s["rule"] = rule
    G.withdrawn = lambda t, rule, key: withdraw(t, rule)
    for s in seqs:
        s["gate"] = s["rule"]
    G.write(seqs, base_run, out_run)
    tracks = [t for s in seqs for f in s["frames"] for t in f["regions"] if withdraw(t, s["rule"])]
    return {"chosen": chosen, "withdrawn": len(tracks), "withdrawn_absent": sum(t["absent"] for t in tracks),
            "withdrawn_correct": sum(t["correct"] for t in tracks)}


def main():
    dataset = sys.argv[1]
    root, _, feat_run, base_run, prefix = G.SETS[dataset]
    logs = json.load(open(G.A.R / base_run / "object_logs.json"))
    seqs = [sequence_tracks(dataset, root, feat_run, base_run, logs, tag, fids, load, H, W)
            for tag, (fids, load, _, (H, W)) in sequence_index(dataset, root).items()]
    tracks = [t for s in seqs for f in s["frames"] for t in f["regions"]]
    report = {"tracks": len(tracks), "absent": sum(t["absent"] for t in tracks), "signals": signal_aurocs(tracks)}
    print(json.dumps(report), flush=True)
    obj_rules = [(o, None, None) for o in OBJ]
    zero_rules = list(itertools.product(OBJ, MARGIN, OVERLAP))
    report["ObjGate"] = run_arm(seqs, obj_rules, base_run, f"{prefix}_P1ObjGate")
    report["ZeroGate"] = run_arm(seqs, zero_rules, base_run, f"{prefix}_P1ZeroGate")
    Path(f"/workspace/sprint2/zero_gate_{dataset}.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("ObjGate", "ZeroGate")}, default=str), flush=True)


if __name__ == "__main__":
    main()
