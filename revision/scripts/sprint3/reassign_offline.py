"""Offline pilot of appearance-based reassignment: relabel an object's whole predicted region to the prompted
class whose first-frame prototype it resembles most, when that differs from the label it carries.

Descriptor of a region = mean of the coarsest tracker backbone map (36x36, saved by --save-features) over the
region, L2-normalized; prototype of a class = the same over its frame-0 ground-truth mask.
Error object-frames are counted as in scripts/correction_schedules.py.
"""
import os
import json
import sys
from pathlib import Path
from itertools import product

import cv2
import numpy as np

sys.path.insert(0, os.environ.get("MDSAM3_ROOT", "/workspace/md-sam3") + "/scripts")
from multimetric_offline import sequence_index  # noqa: E402

R = "/workspace/results/ipcai"


def pooled(maps, mask):
    small = cv2.resize(mask.astype(np.float32), maps.shape[:0:-1], interpolation=cv2.INTER_AREA)
    if small.sum() < 1.0:
        return None
    v = (maps * small).sum((1, 2)) / small.sum()
    return v / (np.linalg.norm(v) + 1e-8)


def object_error(pred, gt, c, H, W):
    p, g = pred == c, gt == c
    if g.any():
        return (p & g).sum() / (p | g).sum() < 0.5
    return p.sum() > 0.001 * H * W


def collect(dataset, root, run):
    logs = json.load(open(f"{R}/{run}/object_logs.json"))
    frames = []
    for tag, (frame_ids, load_gt, prompted, (H, W)) in sequence_index(dataset, root).items():
        feats = np.load(f"{R}/{run}/features/{tag}.npz")
        maps = {int(f): m.astype(np.float32) for f, m in zip(feats["frame_ids"], feats["maps"])}
        gt0 = load_gt(frame_ids[0])
        protos = {c: pooled(maps[int(frame_ids[0])], gt0 == c) for c in prompted}
        init_area = {c: max(int((gt0 == c).sum()), 1) for c in prompted}
        lg = logs[tag]
        idx = {f: i for i, f in enumerate(lg["frames"])}
        last_off = {c: -99 for c in lg["obj_ids"]}
        was_off = {c: False for c in lg["obj_ids"]}
        for t in range(1, len(frame_ids)):
            if t in idx:
                for j, c in enumerate(lg["obj_ids"]):
                    on = lg["obj_score_logits"][idx[t]][j] > 0
                    if on and was_off[c]:
                        last_off[c] = t
                    was_off[c] = not on
            gt = load_gt(frame_ids[t])
            if gt is None or t not in idx:
                continue
            pred = cv2.imread(f"{R}/{run}/preds/{tag}/{frame_ids[t]:05d}.png", 0)
            regions = []
            drawn_share = {c: (pred == c).sum() / init_area[c] for c in prompted}
            for j, c in enumerate(lg["obj_ids"]):
                m = pred == c
                if m.sum() <= 0.001 * H * W:
                    continue
                d = pooled(maps[int(frame_ids[t])], m)
                if d is None:
                    continue
                sims = {k: float(d @ protos[k]) for k in prompted if protos[k] is not None}
                owner_counts = np.bincount(gt[m], minlength=256)
                owner = int(owner_counts.argmax())
                regions.append(dict(c=c, desc=d, logit=lg["obj_score_logits"][idx[t]][j], sims=sims, owner=owner,
                                    recovering=t - last_off[c] < 3,
                                    lost={k for k in prompted if drawn_share[k] < 0.25}))
            frames.append(dict(tag=tag, protos=protos, fid=int(frame_ids[t]), H=H, W=W, prompted=prompted, pred=pred, gt=gt, regions=regions))
    return frames


def relabel(frame, choose):
    out = frame["pred"].copy()
    for r in frame["regions"]:
        k = choose(r)
        if k is not None and k != r["c"]:
            out[frame["pred"] == r["c"]] = k
    return out


def count_errors(frames, choose):
    total = 0
    for f in frames:
        pred = relabel(f, choose) if choose else f["pred"]
        total += sum(object_error(pred, f["gt"], c, f["H"], f["W"]) for c in f["prompted"])
    return total


def rule(tau, margin, only_lost=False):
    def choose(r):
        if r["logit"] >= tau or len(r["sims"]) < 2:
            return None
        candidates = {k: v for k, v in r["sims"].items() if not only_lost or k in r["lost"] or k == r["c"]}
        k = max(candidates, key=candidates.get)
        return k if candidates[k] - r["sims"].get(r["c"], -1) > margin else None
    return choose


def remedi_trigger(r):
    if not r["recovering"] or len(r["sims"]) < 2:
        return None
    k = max(r["sims"], key=r["sims"].get)
    return k if k != r["c"] else None


def oracle(r):
    return r["owner"] if r["owner"] in r["sims"] else None


def write_relabeled(frames, out_run, choose):
    for f in frames:
        d = Path(f"{R}/{out_run}/preds/{f['tag']}")
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{f['fid']:05d}.png"), relabel(f, choose))


DATASETS = [("ev17train", "/workspace/data/endovis_2017", "DEVev17tr_keepFeat"),
            ("cholecdev", "/workspace/data/CholecSeg8k", "DEVcholecL_keepFeat")]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "write":
        for dataset, root, run in DATASETS:
            write_relabeled(collect(dataset, root, run), run.replace("keepFeat", "keepReassign"), rule(4, 0.0))
            print("wrote", dataset)
        return

    for dataset, root, run in DATASETS:
        frames = collect(dataset, root, run)
        regs = [r for f in frames for r in f["regions"]]
        hijacked = [r for r in regs if r["owner"] in r["sims"] and r["owner"] != r["c"]]
        nearest_right = np.mean([max(r["sims"], key=r["sims"].get) == r["owner"] for r in hijacked]) if hijacked else float("nan")
        own_right = np.mean([max(r["sims"], key=r["sims"].get) == r["c"] for r in regs if r["owner"] == r["c"] and len(r["sims"]) > 1])
        base = count_errors(frames, None)
        print(f"== {dataset}: baseline errors {base}; oracle whole-region transfer {count_errors(frames, oracle)}")
        rec = [r for r in hijacked if r["recovering"]]
        print(f"   hijacked regions within 3 frames of an occlusion recovery: {len(rec)} of {len(hijacked)}")
        print(f"   ReMeDI-style trigger (recovery only): errors {count_errors(frames, remedi_trigger)}; per-frame trigger tau 4: {count_errors(frames, rule(4, 0.0))}")
        print(f"   regions {len(regs)}, lying mostly on another prompted instrument {len(hijacked)}; nearest prototype = true owner there {nearest_right:.1%}; on correctly owned regions nearest = own label {own_right:.1%}")




if __name__ == "__main__":
    main()
