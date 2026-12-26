"""Feature-free controls for absent_gate3.py on the same tracks, chosen leave-one-video-out:
- ObjGate: withdraw a track whose object-score logit is below o; o maximises the safety objective of absent_gate3.py
  (cost 8, eligible only when positive on at least two of the other videos, else no gate);
- Prior: withdraw every track of a class that is absent on more than half of its tracked frames in the other videos.
Writes <BASE_RUN>_ObjGate3c8 and <BASE_RUN>_Prior.
usage: python simple_gates.py ev17train|cholecdev|sardev|grasptrain BASE_RUN
"""
import json
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import absent_gate as G
import assign_p1 as A
from multimetric_offline import sequence_index, source_video

WRONG_COST, MIN_VIDEOS = 8, 2
OBJ = (-4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)


def tracks_of(task):
    dataset, root, base_run, tag = task
    fids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    masks, _ = G.class_masks(base_run, tag)
    logs = json.load(open(A.R / base_run / "object_logs.json"))[tag]
    score = {int(c): dict(zip(l["frames"], l["obj_score_logits"])) for c, l in logs.items()}
    seen, out = set(), []
    for li, fid in enumerate(fids):
        gt = load_gt(fid)
        if gt is None:
            continue
        for c, bits in sorted(masks.get(int(fid), {}).items()):
            m, g = G.unpack(bits, H, W), gt == c
            if c in seen and m.sum() > A.MIN_SHARE * H * W:
                present = bool(g.any())
                out.append(dict(tag=tag, video=source_video(dataset, tag), fid=int(fid), c=c, obj=score[c][li],
                                absent=not present, correct=present and bool((m & g).sum() / (m | g).sum() >= 0.5)))
        seen |= {int(c) for c in np.unique(gt[gt > 0])}
    return out


def choose_threshold(tracks, cue="obj", grid=OBJ):
    def gain(video, o):
        return sum(1 if t["absent"] else -WRONG_COST if t["correct"] else 0
                   for t in tracks if t["video"] == video and t[cue] < o)
    videos = sorted({t["video"] for t in tracks})
    gains = {o: [gain(v, o) for v in videos] for o in grid}
    eligible = [o for o in grid if sum(g > 0 for g in gains[o]) >= MIN_VIDEOS]
    return max(eligible, key=lambda o: sum(gains[o])) if eligible else None


def mostly_absent(tracks):
    classes = {t["c"] for t in tracks}
    return {c for c in classes if np.mean([t["absent"] for t in tracks if t["c"] == c]) > 0.5}


def render(task):
    base_run, out_run, tag, drop = task
    masks, (H, W) = G.class_masks(base_run, tag)
    d = A.R / out_run / "preds" / tag
    d.mkdir(parents=True, exist_ok=True)
    for path in sorted((A.R / base_run / "preds" / tag).glob("*.png")):
        fid = int(path.stem)
        if fid not in drop:
            shutil.copyfile(path, d / path.name)
            continue
        out = np.zeros((H, W), np.uint8)
        for c, bits in sorted(masks[fid].items()):
            if c not in drop[fid]:
                out[G.unpack(bits, H, W)] = c
        cv2.imwrite(str(d / path.name), out)


def main():
    dataset, base_run = sys.argv[1:]
    root = G.SETS[dataset][0]
    tags = list(sequence_index(dataset, root))
    with Pool(int(os.environ.get("EVAL_WORKERS", 4))) as pool:
        tracks = [t for ts in pool.imap(tracks_of, [(dataset, root, base_run, t) for t in tags]) for t in ts]
        videos = sorted({t["video"] for t in tracks})
        obj = {v: choose_threshold([t for t in tracks if t["video"] != v]) for v in videos}
        prior = {v: mostly_absent([t for t in tracks if t["video"] != v]) for v in videos}
        rules = {"ObjGate3c8": lambda t: obj[t["video"]] is not None and t["obj"] < obj[t["video"]],
                 "Prior": lambda t: t["c"] in prior[t["video"]]}
        report = {"obj": obj, "prior": {v: sorted(p) for v, p in prior.items()}}
        for name, rule in rules.items():
            out = [t for t in tracks if rule(t)]
            drop = {tag: {} for tag in tags}
            for t in out:
                drop[t["tag"]].setdefault(t["fid"], set()).add(t["c"])
            pool.map(render, [(base_run, f"{base_run}_{name}", tag, drop[tag]) for tag in tags])
            report[name] = {"withdrawn": len(out), "absent": sum(t["absent"] for t in out),
                            "correct": sum(t["correct"] for t in out)}
        report["absent_tracks"] = sum(t["absent"] for t in tracks)
    Path(f"/workspace/sprint2/simple_gates_{base_run}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
