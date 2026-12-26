"""Cache, per sequence, what absent_gate2.py needs from a P1 run (first-appearance descriptors, per-frame class-track
descriptors with their absent / correct flags and SAM3 object scores), so a chunk's feature maps can be deleted.
usage: python track_cache.py DATASET DATA_ROOT FEAT_RUN P1_RUN OUT_DIR
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import absent_gate as G
import assign_p1 as A
from multimetric_offline import sequence_index, source_video
from reassign_offline import pooled


def cache_sequence(dataset, root, tag, feat_path, p1_run, logs):
    fids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    feats = np.load(feat_path)
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    masks, (h, w) = G.class_masks(p1_run, tag)
    scores = {int(c): dict(zip(l["frames"], l["obj_score_logits"])) for c, l in logs[tag].items()}
    first, frames = {}, []
    for li, fid in enumerate(fids):
        gt = load_gt(fid)
        if gt is None:
            continue
        fmap = maps[int(fid)].astype(np.float32) if int(fid) in maps else None
        for c in np.unique(gt[gt > 0]):
            if int(c) not in first:
                first[int(c)] = (li, pooled(fmap, gt == c) if fmap is not None else None)
        if fmap is None:
            continue
        tracks = G.frame_tracks(fmap, gt, masks.get(int(fid), {}), li, first, h, w)
        for t in tracks:
            t["obj"] = scores[t["c"]][li]
        frames.append(dict(li=li, fid=int(fid), dets=[], regions=tracks))
    return dict(tag=tag, video=source_video(dataset, tag), first=first, frames=frames, H=H, W=W)


def main():
    dataset, root, feat_run, p1_run, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logs = json.load(open(A.R / p1_run / "object_logs.json"))
    for feat_path in sorted((A.R / feat_run / "features").glob("*.npz")):
        tag = feat_path.stem
        s = cache_sequence(dataset, root, tag, feat_path, p1_run, logs)
        pickle.dump(s, open(out / f"{tag}.pkl", "wb"))
        print(tag, len(s["frames"]), sum(len(f["regions"]) for f in s["frames"]), flush=True)


if __name__ == "__main__":
    main()
