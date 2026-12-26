"""P1 and VM50Q started from the prompts of init_prompts.py instead of the ground-truth masks. All variants of a sequence
share one backbone pass. Writes <prefix>_<ARM>_I<variant> in the layout of verified_memory.py.
usage: python init_tracking.py DATASET VARIANT [VARIANT ...]     (gt, box, box20, click, auto; env INIT_EVERY)
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import assign_p1 as A
import init_prompts as I
import verified_memory as V
from export_heads import CausalHead

ARMS = ("P1", "VM50Q")


def main():
    dataset, *variants = sys.argv[1:]
    root, *_, prefix = V.SETS[dataset]
    torch.manual_seed(1)
    cfg = V.MDSam3Config(dms=False, dm=True, dfs=False, prune_mode="quantile", prune_rate=0.5)
    inferencer = V.build_md_sam3(cfg, I.CHECKPOINT, "cuda")
    predictor, native_filter = inferencer.predictor, inferencer.predictor.frame_filter
    heads = {v: np.load(I.ROOT / dataset / f"heads_{v}.npz") for v in variants}
    out = {(a, v): A.R / f"{prefix}_{a}_I{v}" for a in ARMS for v in variants}
    logs, tags = {k: {} for k in out}, set(I.chosen_tags(dataset))
    for seq in V.LOADERS[dataset](root):
        tag = seq["seq_tag"]
        if tag not in tags:
            continue
        t0, (H, W) = time.time(), cv2.imread(seq["frame_files"][0]).shape[:2]
        inferencer.seq_tag = tag
        video = V.load_video(predictor, seq["frame_files"])
        shared = V.SharedFrameFeatures(predictor, video["images"])
        maps = V.FrameMaps(shared)
        for (arm, variant), folder in out.items():
            level = V.ADMISSION[arm]
            predictor.frame_filter = native_filter if level is None else V.held_only(predictor)
            head = CausalHead(heads[variant], tag)
            results = {c: V.track(inferencer, video, shared, maps, c, start, mask, level, head, arm in V.RANKED)
                       for c, (start, mask) in I.read_starts(dataset, tag, variant).items()}
            logs[arm, variant][tag] = {str(c): log for c, (_, log) in results.items()}
            V.save(folder, seq, {c: masks for c, (masks, _) in results.items()}, H, W)
            Path(folder / "object_logs.json").write_text(json.dumps(logs[arm, variant]))
        print(f"{tag}: {len(seq['frame_files'])} frames, {time.time() - t0:.0f}s", flush=True)
    print("TRACKED", dataset, *variants, flush=True)


if __name__ == "__main__":
    main()
