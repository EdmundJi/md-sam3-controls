"""Class head inside the tracking loop (P1 protocol, one tracker per class): a frame enters a class's SAM3 memory only
when the head's probability that the tracked region shows that class reaches the arm's admission level; memory slots
are filled with the most recent admitted frames. Frames whose region is too small to describe follow SAM3's own rule.
All arms of a sequence share one backbone pass. Each arm writes <prefix>_<ARM> in the layout of inference_extra.py,
annotated frames only.
usage: python verified_memory.py ev17train|cholecdev|sardev|grasptrain|graspdry|grasptest [ARM ...]     (default: P1 VM50 VM20)
VM50Q additionally drops frames that the online Rank rule (Q50) scores low.
env: SEQ_EVERY=n keeps every n-th sequence, starting at SEQ_FROM; OUT_SUFFIX is appended to the run names;
HEADS_FILE replaces the set's own class heads
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.environ.get("MDSAM3_ROOT", "/workspace/md-sam3"))
import assign_p1 as A  # noqa: E402
from absent_gate import SETS  # noqa: E402
from export_heads import CausalHead  # noqa: E402
from reassign_offline import pooled  # noqa: E402
from src.data.extra_datasets import (cholec_sequences, cholectrack_sequences, ev17_train_sequences,  # noqa: E402
                                     grasp_sequences, sarrarp_sequences)
from src.inference_extra import first_appearances  # noqa: E402
from src.models.md_sam3 import MDSam3Config, SharedFrameFeatures, build_md_sam3  # noqa: E402

ADMISSION = {"P1": None, "VM50": 0.5, "VM20": 0.2, "VM50Q": 0.5}
RANKED = {"VM50Q"}
LOADERS = {"ev17train": ev17_train_sequences, "cholecdev": lambda r: cholec_sequences(r, "dev"),
           "sardev": lambda r: sarrarp_sequences(r, "dev"), "grasptrain": lambda r: grasp_sequences(r, "train"),
           "grasptest": lambda r: grasp_sequences(r, "test"), "graspdry": lambda r: grasp_sequences(r, "dry"),
           **{f"ct20{split}": lambda r, split=split: cholectrack_sequences(r, split) for split in ("train", "dry", "test")}}


class FrameMaps:
    def __init__(self, shared):
        self.shared, self.maps = shared, {}

    def __getitem__(self, li):
        if li not in self.maps:
            coarsest = self.shared.fpn[li][-1][:1].cuda().float()
            self.maps[li] = torch.nn.functional.avg_pool2d(coarsest, 2)[0].half().cpu().numpy().astype(np.float32)
        return self.maps[li]


def held_only(predictor):
    def keep(output_dict, track_in_reverse, frame_idx, num_frames, r):
        valid = type(predictor).frame_filter(predictor, output_dict, track_in_reverse, frame_idx, num_frames, r)
        held = output_dict["non_cond_frame_outputs"].keys() | output_dict["cond_frame_outputs"].keys()
        return [i for i in valid if i in held]
    return keep


def forget(memory, li):
    memory.pop(li, None)


def track(inferencer, video, shared, maps, cls, start, mask, level, head, ranked):
    predictor = inferencer.predictor
    inferencer._qhist = []
    n = video["num_frames"]
    state = predictor.init_state(video_height=video["video_height"], video_width=video["video_width"],
                                 num_frames=n, cached_features=shared)
    predictor.add_new_mask(state, start, cls, torch.from_numpy(mask.astype(bool)))
    memory = state["output_dict"]["non_cond_frame_outputs"]
    H, W = mask.shape
    masks, logits, probs = {}, [], []
    for li, _, _, video_masks, scores in predictor.propagate_in_video(
            state, start_frame_idx=start, max_frame_num_to_track=n - 1 - start, reverse=False, tqdm_disable=True,
            propagate_preflight=True):
        m = masks[li] = (video_masks[0, 0] > 0.0).cpu().numpy()
        logits.append(round(float(scores.flatten()[0]), 3))
        low_rank = ranked and li in memory and inferencer._should_prune(
            inferencer._get_eff_score(memory[li]), inferencer.cfg.tau_rel, li)
        if low_rank:
            forget(memory, li)
        if level is None or li == start or m.sum() <= A.MIN_SHARE * H * W:
            probs.append(None)
            continue
        desc = pooled(maps[li], m)
        p = None if desc is None else float(head.probabilities(desc, li)[cls])
        probs.append(p if p is None else round(p, 4))
        if p is not None and p < level:
            forget(memory, li)
    return masks, {"frames": sorted(masks), "obj_score_logits": logits, "head_prob": probs}


def save(out, seq, class_masks, H, W):
    annotated = [li for li, fid in enumerate(seq["frame_ids"]) if li == 0 or seq["gt"](fid, H, W) is not None]
    d = out / "preds" / seq["seq_tag"]
    d.mkdir(parents=True, exist_ok=True)
    (out / "class_masks").mkdir(exist_ok=True)
    arrays = {}
    for c, tracked in class_masks.items():
        frames = [li for li in annotated if li in tracked]
        arrays[f"c{c}_frame_ids"] = np.array([seq["frame_ids"][li] for li in frames])
        arrays[f"c{c}_bits"] = np.stack([np.packbits(tracked[li].ravel()) for li in frames])
    np.savez_compressed(out / "class_masks" / f"{seq['seq_tag']}.npz", shape=np.array([H, W]), **arrays)
    for li in annotated:
        label = np.zeros((H, W), np.uint8)
        for c in sorted(class_masks):
            if li in class_masks[c]:
                label[class_masks[c][li]] = c
        cv2.imwrite(str(d / f"{seq['frame_ids'][li]:05d}.png"), label)


def load_video(predictor, frame_files):
    folder = tempfile.mkdtemp(prefix="vm_", dir="/dev/shm")
    try:
        for i, path in enumerate(frame_files):
            cv2.imwrite(f"{folder}/{i:05d}.jpg", cv2.imread(path), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return predictor.init_state(video_path=folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    dataset, *arms = sys.argv[1:]
    arms = arms or list(ADMISSION)
    root, *_, prefix = SETS[dataset]
    heads = np.load(os.environ.get("HEADS_FILE", f"/workspace/sprint2/heads_{dataset}.npz"))
    torch.manual_seed(1)
    cfg = MDSam3Config(dms=False, dm=True, dfs=False, prune_mode="quantile", prune_rate=0.5)
    inferencer = build_md_sam3(cfg, "/workspace/models/facebook/sam3/sam3.pt", "cuda")
    predictor = inferencer.predictor
    native_filter = predictor.frame_filter
    outs = {a: A.R / f"{prefix}_{a}{os.environ.get('OUT_SUFFIX', '')}" for a in arms}
    logs = {a: {} for a in arms}
    for seq in LOADERS[dataset](root)[int(os.environ.get("SEQ_FROM", 0))::int(os.environ.get("SEQ_EVERY", 1))]:
        inferencer.seq_tag = seq["seq_tag"]
        t0 = time.time()
        H, W = cv2.imread(seq["frame_files"][0]).shape[:2]
        first = first_appearances(seq, H, W)
        video = load_video(predictor, seq["frame_files"])
        shared = SharedFrameFeatures(predictor, video["images"])
        maps, head = FrameMaps(shared), CausalHead(heads, seq["seq_tag"])
        for arm in arms:
            level = ADMISSION[arm]
            predictor.frame_filter = native_filter if level is None else held_only(predictor)
            results = {c: track(inferencer, video, shared, maps, c, start, mask, level, head, arm in RANKED)
                       for c, (start, mask) in sorted(first.items())}
            logs[arm][seq["seq_tag"]] = {str(c): log for c, (_, log) in results.items()}
            save(outs[arm], seq, {c: masks for c, (masks, _) in results.items()}, H, W)
        print(f"{seq['seq_tag']}: {len(seq['frame_files'])} frames, {len(first)} classes, {time.time() - t0:.0f}s, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        for arm in arms:
            Path(outs[arm] / "object_logs.json").write_text(json.dumps(logs[arm]))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
