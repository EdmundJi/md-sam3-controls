"""First-appearance prompts that do not use the ground-truth mask (docs/council_20261218/sprint3_lines.md, batch 14).
usage: python init_prompts.py base  DATASET     class heads of the other videos only (CPU)
       python init_prompts.py masks DATASET     prompt masks of every variant (GPU, needs base)
       python init_prompts.py heads DATASET     causal class heads refitted with those masks (CPU, needs masks)
env: INIT_EVERY=n keeps every n-th sequence for masks and heads.
"""
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import assign_p1 as A
from absent_gate import SETS
from export_heads import causal_heads
from multimetric_offline import sequence_index, source_video
from probe_match import components, nms
from reassign_offline import pooled

ROOT = Path("/workspace/initexp/inits")
HUMAN = ("box", "box20", "click")
MIN_PIECE = 0.05
SHIFT = 0.2
AUTO_SCORE, AUTO_PROB = 0.3, 0.5
CHECKPOINT = "/workspace/models/facebook/sam3/sam3.pt"


def chosen_tags(dataset):
    return list(sequence_index(dataset, SETS[dataset][0]))[::int(os.environ.get("INIT_EVERY", 1))]


def feature_maps(dataset, tag):
    z = np.load(A.R / SETS[dataset][2] / "features" / f"{tag}.npz")
    return {int(f): m for f, m in zip(z["frame_ids"], z["maps"])}


def write_base(dataset):
    root, probe, feat_run, base_run, _ = SETS[dataset]
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    (ROOT / dataset).mkdir(parents=True, exist_ok=True)
    for video in sorted({s["video"] for s in seqs}):
        x, y = A.training_set(seqs, {video})
        layer = A.fit(x, y, n_classes)
        np.savez(ROOT / dataset / f"base_{video}.npz", x=np.stack(x), y=np.array(y), n_classes=n_classes,
                 w=layer.weight.detach().numpy(), b=layer.bias.detach().numpy())
    print("BASE", dataset, flush=True)


class Prompter:
    def __init__(self):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        self.model = build_sam3_image_model(checkpoint_path=CHECKPOINT, load_from_HF=False, device="cuda",
                                            enable_inst_interactivity=True)
        self.processor = Sam3Processor(self.model, device="cuda")

    def look_at(self, path):
        self.state = self.processor.set_image(Image.open(path).convert("RGB"))

    def from_box(self, box):
        masks, _, _ = self.model.predict_inst(self.state, box=np.array(box, np.float32), multimask_output=False)
        return masks[0] > 0

    def from_click(self, xy):
        masks, scores, _ = self.model.predict_inst(self.state, point_coords=np.array([xy], np.float32),
                                                   point_labels=np.array([1]), multimask_output=True)
        return masks[int(np.argmax(scores))] > 0


def tight_box(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def shifted_box(box, rng, H, W):
    w, h = box[2] - box[0], box[3] - box[1]
    x0, y0, x1, y1 = box + rng.uniform(-SHIFT, SHIFT, 4) * [w, h, w, h]
    return np.array([max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)])


def inner_point(piece, rng):
    depth = cv2.distanceTransform(np.pad(piece, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(depth >= 0.5 * depth.max())
    k = rng.integers(len(xs))
    return xs[k] + 0.5, ys[k] + 0.5


def human_masks(prompter, gt_mask, rng):
    H, W = gt_mask.shape
    out = {v: np.zeros((H, W), bool) for v in HUMAN}
    for piece in components(gt_mask.astype(np.uint8), 1, max(1, MIN_PIECE * gt_mask.sum())):
        box = tight_box(piece)
        out["box"] |= prompter.from_box(box)
        out["box20"] |= prompter.from_box(shifted_box(box, rng, H, W))
        out["click"] |= prompter.from_click(inner_point(piece, rng))
    return out


def automatic_starts(dataset, tag, frame_ids, load_gt, H, W, layer):
    """class -> (frame position, detection boxes) of the first frame on which a detection is taken for that class"""
    z, masks = np.load(A.R / SETS[dataset][1] / f"{tag}.npz"), A.detection_masks(SETS[dataset][1], tag)
    maps, starts = feature_maps(dataset, tag), {}
    detected_on = z["frame_ids"][z["frame"]] if len(z["frame"]) else np.array([], int)
    for li, fid in enumerate(frame_ids):
        if int(fid) not in maps:
            continue
        sel = np.where((detected_on == fid) & (z["score"] >= AUTO_SCORE))[0]
        found = {}
        for k in sel[nms(masks[sel], z["score"][sel])] if len(sel) else []:
            full = cv2.resize(masks[k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            desc = pooled(maps[int(fid)].astype(np.float32), full)
            if desc is None:
                continue
            logits = layer["w"] @ (desc * 10) + layer["b"]
            p = np.exp(logits - logits.max())
            p[~np.isin(np.arange(len(p)), layer["y"])] = 0
            c = int(p.argmax())
            if c and p[c] / p.sum() >= AUTO_PROB:
                found.setdefault(c, []).append(tight_box(full))
        for c, boxes in found.items():
            starts.setdefault(c, (li, boxes))
    return starts


def first_masks(load_gt, frame_ids):
    first = {}
    for li, fid in enumerate(frame_ids):
        gt = load_gt(fid)
        if gt is not None:
            for c in range(1, 8):
                if c not in first and (gt == c).any():
                    first[c] = (li, gt == c)
    return first


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def write_masks(dataset):
    root, index = SETS[dataset][0], sequence_index(dataset, SETS[dataset][0])
    prompter, quality = Prompter(), {v: [] for v in (*HUMAN, "auto")}
    from verified_memory import LOADERS
    files = {s["seq_tag"]: s["frame_files"] for s in LOADERS[dataset](root)}
    (ROOT / dataset / "masks").mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tag in chosen_tags(dataset):
            frame_ids, load_gt, _, (H, W) = index[tag]
            layer = np.load(ROOT / dataset / f"base_{source_video(dataset, tag)}.npz")
            rng = np.random.default_rng(zlib.crc32(tag.encode()))
            first, arrays = first_masks(load_gt, frame_ids), {"shape": np.array([H, W])}

            def keep(variant, c, li, mask):
                arrays[f"{variant}_{c}_li"], arrays[f"{variant}_{c}_bits"] = np.array(li), np.packbits(mask.ravel())
            for c, (li, mask) in sorted(first.items()):
                prompter.look_at(files[tag][li])
                keep("gt", c, li, mask)
                for variant, drawn in human_masks(prompter, mask, rng).items():
                    if drawn.any():
                        keep(variant, c, li, drawn)
                    quality[variant].append({"tag": tag, "class": c, "start": li, "iou": round(iou(drawn, mask), 4)})
            for c, (li, boxes) in sorted(automatic_starts(dataset, tag, frame_ids, load_gt, H, W, layer).items()):
                prompter.look_at(files[tag][li])
                drawn = np.any([prompter.from_box(b) for b in boxes], 0)
                truth = load_gt(frame_ids[li]) == c
                if drawn.any():
                    keep("auto", c, li, drawn)
                quality["auto"].append({"tag": tag, "class": c, "start": li, "iou": round(iou(drawn, truth), 4),
                                        "true_start": first[c][0] if c in first else None})
            np.savez_compressed(ROOT / dataset / "masks" / f"{tag}.npz", **arrays)
            quality.setdefault("classes_present", []).append({"tag": tag, "classes": sorted(first)})
    (ROOT / dataset / "quality.json").write_text(json.dumps(quality))
    for v in (*HUMAN, "auto"):
        values = np.array([q["iou"] for q in quality[v]])
        print("MASKS", dataset, v, "prompts", len(values), "median IoU", round(float(np.median(values)), 3),
              "share >= 0.5", round(float((values >= 0.5).mean()), 3), flush=True)


def read_starts(dataset, tag, variant):
    """class -> (frame position, prompt mask)"""
    z = np.load(ROOT / dataset / "masks" / f"{tag}.npz")
    H, W = (int(v) for v in z["shape"])
    classes = [int(k.split("_")[1]) for k in z.files if k.startswith(f"{variant}_") and k.endswith("_li")]
    return {c: (int(z[f"{variant}_{c}_li"]), np.unpackbits(z[f"{variant}_{c}_bits"])[:H * W].reshape(H, W).astype(bool))
            for c in sorted(classes)}


def write_heads(dataset):
    index, refit_seconds = sequence_index(dataset, SETS[dataset][0]), []
    for variant in ("gt", *HUMAN, "auto"):
        arrays = {}
        for tag in chosen_tags(dataset):
            frame_ids = index[tag][0]
            base = np.load(ROOT / dataset / f"base_{source_video(dataset, tag)}.npz")
            n_classes = int(base["n_classes"])
            if variant == "auto":
                trained = np.isin(np.arange(n_classes), np.append(base["y"], 0))
                starts, heads = [0], [(base["w"], base["b"], trained)]
            else:
                maps = feature_maps(dataset, tag)
                first = {c: (li, pooled(maps[int(frame_ids[li])].astype(np.float32), m))
                         for c, (li, m) in read_starts(dataset, tag, variant).items()}
                t0 = time.perf_counter()
                starts, heads = causal_heads((list(base["x"]), list(base["y"])), first, n_classes)
                refit_seconds.append((time.perf_counter() - t0) / len(starts))
            arrays[f"{tag}_start"] = np.array(starts)
            for name, values in zip(("w", "b", "seen"), zip(*heads)):
                arrays[f"{tag}_{name}"] = np.stack(values)
        np.savez(ROOT / dataset / f"heads_{variant}.npz", **arrays)
    print("HEADS", dataset, "seconds per refit", round(float(np.median(refit_seconds)), 3), flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    {"base": write_base, "masks": write_masks, "heads": write_heads}[sys.argv[1]](sys.argv[2])
