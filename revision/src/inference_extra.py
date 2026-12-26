"""Inference on the development / confirmation data (src/data/extra_datasets.py).

Same configurations, controls and outputs as src/inference_ev17.py; bIoU is the
binary instrument IoU per frame (an empty/empty frame scores 1).
usage:
  python src/inference_extra.py --dataset ev17train|cholec|sarrarp [--split dev|test|train|all] \
      --data-root D --config C0 --output-dir OUT [control args as in inference_ev17.py]
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src import inference_ev17 as ev17  # noqa: E402  (shared args, config, logging)
from src.data.extra_datasets import (cataract_sequences, cholec_sequences, cholecinstance_sequences, cholectrack_sequences, ev17_test_sequences, ev17_train_sequences,  # noqa: E402
                                     extract_class_masks, grasp_sequences, sarrarp_sequences)
from src.evaluation.metrics import EndoVis17Evaluator  # noqa: E402
from src.keyframes import run_keyframes, select_keyframes, small_grey  # noqa: E402
from src.models.md_sam3 import build_md_sam3  # noqa: E402
from src.run_utils import dump_decisions, full_config, save_pred  # noqa: E402

logger = ev17.logger


def first_appearances(seq, H, W):
    first = {}
    for li, fid in enumerate(seq["frame_ids"]):
        g = seq["gt"](fid, H, W)
        if g is None:
            continue
        for c, m in extract_class_masks(g).items():
            if c not in first and m.any():
                first[c] = (li, m)
    return first


def correction_masks(seq, entries, H, W):
    local = {fid: li for li, fid in enumerate(seq["frame_ids"])}
    out = {}
    for fid, cls_id, *given in entries:
        if fid not in local or local[fid] == 0:
            raise ValueError(f"cannot correct {seq['seq_tag']} frame {fid}")
        if given:
            mask = (cv2.imread(given[0], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        else:
            gt = seq["gt"](fid, H, W)
            if gt is None:
                raise ValueError(f"no ground truth to correct {seq['seq_tag']} frame {fid}")
            mask = (gt == cls_id).astype(np.uint8)
        out.setdefault(local[fid], {})[int(cls_id)] = mask
    return out


def main():
    extra = [a for a in ("--dataset", "--split") if a in sys.argv]
    ds_name, split = "cholec", "all"
    argv = list(sys.argv)
    for a in extra:
        i = argv.index(a)
        val = argv[i + 1]
        del argv[i:i + 2]
        if a == "--dataset":
            ds_name = val
        else:
            split = val
    sys.argv = argv
    args = ev17.parse_args()
    ev17.set_seed(args.seed)
    cfg = ev17.get_config(args)
    os.makedirs(args.output_dir, exist_ok=True)
    import yaml
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        yaml.dump({"experiment_id": args.config, "dataset": ds_name, "split": split, "seed": args.seed,
                   "full_config": full_config(cfg, args)}, f)
    inferencer = build_md_sam3(cfg, args.model_path, args.device)
    nm = args.num_maskmem or os.environ.get("MDSAM3_NUM_MASKMEM")
    if nm:
        inferencer.predictor.num_maskmem = int(nm)
    seqs = (ev17_train_sequences(args.data_root) if ds_name == "ev17train"
            else ev17_test_sequences(args.data_root) if ds_name == "ev17test"
            else sarrarp_sequences(args.data_root, split) if ds_name == "sarrarp"
            else grasp_sequences(args.data_root, split) if ds_name == "grasp"
            else cholectrack_sequences(args.data_root, split) if ds_name == "ct20"
            else cholecinstance_sequences(args.data_root, split) if ds_name == "cis"
            else cataract_sequences(args.data_root, split) if ds_name == "cat"
            else cholec_sequences(args.data_root, split))
    keep = os.environ.get("SEQ_TAGS")
    if keep:
        seqs = [s for s in seqs if s["seq_tag"] in set(keep.split(","))]
    logger.info(f"{ds_name}/{split}: {len(seqs)} sequences")

    corrections = json.load(open(args.corrections)) if getattr(args, "corrections", None) else {}
    evaluator = EndoVis17Evaluator(compress=True)   # whole-run metrics; masks stored compressed
    rows, keyframe_log = [], {}
    for s in seqs:
        H, W = cv2.imread(s["frame_files"][0]).shape[:2]
        init = s["gt"](s["init_frame_id"], H, W)
        init_masks = extract_class_masks(init)
        inferencer.seq_tag = s["seq_tag"]
        inferencer.correction_masks = correction_masks(s, corrections.get(s["seq_tag"], []), H, W)
        if getattr(args, "first_appearance", False):
            inferencer.first_masks = first_appearances(s, H, W)
            init_masks = {c: m for c, (_, m) in inferencer.first_masks.items()}
        t0 = time.time()
        if args.keyframe_stride or args.keyframe_motion:
            greys = [small_grey(f) for f in s["frame_files"]]
            starts = {start for start, _ in inferencer.first_masks.values()}
            keys = select_keyframes(greys, args.keyframe_stride, args.keyframe_motion, args.keyframe_max_gap, starts)
            if inferencer.first_masks:
                position = {k: j for j, k in enumerate(keys)}
                inferencer.first_masks = {c: (position[start], m) for c, (start, m) in inferencer.first_masks.items()}
            preds, keyframe_log[s["seq_tag"]] = run_keyframes(inferencer, s["frame_files"], init_masks, greys, keys)
            keyframe_log[s["seq_tag"]]["keys"] = keys
        else:
            preds = inferencer.run_sequence(s["frame_files"], init_masks, 0)
        logger.info(f"  {s['seq_tag']}: {len(s['frame_files'])} frames, classes={sorted(init_masks)}, "
                    f"Done in {time.time() - t0:.1f}s")
        tmp = EndoVis17Evaluator()
        for e in (evaluator, tmp):
            e.set_init_classes(s["dataset_id"], sorted(init_masks))
        for li, fid in enumerate(s["frame_ids"]):
            if li == 0:
                continue
            g = s["gt"](fid, H, W)
            if g is None:
                continue
            p = preds.get(li, np.zeros((H, W), np.uint8))
            evaluator.add_frame(s["dataset_id"], fid, p, g)
            tmp.add_frame(s["dataset_id"], fid, p, g)
        if args.save_preds:
            for li, fid in enumerate(s["frame_ids"]):
                if li in preds:
                    save_pred(args.output_dir, s["seq_tag"], fid, preds[li])
                for name, fused in inferencer.fused_preds.items():
                    if li in fused:
                        save_pred(f"{args.output_dir.rstrip('/')}_{name}", s["seq_tag"], fid, fused[li])
        if getattr(args, "save_class_masks", False) and inferencer.class_masks:
            os.makedirs(os.path.join(args.output_dir, "class_masks"), exist_ok=True)
            arrays = {}
            for c, tracked in inferencer.class_masks.items():
                frames = sorted(tracked)
                arrays[f"c{c}_frame_ids"] = np.array([s["frame_ids"][li] for li in frames])
                arrays[f"c{c}_bits"] = np.stack([np.packbits(tracked[li].ravel()) for li in frames])
            np.savez_compressed(os.path.join(args.output_dir, "class_masks", f"{s['seq_tag']}.npz"),
                                shape=np.array([H, W]), **arrays)
        if inferencer.feature_maps:
            os.makedirs(os.path.join(args.output_dir, "features"), exist_ok=True)
            frames = sorted(inferencer.feature_maps)
            np.savez(os.path.join(args.output_dir, "features", f"{s['seq_tag']}.npz"),
                     frame_ids=np.array([s["frame_ids"][li] for li in frames]),
                     maps=np.stack([inferencer.feature_maps[li] for li in frames]))
        if tmp.results:
            m = tmp.compute()
            rows.append({"seq_tag": s["seq_tag"], "dataset_id": s["dataset_id"], **m})
            logger.info(f"    bIoU={m['challenge_iou']:.2f}")
    if getattr(inferencer, "n_prune_seen", 0):
        logger.info(f"RETENTION: pruned {inferencer.n_pruned}/{inferencer.n_prune_seen} "
                    f"= {100 * inferencer.n_pruned / inferencer.n_prune_seen:.2f}% (mode={cfg.prune_mode})")
    dump_decisions(inferencer, args.output_dir, logger)
    if keyframe_log:
        with open(os.path.join(args.output_dir, "keyframes.json"), "w") as f:
            json.dump(keyframe_log, f, indent=1)
    if inferencer.object_logs:
        with open(os.path.join(args.output_dir, "object_logs.json"), "w") as f:
            json.dump(inferencer.object_logs, f)
    metrics = evaluator.compute()
    logger.info(f"Challenge IoU: {metrics['challenge_iou']:.2f}%")
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    with open(os.path.join(args.output_dir, "per_video.json"), "w") as f:
        json.dump(rows, f, indent=1, default=float)


if __name__ == "__main__":
    main()
