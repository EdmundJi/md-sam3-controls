"""Unified multi-dataset benchmark runner for IPCAI 2027 revision experiments.

Supports:
  Splits:
    - cholec_dev, ev17_train, ev17_train_3x, cholec_dev_3x (DEV ONLY!)
    - ev17_test, ev18, cholec_test, sarrarp (LOCKED TEST SETS!)
  Methods:
    - sam3, dm, ffo, rank, rank_fixslot, topk, stride5, twopath_shared
    - sam2long, dam4sam, samurai
    - pods, pods_noabs, pods_nonov, pods_nokappa, pods_mm, tasa, tasa_mm
    - scar, scar_caca, scar_fastcaca, scar_noptr, caca_gate
    - perm, shift (exact rate-matched random & temporally-matched circular-shift controls)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from cycle_methods import CYCLE_PRESETS, run_cycle_dual_streaming
from engine_core import SharedBackboneEngine, build_frozen_sam3, prepare_video_dir
from fast_eval import FastExactEvaluator
from methods import (
    NovelConfig,
    RunOutput,
    run_dam4sam,
    run_joint_rule,
    run_novel_method,
    run_sam2long,
    run_samurai,
    run_twopath_shared,
)
from src.data.endovis17 import get_test_sequences as ev17_test_sequences
from src.data.endovis17 import load_gt_mask as ev17_load_gt
from src.data.endovis18 import get_sequences as ev18_sequences
from src.data.endovis18 import load_label_mask as ev18_load_gt
from src.data.extra_datasets import (
    cholec_sequences,
    ev17_train_sequences,
    extract_class_masks,
    sarrarp_sequences,
)
from src.evaluation.metrics import EndoVis17Evaluator, compute_iou
from src.inference_ev18 import EndoVis18Evaluator


def load_dataset_sequences(dataset: str, data_root: str) -> List[Dict]:
    """Return standardized list of sequence dicts: {seq_tag, dataset_id, frame_files, frame_ids, init_frame_id, gt, is_ev18}."""
    if dataset == "cholec_dev":
        seqs = cholec_sequences(data_root, split="dev")
        for s in seqs:
            s["is_ev18"] = False
        return seqs
    if dataset == "cholec_dev_3x":
        # Long-horizon / stale-anchor stress split from DEV ONLY (3x temporal subsampling)
        seqs = cholec_sequences(data_root, split="dev")
        out = []
        for s in seqs:
            s2 = dict(s)
            s2["frame_files"] = s["frame_files"][::3]
            s2["frame_ids"] = s["frame_ids"][::3]
            s2["init_frame_id"] = s2["frame_ids"][0]
            s2["is_ev18"] = False
            if len(s2["frame_files"]) >= 20:
                out.append(s2)
        return out
    if dataset == "cholec_test":
        seqs = cholec_sequences(data_root, split="test")
        for s in seqs:
            s["is_ev18"] = False
        return seqs
    if dataset == "ev17_train":
        seqs = ev17_train_sequences(data_root)
        for s in seqs:
            s["is_ev18"] = False
        return seqs
    if dataset == "ev17_train_3x":
        seqs = ev17_train_sequences(data_root)
        out = []
        for s in seqs:
            s2 = dict(s)
            s2["frame_files"] = s["frame_files"][::3]
            s2["frame_ids"] = s["frame_ids"][::3]
            s2["init_frame_id"] = s2["frame_ids"][0]
            s2["is_ev18"] = False
            out.append(s2)
        return out
    if dataset == "ev17_test":
        raw = ev17_test_sequences(data_root)
        out = []
        for s in raw:
            gt_dir = s["gt_dir"]
            out.append({
                "seq_tag": f"DS{s['dataset_id']}",
                "dataset_id": s["dataset_id"],
                "frame_files": s["frame_files"],
                "frame_ids": s["frame_ids"],
                "init_frame_id": s["init_frame_id"],
                "gt": lambda fid, H, W, gd=gt_dir: ev17_load_gt(gd, fid, H, W),
                "is_ev18": False,
            })
        return out
    if dataset == "ev18":
        raw = ev18_sequences(data_root, split="all")
        out = []
        for s in raw:
            lmap = s["label_map"]
            def _gt(fid, H, W, lm=lmap):
                lp = lm.get(fid)
                return ev18_load_gt(lp, H, W) if lp is not None else None
            # Check initializable (excludes seq_4 automatically!)
            H0, W0 = cv2.imread(s["frame_files"][0]).shape[:2]
            g0 = _gt(s["frame_ids"][0], H0, W0)
            if g0 is None or not (g0 > 0).any():
                continue
            out.append({
                "seq_tag": s.get("seq_tag", f"seq_{s['seq_id']}"),
                "dataset_id": s["seq_id"],
                "frame_files": s["frame_files"],
                "frame_ids": s["frame_ids"],
                "init_frame_id": s["frame_ids"][0],
                "gt": _gt,
                "is_ev18": True,
            })
        return out
    if dataset == "sarrarp":
        seqs = sarrarp_sequences(data_root, split="all")
        for s in seqs:
            s["is_ev18"] = False
        return seqs
    if dataset == "sarrarp_train":
        seqs = sarrarp_sequences(data_root, split="train")
        for s in seqs:
            s["is_ev18"] = False
        return seqs
    if dataset == "sarrarp_dev":
        dev_names = {f"video_{i:02d}" for i in range(4, 41, 4)}
        seqs = [s for s in sarrarp_sequences(data_root, split="train") if s["seq_tag"] in dev_names]
        for s in seqs:
            s["is_ev18"] = False
        return seqs
    raise ValueError(f"Unknown dataset: {dataset}")


def make_novel_config(method: str, overrides: Optional[Dict] = None) -> NovelConfig:
    presets = {
        # Direction 1: PODS ablations (1.00x compute)
        "pods": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=False, use_kappa=True,
        ),
        "pods_noabs": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=False,
            non_overlap_mem=False, use_kappa=True,
        ),
        "pods_nonov": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=True, use_kappa=True,
        ),
        "pods_nokappa": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=False, use_kappa=False,
        ),
        # Direction 4: TASA-MM ablations
        "pods_mm": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=False, use_kappa=True, use_psi=True,
        ),
        "tasa": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=False,
            non_overlap_mem=False, use_kappa=True, use_tasa=True, use_psi=False,
        ),
        "tasa_mm": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=False,
            non_overlap_mem=False, use_kappa=True, use_tasa=True, use_psi=True,
        ),
        # Direction 2: SCAR (Online Counterfactual Anchor Reset)
        "scar": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=False, use_kappa=True,
            enable_scar=True, enable_caca=False,
        ),
        # Direction 2 + 3: SCAR + CACA
        "scar_caca": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=False, use_kappa=True,
            enable_scar=True, enable_caca=True, caca_reencode=True,
        ),
        "scar_fastcaca": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=False, use_kappa=True,
            enable_scar=True, enable_caca=True, caca_reencode=False,
        ),
        # Direction 3 standalone: Cycle-verified memory admission
        "caca_gate": NovelConfig(
            per_object=True, fix_slot6=True, pos_only_rank=True, keep_1_abs=True,
            non_overlap_mem=False, use_kappa=True,
            enable_scar=False, enable_caca=True, caca_gate_admission=True, caca_reencode=False,
        ),
    }
    if method not in presets:
        raise ValueError(f"Unknown novel preset: {method}")
    cfg = presets[method]
    if overrides:
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg


def build_control_delete_set(ref_seq_dec: Dict, mode: str, seed: int, seq_tag: str) -> set:
    """Build exact rate-matched random ('perm') or temporally-matched circular-shift ('shift') deletion set."""
    rng = random.Random(f"{seed}:{seq_tag}")
    tested = list(ref_seq_dec["tested"])
    deleted = set(ref_seq_dec["deleted"])
    n = len(tested)
    k = sum(1 for t in tested if t in deleted)
    if k == 0 or n == 0:
        return set()
    if k >= n:
        return set(tested)
    if mode == "perm":
        return set(rng.sample(tested, k))
    elif mode == "shift":
        # Circular shift of the deletion bitvector by a random non-zero offset (matches exact gap/run structure!)
        flags = [t in deleted for t in tested]
        offset = rng.randrange(1, n) if n > 1 else 0
        shifted = flags[-offset:] + flags[:-offset]
        return {tested[i] for i in range(n) if shifted[i]}
    raise ValueError(mode)


def load_seq_gts(seq: Dict, H: int, W: int) -> Dict[int, np.ndarray]:
    gts = {}
    for li, fid in enumerate(seq["frame_ids"]):
        if li == 0:
            continue
        g = seq["gt"](fid, H, W)
        if g is not None:
            gts[li] = g
    return gts


def eval_predictions(preds: Dict[int, np.ndarray], seq: Dict, H: int, W: int, evaluator: FastExactEvaluator, init_classes: List[int], gts: Dict[int, np.ndarray]):
    """Evaluate a single sequence's predictions using FastExactEvaluator (bit-for-bit exact)."""
    return evaluator.add_sequence(seq["dataset_id"], seq["seq_tag"], init_classes, preds, gts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--frame-format", default="jpg95", choices=["jpg95", "png"])
    p.add_argument("--ref-decisions", default="", help="Reference retention_decisions.json for perm/shift controls")
    p.add_argument("--control-seed", type=int, default=1)
    p.add_argument("--novel-overrides", default="{}", help="JSON dict of NovelConfig overrides")
    p.add_argument("--jpg-cache", default="/root/autodl-tmp/gemini_ipcai/jpg_cache")
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--seq-tags", default="", help="Optional comma-separated subset of seq_tags")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    seqs = load_dataset_sequences(args.dataset, args.data_root)
    if args.seq_tags:
        keep = set(args.seq_tags.split(","))
        seqs = [s for s in seqs if s["seq_tag"] in keep]
    is_ev18 = seqs[0]["is_ev18"] if seqs else False

    ref_decs = None
    if args.method in ("perm", "shift"):
        assert args.ref_decisions, "--ref-decisions required for perm/shift controls"
        with open(args.ref_decisions) as f:
            ref_decs = json.load(f)

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)
    overrides = json.loads(args.novel_overrides)

    ev_main = FastExactEvaluator(is_ev18=is_ev18)
    ev_extras: Dict[str, FastExactEvaluator] = {}
    per_video_rows = []
    extra_per_video: Dict[str, List[Dict]] = {}
    all_decisions = {"method": args.method, "control_seed": args.control_seed, "sequences": {}}

    total_frames = 0
    total_track_sec = 0.0
    peak_gb_max = 0.0
    total_fg_frames = 0
    total_fail_05 = 0
    total_resets = 0
    total_anchor_probes = 0
    total_caca_probes = 0

    print(f"[RUN] dataset={args.dataset} ({len(seqs)} seqs) method={args.method} device={args.device}")

    for s in seqs:
        st = s["seq_tag"]
        H, W = cv2.imread(s["frame_files"][0]).shape[:2]
        gt0 = s["gt"](s["init_frame_id"], H, W)
        init_masks = extract_class_masks(gt0)
        if not init_masks:
            continue

        if args.frame_format == "jpg95" and args.jpg_cache:
            cache_ds = "sarrarp" if args.dataset in ("sarrarp", "sarrarp_train", "sarrarp_dev") else args.dataset
            tmpdir = os.path.join(args.jpg_cache, cache_ds, st)
            flag = os.path.join(tmpdir, ".DONE")
            if not os.path.exists(flag):
                os.makedirs(tmpdir, exist_ok=True)
                for i_f, fp_f in enumerate(s["frame_files"]):
                    out_f = os.path.join(tmpdir, f"{i_f:05d}.jpg")
                    if not os.path.exists(out_f):
                        cv2.imwrite(out_f, cv2.imread(fp_f), [cv2.IMWRITE_JPEG_QUALITY, 95])
                open(flag, "w").close()
            cleanup_tmp = False
        else:
            tmpdir = prepare_video_dir(s["frame_files"], args.frame_format)
            cleanup_tmp = True
        try:
            images, vid_h, vid_w = engine.load_video_tensors(tmpdir, offload_video_to_cpu=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(args.device)
            t1 = time.perf_counter()

            if args.method in ("sam3", "dm", "ffo", "rank", "rank_fixslot", "topk", "stride5"):
                out: RunOutput = run_joint_rule(
                    engine, images, vid_h, vid_w, init_masks,
                    mode=args.method,
                    must_include_prev=(args.method != "rank_fixslot"),
                    stride=5 if args.method == "stride5" else 1,
                )
            elif args.method in ("perm", "shift"):
                seq_ref = ref_decs["sequences"][st]
                if "tested_per_obj" in seq_ref:
                    # Per-object control for PODS/SCAR!
                    B = len(seq_ref["tested_per_obj"])
                    del_sets = []
                    for b in range(B):
                        sub_ref = {"tested": seq_ref["tested_per_obj"][b], "deleted": seq_ref["deleted_per_obj"][b]}
                        del_sets.append(build_control_delete_set(sub_ref, args.method, args.control_seed, f"{st}_obj{b}"))
                    cfg = make_novel_config("pods", overrides)
                    out = run_novel_method(engine, images, vid_h, vid_w, init_masks, cfg, replay_delete_per_obj=del_sets)
                else:
                    del_set = build_control_delete_set(seq_ref, args.method, args.control_seed, st)
                    out = run_joint_rule(engine, images, vid_h, vid_w, init_masks, mode=args.method, replay_delete_set=del_set)
            elif args.method == "twopath_shared":
                out = run_twopath_shared(engine, images, vid_h, vid_w, init_masks)
            elif args.method == "sam2long":
                out = run_sam2long(engine, images, vid_h, vid_w, init_masks)
            elif args.method == "dam4sam":
                out = run_dam4sam(engine, images, vid_h, vid_w, init_masks)
            elif args.method == "samurai":
                out = run_samurai(engine, images, vid_h, vid_w, init_masks)
            elif args.method in CYCLE_PRESETS:
                cfg_c = copy.copy(CYCLE_PRESETS[args.method])
                for k, v in overrides.items():
                    if hasattr(cfg_c, k):
                        setattr(cfg_c, k, v)
                out = run_cycle_dual_streaming(engine, images, vid_h, vid_w, init_masks, cfg_c)
            else:
                cfg = make_novel_config(args.method, overrides)
                out = run_novel_method(engine, images, vid_h, vid_w, init_masks, cfg)

            torch.cuda.synchronize()
            dt = time.perf_counter() - t1
            peak_gb = torch.cuda.max_memory_allocated(args.device) / (2**30)
            peak_gb_max = max(peak_gb_max, peak_gb)
            total_frames += len(images)
            total_track_sec += dt
            ms_f = 1000.0 * dt / max(len(images), 1)

            init_classes = sorted(init_masks.keys())
            gts = load_seq_gts(s, H, W)
            m_seq = eval_predictions(out.preds, s, H, W, ev_main, init_classes, gts)
            total_fg_frames += m_seq["n_fg_frames"]
            total_fail_05 += m_seq["n_fail_05"]
            total_resets += int(out.stats.get("n_resets", 0))
            total_anchor_probes += int(out.stats.get("n_anchor_probes", 0))
            total_caca_probes += int(out.stats.get("n_caca_probes", 0))

            row = {"seq_tag": st, "dataset_id": s["dataset_id"], "ms_per_frame": round(ms_f, 2), **m_seq, **out.stats}
            per_video_rows.append(row)
            if out.decisions:
                all_decisions["sequences"][st] = out.decisions

            for ek, epreds in out.extra_preds.items():
                if ek not in ev_extras:
                    ev_extras[ek] = FastExactEvaluator(is_ev18=is_ev18)
                    extra_per_video[ek] = []
                me = eval_predictions(epreds, s, H, W, ev_extras[ek], init_classes, gts)
                extra_per_video[ek].append({"seq_tag": st, "dataset_id": s["dataset_id"], **me})
            del gts

            if args.save_preds:
                pdir = os.path.join(args.output_dir, "preds", st)
                os.makedirs(pdir, exist_ok=True)
                for li, fid in enumerate(s["frame_ids"]):
                    if li in out.preds:
                        cv2.imwrite(os.path.join(pdir, f"{fid:05d}.png"), out.preds[li])

            print(f"  {st:16s}: bIoU={m_seq['challenge_iou']:5.2f} mcIoU*={m_seq.get('mciou_instantiable',0):5.2f} "
                  f"cls={m_seq.get('ciou_cls_gt',0):5.2f} fail={m_seq['fail_rate_05']:5.2f}% "
                  f"({ms_f:5.1f} ms/f, rst={out.stats.get('n_resets',0)})")
        finally:
            if cleanup_tmp:
                shutil.rmtree(tmpdir, ignore_errors=True)

    metrics = ev_main.compute()
    metrics["ms_per_frame"] = round(1000.0 * total_track_sec / max(total_frames, 1), 2)
    metrics["peak_mem_gib"] = round(peak_gb_max, 2)
    metrics["fail_rate_05"] = round(100.0 * total_fail_05 / max(total_fg_frames, 1), 2)
    metrics["n_fg_frames"] = total_fg_frames
    metrics["n_fail_05"] = total_fail_05
    metrics["total_resets"] = total_resets
    metrics["total_anchor_probes"] = total_anchor_probes
    metrics["total_caca_probes"] = total_caca_probes
    metrics["extra_variants"] = {ek: ev.compute() for ek, ev in ev_extras.items()}

    print(f"\n[SUMMARY] {args.dataset} / {args.method}: "
          f"bIoU={metrics['challenge_iou']:.2f} | mcIoU*={metrics.get('mciou_instantiable',0):.2f} | "
          f"cls_gt={metrics.get('ciou_cls_gt',0):.2f} | fail<0.5={metrics['fail_rate_05']:.2f}% | "
          f"{metrics['ms_per_frame']:.1f} ms/f | peak={metrics['peak_mem_gib']:.2f} GiB | resets={total_resets}")
    for ek, em in metrics["extra_variants"].items():
        print(f"  [EXTRA {ek}]: bIoU={em['challenge_iou']:.2f} | mcIoU*={em.get('mciou_instantiable',0):.2f} | cls_gt={em.get('ciou_cls_gt',0):.2f}")

    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    with open(os.path.join(args.output_dir, "per_video.json"), "w") as f:
        json.dump(per_video_rows, f, indent=1, default=float)
    for ek, rows_e in extra_per_video.items():
        with open(os.path.join(args.output_dir, f"per_video_{ek}.json"), "w") as f:
            json.dump(rows_e, f, indent=1, default=float)
    if all_decisions["sequences"]:
        with open(os.path.join(args.output_dir, "retention_decisions.json"), "w") as f:
            json.dump(all_decisions, f)


if __name__ == "__main__":
    main()
