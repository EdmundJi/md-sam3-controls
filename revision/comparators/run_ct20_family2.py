#!/usr/bin/env python3
"""Confirmatory Family-2 Runner for CholecTrack20 (GraSP directory format, sam3 + pods_abs0).

Imports cholectrack_sequences directly from /workspace/confirm2/src/data/extra_datasets.py
so segment tags, frame IDs, GT masks, and CT20_LOCKED_PREREG guards match Family-1 bit-for-bit!
Reuses our verified, bit-exact SharedBackboneEngine + run_one_method_cached from run_grasp_p1.py.

DOUBLE LOCK ON split=test:
  1. Requires CLI flag --confirm-prereg-locked
  2. Requires env CT20_LOCKED_PREREG pointing to an existing locked preregistration file
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CONFIRM2_ROOT = "/workspace/confirm2"
if CONFIRM2_ROOT not in sys.path:
    sys.path.insert(0, CONFIRM2_ROOT)

import run_grasp_p1 as rg
from engine_core import SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_p1_dev import first_appearances


def load_ct20_seqs(data_root: str, split: str) -> List[Dict]:
    import importlib.util
    mod_path = "/workspace/confirm2/src/data/extra_datasets.py"
    spec = importlib.util.spec_from_file_location("confirm2_extra_datasets", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.cholectrack_sequences(data_root, split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/workspace/data/CT20")
    ap.add_argument("--split", default="dry", choices=["train", "dry", "test"])
    ap.add_argument("--confirm-prereg-locked", action="store_true",
                    help="REQUIRED alongside env CT20_LOCKED_PREREG for split=test!")
    ap.add_argument("--methods", default="sam3,pods_abs0")
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--out-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_dev/ct20_dry")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--gpu-cache-max-frames", type=int, default=750)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-finalize", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--dry-list-only", action="store_true", help="CPU-only: list segments and exit")
    args = ap.parse_args()

    if args.split == "test":
        if not args.confirm_prereg_locked:
            raise SystemExit("BLOCKED: split=test requires --confirm-prereg-locked!")
        lock_p = os.environ.get("CT20_LOCKED_PREREG", "")
        if not lock_p or not Path(lock_p).is_file():
            raise SystemExit(f"BLOCKED: split=test requires CT20_LOCKED_PREREG pointing to locked file (got '{lock_p}')!")

    method_names = [m.strip() for m in args.methods.split(",") if m.strip()]
    seqs = load_ct20_seqs(args.data_root, args.split)

    if args.dry_list_only:
        print(f"[CT20-F2-LIST] split={args.split}: {len(seqs)} segments, total_frames={sum(len(s['frame_ids']) for s in seqs)}")
        print("  sample tags:", [s["seq_tag"] for s in seqs[:8]])
        return

    if args.finalize_only:
        rg.finalize_all_methods(seqs, method_names, args.out_root, f"ct20_{args.split}")
        return

    cfgs = {m: rg.resolve_method_cfg(m) for m in method_names}
    my_seqs = [s for idx, s in enumerate(seqs) if (idx % args.num_shards) == args.shard_idx]
    print(f"[CT20-F2] split={args.split} shard={args.shard_idx}/{args.num_shards} ({len(my_seqs)}/{len(seqs)} segs), "
          f"bs={args.batch_size}, io={args.io_workers}, methods={method_names}", flush=True)

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    pending_items = []
    for s in my_seqs:
        st = s["seq_tag"]
        todo = [m for m in method_names if not os.path.exists(os.path.join(args.out_root, m, "_seq_cache", f"{st}.json"))]
        if todo:
            pending_items.append((s, todo))

    print(f"[CT20-F2] shard={args.shard_idx}: {len(pending_items)} segments pending ({len(my_seqs)-len(pending_items)} cached)", flush=True)

    def _prefetch_segment(s: Dict):
        img0 = cv2.imread(s["frame_files"][0])
        H, W = img0.shape[:2]
        first = first_appearances(s, H, W)
        if not first:
            return None
        gts = {}
        for li, fid in enumerate(s["frame_ids"]):
            g = s["gt"](fid, H, W)
            if g is not None:
                gts[li] = g
        images, vid_h, vid_w = engine.load_video_tensors_fast(s["frame_files"], num_workers=args.io_workers)
        return (images, vid_h, vid_w, first, gts)

    t_all = time.perf_counter()
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    writer_pool = ThreadPoolExecutor(max_workers=2)
    write_futs = []

    try:
        next_fut = prefetch_pool.submit(_prefetch_segment, pending_items[0][0]) if pending_items else None
        for idx_p, (s, todo) in enumerate(pending_items):
            st = s["seq_tag"]
            t_wait = time.perf_counter()
            loaded = next_fut.result()
            dt_wait = time.perf_counter() - t_wait

            if idx_p + 1 < len(pending_items):
                next_fut = prefetch_pool.submit(_prefetch_segment, pending_items[idx_p + 1][0])
            else:
                next_fut = None

            if loaded is None:
                continue
            images, vid_h, vid_w, first, gts = loaded
            n_f = len(images)

            t0 = time.perf_counter()
            keep_gpu = (n_f <= args.gpu_cache_max_frames)
            feats_cached = engine.extract_features_batch_gpu(images, batch_size=args.batch_size, keep_on_gpu=keep_gpu)
            del images
            dt_bb = time.perf_counter() - t0

            msg_parts = []
            for m in todo:
                tm = time.perf_counter()
                preds_gt, per_cls_bits, seq_logs, seq_scores, seq_abs, st_stats = rg.run_one_method_cached(
                    engine, s, feats_cached, vid_h, vid_w, first, gts, cfgs[m]
                )
                ev_tmp = FastExactEvaluator(is_ev18=False)
                ms = ev_tmp.add_sequence(s["dataset_id"], st, sorted(first.keys()), preds_gt, gts)
                n_fp = sum(1 for r in seq_abs if r[3] and not r[5])
                n_vis = sum(1 for r in seq_abs if r[3] and r[5])
                pv = {"seq_tag": st, "dataset_id": s["dataset_id"], "classes": sorted(first.keys()),
                      "n_frames": n_f, "n_gt": len(gts), "false_presence": n_fp, "visible_errors": n_vis,
                      **ms, **st_stats}
                write_futs.append(writer_pool.submit(
                    rg._save_clip_outputs, args.out_root, m, st, s["frame_ids"], vid_h, vid_w,
                    preds_gt, per_cls_bits, seq_logs, seq_scores, seq_abs, pv,
                ))
                # For sealed test runs, suppress per-segment FP/Vis readout in stdout!
                if args.split == "test":
                    msg_parts.append(f"{m}:SEALED({time.perf_counter()-tm:.1f}s)")
                else:
                    msg_parts.append(f"{m}:FP={n_fp}/Vis={n_vis}({time.perf_counter()-tm:.1f}s)")

            del feats_cached
            torch.cuda.empty_cache()
            write_futs = [f for f in write_futs if not f.done()]
            vram_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
            print(f"  [S{args.shard_idx} {idx_p+1}/{len(pending_items)}] {st:14s} ({n_f:3d}f,{len(gts):2d}gt): "
                  f"io={dt_wait:.1f}s bb={dt_bb:.1f}s peak={vram_gb:.1f}G | " + " ".join(msg_parts), flush=True)
    finally:
        prefetch_pool.shutdown(wait=True)
        for f in write_futs:
            f.result()
        writer_pool.shutdown(wait=True)

    print(f"[CT20-F2-SHARD{args.shard_idx}-DONE] Elapsed {(time.perf_counter()-t_all)/60:.1f} min", flush=True)

    if not args.skip_finalize and args.num_shards == 1:
        rg.finalize_all_methods(seqs, method_names, args.out_root, f"ct20_{args.split}")


if __name__ == "__main__":
    main()
