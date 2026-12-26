#!/usr/bin/env python3
"""Batch 24 (Pre-registered SASVi Control, IJCARS 2025, arXiv:2502.09653):
Runs BOTH faithful SASVi trigger variants sharing backbone features once per sequence:
  1. variant="paper" (Paper Algorithm 1, per-class mismatch trigger, n_t = 4):
       - Initialize SAM3 at t=0 with O(0).
       - Track forward frame-by-frame with native SAM3 memory (select_slots_sam3_p1).
       - Maintain per-class consecutive mismatch count: (c in O(t)) != (c in active_set).
       - As soon as ANY class c reaches n_t = 4 consecutive mismatch frames, backtrack to the
         first frame s = t - n_t + 1 of that 4-frame streak, clear SAM3 memory completely,
         re-prompt SAM3 at s with the full Overseer segmentation O(s) (or empty -> no tracking),
         reset all mismatch counters, and re-propagate forward from s + 1.
  2. variant="code" (Official MECLabTUDA/SASVi commit ba87d222):
       - Initialize SAM3 at t=0 with O(0); old = O(0); last_reprompt_t = 0.
       - For each t = 1..T-1:
           (1) Periodic refresh: if t - last_reprompt_t >= (25 if first else 24), clear SAM3
               memory and re-prompt at t with O(t) & old (new = empty).
           (2) Otherwise check new = (O(t) - old) & O(t+1) & O(t+2) & O(t+3) (empty if t+3 >= T).
               If new is non-empty, clear SAM3 memory and re-prompt at t with O(t) & (old | new).
               Else run normal native SAM3 propagation at t.
           (3) Update old = (old & O(t)) | new.
         Leaving classes do NOT trigger re-prompting by themselves; empty prompt stops tracking.

Common protocol:
  - Overseer: pre-trained frozen-FPN DenseFPNHead weights reused directly (ZERO retraining):
      * k=1 ("k1", 3 paired draws from surgery_draws.json 07dcc445): verified eqstep k1 weights.
      * all ("all", 1 draw): verified full-LOVO 25ep weights.
  - Overseer runs on EVERY video frame t = 0..T-1; O(t) uses FALSE_ALARM_SHARE = 0.001.
  - ZERO ground-truth prompts anywhere.
  - Exact P1 scoring (BA, FWR vs sam3_p1 PNGs, FP, Vis, ChIoU excluding fi=0) + Full BA + PNGs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, FrozenSet, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_batch_a_mem_baselines import eval_presence_ba_exact
from run_batch_b_bidir_twopath import (
    _atomic_write_text,
    _load_dense_head_ckpt,
    load_full_and_eval_dev,
    run_dense_head_on_feats,
    surgery_id,
)
from run_fewshot_p1_5sets import DRAWS_DS_MAP, _summarize_draws
from run_p1_dev import FALSE_ALARM_SHARE, first_appearances, select_slots_sam3_p1


def resolve_overseer_ckpt(
    dn: str,
    op: str,
    level: str,
    draw_id: str,
    expected_sel_ops: List[str],
    eqstep_k1_g0: Path,
    eqstep_k1_g1: Path,
    all_4sets_root: Path,
    all_ct20_root: Path,
) -> Path:
    """Locate and verify exact pre-trained DenseFPNHead checkpoint (strict single match)."""
    if level == "k1":
        wdir = (eqstep_k1_g0 if dn in ("grasp_train", "ct20_train") else eqstep_k1_g1) / "weights" / dn
        matches = sorted(wdir.glob(f"{dn}__{op}__k1_k1__draw{draw_id}__seed0__ep*__upd*.pt"))
    elif level == "all":
        wdir = (all_ct20_root if dn == "ct20_train" else all_4sets_root) / "weights" / dn
        matches = sorted(wdir.glob(f"{dn}__{op}__all_k*__draw0__seed0__ep25.pt"))
    else:
        raise ValueError(f"Unsupported level: {level}")

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 checkpoint for ({dn}, {op}, {level}, draw{draw_id}) in {wdir}, found {len(matches)}: {matches}"
        )
    ckpt_p = matches[0]
    ckpt_meta = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    assert ckpt_meta["dataset"] == dn, f"Dataset mismatch in {ckpt_p}"
    assert ckpt_meta["heldout_op"] == op, f"Heldout op mismatch in {ckpt_p}"
    assert op not in ckpt_meta["sel_ops"], f"Leakage in {ckpt_p}"
    if level == "k1":
        assert list(ckpt_meta["sel_ops"]) == list(expected_sel_ops), (
            f"sel_ops mismatch in {ckpt_p}: {ckpt_meta['sel_ops']} != {expected_sel_ops}"
        )
    else:
        assert sorted(ckpt_meta["sel_ops"]) == sorted(expected_sel_ops), f"all sel_ops mismatch in {ckpt_p}"
    return ckpt_p


def load_sam3_p1_ref_for_seqs(
    dn: str,
    eval_seqs: List[Dict],
    num_fg: int,
    batch_b_root: Path,
    batch_b_ct20_root: Path,
) -> Tuple[List[Tuple], List[Tuple], Dict[str, Dict[int, Tuple[int, np.ndarray]]], Dict[str, Dict[int, np.ndarray]]]:
    """Load exact sam3_p1 P1/Full baseline rows and GT masks from disk."""
    root = batch_b_ct20_root if dn == "ct20_train" else batch_b_root
    sam3_pred_root = root / dn / "sam3_p1" / "preds"
    if not sam3_pred_root.is_dir():
        raise FileNotFoundError(f"Missing sam3_p1 preds dir: {sam3_pred_root}")

    all_cids = list(range(1, num_fg + 1))
    base_p1_rows: List[Tuple] = []
    base_full_rows: List[Tuple] = []
    gt_first_by_seq: Dict[str, Dict[int, Tuple[int, np.ndarray]]] = {}
    gts_by_seq: Dict[str, Dict[int, np.ndarray]] = {}

    for seq in eval_seqs:
        tag = seq["seq_tag"]
        img0 = cv2.imread(seq["frame_files"][0])
        H, W = img0.shape[:2]
        gt_first = first_appearances(seq, H, W)
        gt_first_by_seq[tag] = gt_first
        gts = {
            int(li): seq["gt"](fid, H, W)
            for li, fid in enumerate(seq["frame_ids"])
            if seq["gt"](fid, H, W) is not None
        }
        gts_by_seq[tag] = gts
        if not gt_first:
            continue
        area_thr = FALSE_ALARM_SHARE * H * W
        fids = seq["frame_ids"]
        for fi in sorted(gts.keys()):
            fid = int(fids[fi])
            p_png = sam3_pred_root / tag / f"{fid:05d}.png"
            if not p_png.is_file():
                raise FileNotFoundError(f"Missing sam3_p1 PNG: {p_png}")
            lbl = cv2.imread(str(p_png), cv2.IMREAD_UNCHANGED)
            gt = gts[fi]
            for c, (start_li, _) in gt_first.items():
                if start_li >= fi:
                    continue
                p_m, g_m = (lbl == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                base_p1_rows.append((tag, fid, int(c), bool(err), shown, present))
            for c in all_cids:
                p_m, g_m = (lbl == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                base_full_rows.append((tag, fid, int(c), bool(err), shown, present))

    return base_p1_rows, base_full_rows, gt_first_by_seq, gts_by_seq


@torch.inference_mode()
def run_sasvi_sequence(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cached: List[FrameFeatures],
    am_all: List[np.ndarray],
    overseer_sets: List[FrozenSet[int]],
    vid_h: int,
    vid_w: int,
    gt_first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
    num_fg: int,
    variant: str,
    n_t: int = 4,
) -> Tuple[Dict[int, np.ndarray], List[Tuple], List[Tuple], Dict]:
    """Run SASVi ('paper' or 'code') with DenseFPNHead as Overseer and native SAM3."""
    assert variant in ("paper", "code"), f"Unknown SASVi variant: {variant}"
    device = engine.device
    n_frames = len(feats_cached)
    frame_ids = seq["frame_ids"]
    all_cids = list(range(1, num_fg + 1))

    def _get_feat(fi: int) -> FrameFeatures:
        fc = feats_cached[fi]
        if fc.vision_feats[0].device.type == "cuda":
            return fc
        return FrameFeatures(
            frame_idx=fc.frame_idx,
            image=fc.image.to(device, non_blocking=True) if fc.image is not None else None,
            vision_feats=[x.to(device, non_blocking=True) for x in fc.vision_feats],
            vision_pos=[x.to(device, non_blocking=True) for x in fc.vision_pos],
            feat_sizes=fc.feat_sizes,
            pre_mem_map=None,
        )

    cond_entry: Dict[int, MemEntry] = {}
    init_fi_map: Dict[int, int] = {}
    kept_pos: Dict[int, Dict[int, MemEntry]] = {}
    active_set: FrozenSet[int] = frozenset()
    preds_gt: Dict[int, np.ndarray] = {}
    reprompt_events: List[Dict] = []

    def _init_state_at(fi_init: int, cls_set: FrozenSet[int]) -> None:
        nonlocal active_set
        cond_entry.clear()
        init_fi_map.clear()
        kept_pos.clear()
        am_i = am_all[fi_init]
        init_masks: Dict[int, np.ndarray] = {}
        for c in sorted(cls_set):
            m_hw = cv2.resize((am_i == c).astype(np.uint8), (vid_w, vid_h), interpolation=cv2.INTER_NEAREST)
            if m_hw.any():
                init_masks[c] = m_hw
        active_set = frozenset(init_masks.keys())
        for c in active_set:
            kept_pos[c] = {}
        if init_masks:
            enc_ids, enc_entries, _ = engine.encode_init_gt_masks(
                _get_feat(fi_init), init_masks, non_overlap_mem=False
            )
            for idx, c in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi_init
                cond_entry[c] = ent0
                init_fi_map[c] = fi_init
        if fi_init in gts:
            lbl = np.zeros((vid_h, vid_w), dtype=np.uint8)
            for c in sorted(init_masks.keys()):
                lbl[init_masks[c] > 0] = c
            preds_gt[fi_init] = lbl

    def _propagate_frame(fi: int) -> None:
        if active_set:
            active_cids = sorted(active_set)
            cond_all = [[cond_entry[c]] for c in active_cids]
            sp_all, pt_all = [], []
            for c in active_cids:
                sb, pb = select_slots_sam3_p1(kept_pos[c], fi, init_fi_map[c])
                sp_all.append(sb)
                pt_all.append(pb)

            res = engine.decode_step(
                _get_feat(fi), fi, n_frames,
                cond_per_obj=cond_all, spatial_per_obj=sp_all, ptr_per_obj=pt_all,
                multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
            )
            entries = engine.make_entries(fi, res)
            for idx, c in enumerate(active_cids):
                kept_pos[c][fi] = entries[idx]

            if fi in gts:
                up = F.interpolate(res.low_res_masks.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False)
                lbl = np.zeros((vid_h, vid_w), dtype=np.uint8)
                for idx, c in enumerate(active_cids):
                    lbl[(up[idx, 0] > 0.0).cpu().numpy()] = c
                preds_gt[fi] = lbl
        else:
            if fi in gts:
                preds_gt[fi] = np.zeros((vid_h, vid_w), dtype=np.uint8)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    n_decode_steps = 0

    if variant == "paper":
        # Paper Algorithm 1: per-class mismatch persisted for n_t=4 consecutive frames
        _init_state_at(0, overseer_sets[0])
        diff_len: Dict[int, int] = {c: 0 for c in all_cids}
        fi = 1
        max_steps = 5 * n_frames + 20
        while fi < n_frames:
            n_decode_steps += 1
            assert n_decode_steps <= max_steps, f"SASVi paper loop exceeded bound on {seq['seq_tag']}"
            _propagate_frame(fi)

            o_fi = overseer_sets[fi]
            triggered_cls = []
            for c in all_cids:
                if (c in o_fi) != (c in active_set):
                    diff_len[c] += 1
                    if diff_len[c] >= n_t:
                        triggered_cls.append(c)
                else:
                    diff_len[c] = 0

            if triggered_cls:
                s = fi - n_t + 1
                old_sorted = sorted(active_set)
                _init_state_at(s, overseer_sets[s])
                reprompt_events.append({
                    "reason": "per_class_mismatch",
                    "t_trigger": int(fi),
                    "t_reinit": int(s),
                    "triggered_classes": triggered_cls,
                    "old_set": old_sorted,
                    "new_set": sorted(active_set),
                })
                diff_len = {c: 0 for c in all_cids}
                fi = s + 1
            else:
                fi += 1

    else:
        # Official code (commit ba87d222): periodic 25/24 refresh + 4-frame lookahead new-class trigger
        old_set: FrozenSet[int] = overseer_sets[0]
        _init_state_at(0, old_set)
        last_reprompt_t = 0
        n_reprompts_done = 0

        for fi in range(1, n_frames):
            n_decode_steps += 1
            o_t = overseer_sets[fi]
            period = 25 if n_reprompts_done == 0 else 24

            if (fi - last_reprompt_t) >= period:
                new_set: FrozenSet[int] = frozenset()
                prompt_set = o_t & old_set
                old_sorted = sorted(active_set)
                _init_state_at(fi, prompt_set)
                last_reprompt_t = fi
                n_reprompts_done += 1
                reprompt_events.append({
                    "reason": "periodic",
                    "t_reinit": int(fi),
                    "old_set": old_sorted,
                    "new_set": sorted(active_set),
                })
            else:
                if fi + (n_t - 1) < n_frames:
                    new_set = o_t - old_set
                    for dt in range(1, n_t):
                        new_set = new_set & overseer_sets[fi + dt]
                else:
                    new_set = frozenset()

                if new_set:
                    prompt_set = o_t & (old_set | new_set)
                    old_sorted = sorted(active_set)
                    _init_state_at(fi, prompt_set)
                    last_reprompt_t = fi
                    n_reprompts_done += 1
                    reprompt_events.append({
                        "reason": "new_class",
                        "t_reinit": int(fi),
                        "new_classes": sorted(new_set),
                        "old_set": old_sorted,
                        "new_set": sorted(active_set),
                    })
                else:
                    _propagate_frame(fi)

            old_set = (old_set & o_t) | new_set

    torch.cuda.synchronize(device)
    loop_s = time.perf_counter() - t0

    # Score finalized GT-frame predictions
    p1_rows: List[Tuple] = []
    full_rows: List[Tuple] = []
    area_thr = FALSE_ALARM_SHARE * vid_h * vid_w
    for gfi in sorted(gts.keys()):
        fid = int(frame_ids[gfi])
        lbl = preds_gt[gfi]
        gt = gts[gfi]
        for c, (start_li, _) in gt_first.items():
            if start_li >= gfi:
                continue
            p_m, g_m = (lbl == c), (gt == c)
            shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
            err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
            p1_rows.append((seq["seq_tag"], fid, int(c), bool(err), shown, present))
        for c in all_cids:
            p_m, g_m = (lbl == c), (gt == c)
            shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
            err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
            full_rows.append((seq["seq_tag"], fid, int(c), bool(err), shown, present))

    stats = {
        "n_frames": int(n_frames),
        "n_decode_steps": int(n_decode_steps),
        "n_reprompts": len(reprompt_events),
        "reprompt_events": reprompt_events,
        "loop_s": float(loop_s),
    }
    return preds_gt, p1_rows, full_rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cholec_dev,ev17_train,sarrarp_dev,grasp_train,ct20_train")
    ap.add_argument("--variants", default="paper,code", help="Comma-separated subset of paper,code")
    ap.add_argument("--levels", default="k1,all", help="Comma-separated subset of k1,all")
    ap.add_argument("--n-t", type=int, default=4)
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--draws-json", default="/workspace/initexp/controls/surgery_draws.json")
    ap.add_argument("--batch-b-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b")
    ap.add_argument("--batch-b-ct20-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b_ct20")
    ap.add_argument("--eqstep-k1-g0", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/fewshot_p1_eqstep_k1_g0")
    ap.add_argument("--eqstep-k1-g1", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/fewshot_p1_eqstep_k1_g1")
    ap.add_argument("--all-4sets-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/fewshot_p1_4sets")
    ap.add_argument("--all-ct20-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/fewshot_p1_ct20")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--io-workers", type=int, default=2)
    args = ap.parse_args()

    draws_p = Path(args.draws_json)
    draws_raw = draws_p.read_bytes()
    draws_md5 = hashlib.md5(draws_raw).hexdigest()
    draws_all = json.loads(draws_raw.decode("utf-8"))
    print(f"[SASVi] Loaded {draws_p} (md5={draws_md5}), variants={args.variants}, n_t={args.n_t}", flush=True)

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    req_variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    req_levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    for v in req_variants:
        assert v in ("paper", "code"), f"Unsupported variant {v}"
    for lv in req_levels:
        assert lv in ("k1", "all"), f"Unsupported level {lv}"

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    summary_all: Dict[str, Dict] = {
        "_meta": {
            "method": "sasvi_dual_variant_paper_and_code_ba87d222",
            "variants": req_variants,
            "n_t": int(args.n_t),
            "overseer_presence_thr": float(FALSE_ALARM_SHARE),
            "draws_json": str(draws_p),
            "draws_md5": draws_md5,
            "levels": req_levels,
            "zero_gt_prompts": True,
        }
    }
    t_all = time.perf_counter()

    for dn in ds_list:
        print(f"\n==================== SASVi ({args.variants}, n_t={args.n_t}): {dn} ====================", flush=True)
        ds_draws = draws_all[DRAWS_DS_MAP[dn]]
        full_seqs, eval_seqs, num_fg = load_full_and_eval_dev(dn)
        all_ops = sorted({surgery_id(dn, s["seq_tag"]) for s in full_seqs})
        eval_ops = sorted({surgery_id(dn, s["seq_tag"]) for s in eval_seqs})
        max_avail = len(all_ops) - 1
        all_cids = list(range(1, num_fg + 1))
        min_px_144 = FALSE_ALARM_SHARE * 144.0 * 144.0

        base_p1_rows, base_full_rows, gt_first_by_seq, gts_by_seq = load_sam3_p1_ref_for_seqs(
            dn, eval_seqs, num_fg, Path(args.batch_b_root), Path(args.batch_b_ct20_root)
        )
        base_p1_m = eval_presence_ba_exact(base_p1_rows, base_p1_rows)
        print(f"  [SAM3-P1 REF {dn}] P1_BA={base_p1_m['ba']:.4f} FP={base_p1_m['false_presence']} Vis={base_p1_m['visible_errors']}", flush=True)

        # Verify ALL overseer checkpoints upfront
        head_passes: List[Tuple[str, str]] = []
        ckpt_map: Dict[Tuple[str, str, str], Path] = {}
        for lv in req_levels:
            k_str = "1" if lv == "k1" else str(max_avail)
            for draw_id in sorted(ds_draws[k_str].keys(), key=int):
                head_passes.append((lv, draw_id))
                for op in eval_ops:
                    exp_sel = list(ds_draws[k_str][draw_id][op])
                    ckpt_map[(lv, draw_id, op)] = resolve_overseer_ckpt(
                        dn, op, lv, draw_id, exp_sel,
                        Path(args.eqstep_k1_g0), Path(args.eqstep_k1_g1),
                        Path(args.all_4sets_root), Path(args.all_ct20_root),
                    )

        full_passes: List[Tuple[str, str, str]] = [
            (var, lv, draw_id) for var in req_variants for (lv, draw_id) in head_passes
        ]
        print(f"  [VERIFIED CKPTS {dn}] {len(ckpt_map)} checkpoints -> {len(full_passes)} (variant,level,draw) passes.", flush=True)

        evs_p1 = {p: FastExactEvaluator(is_ev18=False) for p in full_passes}
        p1_rows_all = {p: [] for p in full_passes}
        full_rows_all = {p: [] for p in full_passes}
        inter_full = {p: {c: 0 for c in all_cids} for p in full_passes}
        union_full = {p: {c: 0 for c in all_cids} for p in full_passes}
        pass_stats = {
            p: {"n_frames": 0, "n_decode_steps": 0, "n_reprompts": 0, "loop_s": 0.0, "head_s": 0.0, "reprompt_log": {}}
            for p in full_passes
        }

        for si, seq in enumerate(eval_seqs):
            tag = seq["seq_tag"]
            op = surgery_id(dn, tag)
            gt_first = gt_first_by_seq[tag]
            gts = gts_by_seq[tag]
            if not gt_first:
                continue
            gts_no0 = {fi: m for fi, m in gts.items() if fi > 0}
            fids = seq["frame_ids"]

            # Load any already-cached (variant, level, draw) passes for this sequence
            need_by_head: Dict[Tuple[str, str], List[str]] = {}
            for var, lv, draw_id in full_passes:
                p = (var, lv, draw_id)
                run_dir = out_root / dn / f"sasvi_{var}_{lv}_draw{draw_id}"
                c_json = run_dir / "seq_cache" / f"{tag}.json"
                pdir = run_dir / "preds" / tag
                if c_json.is_file() and all((pdir / f"{int(fids[fi]):05d}.png").is_file() for fi in gts):
                    rec = json.loads(c_json.read_text())
                    preds_gt = {
                        fi: cv2.imread(str(pdir / f"{int(fids[fi]):05d}.png"), cv2.IMREAD_UNCHANGED)
                        for fi in gts
                    }
                    preds_no0 = {fi: preds_gt[fi] for fi in gts_no0}
                    evs_p1[p].add_sequence(seq["dataset_id"], tag, sorted(gt_first.keys()), preds_no0, gts_no0)
                    p1_rows_all[p].extend([tuple(r) for r in rec["p1r"]])
                    full_rows_all[p].extend([tuple(r) for r in rec["flr"]])
                    for fi, lbl in preds_gt.items():
                        gt = gts[fi]
                        for c in all_cids:
                            p_m, g_m = (lbl == c), (gt == c)
                            inter_full[p][c] += int((p_m & g_m).sum())
                            union_full[p][c] += int((p_m | g_m).sum())
                    pass_stats[p]["n_frames"] += int(rec["n_frames"])
                    pass_stats[p]["n_decode_steps"] += int(rec["n_decode_steps"])
                    pass_stats[p]["n_reprompts"] += int(rec["n_reprompts"])
                    pass_stats[p]["loop_s"] += float(rec["loop_s"])
                    pass_stats[p]["head_s"] += float(rec["head_s"])
                    pass_stats[p]["reprompt_log"][tag] = rec["reprompt_events"]
                else:
                    need_by_head.setdefault((lv, draw_id), []).append(var)

            if not need_by_head:
                continue

            images, vid_h, vid_w = engine.load_video_tensors_fast(seq["frame_files"], num_workers=args.io_workers)
            keep_gpu = (len(images) <= 750)
            feats = engine.extract_features_batch_gpu(images, batch_size=args.batch_size, keep_on_gpu=keep_gpu)
            del images

            for (lv, draw_id), vars_needed in need_by_head.items():
                head, _ = _load_dense_head_ckpt(ckpt_map[(lv, draw_id, op)], args.device)
                probs_144, head_s = run_dense_head_on_feats(head, feats, args.device)
                del head

                # Precompute Overseer argmax & O(t) ONCE, shared across paper & code variants!
                am_all: List[np.ndarray] = []
                overseer_sets: List[FrozenSet[int]] = []
                for fi_o in range(len(probs_144)):
                    am = probs_144[fi_o].astype(np.float32).argmax(axis=0).astype(np.uint8)
                    am_all.append(am)
                    overseer_sets.append(frozenset(c for c in all_cids if float((am == c).sum()) > min_px_144))
                del probs_144

                for var in vars_needed:
                    p = (var, lv, draw_id)
                    preds_gt, p1r, flr, st = run_sasvi_sequence(
                        engine, seq, feats, am_all, overseer_sets, vid_h, vid_w,
                        gt_first, gts, num_fg, variant=var, n_t=args.n_t,
                    )

                    run_dir = out_root / dn / f"sasvi_{var}_{lv}_draw{draw_id}"
                    pdir = run_dir / "preds" / tag
                    pdir.mkdir(parents=True, exist_ok=True)
                    for fi_s, lbl in preds_gt.items():
                        cv2.imwrite(str(pdir / f"{int(fids[fi_s]):05d}.png"), lbl)
                    _atomic_write_text(
                        json.dumps({
                            "seq_tag": tag,
                            "variant": var,
                            "head_s": float(head_s),
                            "loop_s": float(st["loop_s"]),
                            "n_frames": int(st["n_frames"]),
                            "n_decode_steps": int(st["n_decode_steps"]),
                            "n_reprompts": int(st["n_reprompts"]),
                            "reprompt_events": st["reprompt_events"],
                            "p1r": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in p1r],
                            "flr": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in flr],
                        }),
                        run_dir / "seq_cache" / f"{tag}.json",
                    )

                    preds_no0 = {fi_s: preds_gt[fi_s] for fi_s in gts_no0}
                    evs_p1[p].add_sequence(seq["dataset_id"], tag, sorted(gt_first.keys()), preds_no0, gts_no0)
                    p1_rows_all[p].extend(p1r)
                    full_rows_all[p].extend(flr)
                    for fi_s, lbl in preds_gt.items():
                        gt = gts[fi_s]
                        for c in all_cids:
                            p_m, g_m = (lbl == c), (gt == c)
                            inter_full[p][c] += int((p_m & g_m).sum())
                            union_full[p][c] += int((p_m | g_m).sum())
                    pass_stats[p]["n_frames"] += int(st["n_frames"])
                    pass_stats[p]["n_decode_steps"] += int(st["n_decode_steps"])
                    pass_stats[p]["n_reprompts"] += int(st["n_reprompts"])
                    pass_stats[p]["loop_s"] += float(st["loop_s"])
                    pass_stats[p]["head_s"] += float(head_s)
                    pass_stats[p]["reprompt_log"][tag] = st["reprompt_events"]

                del am_all, overseer_sets

            del feats
            torch.cuda.empty_cache()
            if (si + 1) % 5 == 0 or (si + 1) == len(eval_seqs):
                print(f"  [SASVi {dn} {si+1}/{len(eval_seqs)}] {tag} SAVED | elapsed {(time.perf_counter()-t_all)/60:.1f} min", flush=True)

        ds_out: Dict[str, Dict] = {"sam3_p1_ref": base_p1_m, "variants": {}}
        for var in req_variants:
            ds_out["variants"][var] = {}
            for lv in req_levels:
                k_str = "1" if lv == "k1" else str(max_avail)
                draw_results: Dict[str, Dict] = {}
                for draw_id in sorted(ds_draws[k_str].keys(), key=int):
                    p = (var, lv, draw_id)
                    ev_ov = evs_p1[p].compute()
                    p1_m = eval_presence_ba_exact(base_p1_rows, p1_rows_all[p])
                    full_m = eval_presence_ba_exact(base_full_rows, full_rows_all[p])
                    mc_ious = [100.0 * inter_full[p][c] / union_full[p][c] for c in all_cids if union_full[p][c] > 0]
                    ps = pass_stats[p]
                    nf = max(ps["n_frames"], 1)
                    d_info = {
                        "variant": var,
                        "n_train_ops": int(k_str),
                        "draw_id": str(draw_id),
                        "p1_ba": p1_m["ba"],
                        "p1_fwr_pct": p1_m["fwr_pct"],
                        "p1_fp": p1_m["false_presence"],
                        "p1_vis_err": p1_m["visible_errors"],
                        "ciou_cls_gt_no0": ev_ov.get("ciou_cls_gt"),
                        "mciou_star_no0": ev_ov.get("mciou_instantiable"),
                        "full_ba": full_m["ba"],
                        "full_mc_iou_orig_res": round(float(np.mean(mc_ious)), 2) if mc_ious else None,
                        "n_frames": ps["n_frames"],
                        "n_decode_steps": ps["n_decode_steps"],
                        "n_reprompts": ps["n_reprompts"],
                        "reprompts_per_100f": round(100.0 * ps["n_reprompts"] / nf, 3),
                        "head_ms_per_frame": round(1000.0 * ps["head_s"] / nf, 3),
                        "loop_ms_per_frame": round(1000.0 * ps["loop_s"] / nf, 3),
                    }
                    draw_results[str(draw_id)] = d_info
                    run_dir = out_root / dn / f"sasvi_{var}_{lv}_draw{draw_id}"
                    _atomic_write_text(
                        json.dumps({"overall": ev_ov, "p1_exact": p1_m, "full_exact": full_m, "summary": d_info}, indent=2),
                        run_dir / "metrics.json",
                    )
                    _atomic_write_text(json.dumps(evs_p1[p].per_seq, indent=2), run_dir / "per_video.json")
                    _atomic_write_text(json.dumps(ps["reprompt_log"], indent=2), run_dir / "reprompt_events.json")
                    print(
                        f"  [{dn:12s} | sasvi-{var:5s} {lv:3s} d{draw_id}] P1_BA={p1_m['ba']:.4f} FWR={p1_m['fwr_pct']:5.2f}% "
                        f"ChIoU={ev_ov.get('ciou_cls_gt', 0):5.2f} | FP={p1_m['false_presence']:4d} Vis={p1_m['visible_errors']:4d} "
                        f"| reprompts={ps['n_reprompts']:4d} ({d_info['reprompts_per_100f']:.2f}/100f) "
                        f"loop={d_info['loop_ms_per_frame']:.1f}ms/f",
                        flush=True,
                    )

                agg = _summarize_draws(draw_results)
                agg["n_train_ops"] = int(k_str)
                ds_out["variants"][var][lv] = agg
                m, s = agg["mean"], agg["std"]
                print(
                    f"  >>> [{dn:12s} | sasvi-{var:5s} {lv:3s} MEAN({agg['n_draws']} draws)] "
                    f"P1_BA={m['p1_ba']:.4f}±{s['p1_ba']:.4f} FWR={m['p1_fwr_pct']:.2f}±{s['p1_fwr_pct']:.2f}% "
                    f"ChIoU={m['ciou_cls_gt_no0']:.2f}±{s['ciou_cls_gt_no0']:.2f}",
                    flush=True,
                )

        summary_all[dn] = ds_out
        _atomic_write_text(json.dumps(summary_all, indent=2), out_root / "sasvi_summary.json")

    print(f"\n[SASVi DONE] Elapsed {(time.perf_counter()-t_all)/60:.1f} min -> {out_root / 'sasvi_summary.json'}")


if __name__ == "__main__":
    main()
