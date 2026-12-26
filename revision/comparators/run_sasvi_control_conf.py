#!/usr/bin/env python3
"""Batch 24b (Confidence-Fused SASVi Control, IJCARS 2025, arXiv:2502.09653):
Identical to run_sasvi_control.py (d41cf31e) in Overseer, checkpoints, trigger state machines
('paper' and 'code'), and native SAM3 tracking, EXCEPT in the SAME inference pass it saves BOTH:
  - preds/      : class-ID overwrite (bit-exact match to d41cf31e for cross-check)
  - preds_conf/ : confidence-based fusion matching scripts/sprint3/gate_then_fuse.py:
                  overlap pixels go to highest reliability = 2*sigmoid(obj_score_logit) - 1
                  (reprompt/init frames have reliability = 1.0; ties keep lower class ID).

Supports --variant-map (JSON string or file path mapping dn -> level -> variant) so only the
higher-BA variant per (dataset, level) needs to be run for the fair fused comparison table.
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
from run_p1_dev import FALSE_ALARM_SHARE, select_slots_sam3_p1
from run_sasvi_control import load_sam3_p1_ref_for_seqs, resolve_overseer_ckpt


def fuse_masks_conf(
    active_cids: List[int],
    masks_bool: List[np.ndarray],
    logits: List[float],
    vid_h: int,
    vid_w: int,
) -> np.ndarray:
    """Confidence-based multi-class fusion matching scripts/sprint3/gate_then_fuse.py:
    reliability = 2 / (1 + exp(-logit)) - 1; overlap goes to strictly higher reliability."""
    label = np.zeros((vid_h, vid_w), dtype=np.uint8)
    best = np.full((vid_h, vid_w), -1.0, dtype=np.float32)
    for c, m_bool, logit_v in zip(active_cids, masks_bool, logits):
        rel = float(2.0 / (1.0 + np.exp(-float(logit_v))) - 1.0)
        wins = m_bool & (rel > best)
        label[wins] = c
        best[wins] = rel
    return label


def _score_preds_dict(
    seq_tag: str,
    frame_ids: List[int],
    preds_gt: Dict[int, np.ndarray],
    gt_first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
    all_cids: List[int],
    vid_h: int,
    vid_w: int,
) -> Tuple[List[Tuple], List[Tuple]]:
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
            p1_rows.append((seq_tag, fid, int(c), bool(err), shown, present))
        for c in all_cids:
            p_m, g_m = (lbl == c), (gt == c)
            shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
            err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
            full_rows.append((seq_tag, fid, int(c), bool(err), shown, present))
    return p1_rows, full_rows


@torch.inference_mode()
def run_sasvi_sequence_dual_fuse(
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
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], List[Tuple], List[Tuple], List[Tuple], List[Tuple], Dict]:
    """Run SASVi ('paper' or 'code') and emit BOTH ID-order and confidence-fused label maps."""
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
    preds_id: Dict[int, np.ndarray] = {}
    preds_conf: Dict[int, np.ndarray] = {}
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
            # Reprompt frame: reliability = 1.0 for every prompted class (and argmax masks are disjoint)
            lbl = np.zeros((vid_h, vid_w), dtype=np.uint8)
            for c in sorted(init_masks.keys()):
                lbl[init_masks[c] > 0] = c
            preds_id[fi_init] = lbl
            preds_conf[fi_init] = lbl.copy()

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
                s_logits = res.obj_score_logits.reshape(-1).detach().cpu().tolist()
                masks_bool = [(up[idx, 0] > 0.0).cpu().numpy() for idx in range(len(active_cids))]

                lbl_id = np.zeros((vid_h, vid_w), dtype=np.uint8)
                for c, mb in zip(active_cids, masks_bool):
                    lbl_id[mb] = c
                preds_id[fi] = lbl_id
                preds_conf[fi] = fuse_masks_conf(active_cids, masks_bool, s_logits, vid_h, vid_w)
        else:
            if fi in gts:
                z = np.zeros((vid_h, vid_w), dtype=np.uint8)
                preds_id[fi] = z
                preds_conf[fi] = z.copy()

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    n_decode_steps = 0

    if variant == "paper":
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

    p1_id, fl_id = _score_preds_dict(seq["seq_tag"], frame_ids, preds_id, gt_first, gts, all_cids, vid_h, vid_w)
    p1_cf, fl_cf = _score_preds_dict(seq["seq_tag"], frame_ids, preds_conf, gt_first, gts, all_cids, vid_h, vid_w)

    stats = {
        "n_frames": int(n_frames),
        "n_decode_steps": int(n_decode_steps),
        "n_reprompts": len(reprompt_events),
        "reprompt_events": reprompt_events,
        "loop_s": float(loop_s),
    }
    return preds_id, preds_conf, p1_id, fl_id, p1_cf, fl_cf, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cholec_dev,ev17_train,sarrarp_dev,grasp_train,ct20_train")
    ap.add_argument("--variants", default="paper,code", help="Used if --variant-map is not provided")
    ap.add_argument(
        "--variant-map",
        default="",
        help='Optional JSON string or file path: {"cholec_dev": {"k1": "paper", "all": "code"}, ...}',
    )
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

    variant_map = None
    if args.variant_map:
        vm_p = Path(args.variant_map)
        variant_map = json.loads(vm_p.read_text()) if vm_p.is_file() else json.loads(args.variant_map)

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    req_variants_default = [x.strip() for x in args.variants.split(",") if x.strip()]
    req_levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    for lv in req_levels:
        assert lv in ("k1", "all"), f"Unsupported level {lv}"

    print(f"[SASVi-CONF] Loaded {draws_p} (md5={draws_md5}), n_t={args.n_t}, variant_map={variant_map}", flush=True)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    summary_all: Dict[str, Dict] = {
        "_meta": {
            "method": "sasvi_dual_fuse_id_and_conf_2sig_minus_1",
            "reprompt_reliability": 1.0,
            "n_t": int(args.n_t),
            "overseer_presence_thr": float(FALSE_ALARM_SHARE),
            "draws_json": str(draws_p),
            "draws_md5": draws_md5,
            "levels": req_levels,
            "variant_map": variant_map,
            "zero_gt_prompts": True,
        }
    }
    t_all = time.perf_counter()

    for dn in ds_list:
        print(f"\n==================== SASVi-CONF (n_t={args.n_t}): {dn} ====================", flush=True)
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

        # Build exact (variant, level, draw_id) passes for this dataset
        full_passes: List[Tuple[str, str, str]] = []
        ckpt_map: Dict[Tuple[str, str, str], Path] = {}
        for lv in req_levels:
            k_str = "1" if lv == "k1" else str(max_avail)
            if variant_map is not None:
                v_spec = variant_map[dn][lv]
                vars_for_lv = [v_spec] if isinstance(v_spec, str) else list(v_spec)
            else:
                vars_for_lv = req_variants_default
            for var in vars_for_lv:
                assert var in ("paper", "code"), f"Invalid variant {var}"
            for draw_id in sorted(ds_draws[k_str].keys(), key=int):
                for op in eval_ops:
                    if (lv, draw_id, op) not in ckpt_map:
                        exp_sel = list(ds_draws[k_str][draw_id][op])
                        ckpt_map[(lv, draw_id, op)] = resolve_overseer_ckpt(
                            dn, op, lv, draw_id, exp_sel,
                            Path(args.eqstep_k1_g0), Path(args.eqstep_k1_g1),
                            Path(args.all_4sets_root), Path(args.all_ct20_root),
                        )
                for var in vars_for_lv:
                    full_passes.append((var, lv, draw_id))

        print(f"  [VERIFIED CKPTS {dn}] {len(ckpt_map)} ckpts -> {len(full_passes)} passes: {sorted({(v, l) for v, l, _ in full_passes})}", flush=True)

        evs_id = {p: FastExactEvaluator(is_ev18=False) for p in full_passes}
        evs_cf = {p: FastExactEvaluator(is_ev18=False) for p in full_passes}
        p1_id_all = {p: [] for p in full_passes}
        fl_id_all = {p: [] for p in full_passes}
        p1_cf_all = {p: [] for p in full_passes}
        fl_cf_all = {p: [] for p in full_passes}
        inter_id = {p: {c: 0 for c in all_cids} for p in full_passes}
        union_id = {p: {c: 0 for c in all_cids} for p in full_passes}
        inter_cf = {p: {c: 0 for c in all_cids} for p in full_passes}
        union_cf = {p: {c: 0 for c in all_cids} for p in full_passes}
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

            need_by_head: Dict[Tuple[str, str], List[str]] = {}
            for var, lv, draw_id in full_passes:
                p = (var, lv, draw_id)
                run_dir = out_root / dn / f"sasvi_{var}_{lv}_draw{draw_id}"
                c_json = run_dir / "seq_cache" / f"{tag}.json"
                pdir_id = run_dir / "preds" / tag
                pdir_cf = run_dir / "preds_conf" / tag
                if (
                    c_json.is_file()
                    and all((pdir_id / f"{int(fids[fi]):05d}.png").is_file() for fi in gts)
                    and all((pdir_cf / f"{int(fids[fi]):05d}.png").is_file() for fi in gts)
                ):
                    rec = json.loads(c_json.read_text())
                    pr_id = {fi: cv2.imread(str(pdir_id / f"{int(fids[fi]):05d}.png"), cv2.IMREAD_UNCHANGED) for fi in gts}
                    pr_cf = {fi: cv2.imread(str(pdir_cf / f"{int(fids[fi]):05d}.png"), cv2.IMREAD_UNCHANGED) for fi in gts}
                    evs_id[p].add_sequence(seq["dataset_id"], tag, sorted(gt_first.keys()), {fi: pr_id[fi] for fi in gts_no0}, gts_no0)
                    evs_cf[p].add_sequence(seq["dataset_id"], tag, sorted(gt_first.keys()), {fi: pr_cf[fi] for fi in gts_no0}, gts_no0)
                    p1_id_all[p].extend([tuple(r) for r in rec["p1r_id"]])
                    fl_id_all[p].extend([tuple(r) for r in rec["flr_id"]])
                    p1_cf_all[p].extend([tuple(r) for r in rec["p1r_conf"]])
                    fl_cf_all[p].extend([tuple(r) for r in rec["flr_conf"]])
                    for fi in gts:
                        gt = gts[fi]
                        for c in all_cids:
                            g_m = (gt == c)
                            pm_i, pm_c = (pr_id[fi] == c), (pr_cf[fi] == c)
                            inter_id[p][c] += int((pm_i & g_m).sum())
                            union_id[p][c] += int((pm_i | g_m).sum())
                            inter_cf[p][c] += int((pm_c & g_m).sum())
                            union_cf[p][c] += int((pm_c | g_m).sum())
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

                am_all: List[np.ndarray] = []
                overseer_sets: List[FrozenSet[int]] = []
                for fi_o in range(len(probs_144)):
                    am = probs_144[fi_o].astype(np.float32).argmax(axis=0).astype(np.uint8)
                    am_all.append(am)
                    overseer_sets.append(frozenset(c for c in all_cids if float((am == c).sum()) > min_px_144))
                del probs_144

                for var in vars_needed:
                    p = (var, lv, draw_id)
                    pr_id, pr_cf, p1_i, fl_i, p1_c, fl_c, st = run_sasvi_sequence_dual_fuse(
                        engine, seq, feats, am_all, overseer_sets, vid_h, vid_w,
                        gt_first, gts, num_fg, variant=var, n_t=args.n_t,
                    )

                    run_dir = out_root / dn / f"sasvi_{var}_{lv}_draw{draw_id}"
                    pdir_id = run_dir / "preds" / tag
                    pdir_cf = run_dir / "preds_conf" / tag
                    pdir_id.mkdir(parents=True, exist_ok=True)
                    pdir_cf.mkdir(parents=True, exist_ok=True)
                    for fi_s in gts:
                        fname = f"{int(fids[fi_s]):05d}.png"
                        cv2.imwrite(str(pdir_id / fname), pr_id[fi_s])
                        cv2.imwrite(str(pdir_cf / fname), pr_cf[fi_s])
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
                            "p1r_id": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in p1_i],
                            "flr_id": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in fl_i],
                            "p1r_conf": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in p1_c],
                            "flr_conf": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in fl_c],
                        }),
                        run_dir / "seq_cache" / f"{tag}.json",
                    )

                    evs_id[p].add_sequence(seq["dataset_id"], tag, sorted(gt_first.keys()), {fi_s: pr_id[fi_s] for fi_s in gts_no0}, gts_no0)
                    evs_cf[p].add_sequence(seq["dataset_id"], tag, sorted(gt_first.keys()), {fi_s: pr_cf[fi_s] for fi_s in gts_no0}, gts_no0)
                    p1_id_all[p].extend(p1_i)
                    fl_id_all[p].extend(fl_i)
                    p1_cf_all[p].extend(p1_c)
                    fl_cf_all[p].extend(fl_c)
                    for fi_s in gts:
                        gt = gts[fi_s]
                        for c in all_cids:
                            g_m = (gt == c)
                            pm_i, pm_c = (pr_id[fi_s] == c), (pr_cf[fi_s] == c)
                            inter_id[p][c] += int((pm_i & g_m).sum())
                            union_id[p][c] += int((pm_i | g_m).sum())
                            inter_cf[p][c] += int((pm_c & g_m).sum())
                            union_cf[p][c] += int((pm_c | g_m).sum())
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
                print(f"  [SASVi-CONF {dn} {si+1}/{len(eval_seqs)}] {tag} SAVED | elapsed {(time.perf_counter()-t_all)/60:.1f} min", flush=True)

        ds_out: Dict[str, Dict] = {"sam3_p1_ref": base_p1_m, "results": {}}
        grouped_vl = sorted({(v, lv) for v, lv, _ in full_passes})
        for var, lv in grouped_vl:
            k_str = "1" if lv == "k1" else str(max_avail)
            draws_id: Dict[str, Dict] = {}
            draws_cf: Dict[str, Dict] = {}
            for draw_id in sorted(ds_draws[k_str].keys(), key=int):
                p = (var, lv, draw_id)
                ps = pass_stats[p]
                nf = max(ps["n_frames"], 1)
                for mode, ev_obj, p1r, flr, inter_d, union_d, target_dict, m_fname in [
                    ("id_order", evs_id[p], p1_id_all[p], fl_id_all[p], inter_id[p], union_id[p], draws_id, "metrics.json"),
                    ("conf_fused", evs_cf[p], p1_cf_all[p], fl_cf_all[p], inter_cf[p], union_cf[p], draws_cf, "metrics_conf.json"),
                ]:
                    ev_ov = ev_obj.compute()
                    p1_m = eval_presence_ba_exact(base_p1_rows, p1r)
                    full_m = eval_presence_ba_exact(base_full_rows, flr)
                    mc_ious = [100.0 * inter_d[c] / union_d[c] for c in all_cids if union_d[c] > 0]
                    d_info = {
                        "mode": mode,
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
                        "n_reprompts": ps["n_reprompts"],
                        "reprompts_per_100f": round(100.0 * ps["n_reprompts"] / nf, 3),
                        "loop_ms_per_frame": round(1000.0 * ps["loop_s"] / nf, 3),
                    }
                    target_dict[str(draw_id)] = d_info
                    run_dir = out_root / dn / f"sasvi_{var}_{lv}_draw{draw_id}"
                    _atomic_write_text(
                        json.dumps({"overall": ev_ov, "p1_exact": p1_m, "full_exact": full_m, "summary": d_info}, indent=2),
                        run_dir / m_fname,
                    )
                di, dc = draws_id[str(draw_id)], draws_cf[str(draw_id)]
                print(
                    f"  [{dn:12s} | sasvi-{var:5s} {lv:3s} d{draw_id}] "
                    f"ID={di['p1_ba']:.4f}/{di['ciou_cls_gt_no0']:5.2f} -> "
                    f"CONF={dc['p1_ba']:.4f}/{dc['ciou_cls_gt_no0']:5.2f} (FWR={dc['p1_fwr_pct']:5.2f}%)",
                    flush=True,
                )

            agg_id = _summarize_draws(draws_id)
            agg_cf = _summarize_draws(draws_cf)
            ds_out["results"][f"{var}_{lv}"] = {"id_order": agg_id, "conf_fused": agg_cf}
            mi, mc = agg_id["mean"], agg_cf["mean"]
            print(
                f"  >>> [{dn:12s} | sasvi-{var:5s} {lv:3s} MEAN] "
                f"ID={mi['p1_ba']:.4f}/{mi['ciou_cls_gt_no0']:.2f} -> "
                f"CONF={mc['p1_ba']:.4f}/{mc['ciou_cls_gt_no0']:.2f} (FWR={mc['p1_fwr_pct']:.2f}%)",
                flush=True,
            )

        summary_all[dn] = ds_out
        _atomic_write_text(json.dumps(summary_all, indent=2), out_root / "sasvi_conf_summary.json")

    print(f"\n[SASVi-CONF DONE] Elapsed {(time.perf_counter()-t_all)/60:.1f} min -> {out_root / 'sasvi_conf_summary.json'}")


if __name__ == "__main__":
    main()
