#!/usr/bin/env python3
"""Turbo single-pass shared-backbone P1 box-prompt runner for CholecTrack20.

Evaluates true multi-instance surgical instrument tracking initialized strictly from
a SINGLE bounding box per intraoperative track on its first visible frame (zero masks!):
  - Prompting-modality generalization (box prompt -> mask propagation -> tight pred bbox)
  - True multi-instance disambiguation (e.g., two simultaneous graspers by track ID)
  - Full-surgery exit & re-entry recovery after trocar withdrawal (>=5s absence)
  - P1 Presence Balanced Accuracy, False Withdrawal Rate, Box IoU, Swap Rate

SAFETY LOCK:
  --split Testing is HARD-BLOCKED unless --confirm-prereg-locked is explicitly passed!
  By default excludes VID01 and VID12 (overlap with CholecSeg8k).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3
from cyclegov_lab import CycleGovConfig, encode_counterfactual_absence, gather_cyclegov_slots
from run_grasp_p1 import (
    FALSE_ALARM_SHARE,
    compute_kappa_fast,
    compute_p1_absent_summary,
    gather_dual_slots,
    resolve_method_cfg,
    select_slots_sam3_p1,
)


def box_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ba - inter
    return float(inter / union) if union > 0.0 else 0.0


def mask_to_norm_xyxy(mask_bool: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Convert binary mask [H, W] to normalized [x1, y1, x2, y2] tight bbox."""
    ys, xs = np.nonzero(mask_bool)
    if len(xs) == 0:
        return None
    H, W = mask_bool.shape
    return (
        float(xs.min()) / W,
        float(ys.min()) / H,
        float(xs.max() + 1) / W,
        float(ys.max() + 1) / H,
    )


def load_cholectrack20_sequences(
    data_root: str,
    split: str = "Validation",
    exclude_vids: Set[str] = frozenset({"VID01", "VID12"}),
    track_key: str = "intraoperative_track",
    segment_len: int = 0,
    min_track_frames: int = 2,
) -> List[Dict]:
    """Load CholecTrack20 videos (1fps Frames/ + JSON box annotations).

    Only iterates over frames that exist in BOTH Frames/ and annotations (1fps).
    If segment_len > 0, splits long surgeries into contiguous chunks of segment_len frames.
    """
    split_dir = os.path.join(data_root, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    seqs = []
    for vid in sorted(os.listdir(split_dir)):
        if not vid.startswith("VID") or vid in exclude_vids:
            continue
        vdir = os.path.join(split_dir, vid)
        jpath = os.path.join(vdir, f"{vid}.json")
        fdir = os.path.join(vdir, "Frames")
        if not (os.path.isfile(jpath) and os.path.isdir(fdir)):
            continue
        meta = json.load(open(jpath))
        ann = meta["annotations"]

        # Map available PNGs {frame_id: path}
        png_map = {}
        for fn in os.listdir(fdir):
            if fn.endswith(".png"):
                stem = os.path.splitext(fn)[0]
                if stem.isdigit():
                    png_map[int(stem)] = os.path.join(fdir, fn)

        # Keep annotated frames that have extracted PNGs, sorted chronologically
        valid_fids = sorted(int(k) for k in ann.keys() if int(k) in png_map)
        if not valid_fids:
            continue

        chunks = (
            [valid_fids[k:k + segment_len] for k in range(0, len(valid_fids), segment_len)]
            if segment_len > 0
            else [valid_fids]
        )
        for ci, chunk_fids in enumerate(chunks):
            # Parse per-frame GT boxes {local_idx: {track_id: (x1, y1, x2, y2, inst_cls)}}
            gt_by_li: Dict[int, Dict[int, Tuple[float, float, float, float, int]]] = {}
            track_counts: Dict[int, int] = {}
            for li, fid in enumerate(chunk_fids):
                objs = ann.get(str(fid), [])
                d_li = {}
                for o in objs:
                    tid = int(o[track_key])
                    x, y, w, h = [float(v) for v in o["tool_bbox"]]
                    x1 = max(0.0, min(1.0, x))
                    y1 = max(0.0, min(1.0, y))
                    x2 = max(x1 + 1e-4, min(1.0, x + w))
                    y2 = max(y1 + 1e-4, min(1.0, y + h))
                    d_li[tid] = (x1, y1, x2, y2, int(o["instrument"]))
                    track_counts[tid] = track_counts.get(tid, 0) + 1
                gt_by_li[li] = d_li

            # Filter out single-frame flicker tracks if min_track_frames >= 2
            keep_tids = {t for t, cnt in track_counts.items() if cnt >= min_track_frames}
            if not keep_tids:
                continue
            for li in gt_by_li:
                gt_by_li[li] = {t: v for t, v in gt_by_li[li].items() if t in keep_tids}

            # First appearance per track
            first_app: Dict[int, Tuple[int, Tuple[float, float, float, float], int]] = {}
            for li in range(len(chunk_fids)):
                for tid, (x1, y1, x2, y2, inst) in gt_by_li[li].items():
                    if tid not in first_app:
                        first_app[tid] = (li, (x1, y1, x2, y2), inst)

            if not first_app:
                continue
            tag = f"{vid}_s{ci:02d}" if segment_len > 0 else vid
            seqs.append({
                "seq_tag": tag,
                "vid": vid,
                "frame_ids": chunk_fids,
                "frame_files": [png_map[fid] for fid in chunk_fids],
                "gt_by_li": gt_by_li,
                "first_app": first_app,
            })
    return seqs


@torch.inference_mode()
def run_one_method_ct20(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cached: List[FrameFeatures],
    vid_h: int,
    vid_w: int,
    cfg: CycleGovConfig,
):
    device = engine.device
    frame_ids = seq["frame_ids"]
    gt_by_li = seq["gt_by_li"]
    first_app = seq["first_app"]
    n_frames = len(frame_ids)
    sorted_tids = sorted(first_app.keys())

    starts_at: Dict[int, List[int]] = {}
    for tid, (li0, _, _) in first_app.items():
        starts_at.setdefault(li0, []).append(tid)

    # Precompute re-entry frames per track (present after >=5 consecutive absent frames)
    reentry_frames: Dict[int, Set[int]] = {t: set() for t in sorted_tids}
    for tid in sorted_tids:
        li0 = first_app[tid][0]
        abs_run = 0
        for li in range(li0 + 1, n_frames):
            if tid in gt_by_li[li]:
                if abs_run >= 5:
                    reentry_frames[tid].add(li)
                abs_run = 0
            else:
                abs_run += 1

    def _get_feat(fi: int) -> FrameFeatures:
        fc = feats_cached[fi]
        if fc.vision_feats[0].device == device:
            return fc
        vf = [x.to(device, non_blocking=True) for x in fc.vision_feats]
        vp = [x.to(device, non_blocking=True) for x in fc.vision_pos]
        H_top, W_top = fc.feat_sizes[-1]
        pm = vf[-1].squeeze(1).transpose(0, 1).view(-1, H_top, W_top)
        return FrameFeatures(
            frame_idx=fi, image=fc.image, vision_feats=vf, vision_pos=vp,
            feat_sizes=fc.feat_sizes, pre_mem_map=pm,
        )

    is_cyclemem = cfg.mode == "cyclemem"
    is_cg = cfg.mode == "cyclegov"
    use_bwd = is_cyclemem or is_cg
    max_anc = (
        3 if is_cyclemem
        else (cfg.max_anchors_multi if len(sorted_tids) >= 2 else cfg.max_anchors_single) if is_cg
        else 0
    )

    cond_entry: Dict[int, MemEntry] = {}
    kept_pos: Dict[int, Dict[int, MemEntry]] = {t: {} for t in sorted_tids}
    score_hist: Dict[int, List[float]] = {t: [] for t in sorted_tids}
    abs_slots: Dict[int, List[MemEntry]] = {t: [] for t in sorted_tids}
    cert_anchors: Dict[int, List[Tuple[MemEntry, torch.Tensor, float]]] = {t: [] for t in sorted_tids}

    init_feat_gpu: Dict[int, FrameFeatures] = {}
    init_mask_1008_gpu: Dict[int, torch.Tensor] = {}
    init_self_idx: Dict[int, int] = {}
    obj_proto: Dict[int, torch.Tensor] = {}
    auditable_tid: Dict[int, bool] = {t: True for t in sorted_tids}
    absent_state: Dict[int, bool] = {t: False for t in sorted_tids}
    consec_fail: Dict[int, int] = {t: 0 for t in sorted_tids}

    obj_logs: Dict[str, Dict] = {str(t): {"frames": [], "obj_score_logits": [], "inst": first_app[t][2]} for t in sorted_tids}
    score_rows: List[Dict] = []
    absent_rows: List[Tuple] = []
    pred_boxes_out: Dict[str, Dict[str, List[float]]] = {}

    box_ious_present: List[float] = []
    box_ious_all: List[float] = []
    reentry_ious: List[float] = []
    reentry_hits, reentry_tot = 0, 0
    n_swaps, n_multi_present = 0, 0
    n_evictions = 0

    for fi in range(n_frames):
        fid = int(frame_ids[fi])
        feat_t = _get_feat(fi)
        gt_f = gt_by_li[fi]

        new_tids = sorted(starts_at.get(fi, []))
        new_gt_288_list: List[torch.Tensor] = []
        if new_tids:
            init_boxes = {t: first_app[t][1] for t in new_tids}
            enc_ids, enc_entries, init_m1008, init_low = engine.encode_init_gt_boxes(
                feat_t, init_boxes, non_overlap_mem=False
            )
            for idx, tid in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi
                cond_entry[tid] = ent0
                obj_logs[str(tid)]["frames"].append(int(fi))
                obj_logs[str(tid)]["obj_score_logits"].append(round(float(ent0.obj_score_logit), 3))
                m_288 = (init_low[idx, 0] > 0.0)
                new_gt_288_list.append(m_288)

            if use_bwd:
                protos_new, _ = engine.compute_pre_mem_prototypes(feat_t, init_m1008)
                for idx, tid in enumerate(enc_ids):
                    init_feat_gpu[tid] = feat_t
                    init_mask_1008_gpu[tid] = init_m1008
                    init_self_idx[tid] = idx
                    obj_proto[tid] = protos_new[idx].clone()
                    if is_cg:
                        frac0 = float((init_m1008[idx, 0] > 0.5).float().mean().item())
                        toks0 = frac0 * (72 * 72)
                        s0 = engine.run_slots_caca_batch(feat_t, init_m1008, [(idx, cond_entry[tid])])
                        if toks0 < 10.0 or float(s0["gamma"][0]) < 0.60:
                            auditable_tid[tid] = False

        active_tids = [t for t in sorted_tids if first_app[t][0] < fi]
        if not active_tids:
            continue

        cond_all = [[cond_entry[t]] for t in active_tids]
        sp_all, pt_all = [], []
        used_recent_fids: Dict[int, Set[int]] = {}
        anchor_fids_map: Dict[int, Set[int]] = {}

        for t in active_tids:
            if cfg.mode in ("sam3", "q50"):
                sb, pb = select_slots_sam3_p1(kept_pos[t], fi, first_app[t][0])
            elif cfg.mode == "pods":
                sb, pb = gather_dual_slots(kept_pos[t], abs_slots[t][-1] if abs_slots[t] else None, [], "none", 0, fi)
            elif is_cyclemem:
                sb, pb = gather_dual_slots(kept_pos[t], abs_slots[t][-1] if abs_slots[t] else None, cert_anchors[t], "tpos", 3, fi)
                af = {a_ent.frame_idx for a_ent, _, _ in cert_anchors[t][:3]}
                anchor_fids_map[t] = af
                used_recent_fids[t] = {e.frame_idx for _, e in sb if e.frame_idx not in af}
            else:
                sb, pb = gather_cyclegov_slots(kept_pos[t], abs_slots[t], cert_anchors[t], max_anc)
                af = {a_ent.frame_idx for a_ent, _, _ in cert_anchors[t][:max_anc]}
                anchor_fids_map[t] = af
                used_recent_fids[t] = {e.frame_idx for _, e in sb if e.frame_idx not in af}
            sp_all.append(sb)
            pt_all.append(pb)

        res = engine.decode_step(
            feat_t, fi, n_frames,
            cond_per_obj=cond_all, spatial_per_obj=sp_all, ptr_per_obj=pt_all,
            multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
        )
        entries = engine.make_entries(fi, res)
        out_low_masks = res.low_res_masks.clone()
        res_obj_logits = res.obj_score_logits.clone()
        res_r_obj = res.r_obj.clone()

        if use_bwd and (fi % cfg.audit_cadence == 0):
            redecode_idxs = []
            for idx, t in enumerate(active_tids):
                if not auditable_tid[t] or float(res_obj_logits[idx, 0].item()) <= 0.0:
                    continue
                af = anchor_fids_map[t]
                cap_c = max(1, 6 - len(cert_anchors[t][:max_anc]))
                rec_keys = [k for k in sorted(kept_pos[t].keys()) if k not in af][-cap_c:]
                rec_list = [kept_pos[t][k] for k in rec_keys]
                if not rec_list:
                    continue
                f0_gpu = init_feat_gpu[t]
                gt0_gpu = init_mask_1008_gpu[t]
                sidx = init_self_idx[t]
                alists = [[] for _ in range(gt0_gpu.shape[0])]
                alists[sidx] = rec_list
                bc = engine.run_bank_caca_probe(f0_gpu, gt0_gpu, alists)
                cs_b, cr_b, lb_b, br_b = float(bc["C_self"][sidx]), float(bc["C_rival"][sidx]), float(bc["L_bg"][sidx]), float(bc["bwd_r"][sidx])
                gam_b = br_b * max(0.0, cs_b - cr_b)
                if gam_b < 0.30 or lb_b > 0.55 or cr_b > cs_b + 0.08:
                    sr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, ent) for ent in rec_list])
                    ev_active = False
                    for qi, ent in enumerate(rec_list):
                        if float(sr["gamma"][qi]) < 0.28 or float(sr["L_bg"][qi]) > 0.55 or float(sr["C_rival"][qi]) > float(sr["C_self"][qi]) + 0.05:
                            kept_pos[t].pop(ent.frame_idx, None)
                            n_evictions += 1
                            if ent.frame_idx in used_recent_fids[t]:
                                ev_active = True
                    if ev_active:
                        redecode_idxs.append(idx)

            if redecode_idxs:
                sp_re, pt_re = [], []
                for t in active_tids:
                    if is_cyclemem:
                        sb, pb = gather_dual_slots(kept_pos[t], abs_slots[t][-1] if abs_slots[t] else None, cert_anchors[t], "tpos", 3, fi)
                    else:
                        sb, pb = gather_cyclegov_slots(kept_pos[t], abs_slots[t], cert_anchors[t], max_anc)
                    sp_re.append(sb)
                    pt_re.append(pb)
                res_re = engine.decode_step(
                    feat_t, fi, n_frames,
                    cond_per_obj=cond_all, spatial_per_obj=sp_re, ptr_per_obj=pt_re,
                    multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
                )
                re_ents = engine.make_entries(fi, res_re)
                for idx in redecode_idxs:
                    out_low_masks[idx:idx+1] = res_re.low_res_masks[idx:idx+1]
                    entries[idx] = re_ents[idx]
                    if is_cg:
                        res_obj_logits[idx:idx+1] = res_re.obj_score_logits[idx:idx+1]
                        res_r_obj[idx:idx+1] = res_re.r_obj[idx:idx+1]

        kappa = compute_kappa_fast(out_low_masks, new_gt_288_list)
        s_logits_list = res_obj_logits[:, 0].tolist()
        r_raw_list = res_r_obj.tolist()
        cf_failed_set: Set[int] = set()

        if is_cg and cfg.enable_cycle_admit_gate:
            for idx, t in enumerate(active_tids):
                if not auditable_tid[t]:
                    continue
                s_logit = float(s_logits_list[idx])
                kap_v = float(kappa[idx])
                if s_logit <= 0.0:
                    absent_state[t] = True
                    consec_fail[t] += 1
                    continue
                need_check = (
                    (fi % cfg.audit_cadence == 0)
                    or absent_state[t]
                    or (s_logit < cfg.event_slogit_thr)
                    or (kap_v < cfg.event_kappa_thr)
                )
                if not need_check:
                    consec_fail[t] = 0
                    continue
                f0_gpu = init_feat_gpu[t]
                gt0_gpu = init_mask_1008_gpu[t]
                sidx = init_self_idx[t]
                cr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, entries[idx])])
                gam_c, cs_c, cr_c, lbg_c = float(cr["gamma"][0]), float(cr["C_self"][0]), float(cr["C_rival"][0]), float(cr["L_bg"][0])
                is_hijack = (cr_c > cs_c + cfg.rival_margin_thr) and (kap_v < cfg.withdraw_hijack_kappa or cs_c < 0.25)
                is_bg_hall = (gam_c < cfg.gamma_fail_thr) or (lbg_c > cfg.lbg_fail_thr)
                if is_hijack or is_bg_hall:
                    consec_fail[t] += 1
                    cf_failed_set.add(t)
                else:
                    absent_state[t] = False
                    consec_fail[t] = 0

        # Compute tight normalized boxes directly from 288x288 masks (super fast, ~0.3% pixel error vs 854x480!)
        low_bool = (out_low_masks[:, 0] > 0.0).cpu().numpy()
        pboxes_f: Dict[str, List[float]] = {}

        for idx, t in enumerate(active_tids):
            s_logit = float(s_logits_list[idx])
            r_raw = float(r_raw_list[idx])
            kap_v = float(kappa[idx])

            obj_logs[str(t)]["frames"].append(int(fi))
            obj_logs[str(t)]["obj_score_logits"].append(round(s_logit, 3))

            if cfg.mode == "sam3":
                kept_pos[t][fi] = entries[idx]
            elif cfg.mode == "q50":
                eff_q = r_raw if s_logit > 0.0 else 0.0
                hit_prune = bool(score_hist[t]) and (eff_q < float(np.quantile(score_hist[t], 0.5)))
                score_hist[t].append(eff_q)
                if not hit_prune:
                    kept_pos[t][fi] = entries[idx]
            else:
                r_eff = r_raw * kap_v
                if s_logit > 0.0:
                    if t not in cf_failed_set:
                        admit = True if len(score_hist[t]) == 0 else (r_eff >= float(np.quantile(score_hist[t], 0.5)))
                        score_hist[t].append(r_eff)
                        if admit and r_eff > 0.01:
                            kept_pos[t][fi] = entries[idx]
                            abs_slots[t].clear()
                            if is_cg:
                                absent_state[t] = False
                        if max_anc > 0 and (fi % 4 == 0) and r_raw >= 0.80 and kap_v >= 0.98:
                            f0_gpu = init_feat_gpu[t]
                            gt0_gpu = init_mask_1008_gpu[t]
                            sidx = init_self_idx[t]
                            cr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, entries[idx])])
                            if float(cr["gamma"][0]) >= 0.65 and float(cr["L_bg"][0]) <= 0.18 and float(cr["C_rival"][0]) <= 0.05:
                                cur_bin = out_low_masks[idx, 0] > 0.0
                                C_f, H_f, W_f = feat_t.pre_mem_map.shape
                                m_low = F.interpolate(cur_bin.float()[None, None], size=(H_f, W_f), mode="area")[0, 0].reshape(-1)
                                if m_low.sum() > 1e-4:
                                    p_vec = F.normalize((feat_t.pre_mem_map.float().reshape(C_f, -1) * m_low.unsqueeze(0)).sum(dim=1), dim=0)
                                    ref_vecs = [obj_proto[t]] + [x[1] for x in cert_anchors[t]]
                                    max_sim = max(float(torch.dot(p_vec, rv).item()) for rv in ref_vecs)
                                    sim_to_0 = float(torch.dot(p_vec, obj_proto[t]).item())
                                    if max_sim < 0.94 and sim_to_0 >= 0.45:
                                        anc_ent = copy.copy(entries[idx])
                                        anc_ent.use_temporal_pe = True
                                        anc_ent.is_cond = False
                                        if len(cert_anchors[t]) < max_anc:
                                            cert_anchors[t].append((anc_ent, p_vec, float(cr["gamma"][0])))
                                        else:
                                            sims0 = [float(torch.dot(x[1], obj_proto[t]).item()) for x in cert_anchors[t]]
                                            rep = int(np.argmax(sims0))
                                            if sim_to_0 < sims0[rep]:
                                                cert_anchors[t][rep] = (anc_ent, p_vec, float(cr["gamma"][0]))
                elif s_logit <= cfg.passive_abs_thr:
                    ae = entries[idx]
                    if is_cg:
                        ae._allow_empty = False
                        absent_state[t] = True
                    abs_slots[t].append(ae)
                    if len(abs_slots[t]) > cfg.k_abs_slots:
                        abs_slots[t] = abs_slots[t][-cfg.k_abs_slots:]

            # Evaluate against GT box on frame fi
            mb = low_bool[idx]
            area_frac = float(mb.mean())
            shown = bool(area_frac > FALSE_ALARM_SHARE)
            pbox = mask_to_norm_xyxy(mb) if shown else None
            if pbox is not None:
                pboxes_f[str(t)] = [round(v, 4) for v in pbox]

            present = t in gt_f
            if present:
                gt_box = gt_f[t][:4]
                biou = box_iou_xyxy(pbox, gt_box) if pbox is not None else 0.0
                box_ious_present.append(biou)
                box_ious_all.append(biou)
                err = (biou < 0.50)
                if fi in reentry_frames[t]:
                    reentry_tot += 1
                    reentry_ious.append(biou)
                    if biou >= 0.50:
                        reentry_hits += 1
                # Check multi-instance swap against any rival present GT box
                rivals = [gt_f[rt][:4] for rt in gt_f if rt != t]
                if rivals:
                    n_multi_present += 1
                    if pbox is not None:
                        max_riv = max(box_iou_xyxy(pbox, rb) for rb in rivals)
                        if max_riv >= 0.30 and max_riv > biou + 0.10:
                            n_swaps += 1
            else:
                err = shown
                if shown:
                    box_ious_all.append(0.0)

            absent_rows.append((seq["seq_tag"], fid, int(t), bool(err), shown, present))
            score_rows.append({
                "seq_tag": seq["seq_tag"], "fi": fi, "fid": fid, "track_id": t,
                "inst": first_app[t][2], "init_fi": first_app[t][0],
                "obj_score_logit": round(s_logit, 4), "r_obj": round(r_raw, 4),
                "kappa": round(kap_v, 4), "area_frac": round(area_frac, 5), "present": int(present),
            })

        if pboxes_f:
            pred_boxes_out[str(fid)] = pboxes_f

    ab = compute_p1_absent_summary(absent_rows)
    summary = {
        "seq_tag": seq["seq_tag"],
        "n_frames": n_frames,
        "n_tracks": len(sorted_tids),
        "box_iou_present": round(100.0 * float(np.mean(box_ious_present)), 2) if box_ious_present else 0.0,
        "box_iou_all": round(100.0 * float(np.mean(box_ious_all)), 2) if box_ious_all else 0.0,
        "reentry_tot": reentry_tot,
        "reentry_hit50": reentry_hits,
        "reentry_rate": round(100.0 * reentry_hits / max(1, reentry_tot), 2),
        "reentry_box_iou": round(100.0 * float(np.mean(reentry_ious)), 2) if reentry_ious else 0.0,
        "multi_present": n_multi_present,
        "swaps": n_swaps,
        "swap_rate": round(100.0 * n_swaps / max(1, n_multi_present), 2),
        "evictions": n_evictions,
        **ab,
    }
    return summary, obj_logs, score_rows, absent_rows, pred_boxes_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/root/autodl-tmp/claude/data_new/CholecTrack20")
    ap.add_argument("--split", default="Validation", choices=["Training", "Validation", "Testing"])
    ap.add_argument("--confirm-prereg-locked", action="store_true",
                    help="REQUIRED for split=Testing! Prevents accidental test peek before pre-registration.")
    ap.add_argument("--exclude-vids", default="VID01,VID12", help="Comma-separated video IDs to exclude (CholecSeg8k overlap)")
    ap.add_argument("--segment-len", type=int, default=0, help="0=full surgery; >0=chunk into N-frame segments")
    ap.add_argument("--methods", default="sam3,q50,pods_clean,pods_abs0,cdual33_evict_safe,cyclegov_mem")
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--out-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_dev/ct20_val")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--io-workers", type=int, default=6)
    ap.add_argument("--gpu-cache-max-frames", type=int, default=900)
    args = ap.parse_args()

    if args.split == "Testing" and not args.confirm_prereg_locked:
        raise SystemExit("BLOCKED: split=Testing requires --confirm-prereg-locked after joint pre-registration!")

    excl = {v.strip() for v in args.exclude_vids.split(",") if v.strip()}
    method_names = [m.strip() for m in args.methods.split(",") if m.strip()]
    cfgs = {m: resolve_method_cfg(m) for m in method_names}
    seqs = load_cholectrack20_sequences(
        args.data_root, split=args.split, exclude_vids=excl, segment_len=args.segment_len
    )
    print(f"[CT20-P1] split={args.split} ({len(seqs)} seqs, excl={sorted(excl)}, seg_len={args.segment_len}), methods={method_names}", flush=True)

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    agg_rows: Dict[str, List[Dict]] = {m: [] for m in method_names}
    agg_abs: Dict[str, List[Tuple]] = {m: [] for m in method_names}
    agg_logs: Dict[str, Dict] = {m: {} for m in method_names}
    agg_scores: Dict[str, List[Dict]] = {m: [] for m in method_names}

    for si, s in enumerate(seqs):
        st = s["seq_tag"]
        t0 = time.perf_counter()
        images, vid_h, vid_w = engine.load_video_tensors_fast(s["frame_files"], num_workers=args.io_workers)
        dt_io = time.perf_counter() - t0

        t1 = time.perf_counter()
        keep_gpu = (len(images) <= args.gpu_cache_max_frames)
        feats_cached = engine.extract_features_batch_gpu(images, batch_size=args.batch_size, keep_on_gpu=keep_gpu)
        del images
        dt_bb = time.perf_counter() - t1

        print(f"  [{si+1}/{len(seqs)}] {st} ({len(feats_cached)}f, {len(s['first_app'])} tracks, gpu_cache={keep_gpu}): io={dt_io:.1f}s bb={dt_bb:.1f}s", flush=True)
        for m in method_names:
            tm = time.perf_counter()
            summ, ologs, srows, arows, pboxes = run_one_method_ct20(engine, s, feats_cached, vid_h, vid_w, cfgs[m])
            agg_rows[m].append(summ)
            agg_abs[m].extend(arows)
            agg_logs[m][st] = ologs
            agg_scores[m].extend(srows)

            mdir = os.path.join(args.out_root, m)
            os.makedirs(os.path.join(mdir, "pred_boxes"), exist_ok=True)
            with open(os.path.join(mdir, "pred_boxes", f"{st}.json"), "w") as f:
                json.dump(pboxes, f)

            print(f"      {m:20s}: BoxIoU(pres)={summ['box_iou_present']:.2f} BoxIoU(all)={summ['box_iou_all']:.2f} | "
                  f"Err={summ['errors']} (FP={summ['false_presence']},Vis={summ['visible_errors']}) | "
                  f"PresBA={summ['presence_ba']} | "
                  f"ReEnt={summ['reentry_rate']:.1f}%({summ['reentry_hit50']}/{summ['reentry_tot']}) Swap={summ['swaps']} ({time.perf_counter()-tm:.1f}s)", flush=True)

        del feats_cached
        torch.cuda.empty_cache()

    print("\n=== CHOLECTRACK20 SUMMARY ===", flush=True)
    base_rows = {(r[0], r[1], r[2]): r for r in agg_abs[method_names[0]]}
    base_right = [k for k, r in base_rows.items() if r[5] and not r[3]]
    for m in method_names:
        mdir = os.path.join(args.out_root, m)
        os.makedirs(mdir, exist_ok=True)
        ab = compute_p1_absent_summary(agg_abs[m])
        cur_rows = {(r[0], r[1], r[2]): r for r in agg_abs[m]}
        rel_fwr = round(100.0 * sum(not cur_rows[k][4] for k in base_right if k in cur_rows) / max(1, len(base_right)), 2)
        # Pooled stats across all sequences
        re_hit = sum(r["reentry_hit50"] for r in agg_rows[m])
        re_tot = sum(r["reentry_tot"] for r in agg_rows[m])
        sw_tot = sum(r["swaps"] for r in agg_rows[m])
        mp_tot = sum(r["multi_present"] for r in agg_rows[m])
        met = {
            "protocol": "P1_box_prompt",
            "dataset": f"cholectrack20_{args.split.lower()}",
            "method": m,
            "n_seqs": len(agg_rows[m]),
            "mean_box_iou_present": round(float(np.mean([r["box_iou_present"] for r in agg_rows[m]])), 2),
            "mean_box_iou_all": round(float(np.mean([r["box_iou_all"] for r in agg_rows[m]])), 2),
            "reentry_hit50": re_hit,
            "reentry_tot": re_tot,
            "reentry_rate": round(100.0 * re_hit / max(1, re_tot), 2),
            "swaps": sw_tot,
            "multi_present": mp_tot,
            "swap_rate": round(100.0 * sw_tot / max(1, mp_tot), 2),
            "rel_fwr_vs_sam3_pct": rel_fwr,
            "p1_absent": ab,
        }
        with open(os.path.join(mdir, "metrics.json"), "w") as f:
            json.dump(met, f, indent=2)
        with open(os.path.join(mdir, "per_video.json"), "w") as f:
            json.dump(agg_rows[m], f, indent=2)
        with open(os.path.join(mdir, "object_logs.json"), "w") as f:
            json.dump(agg_logs[m], f)
        if agg_scores[m]:
            with open(os.path.join(mdir, "obj_scores.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(agg_scores[m][0].keys()))
                w.writeheader()
                w.writerows(agg_scores[m])
        print(f"  {m:20s}: BoxIoU_pres={met['mean_box_iou_present']:.2f} BoxIoU_all={met['mean_box_iou_all']:.2f} | "
              f"Err={ab['errors']} (FP={ab['false_presence']},Vis={ab['visible_errors']}) | "
              f"PresBA={ab['presence_ba']} relFWR={rel_fwr:.2f}% | "
              f"ReEnt={met['reentry_rate']:.1f}% ({re_hit}/{re_tot}) | Swaps={sw_tot}/{mp_tot} ({met['swap_rate']:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
