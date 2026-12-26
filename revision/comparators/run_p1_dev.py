"""Protocol P1 (first-appearance per-class init) DEV runner + Exclusive Timing Harness.

100% drop-in compatible with Claude's sprint3 evaluators & output gates:
  - absent_eval.py   -> reads preds/<seq_tag>/<fid:05d>.png
  - presence_ba.py   -> reads preds/<seq_tag>/<fid:05d>.png
  - absent_gate2.py  -> reads preds/, class_masks/<seq_tag>.npz, object_logs.json
  - absent_gate3.py  -> reads preds/, class_masks/<seq_tag>.npz, object_logs.json

Also writes:
  - obj_scores.csv   -> full per-(seq, fi, fid, class_id) telemetry (obj_score_logit, iou, r_obj, kappa, area, admitted)
  - metrics.json     -> FastExactEvaluator (bIoU, mcIoU*, cls_gt, cls_union) + absent_eval + presence_ba summary
  - per_video.json   -> per-sequence breakdown

Supported methods under P1 (all using SharedBackboneEngine — 1 ViT forward per frame):
  - sam3               : exact parity with SAM3 per-class P1 (_run_first_appearance), shared backbone
  - pods_clean         : PODS (1.00x) — per-object rank-median + cross-class kappa + K_abs=1
  - pods_noabs         : PODS ablation without K_abs=1 (directly tests K_abs effect on absent-frame FP!)
  - cdual33_evict_tpos : CycleMem under P1 (per-class first-appearance backward audit + 3 diverse anchors)

Restricted to DEV splits ONLY (ev17_train, cholec_dev, sarrarp_dev, sarrarp_train) to preserve
strict single-read discipline on locked confirmation datasets.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from cycle_methods import CYCLE_PRESETS, CycleDualConfig, compute_kappa, gather_dual_slots
from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3, prepare_video_dir
from fast_eval import FastExactEvaluator
from run_benchmark import load_dataset_sequences
from src.data.extra_datasets import extract_class_masks

ALLOWED_DEV_DATASETS = {"ev17_train", "cholec_dev", "sarrarp_dev", "sarrarp_train"}
FALSE_ALARM_SHARE = 0.001
MIN_BA_SUPPORT = 20


def first_appearances(seq: Dict, H: int, W: int) -> Dict[int, Tuple[int, np.ndarray]]:
    """Exact match to src/inference_extra.py:first_appearances."""
    first: Dict[int, Tuple[int, np.ndarray]] = {}
    for li, fid in enumerate(seq["frame_ids"]):
        g = seq["gt"](fid, H, W)
        if g is None:
            continue
        for c, m in extract_class_masks(g).items():
            if c not in first and m.any():
                first[c] = (li, m)
    return first


def select_slots_sam3_p1(
    kept_dict: Dict[int, MemEntry],
    frame_idx: int,
    init_fi: int,
    num_maskmem: int = 7,
    max_obj_ptrs: int = 16,
    mf_threshold: float = 0.01,
    must_include_prev: bool = True,
) -> Tuple[List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """Exact SAM3 frame_filter for a class initialized at init_fi (non-cond frames > init_fi)."""
    valid = []
    for i in range(frame_idx - 1, init_fi, -1):
        ent = kept_dict.get(i)
        if ent is None:
            continue
        if ent.r_score > mf_threshold:
            valid.insert(0, i)
        if len(valid) >= max_obj_ptrs - 1:
            break
    if must_include_prev:
        mi = frame_idx - 1
        if mi > init_fi and mi not in valid and mi in kept_dict:
            valid.append(mi)

    spatial = []
    for t_pos in range(1, num_maskmem):
        t_rel = num_maskmem - t_pos
        if t_rel > len(valid):
            continue
        fi = valid[-t_rel]
        ent = kept_dict.get(fi)
        if ent is not None:
            spatial.append((t_pos, ent))

    ptrs = []
    for t_diff in range(1, max_obj_ptrs):
        if t_diff > len(valid):
            break
        fi = valid[-t_diff]
        ent = kept_dict.get(fi)
        if ent is not None:
            ptrs.append((t_diff, ent))
    return spatial, ptrs


def compute_kappa_with_new(
    active_low_masks: torch.Tensor,         # [B_act, 1, 288, 288]
    new_gt_masks_288: Optional[List[torch.Tensor]] = None,  # list of [288, 288] bool
) -> np.ndarray:
    """Compute cross-class exclusivity kappa across active predictions + newly prompted classes."""
    B_act = active_low_masks.shape[0]
    bins = [(active_low_masks[b, 0] > 0.0) for b in range(B_act)]
    extra = list(new_gt_masks_288) if new_gt_masks_288 else []
    all_bins = bins + extra
    kappa = np.ones(B_act, dtype=np.float32)
    if len(all_bins) <= 1:
        return kappa
    for b in range(B_act):
        ab = float(bins[b].sum().item())
        if ab > 0:
            max_ov = 0.0
            for j in range(len(all_bins)):
                if j == b:
                    continue
                ov = float((bins[b] & all_bins[j]).sum().item()) / ab
                if ov > max_ov:
                    max_ov = ov
            kappa[b] = max(0.0, 1.0 - max_ov)
    return kappa


def compute_p1_absent_summary(all_rows: List[Tuple[str, int, int, bool, bool, bool]]) -> Dict:
    """Exact match to Claude's absent_eval.py + presence_ba.py summary."""
    errors = [r for r in all_rows if r[3]]
    absent = sum(not r[5] for r in errors)
    frames = len({(r[0], r[1]) for r in all_rows})
    per_class = {}
    for *_, c, _, shown, present in all_rows:
        d = per_class.setdefault(int(c), {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        d["tp" if shown and present else "fp" if shown else "fn" if present else "tn"] += 1
    f1s = []
    bas = []
    ba_classes = []
    for c in sorted(per_class):
        d = per_class[c]
        d["precision"] = round(d["tp"] / (d["tp"] + d["fp"]), 4) if d["tp"] + d["fp"] else None
        d["recall"] = round(d["tp"] / (d["tp"] + d["fn"]), 4) if d["tp"] + d["fn"] else None
        d["specificity"] = round(d["tn"] / (d["tn"] + d["fp"]), 4) if d["tn"] + d["fp"] else None
        d["f1"] = round(2 * d["tp"] / (2 * d["tp"] + d["fp"] + d["fn"]), 4) if 2 * d["tp"] + d["fp"] + d["fn"] else None
        if d["f1"] is not None and (d["tp"] + d["fn"]) > 0:
            f1s.append(d["f1"])
        n_pos = d["tp"] + d["fn"]
        n_neg = d["tn"] + d["fp"]
        if n_pos >= MIN_BA_SUPPORT and n_neg >= MIN_BA_SUPPORT:
            ba_c = 0.5 * (d["tp"] / n_pos + d["tn"] / n_neg)
            d["ba"] = round(ba_c, 4)
            bas.append(ba_c)
            ba_classes.append(c)
    return {
        "errors": len(errors),
        "false_presence": absent,
        "visible_errors": len(errors) - absent,
        "false_presence_per_frame": round(absent / frames, 4) if frames else None,
        "presence_macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "presence_ba": round(float(np.mean(bas)), 4) if bas else None,
        "presence_ba_classes": ba_classes,
        "per_class": per_class,
    }


@torch.inference_mode()
def run_p1_sequence(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    seq: Dict,
    first: Dict[int, Tuple[int, np.ndarray]],
    method: str,
    save_class_masks: bool = True,
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[int, np.ndarray]], Dict[str, Dict], List[Dict], Dict]:
    """Run a single sequence under Protocol P1 with SharedBackboneEngine."""
    device = engine.device
    n_frames = len(images)
    frame_ids = seq["frame_ids"]
    sorted_cids = sorted(first.keys())
    starts_at: Dict[int, List[int]] = {}
    for c, (li0, _) in first.items():
        starts_at.setdefault(li0, []).append(c)

    # Per-class tracking state
    cond_entry: Dict[int, MemEntry] = {}
    kept_pos: Dict[int, Dict[int, MemEntry]] = {c: {} for c in sorted_cids}
    score_hist: Dict[int, List[float]] = {c: [] for c in sorted_cids}
    abs_slot: Dict[int, Optional[MemEntry]] = {c: None for c in sorted_cids}

    # CycleMem P1 per-class anchor state (only allocated if method == "cdual33_evict_tpos")
    is_cycle = method in ("cdual33_evict_tpos", "cdual33_evict_safe")
    cfg_c: Optional[CycleDualConfig] = CYCLE_PRESETS[method] if is_cycle else None
    cert_anchors: Dict[int, List[Tuple[MemEntry, torch.Tensor, float]]] = {c: [] for c in sorted_cids}
    init_feat_cpu: Dict[int, FrameFeatures] = {}
    init_gt_1008: Dict[int, torch.Tensor] = {}   # [B_at_init, 1, 1008, 1008]
    init_self_idx: Dict[int, int] = {}
    obj_proto: Dict[int, torch.Tensor] = {}
    auditable_cls: Dict[int, bool] = {c: True for c in sorted_cids}
    n_evictions = 0
    n_anchors = 0
    n_bwd_calls = 0

    per_class_masks: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in sorted_cids}
    obj_logs: Dict[str, Dict] = {str(c): {"frames": [], "obj_score_logits": []} for c in sorted_cids}
    score_rows: List[Dict] = []
    preds: Dict[int, np.ndarray] = {}

    for fi in range(n_frames):
        fid = int(frame_ids[fi])
        feat_t = engine.extract_features(images, fi)

        # 1. Initialize classes whose first appearance is frame fi
        new_cids = sorted(starts_at.get(fi, []))
        new_gt_288_list: List[torch.Tensor] = []
        if new_cids:
            init_dict = {c: first[c][1] for c in new_cids}
            # Match Claude's B=1 _run_first_appearance -> non_overlap_mem=False
            enc_ids, enc_entries, gt_1008_new = engine.encode_init_gt_masks(feat_t, init_dict, non_overlap_mem=False)
            for idx, c in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi
                cond_entry[c] = ent0
                m_bool = first[c][1].astype(bool)
                if save_class_masks:
                    per_class_masks[c][fi] = np.packbits(m_bool.ravel())
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(float(ent0.obj_score_logit), 3))
                score_rows.append({
                    "seq_tag": seq["seq_tag"], "fi": fi, "fid": fid, "class_id": c, "init_fi": fi,
                    "obj_score_logit": round(float(ent0.obj_score_logit), 4),
                    "iou_score": 1.0, "r_obj": 1.0, "kappa": 1.0,
                    "pred_area": int(m_bool.sum()), "admitted": 1,
                })
                m_288 = (F.interpolate(gt_1008_new[idx:idx+1].float(), size=(288, 288), mode="nearest")[0, 0] > 0.5)
                new_gt_288_list.append(m_288)

            if is_cycle:
                # Cache this frame's CPU features + all GT classes present at fi (for exact C_rival audit!)
                gt_fi = seq["gt"](fid, vid_h, vid_w)
                all_fi_masks = extract_class_masks(gt_fi) if gt_fi is not None else init_dict
                all_fi_cids = sorted(all_fi_masks.keys())
                S_img = engine.predictor.image_size
                m_all_1008 = []
                for ac in all_fi_cids:
                    mt = torch.from_numpy(all_fi_masks[ac].astype(np.float32)).to(device)[None, None]
                    if mt.shape[-2:] != (S_img, S_img):
                        mt = F.interpolate(mt, size=(S_img, S_img), mode="bilinear", align_corners=False, antialias=True)
                    m_all_1008.append((mt > 0.5).float())
                gt_all_1008 = torch.cat(m_all_1008, dim=0)
                protos_all, _ = engine.compute_pre_mem_prototypes(feat_t, gt_all_1008)
                feat_cpu = FrameFeatures(
                    frame_idx=fi,
                    image=feat_t.image.cpu(),
                    vision_feats=[x.cpu() for x in feat_t.vision_feats],
                    vision_pos=[x.cpu() for x in feat_t.vision_pos],
                    feat_sizes=feat_t.feat_sizes,
                    pre_mem_map=feat_t.pre_mem_map.cpu(),
                )
                for c in enc_ids:
                    sidx = all_fi_cids.index(c)
                    init_feat_cpu[c] = feat_cpu
                    init_gt_1008[c] = gt_all_1008.cpu()
                    init_self_idx[c] = sidx
                    obj_proto[c] = protos_all[sidx].clone()
                    if cfg_c.safe_audit_gate:
                        frac0 = float((gt_all_1008[sidx, 0] > 0.5).float().mean().item())
                        toks0 = frac0 * (72 * 72)
                        s0 = engine.run_slots_caca_batch(feat_t, gt_all_1008, [(sidx, cond_entry[c])])
                        if toks0 < 10.0 or float(s0["gamma"][0]) < 0.60:
                            auditable_cls[c] = False

        # 2. Track all classes initialized strictly before frame fi
        active_cids = [c for c in sorted_cids if first[c][0] < fi]
        frame_masks_bool: Dict[int, np.ndarray] = {}
        for c in new_cids:
            frame_masks_bool[c] = first[c][1].astype(bool)

        if active_cids:
            cond_all = [[cond_entry[c]] for c in active_cids]
            sp_all, pt_all = [], []
            used_recent_fids: Dict[int, Set[int]] = {}
            anchor_fids_map: Dict[int, Set[int]] = {}

            for c in active_cids:
                if method == "sam3":
                    sb, pb = select_slots_sam3_p1(kept_pos[c], fi, first[c][0])
                elif method in ("pods_clean", "pods_noabs"):
                    sb, pb = gather_dual_slots(
                        kept_pos[c],
                        abs_slot[c] if method == "pods_clean" else None,
                        [],
                        anchor_mode="none", max_anchors=0, fi=fi,
                    )
                elif is_cycle:
                    sb, pb = gather_dual_slots(
                        kept_pos[c], abs_slot[c], cert_anchors[c],
                        cfg_c.anchor_mode, cfg_c.max_anchors, fi,
                    )
                    af = {a_ent.frame_idx for a_ent, _, _ in cert_anchors[c][:cfg_c.max_anchors]}
                    anchor_fids_map[c] = af
                    used_recent_fids[c] = {e.frame_idx for _, e in sb if e.frame_idx not in af}
                else:
                    raise ValueError(f"Unsupported P1 method: {method}")
                sp_all.append(sb)
                pt_all.append(pb)

            res = engine.decode_step(
                feat_t, fi, n_frames,
                cond_per_obj=cond_all,
                spatial_per_obj=sp_all,
                ptr_per_obj=pt_all,
                multimask_output=True,
                run_mem_encoder=True,
                non_overlap_mem=False,
            )
            entries = engine.make_entries(fi, res)
            out_low_masks = res.low_res_masks.clone()
            res_obj_logits = res.obj_score_logits.clone()
            res_r_obj = res.r_obj.clone()
            res_best_ious = res.best_ious.clone()

            # Optional CycleMem periodic backward audit + surgical recent eviction (per active class)
            if is_cycle and cfg_c.enable_evict and (fi % cfg_c.audit_cadence == 0):
                redecode_idxs = []
                for idx, c in enumerate(active_cids):
                    if not auditable_cls[c] or float(res_obj_logits[idx, 0].item()) <= 0.0:
                        continue
                    af = anchor_fids_map[c]
                    cap_c = 6 - len(cert_anchors[c][:cfg_c.max_anchors])
                    rec_keys = [k for k in sorted(kept_pos[c].keys()) if k not in af][-max(cap_c, 1):]
                    rec_list = [kept_pos[c][k] for k in rec_keys]
                    if len(rec_list) < 1:
                        continue
                    fc = init_feat_cpu[c]
                    f0_gpu = FrameFeatures(
                        frame_idx=fc.frame_idx,
                        image=fc.image.to(device, non_blocking=True),
                        vision_feats=[x.to(device, non_blocking=True) for x in fc.vision_feats],
                        vision_pos=[x.to(device, non_blocking=True) for x in fc.vision_pos],
                        feat_sizes=fc.feat_sizes,
                        pre_mem_map=fc.pre_mem_map.to(device, non_blocking=True),
                    )
                    gt0_gpu = init_gt_1008[c].to(device, non_blocking=True)
                    sidx = init_self_idx[c]
                    B0 = gt0_gpu.shape[0]
                    alists = [[] for _ in range(B0)]
                    alists[sidx] = rec_list
                    n_bwd_calls += 1
                    bc = engine.run_bank_caca_probe(f0_gpu, gt0_gpu, alists)
                    cs_b, cr_b, lb_b, br_b = float(bc["C_self"][sidx]), float(bc["C_rival"][sidx]), float(bc["L_bg"][sidx]), float(bc["bwd_r"][sidx])
                    gam_b = br_b * max(0.0, cs_b - cr_b)
                    if gam_b < cfg_c.gamma_bank_thr or lb_b > cfg_c.lbg_bank_thr or cr_b > cs_b + 0.08:
                        n_bwd_calls += 1
                        sr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, ent) for ent in rec_list])
                        ev_active = False
                        for qi, ent in enumerate(rec_list):
                            g_q, lb_q, cr_q, cs_q = float(sr["gamma"][qi]), float(sr["L_bg"][qi]), float(sr["C_rival"][qi]), float(sr["C_self"][qi])
                            if g_q < cfg_c.gamma_slot_thr or lb_q > cfg_c.lbg_slot_thr or cr_q > cs_q + 0.05:
                                kept_pos[c].pop(ent.frame_idx, None)
                                n_evictions += 1
                                if ent.frame_idx in used_recent_fids[c]:
                                    ev_active = True
                        if ev_active:
                            redecode_idxs.append(idx)

                if redecode_idxs:
                    sp_re, pt_re = [], []
                    for c in active_cids:
                        sb, pb = gather_dual_slots(
                            kept_pos[c], abs_slot[c], cert_anchors[c],
                            cfg_c.anchor_mode, cfg_c.max_anchors, fi,
                        )
                        sp_re.append(sb)
                        pt_re.append(pb)
                    res_re = engine.decode_step(
                        feat_t, fi, n_frames,
                        cond_per_obj=cond_all,
                        spatial_per_obj=sp_re, ptr_per_obj=pt_re,
                        multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
                    )
                    re_ents = engine.make_entries(fi, res_re)
                    for idx in redecode_idxs:
                        out_low_masks[idx:idx+1] = res_re.low_res_masks[idx:idx+1]
                        entries[idx] = re_ents[idx]
                        if cfg_c.safe_audit_gate:
                            res_obj_logits[idx:idx+1] = res_re.obj_score_logits[idx:idx+1]
                            res_r_obj[idx:idx+1] = res_re.r_obj[idx:idx+1]
                            res_best_ious[idx] = res_re.best_ious[idx]

            # Cross-class exclusivity kappa (active classes + any newly prompted classes at fi)
            kappa = compute_kappa_with_new(out_low_masks, new_gt_288_list)

            # Upsample masks to video resolution
            up_masks = F.interpolate(out_low_masks.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False)

            for idx, c in enumerate(active_cids):
                s_logit = float(res_obj_logits[idx, 0].item())
                iou_v = float(res_best_ious[idx].item())
                r_raw = float(res_r_obj[idx].item())
                kap_v = float(kappa[idx])
                admitted = 0

                if method == "sam3":
                    kept_pos[c][fi] = entries[idx]
                    admitted = 1
                else:
                    r_eff = r_raw * kap_v
                    if s_logit > 0.0:
                        admit = True if len(score_hist[c]) == 0 else (r_eff >= float(np.quantile(score_hist[c], 0.5)))
                        score_hist[c].append(r_eff)
                        if admit and r_eff > 0.01:
                            kept_pos[c][fi] = entries[idx]
                            abs_slot[c] = None
                            admitted = 1
                        # Certified anchor promotion for CycleMem
                        if is_cycle and (fi % 4 == 0) and r_raw >= 0.80 and kap_v >= 0.98:
                            fc = init_feat_cpu[c]
                            f0_gpu = FrameFeatures(
                                frame_idx=fc.frame_idx,
                                image=fc.image.to(device, non_blocking=True),
                                vision_feats=[x.to(device, non_blocking=True) for x in fc.vision_feats],
                                vision_pos=[x.to(device, non_blocking=True) for x in fc.vision_pos],
                                feat_sizes=fc.feat_sizes,
                                pre_mem_map=fc.pre_mem_map.to(device, non_blocking=True),
                            )
                            gt0_gpu = init_gt_1008[c].to(device, non_blocking=True)
                            sidx = init_self_idx[c]
                            n_bwd_calls += 1
                            cr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, entries[idx])])
                            gam_c, lbg_c, cr_c = float(cr["gamma"][0]), float(cr["L_bg"][0]), float(cr["C_rival"][0])
                            if gam_c >= cfg_c.gamma_cert_thr and lbg_c <= cfg_c.lbg_cert_thr and cr_c <= 0.05:
                                cur_bin = out_low_masks[idx, 0] > 0.0
                                C_f, H_f, W_f = feat_t.pre_mem_map.shape
                                m_low = F.interpolate(cur_bin.float()[None, None], size=(H_f, W_f), mode="area")[0, 0].reshape(-1)
                                if m_low.sum() > 1e-4:
                                    p_vec = F.normalize((feat_t.pre_mem_map.reshape(C_f, -1) * m_low.unsqueeze(0)).sum(dim=1), dim=0)
                                    ref_vecs = [obj_proto[c]] + [x[1] for x in cert_anchors[c]]
                                    max_sim = max(float(torch.dot(p_vec, rv).item()) for rv in ref_vecs)
                                    sim_to_0 = float(torch.dot(p_vec, obj_proto[c]).item())
                                    if max_sim < cfg_c.div_cos_max and sim_to_0 >= cfg_c.div_cos_min:
                                        anc_ent = copy.copy(entries[idx])
                                        anc_ent.use_temporal_pe = True
                                        anc_ent.is_cond = False
                                        if len(cert_anchors[c]) < cfg_c.max_anchors:
                                            cert_anchors[c].append((anc_ent, p_vec, gam_c))
                                            n_anchors += 1
                                        else:
                                            sims0 = [float(torch.dot(x[1], obj_proto[c]).item()) for x in cert_anchors[c]]
                                            rep_idx = int(np.argmax(sims0))
                                            if sim_to_0 < sims0[rep_idx]:
                                                cert_anchors[c][rep_idx] = (anc_ent, p_vec, gam_c)
                                                n_anchors += 1
                    elif s_logit < -1.0 and method != "pods_noabs":
                        ae = entries[idx]
                        if is_cycle and cfg_c.safe_audit_gate:
                            ae._require_pos = True
                        abs_slot[c] = ae

                m_bool = (up_masks[idx, 0] > 0.0).cpu().numpy()
                frame_masks_bool[c] = m_bool
                if save_class_masks:
                    per_class_masks[c][fi] = np.packbits(m_bool.ravel())
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(s_logit, 3))
                score_rows.append({
                    "seq_tag": seq["seq_tag"], "fi": fi, "fid": fid, "class_id": c, "init_fi": first[c][0],
                    "obj_score_logit": round(s_logit, 4),
                    "iou_score": round(iou_v, 4), "r_obj": round(r_raw, 4), "kappa": round(kap_v, 4),
                    "pred_area": int(m_bool.sum()), "admitted": admitted,
                })

        # 3. Compose merged label map in sorted class order (identical to md_sam3.py _run_first_appearance!)
        label = np.zeros((vid_h, vid_w), dtype=np.uint8)
        for c in sorted(frame_masks_bool):
            label[frame_masks_bool[c]] = c
        preds[fi] = label

    stats = {"n_evictions": n_evictions, "n_anchors": n_anchors, "n_bwd_calls": n_bwd_calls}
    return preds, per_class_masks, obj_logs, score_rows, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=sorted(ALLOWED_DEV_DATASETS))
    p.add_argument("--data-root", required=True)
    p.add_argument("--method", required=True, choices=["sam3", "pods_clean", "pods_noabs", "cdual33_evict_tpos", "cdual33_evict_safe"])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--frame-format", default="jpg95", choices=["jpg95", "png"])
    p.add_argument("--jpg-cache", default="/root/autodl-tmp/gemini_ipcai/jpg_cache")
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--save-class-masks", action="store_true")
    p.add_argument("--seq-tags", default="")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    seqs = load_dataset_sequences(args.dataset, args.data_root)
    if args.seq_tags:
        keep = set(args.seq_tags.split(","))
        seqs = [s for s in seqs if s["seq_tag"] in keep]

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    ev_main = FastExactEvaluator(is_ev18=False)
    per_video_rows = []
    all_object_logs: Dict[str, Dict] = {}
    all_score_rows: List[Dict] = []
    all_absent_rows: List[Tuple[str, int, int, bool, bool, bool]] = []

    total_frames = 0
    total_track_sec = 0.0
    total_wall_sec = 0.0
    peak_gb_max = 0.0

    print(f"[P1-DEV] dataset={args.dataset} ({len(seqs)} seqs) method={args.method} device={args.device}")

    for s in seqs:
        st = s["seq_tag"]
        H, W = cv2.imread(s["frame_files"][0]).shape[:2]
        first = first_appearances(s, H, W)
        if not first:
            continue

        t_wall0 = time.perf_counter()
        if args.frame_format == "jpg95" and args.jpg_cache:
            cache_ds = "sarrarp" if args.dataset in ("sarrarp_train", "sarrarp_dev") else args.dataset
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

            preds, per_class_masks, seq_obj_logs, seq_score_rows, stats = run_p1_sequence(
                engine, images, vid_h, vid_w, s, first, args.method,
                save_class_masks=args.save_class_masks,
            )

            torch.cuda.synchronize()
            dt = time.perf_counter() - t1
            dt_wall = time.perf_counter() - t_wall0
            peak_gb = torch.cuda.max_memory_allocated(args.device) / (2**30)
            peak_gb_max = max(peak_gb_max, peak_gb)
            total_frames += len(images)
            total_track_sec += dt
            total_wall_sec += dt_wall
            ms_f = 1000.0 * dt / max(len(images), 1)

            all_object_logs[st] = seq_obj_logs
            all_score_rows.extend(seq_score_rows)

            # Evaluate BOTH FastExactEvaluator AND exact absent_eval/presence_ba rows!
            gts = {}
            seq_absent_rows = []
            for li, fid in enumerate(s["frame_ids"]):
                if li == 0:
                    continue
                g = s["gt"](fid, H, W)
                if g is None:
                    continue
                gts[li] = g
                pred = preds[li]
                for c, (start_li, _) in first.items():
                    if start_li >= li:
                        continue
                    pm = (pred == c)
                    gm = (g == c)
                    shown = bool(pm.sum() > FALSE_ALARM_SHARE * H * W)
                    present = bool(gm.any())
                    if present:
                        inter = int((pm & gm).sum())
                        union = int((pm | gm).sum())
                        err = (inter / union < 0.5) if union > 0 else False
                    else:
                        err = shown
                    seq_absent_rows.append((st, int(fid), int(c), bool(err), shown, present))
            all_absent_rows.extend(seq_absent_rows)

            m_seq = ev_main.add_sequence(s["dataset_id"], st, sorted(first.keys()), preds, gts)
            n_fp_seq = sum(1 for r in seq_absent_rows if r[3] and not r[5])
            n_vis_seq = sum(1 for r in seq_absent_rows if r[3] and r[5])
            per_video_rows.append({
                "seq_tag": st, "dataset_id": s["dataset_id"], "classes": sorted(first.keys()),
                "n_frames": len(images), "ms_per_frame": round(ms_f, 2),
                "false_presence": n_fp_seq, "visible_errors": n_vis_seq,
                **m_seq, **stats,
            })

            if args.save_preds:
                pdir = os.path.join(args.output_dir, "preds", st)
                os.makedirs(pdir, exist_ok=True)
                for li, fid in enumerate(s["frame_ids"]):
                    if li in preds:
                        cv2.imwrite(os.path.join(pdir, f"{fid:05d}.png"), preds[li])

            if args.save_class_masks:
                cmdir = os.path.join(args.output_dir, "class_masks")
                os.makedirs(cmdir, exist_ok=True)
                arrays = {}
                for c, tracked in per_class_masks.items():
                    frames_c = sorted(tracked)
                    arrays[f"c{c}_frame_ids"] = np.array([s["frame_ids"][li] for li in frames_c])
                    arrays[f"c{c}_bits"] = np.stack([tracked[li] for li in frames_c])
                np.savez_compressed(os.path.join(cmdir, f"{st}.npz"), shape=np.array([H, W]), **arrays)

            print(f"  {st:16s} cls={sorted(first.keys())}: bIoU={m_seq['challenge_iou']:5.2f} "
                  f"mcIoU*={m_seq.get('mciou_instantiable',0):5.2f} FP={n_fp_seq:3d} VisErr={n_vis_seq:3d} "
                  f"({ms_f:5.1f} ms/f)")
            del gts
        finally:
            if cleanup_tmp:
                shutil.rmtree(tmpdir, ignore_errors=True)

    metrics = ev_main.compute()
    metrics["protocol"] = "P1"
    metrics["method"] = args.method
    metrics["dataset"] = args.dataset
    metrics["ms_per_frame"] = round(1000.0 * total_track_sec / max(total_frames, 1), 2)
    metrics["wall_ms_per_frame"] = round(1000.0 * total_wall_sec / max(total_frames, 1), 2)
    metrics["peak_mem_gib"] = round(peak_gb_max, 2)
    metrics["p1_absent"] = compute_p1_absent_summary(all_absent_rows)

    ab = metrics["p1_absent"]
    print(f"\n[P1-SUMMARY] {args.dataset} / {args.method}: "
          f"bIoU={metrics['challenge_iou']:.2f} | mcIoU*={metrics.get('mciou_instantiable',0):.2f} | "
          f"cls_gt={metrics.get('ciou_cls_gt',0):.2f} | cls_union={metrics.get('ciou_cls_union',0):.2f} | "
          f"Err={ab['errors']} (FP={ab['false_presence']}, Vis={ab['visible_errors']}) | "
          f"PresF1={ab['presence_macro_f1']} | PresBA={ab['presence_ba']} | "
          f"{metrics['ms_per_frame']:.1f} ms/f (wall {metrics['wall_ms_per_frame']:.1f})")

    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    with open(os.path.join(args.output_dir, "per_video.json"), "w") as f:
        json.dump(per_video_rows, f, indent=1, default=float)
    with open(os.path.join(args.output_dir, "object_logs.json"), "w") as f:
        json.dump(all_object_logs, f)
    if all_score_rows:
        with open(os.path.join(args.output_dir, "obj_scores.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_score_rows[0].keys()))
            w.writeheader()
            w.writerows(all_score_rows)


if __name__ == "__main__":
    main()
