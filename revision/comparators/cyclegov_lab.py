"""CycleGov DEV Lab: Zero-Training Closed-Loop Counterfactual Absence Memory & Presence Governance.

STRICTLY FOR DEV SETS ONLY (ev17_train, cholec_dev, sarrarp_dev)!
Caches exact FP32/BF16 ViT backbone features ONCE per dataset in host RAM (754 GiB available on 43716)
and runs a systematic, strictly causal, zero-training ablation ladder measuring ALL unified metrics:
  - bIoU, mcIoU*, cls_gt, cls_union (FastExactEvaluator)
  - Errors, False Presence (FP), Visible Errors (VisErr) (exact Claude absent_eval.py semantics)
  - Per-class Balanced Accuracy (PresBA) & False Withdrawal Rate vs SAM3 (FWR) (exact presence_ba.py semantics!)

Core Innovations Tested:
  1. Adaptive Multi-Object Anchor Budget (avoids starving recent motion slots on single-class fast-churn videos)
  2. Active Counterfactual Absence Memory Injection (synthesizes frozen SAM3 native empty-mask + no_obj_ptr
     memory slot on the current frame whenever backward cycle audit detects an absent/hijacked hallucination!)
  3. Asymmetric Re-Entry Hysteresis (does not wipe absence memory on a single noisy s_logit>0 frame; requires
     backward-cycle verified re-entry to clear absence state)
  4. Zero-Training Cycle-Audited Output Withdrawal with strict false-withdrawal safety guardrails
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from cycle_methods import CYCLE_PRESETS, gather_dual_slots
from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_benchmark import load_dataset_sequences, load_seq_gts
from run_controls_fast import get_cached_jpg_dir
from run_p1_dev import (
    FALSE_ALARM_SHARE,
    compute_kappa_with_new,
    compute_p1_absent_summary,
    first_appearances,
    select_slots_sam3_p1,
)
from src.data.extra_datasets import extract_class_masks

ALLOWED_DEV = {"ev17_train", "cholec_dev", "sarrarp_dev"}


@dataclass
class CycleGovConfig:
    name: str
    mode: str = "cyclegov"           # "sam3" | "q50" | "pods" | "cyclemem" | "cyclegov"
    max_anchors_multi: int = 2       # anchor slots when >=2 classes ever appear
    max_anchors_single: int = 0      # anchor slots when 1 class (protects single-tool motion slots!)
    audit_cadence: int = 4
    passive_abs_thr: float = -1.0    # -1.0 (PODS/CycleMem legacy) vs 0.0 (SAM3 native empty boundary!)
    # Cycle-Gated Admission (refuse admitting cycle-failed frame into positive memory bank)
    enable_cycle_admit_gate: bool = True
    # Active Counterfactual Absence Memory Injection
    enable_cf_abs: bool = False
    k_abs_slots: int = 1             # 1 or 2 absence memory slots
    use_hysteresis: bool = False     # require verified re-entry to clear absence state
    # Backward cycle failure thresholds
    gamma_fail_thr: float = 0.22
    lbg_fail_thr: float = 0.58
    rival_margin_thr: float = 0.05   # C_rival > C_self + 0.05
    gamma_reentry_thr: float = 0.35
    lbg_reentry_thr: float = 0.40
    # Zero-training output withdrawal (low/mid-logit cycle fail)
    enable_withdraw: bool = False
    withdraw_consec_fail: int = 2
    withdraw_max_slogit: float = 3.0 # safety guard: low/mid-logit background-fail withdrawal cap
    withdraw_hijack_kappa: float = 0.65
    withdraw_hijack_slogit: float = 6.0
    # Dual-Audit Echo-Chamber Breaker (high-logit hallucinations: requires BOTH severe cycle collapse AND visual mismatch!)
    enable_dual_echo: bool = False
    echo_gamma_thr: float = 0.10
    echo_lbg_thr: float = 0.72
    echo_cos_thr: float = 0.58
    echo_rm_thr: float = -0.02
    echo_consec_fail: int = 2
    # Trigger extra immediate audit when forward signals look suspicious
    event_slogit_thr: float = 2.5
    event_kappa_thr: float = 0.80


VARIANTS: List[CycleGovConfig] = [
    CycleGovConfig(name="0_sam3", mode="sam3"),
    CycleGovConfig(name="0b_q50_shared", mode="q50"),
    CycleGovConfig(name="1_pods", mode="pods", passive_abs_thr=-1.0),
    CycleGovConfig(name="1b_pods_abs0", mode="pods", passive_abs_thr=0.0),
    CycleGovConfig(name="2_cyclemem", mode="cyclemem", passive_abs_thr=-1.0),
    CycleGovConfig(name="3_cg_adapt_abs0", mode="cyclegov", max_anchors_multi=2, max_anchors_single=0,
                   passive_abs_thr=0.0, enable_cf_abs=False, k_abs_slots=1, use_hysteresis=False, enable_withdraw=False),
    CycleGovConfig(name="4_cg_cfabs1_mem", mode="cyclegov", max_anchors_multi=2, max_anchors_single=0,
                   passive_abs_thr=0.0, enable_cf_abs=True, k_abs_slots=1, use_hysteresis=True, enable_withdraw=False),
    CycleGovConfig(name="5_cg_cfabs2_mem", mode="cyclegov", max_anchors_multi=2, max_anchors_single=0,
                   passive_abs_thr=0.0, enable_cf_abs=True, k_abs_slots=2, use_hysteresis=True, enable_withdraw=False),
    CycleGovConfig(name="6_cg_wd_strict", mode="cyclegov", max_anchors_multi=2, max_anchors_single=0,
                   passive_abs_thr=0.0, enable_cf_abs=True, k_abs_slots=2, use_hysteresis=True, enable_withdraw=True,
                   withdraw_consec_fail=2, withdraw_max_slogit=2.0, gamma_fail_thr=0.18, lbg_fail_thr=0.60),
    CycleGovConfig(name="7_cg_wd_bal", mode="cyclegov", max_anchors_multi=2, max_anchors_single=0,
                   passive_abs_thr=0.0, enable_cf_abs=True, k_abs_slots=2, use_hysteresis=True, enable_withdraw=True,
                   withdraw_consec_fail=2, withdraw_max_slogit=3.5, gamma_fail_thr=0.22, lbg_fail_thr=0.55),
    CycleGovConfig(name="8_cg_dual_echo_safe", mode="cyclegov", max_anchors_multi=2, max_anchors_single=0,
                   passive_abs_thr=0.0, enable_cf_abs=True, k_abs_slots=2, use_hysteresis=True, enable_withdraw=True,
                   withdraw_consec_fail=2, withdraw_max_slogit=2.5, gamma_fail_thr=0.20, lbg_fail_thr=0.58,
                   enable_dual_echo=True, echo_gamma_thr=0.10, echo_lbg_thr=0.72, echo_cos_thr=0.55, echo_rm_thr=-0.03, echo_consec_fail=2),
    CycleGovConfig(name="9_cg_dual_echo_bal", mode="cyclegov", max_anchors_multi=2, max_anchors_single=0,
                   passive_abs_thr=0.0, enable_cf_abs=True, k_abs_slots=2, use_hysteresis=True, enable_withdraw=True,
                   withdraw_consec_fail=2, withdraw_max_slogit=3.5, gamma_fail_thr=0.22, lbg_fail_thr=0.55,
                   enable_dual_echo=True, echo_gamma_thr=0.14, echo_lbg_thr=0.66, echo_cos_thr=0.62, echo_rm_thr=0.0, echo_consec_fail=2),
]


def gather_cyclegov_slots(
    recent_dict: Dict[int, MemEntry],
    abs_list: List[MemEntry],
    cert_anchors: List[Tuple[MemEntry, torch.Tensor, float]],
    max_anchors: int,
    max_ptrs: int = 15,
) -> Tuple[List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """Gather up to 6 spatial slots supporting K_abs in {0,1,2} + up to max_anchors diverse anchors."""
    sp: List[Tuple[int, MemEntry]] = []
    anchor_fids: Set[int] = set()
    non_cond_anchors: List[MemEntry] = []

    active_anc = cert_anchors[:max_anchors] if max_anchors > 0 else []
    for idx_a, (a_ent, _, _) in enumerate(active_anc):
        sp.append((1 + idx_a, a_ent))
        anchor_fids.add(a_ent.frame_idx)
        non_cond_anchors.append(a_ent)

    n_rem = 6 - len(active_anc)
    rec_items = {k: v for k, v in recent_dict.items() if k not in anchor_fids}

    # Include abs_list entries only when positive bank is non-empty OR explicitly allowed (active CF abs!)
    valid_abs = [ae for ae in abs_list if ae.frame_idx not in anchor_fids and (len(rec_items) > 0 or getattr(ae, "_allow_empty", False))]
    # Reserve up to len(valid_abs) newest slots for absence memory + remaining for recent positive history
    n_pos_cap = max(0, n_rem - len(valid_abs))
    rec_fis = sorted(rec_items.keys())[-n_pos_cap:] if n_pos_cap > 0 else []

    merged = {rfi: rec_items[rfi] for rfi in rec_fis}
    for ae in valid_abs:
        merged[ae.frame_idx] = ae

    m_fis = sorted(merged.keys())[-n_rem:]
    n_m = len(m_fis)
    for idx_m, mfi in enumerate(m_fis):
        t_pos = 7 - n_m + idx_m  # newest gets t_pos=6
        sp.append((t_pos, merged[mfi]))

    ptr_pool: Dict[int, MemEntry] = {}
    for a_ent in non_cond_anchors:
        ptr_pool[a_ent.frame_idx] = a_ent
    for rfi in sorted(rec_items.keys())[-max_ptrs:]:
        ptr_pool[rfi] = rec_items[rfi]
    for ae in valid_abs:
        ptr_pool[ae.frame_idx] = ae
    all_ents = sorted(ptr_pool.values(), key=lambda e: e.frame_idx, reverse=True)[:max_ptrs]
    pt = [(td, all_ents[td - 1]) for td in range(1, len(all_ents) + 1)]
    return sp, pt


@torch.inference_mode()
def encode_counterfactual_absence(
    engine: SharedBackboneEngine,
    feat_t: FrameFeatures,
    frame_idx: int,
    allow_empty: bool = True,
) -> MemEntry:
    """Synthesize a native frozen-SAM3 absence memory slot for frame_idx using empty mask + no_obj_ptr."""
    device = engine.device
    S_img = engine.predictor.image_size
    empty_hr = torch.full((1, 1, S_img, S_img), -10.0, device=device, dtype=torch.float32)
    neg_logit = torch.tensor([[-10.0]], device=device, dtype=torch.float32)
    no_ptr = engine.predictor.no_obj_ptr.reshape(1, -1).to(device)
    ent = engine.encode_single_obj_memory(
        feat_t, empty_hr, neg_logit, no_ptr, frame_idx=frame_idx, iou_val=0.0, use_temporal_pe=True,
    )
    ent._allow_empty = allow_empty
    return ent


@torch.inference_mode()
def run_cyclegov_seq_cached(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cpu: List[FrameFeatures],
    vid_h: int,
    vid_w: int,
    first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
    cfg: CycleGovConfig,
) -> Tuple[Dict[int, np.ndarray], List[Tuple[str, int, int, bool, bool, bool]], Dict]:
    """Run a single P1 sequence from cached CPU FrameFeatures with exact CycleGov logic."""
    device = engine.device
    n_frames = len(feats_cpu)
    frame_ids = seq["frame_ids"]
    sorted_cids = sorted(first.keys())
    starts_at: Dict[int, List[int]] = {}
    for c, (li0, _) in first.items():
        starts_at.setdefault(li0, []).append(c)

    def _to_gpu(fi: int) -> FrameFeatures:
        fc = feats_cpu[fi]
        return FrameFeatures(
            frame_idx=fc.frame_idx,
            image=fc.image.to(device, non_blocking=True),
            vision_feats=[x.to(device, non_blocking=True) for x in fc.vision_feats],
            vision_pos=[x.to(device, non_blocking=True) for x in fc.vision_pos],
            feat_sizes=fc.feat_sizes,
            pre_mem_map=fc.pre_mem_map.to(device, non_blocking=True),
        )

    is_cyclemem = cfg.mode == "cyclemem"
    is_cg = cfg.mode == "cyclegov"
    use_bwd = is_cyclemem or is_cg
    max_anc = (
        3 if is_cyclemem
        else (cfg.max_anchors_multi if len(sorted_cids) >= 2 else cfg.max_anchors_single) if is_cg
        else 0
    )

    cond_entry: Dict[int, MemEntry] = {}
    kept_pos: Dict[int, Dict[int, MemEntry]] = {c: {} for c in sorted_cids}
    score_hist: Dict[int, List[float]] = {c: [] for c in sorted_cids}
    abs_slots: Dict[int, List[MemEntry]] = {c: [] for c in sorted_cids}
    cert_anchors: Dict[int, List[Tuple[MemEntry, torch.Tensor, float]]] = {c: [] for c in sorted_cids}

    init_feat_fi: Dict[int, int] = {}
    init_gt_1008: Dict[int, torch.Tensor] = {}
    init_self_idx: Dict[int, int] = {}
    obj_proto: Dict[int, torch.Tensor] = {}
    auditable_cls: Dict[int, bool] = {c: True for c in sorted_cids}

    absent_state: Dict[int, bool] = {c: False for c in sorted_cids}
    consec_fail: Dict[int, int] = {c: 0 for c in sorted_cids}

    n_cf_inj = 0
    n_withdraw = 0
    n_evictions = 0
    n_bwd_calls = 0

    preds: Dict[int, np.ndarray] = {}
    absent_rows: List[Tuple[str, int, int, bool, bool, bool]] = []

    for fi in range(n_frames):
        fid = int(frame_ids[fi])
        feat_t = _to_gpu(fi)

        # 1. Initialize newly appearing classes
        new_cids = sorted(starts_at.get(fi, []))
        new_gt_288_list: List[torch.Tensor] = []
        if new_cids:
            init_dict = {c: first[c][1] for c in new_cids}
            enc_ids, enc_entries, gt_1008_new = engine.encode_init_gt_masks(feat_t, init_dict, non_overlap_mem=False)
            for idx, c in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi
                cond_entry[c] = ent0
                m_288 = (F.interpolate(gt_1008_new[idx:idx+1].float(), size=(288, 288), mode="nearest")[0, 0] > 0.5)
                new_gt_288_list.append(m_288)

            if use_bwd:
                gt_fi = gts.get(fi) if fi > 0 else seq["gt"](fid, vid_h, vid_w)
                all_fi_masks = extract_class_masks(gt_fi) if gt_fi is not None else init_dict
                all_fi_cids = sorted(all_fi_masks.keys())
                S_img = engine.predictor.image_size
                m_all = []
                for ac in all_fi_cids:
                    mt = torch.from_numpy(all_fi_masks[ac].astype(np.float32)).to(device)[None, None]
                    if mt.shape[-2:] != (S_img, S_img):
                        mt = F.interpolate(mt, size=(S_img, S_img), mode="bilinear", align_corners=False, antialias=True)
                    m_all.append((mt > 0.5).float())
                gt_all_1008 = torch.cat(m_all, dim=0)
                protos_all, _ = engine.compute_pre_mem_prototypes(feat_t, gt_all_1008)
                for c in enc_ids:
                    sidx = all_fi_cids.index(c)
                    init_feat_fi[c] = fi
                    init_gt_1008[c] = gt_all_1008.cpu()
                    init_self_idx[c] = sidx
                    obj_proto[c] = protos_all[sidx].clone()
                    if is_cg and (cfg.enable_cycle_admit_gate or cfg.enable_cf_abs or cfg.enable_withdraw):
                        # Frame-0 self-audit observability gate (>=10 ViT tokens & self-gamma >= 0.60)
                        frac0 = float((gt_all_1008[sidx, 0] > 0.5).float().mean().item())
                        toks0 = frac0 * (72 * 72)
                        s0 = engine.run_slots_caca_batch(feat_t, gt_all_1008, [(sidx, cond_entry[c])])
                        if toks0 < 10.0 or float(s0["gamma"][0]) < 0.60:
                            auditable_cls[c] = False

        # 2. Decode active classes
        active_cids = [c for c in sorted_cids if first[c][0] < fi]
        frame_masks_bool: Dict[int, np.ndarray] = {c: first[c][1].astype(bool) for c in new_cids}

        if active_cids:
            cond_all = [[cond_entry[c]] for c in active_cids]
            sp_all, pt_all = [], []
            used_recent_fids: Dict[int, Set[int]] = {}
            anchor_fids_map: Dict[int, Set[int]] = {}

            for c in active_cids:
                if cfg.mode in ("sam3", "q50"):
                    sb, pb = select_slots_sam3_p1(kept_pos[c], fi, first[c][0])
                elif cfg.mode == "pods":
                    sb, pb = gather_dual_slots(kept_pos[c], abs_slots[c][-1] if abs_slots[c] else None, [], "none", 0, fi)
                elif is_cyclemem:
                    sb, pb = gather_dual_slots(kept_pos[c], abs_slots[c][-1] if abs_slots[c] else None, cert_anchors[c], "tpos", 3, fi)
                    af = {a_ent.frame_idx for a_ent, _, _ in cert_anchors[c][:3]}
                    anchor_fids_map[c] = af
                    used_recent_fids[c] = {e.frame_idx for _, e in sb if e.frame_idx not in af}
                else:
                    sb, pb = gather_cyclegov_slots(kept_pos[c], abs_slots[c], cert_anchors[c], max_anc)
                    af = {a_ent.frame_idx for a_ent, _, _ in cert_anchors[c][:max_anc]}
                    anchor_fids_map[c] = af
                    used_recent_fids[c] = {e.frame_idx for _, e in sb if e.frame_idx not in af}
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

            # Periodic Bank-Level Eviction (shared by CycleMem & CycleGov)
            if use_bwd and (fi % cfg.audit_cadence == 0):
                redecode_idxs = []
                for idx, c in enumerate(active_cids):
                    if not auditable_cls[c] or float(res_obj_logits[idx, 0].item()) <= 0.0:
                        continue
                    af = anchor_fids_map[c]
                    cap_c = max(1, 6 - len(cert_anchors[c][:max_anc]))
                    rec_keys = [k for k in sorted(kept_pos[c].keys()) if k not in af][-cap_c:]
                    rec_list = [kept_pos[c][k] for k in rec_keys]
                    if not rec_list:
                        continue
                    f0_gpu = _to_gpu(init_feat_fi[c])
                    gt0_gpu = init_gt_1008[c].to(device, non_blocking=True)
                    sidx = init_self_idx[c]
                    alists = [[] for _ in range(gt0_gpu.shape[0])]
                    alists[sidx] = rec_list
                    n_bwd_calls += 1
                    bc = engine.run_bank_caca_probe(f0_gpu, gt0_gpu, alists)
                    cs_b, cr_b, lb_b, br_b = float(bc["C_self"][sidx]), float(bc["C_rival"][sidx]), float(bc["L_bg"][sidx]), float(bc["bwd_r"][sidx])
                    gam_b = br_b * max(0.0, cs_b - cr_b)
                    if gam_b < 0.30 or lb_b > 0.55 or cr_b > cs_b + 0.08:
                        n_bwd_calls += 1
                        sr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, ent) for ent in rec_list])
                        ev_active = False
                        for qi, ent in enumerate(rec_list):
                            if float(sr["gamma"][qi]) < 0.28 or float(sr["L_bg"][qi]) > 0.55 or float(sr["C_rival"][qi]) > float(sr["C_self"][qi]) + 0.05:
                                kept_pos[c].pop(ent.frame_idx, None)
                                n_evictions += 1
                                if ent.frame_idx in used_recent_fids[c]:
                                    ev_active = True
                        if ev_active:
                            redecode_idxs.append(idx)

                if redecode_idxs:
                    sp_re, pt_re = [], []
                    for c in active_cids:
                        if is_cyclemem:
                            sb, pb = gather_dual_slots(kept_pos[c], abs_slots[c][-1] if abs_slots[c] else None, cert_anchors[c], "tpos", 3, fi)
                        else:
                            sb, pb = gather_cyclegov_slots(kept_pos[c], abs_slots[c], cert_anchors[c], max_anc)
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
                        if is_cg and (cfg.enable_cycle_admit_gate or cfg.enable_cf_abs or cfg.enable_withdraw):
                            res_obj_logits[idx:idx+1] = res_re.obj_score_logits[idx:idx+1]
                            res_r_obj[idx:idx+1] = res_re.r_obj[idx:idx+1]

            kappa = compute_kappa_with_new(out_low_masks, new_gt_288_list)
            up_masks = F.interpolate(out_low_masks.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False)

            # CycleGov Event-Triggered Current-Frame Verification + Active Counterfactual Absence Injection + Withdrawal
            withdrawn_set: Set[int] = set()
            cf_failed_set: Set[int] = set()
            if is_cg and (cfg.enable_cycle_admit_gate or cfg.enable_cf_abs or cfg.enable_withdraw):
                for idx, c in enumerate(active_cids):
                    if not auditable_cls[c]:
                        continue
                    s_logit = float(res_obj_logits[idx, 0].item())
                    kap_v = float(kappa[idx])
                    if s_logit <= 0.0:
                        absent_state[c] = True
                        consec_fail[c] += 1
                        continue
                    need_check = (
                        (fi % cfg.audit_cadence == 0)
                        or absent_state[c]
                        or (s_logit < cfg.event_slogit_thr)
                        or (kap_v < cfg.event_kappa_thr)
                    )
                    if not need_check:
                        # Clean confident frame while not absent -> decay failure streak
                        consec_fail[c] = 0
                        continue

                    f0_gpu = _to_gpu(init_feat_fi[c])
                    gt0_gpu = init_gt_1008[c].to(device, non_blocking=True)
                    sidx = init_self_idx[c]
                    n_bwd_calls += 1
                    cr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, entries[idx])])
                    gam_c = float(cr["gamma"][0])
                    cs_c = float(cr["C_self"][0])
                    cr_c = float(cr["C_rival"][0])
                    lbg_c = float(cr["L_bg"][0])

                    # 0.1 ms pre-memory visual prototype fidelity + Rival Margin
                    cos_self, rm_val = 1.0, 1.0
                    cur_bin = out_low_masks[idx, 0] > 0.0
                    C_f, H_f, W_f = feat_t.pre_mem_map.shape
                    m_low = F.interpolate(cur_bin.float()[None, None], size=(H_f, W_f), mode="area")[0, 0].reshape(-1)
                    if m_low.sum() > 1e-4 and c in obj_proto:
                        p_vec = F.normalize((feat_t.pre_mem_map.reshape(C_f, -1) * m_low.unsqueeze(0)).sum(dim=1), dim=0)
                        cos_self = float(torch.dot(p_vec, obj_proto[c]).item())
                        rivals = [obj_proto[rc] for rc in obj_proto if rc != c]
                        if rivals:
                            max_rc = max(float(torch.dot(p_vec, rv).item()) for rv in rivals)
                            rm_val = cos_self - max_rc

                    is_hijack = (cr_c > cs_c + cfg.rival_margin_thr) and (kap_v < cfg.withdraw_hijack_kappa or cs_c < 0.25)
                    is_bg_hall = (gam_c < cfg.gamma_fail_thr) or (lbg_c > cfg.lbg_fail_thr)
                    is_dual_echo = (
                        cfg.enable_dual_echo
                        and (gam_c < cfg.echo_gamma_thr or lbg_c > cfg.echo_lbg_thr or cr_c > cs_c + 0.12)
                        and (cos_self < cfg.echo_cos_thr or rm_val < cfg.echo_rm_thr)
                    )

                    if is_hijack or is_bg_hall or is_dual_echo:
                        consec_fail[c] += 1
                        cf_failed_set.add(c)
                        if cfg.enable_cf_abs and (is_hijack or is_dual_echo or consec_fail[c] >= 2):
                            absent_state[c] = True
                            cf_ent = encode_counterfactual_absence(engine, feat_t, fi, allow_empty=True)
                            abs_slots[c].append(cf_ent)
                            if len(abs_slots[c]) > cfg.k_abs_slots:
                                abs_slots[c] = abs_slots[c][-cfg.k_abs_slots:]
                            n_cf_inj += 1

                        if cfg.enable_withdraw:
                            wd_hijack = is_hijack and (s_logit < cfg.withdraw_hijack_slogit)
                            wd_bg = is_bg_hall and (consec_fail[c] >= cfg.withdraw_consec_fail) and (s_logit < cfg.withdraw_max_slogit)
                            wd_echo = is_dual_echo and (consec_fail[c] >= cfg.echo_consec_fail)
                            if wd_hijack or wd_bg or wd_echo:
                                withdrawn_set.add(c)
                                n_withdraw += 1
                    else:
                        # Verified real presence! Check asymmetric re-entry if currently absent
                        if absent_state[c] and cfg.use_hysteresis:
                            if gam_c >= cfg.gamma_reentry_thr and lbg_c <= cfg.lbg_reentry_thr and cs_c > cr_c:
                                absent_state[c] = False
                                consec_fail[c] = 0
                                abs_slots[c].clear()
                            else:
                                # Ambiguous frame during absence -> keep absence memory intact, withdraw if enabled & weak
                                if cfg.enable_withdraw and s_logit < cfg.withdraw_max_slogit:
                                    withdrawn_set.add(c)
                                    n_withdraw += 1
                        else:
                            absent_state[c] = False
                            consec_fail[c] = 0

            # Memory update + mask output
            for idx, c in enumerate(active_cids):
                s_logit = float(res_obj_logits[idx, 0].item())
                r_raw = float(res_r_obj[idx].item())
                kap_v = float(kappa[idx])

                if cfg.mode == "sam3":
                    kept_pos[c][fi] = entries[idx]
                elif cfg.mode == "q50":
                    eff_q = r_raw if s_logit > 0.0 else 0.0
                    hit_prune = bool(score_hist[c]) and (eff_q < float(np.quantile(score_hist[c], 0.5)))
                    score_hist[c].append(eff_q)
                    if not hit_prune:
                        kept_pos[c][fi] = entries[idx]
                else:
                    r_eff = r_raw * kap_v
                    if s_logit > 0.0:
                        if c not in cf_failed_set and (not (is_cg and cfg.use_hysteresis and absent_state[c])):
                            admit = True if len(score_hist[c]) == 0 else (r_eff >= float(np.quantile(score_hist[c], 0.5)))
                            score_hist[c].append(r_eff)
                            if admit and r_eff > 0.01:
                                kept_pos[c][fi] = entries[idx]
                                if not (is_cg and cfg.use_hysteresis and absent_state[c]):
                                    abs_slots[c].clear()
                            # Diverse anchor promotion
                            if max_anc > 0 and (fi % 4 == 0) and r_raw >= 0.80 and kap_v >= 0.98:
                                f0_gpu = _to_gpu(init_feat_fi[c])
                                gt0_gpu = init_gt_1008[c].to(device, non_blocking=True)
                                sidx = init_self_idx[c]
                                n_bwd_calls += 1
                                cr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, entries[idx])])
                                if float(cr["gamma"][0]) >= 0.65 and float(cr["L_bg"][0]) <= 0.18 and float(cr["C_rival"][0]) <= 0.05:
                                    cur_bin = out_low_masks[idx, 0] > 0.0
                                    C_f, H_f, W_f = feat_t.pre_mem_map.shape
                                    m_low = F.interpolate(cur_bin.float()[None, None], size=(H_f, W_f), mode="area")[0, 0].reshape(-1)
                                    if m_low.sum() > 1e-4:
                                        p_vec = F.normalize((feat_t.pre_mem_map.reshape(C_f, -1) * m_low.unsqueeze(0)).sum(dim=1), dim=0)
                                        ref_vecs = [obj_proto[c]] + [x[1] for x in cert_anchors[c]]
                                        max_sim = max(float(torch.dot(p_vec, rv).item()) for rv in ref_vecs)
                                        sim_to_0 = float(torch.dot(p_vec, obj_proto[c]).item())
                                        if max_sim < 0.94 and sim_to_0 >= 0.45:
                                            anc_ent = copy.copy(entries[idx])
                                            anc_ent.use_temporal_pe = True
                                            anc_ent.is_cond = False
                                            if len(cert_anchors[c]) < max_anc:
                                                cert_anchors[c].append((anc_ent, p_vec, float(cr["gamma"][0])))
                                            else:
                                                sims0 = [float(torch.dot(x[1], obj_proto[c]).item()) for x in cert_anchors[c]]
                                                rep = int(np.argmax(sims0))
                                                if sim_to_0 < sims0[rep]:
                                                    cert_anchors[c][rep] = (anc_ent, p_vec, float(cr["gamma"][0]))
                    elif s_logit <= cfg.passive_abs_thr:
                        ae = entries[idx]
                        if is_cg and (cfg.enable_cycle_admit_gate or cfg.enable_cf_abs or cfg.enable_withdraw):
                            ae._allow_empty = False  # passive abs_slot still guarded on empty positive bank
                            absent_state[c] = True
                        abs_slots[c].append(ae)
                        if len(abs_slots[c]) > cfg.k_abs_slots:
                            abs_slots[c] = abs_slots[c][-cfg.k_abs_slots:]

                if c in withdrawn_set:
                    frame_masks_bool[c] = np.zeros((vid_h, vid_w), dtype=bool)
                else:
                    frame_masks_bool[c] = (up_masks[idx, 0] > 0.0).cpu().numpy()

        label = np.zeros((vid_h, vid_w), dtype=np.uint8)
        for c in sorted(frame_masks_bool):
            label[frame_masks_bool[c]] = c
        preds[fi] = label

        if fi > 0 and fi in gts:
            g = gts[fi]
            for c, (start_li, _) in first.items():
                if start_li >= fi:
                    continue
                pm, gm = (label == c), (g == c)
                shown = bool(pm.sum() > FALSE_ALARM_SHARE * vid_h * vid_w)
                present = bool(gm.any())
                if present:
                    inter = int((pm & gm).sum())
                    union = int((pm | gm).sum())
                    err = (inter / union < 0.5) if union > 0 else False
                else:
                    err = shown
                absent_rows.append((seq["seq_tag"], fid, int(c), bool(err), shown, present))

    return preds, absent_rows, {"n_cf_inj": n_cf_inj, "n_withdraw": n_withdraw, "n_evictions": n_evictions, "n_bwd": n_bwd_calls}


def compute_fwr(base_rows: List[Tuple], cand_rows: List[Tuple]) -> float:
    bmap = {(r[0], r[1], r[2]): r for r in base_rows}
    cmap = {(r[0], r[1], r[2]): r for r in cand_rows}
    right = [k for k, r in bmap.items() if r[5] and not r[3]]
    if not right:
        return 0.0
    return round(100.0 * sum(1 for k in right if not cmap[k][4]) / len(right), 2)


def run_dataset_lab(engine: SharedBackboneEngine, dataset: str, data_root: str, jpg_cache: str) -> Dict:
    seqs = load_dataset_sequences(dataset, data_root)
    cache_ds = "sarrarp" if dataset == "sarrarp_dev" else dataset

    print(f"\n================ CYCLEGOV DEV LAB: {dataset} ({len(seqs)} seqs) ================", flush=True)
    ev_map = {cfg.name: FastExactEvaluator(is_ev18=False) for cfg in VARIANTS}
    abs_map: Dict[str, List[Tuple[str, int, int, bool, bool, bool]]] = {cfg.name: [] for cfg in VARIANTS}
    cf_map = {cfg.name: 0 for cfg in VARIANTS}
    wd_map = {cfg.name: 0 for cfg in VARIANTS}
    evict_map = {cfg.name: 0 for cfg in VARIANTS}
    sec_map = {cfg.name: 0.0 for cfg in VARIANTS}

    t_all = time.perf_counter()
    for si, s in enumerate(seqs):
        st = s["seq_tag"]
        H, W = cv2.imread(s["frame_files"][0]).shape[:2]
        first = first_appearances(s, H, W)
        if not first:
            continue
        t_s = time.perf_counter()
        jpg_dir = get_cached_jpg_dir(cache_ds, st, s["frame_files"], jpg_cache)
        images, vid_h, vid_w = engine.load_video_tensors(jpg_dir, offload_video_to_cpu=True)
        feats_cpu = []
        for fi in range(len(images)):
            f = engine.extract_features(images, fi)
            feats_cpu.append(FrameFeatures(
                frame_idx=fi,
                image=f.image.cpu(),
                vision_feats=[x.cpu() for x in f.vision_feats],
                vision_pos=[x.cpu() for x in f.vision_pos],
                feat_sizes=f.feat_sizes,
                pre_mem_map=f.pre_mem_map.cpu(),
            ))
        n_f = len(images)
        del images
        gts = load_seq_gts(s, H, W)
        dt_bb = time.perf_counter() - t_s

        for cfg in VARIANTS:
            t0 = time.perf_counter()
            preds, seq_abs, st_stats = run_cyclegov_seq_cached(engine, s, feats_cpu, vid_h, vid_w, first, gts, cfg)
            ev_map[cfg.name].add_sequence(s["dataset_id"], s["seq_tag"], sorted(first.keys()), preds, gts)
            abs_map[cfg.name].extend(seq_abs)
            cf_map[cfg.name] += st_stats["n_cf_inj"]
            wd_map[cfg.name] += st_stats["n_withdraw"]
            evict_map[cfg.name] += st_stats["n_evictions"]
            sec_map[cfg.name] += time.perf_counter() - t0

        del feats_cpu, gts
        torch.cuda.empty_cache()
        print(f"  [{si+1}/{len(seqs)}] {st:16s} ({n_f:3d}f): bb={dt_bb:.1f}s, 12-var total={time.perf_counter()-t_s:.1f}s", flush=True)

    results = {}
    base_abs_rows = abs_map[VARIANTS[0].name]
    print(f"\n--- {dataset} SUMMARY ({time.perf_counter()-t_all:.1f}s total) ---", flush=True)
    print(f"{'Variant':24s} | {'bIoU':5s} | {'mcIoU*':6s} | {'cls_gt':6s} | {'cls_un':6s} | {'Err':5s} | {'FP':5s} | {'Vis':4s} | {'PresBA':6s} | {'FWR%':5s} | {'CF':4s} | {'WD':4s} | {'sec':5s}", flush=True)
    print("-" * 120, flush=True)

    for cfg in VARIANTS:
        all_abs = abs_map[cfg.name]
        fwr = compute_fwr(base_abs_rows, all_abs)
        m = ev_map[cfg.name].compute()
        ab = compute_p1_absent_summary(all_abs)
        dt = sec_map[cfg.name]
        results[cfg.name] = {
            "bIoU": m["challenge_iou"],
            "mcIoU*": m.get("mciou_instantiable", 0.0),
            "cls_gt": m.get("ciou_cls_gt", 0.0),
            "cls_union": m.get("ciou_cls_union", 0.0),
            "errors": ab["errors"],
            "fp": ab["false_presence"],
            "vis": ab["visible_errors"],
            "pres_f1": ab["presence_macro_f1"],
            "pres_ba": ab["presence_ba"],
            "fwr_pct": fwr,
            "cf_inj": cf_map[cfg.name],
            "withdraw": wd_map[cfg.name],
            "evictions": evict_map[cfg.name],
            "sec": round(dt, 1),
        }
        print(f"{cfg.name:24s} | {m['challenge_iou']:5.2f} | {m.get('mciou_instantiable',0):6.2f} | "
              f"{m.get('ciou_cls_gt',0):6.2f} | {m.get('ciou_cls_union',0):6.2f} | "
              f"{ab['errors']:5d} | {ab['false_presence']:5d} | {ab['visible_errors']:4d} | "
              f"{ab['presence_ba']:6.4f} | {fwr:5.2f} | {cf_map[cfg.name]:4d} | {wd_map[cfg.name]:4d} | {dt:5.1f}", flush=True)

    torch.cuda.empty_cache()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="ev17_train,cholec_dev,sarrarp_dev")
    p.add_argument("--data-base", default="/root/autodl-tmp/gemini_ipcai")
    p.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    p.add_argument("--jpg-cache", default="/root/autodl-tmp/gemini_ipcai/jpg_cache")
    p.add_argument("--out-json", default="/root/autodl-tmp/gemini_ipcai/results/cyclegov_dev_lab.json")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    dlist = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in dlist:
        assert d in ALLOWED_DEV, f"CycleGov lab is strictly DEV ONLY! Refused: {d}"

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    roots = {
        "ev17_train": os.path.join(args.data_base, "data/endovis_2017"),
        "cholec_dev": os.path.join(args.data_base, "data/CholecSeg8k"),
        "sarrarp_dev": os.path.join(args.data_base, "data_sar/prepared"),
    }
    all_res = {}
    for d in dlist:
        all_res[d] = run_dataset_lab(engine, d, roots[d], args.jpg_cache)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(all_res, f, indent=2)

    print(f"\n[CYCLEGOV-LAB] Saved complete 3-dev-set ablation to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
