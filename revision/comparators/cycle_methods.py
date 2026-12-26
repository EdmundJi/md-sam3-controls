"""Production streaming & feature-cached implementation of Cycle-Audited Dual-Bank Surgical Memory.

Both streaming (run_cycle_dual_streaming) and feature-cached DEV evaluation (run_cycle_dual_cached)
share the EXACT same core stepper (_run_cycle_dual_core) -> 100% bit-for-bit parity between DEV lab
and test-set evaluation!

Key fixes & architecture:
  - Exact in-distribution SAM3 pointer temporal positions td = 1..len(ptrs) (never raw fi - frame_idx!)
  - Dynamic spatial slot fill: early in video before certified anchors accumulate, recent slots use all
    remaining capacity up to 6; once anchors are certified, up to max_anchors (2 or 3) occupy t_pos=1..K
    and recent motion slots occupy t_pos=K+1..6 (newest gets 6).
  - Permanent eviction pop from kept_pos removes poisoned frames from BOTH spatial memory and obj_ptrs.
  - Batched multi-object Backward-Cycle Audit (gamma = bwd_r * max(0, C_self - C_rival)) against ALL B
    Frame-0 ground-truth masks in ONE GPU call.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine
from methods import RunOutput


def compute_kappa(low_res_masks: torch.Tensor) -> np.ndarray:
    B = low_res_masks.shape[0]
    kappa = np.ones(B, dtype=np.float32)
    if B <= 1:
        return kappa
    bins = [(low_res_masks[b, 0] > 0.0) for b in range(B)]
    for b in range(B):
        ab = float(bins[b].sum().item())
        if ab > 0:
            max_ov = 0.0
            for j in range(B):
                if j == b:
                    continue
                ov = float((bins[b] & bins[j]).sum().item()) / ab
                if ov > max_ov:
                    max_ov = ov
            kappa[b] = max(0.0, 1.0 - max_ov)
    return kappa


def gather_dual_slots(
    recent_dict: Dict[int, MemEntry],
    abs_ent: Optional[MemEntry],
    cert_anchors: List[Tuple[MemEntry, torch.Tensor, float]],
    anchor_mode: str,   # "none" | "notpe" | "tpos" | "cond2"
    max_anchors: int,
    fi: int,
    max_ptrs: int = 15,
) -> Tuple[List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """Gather up to 6 spatial slots + up to 15 in-distribution object pointers (td=1..15)."""
    sp: List[Tuple[int, MemEntry]] = []
    anchor_fids: Set[int] = set()
    non_cond_anchors: List[MemEntry] = []

    if anchor_mode in ("notpe", "tpos"):
        active_anc = cert_anchors[:max_anchors]
        for idx_a, (a_ent, _, _) in enumerate(active_anc):
            sp.append((1 + idx_a, a_ent))  # t_pos=1..K (ignored when use_temporal_pe=False)
            anchor_fids.add(a_ent.frame_idx)
            non_cond_anchors.append(a_ent)
        n_recent_cap = 6 - len(active_anc)
    elif anchor_mode == "cond2":
        for a_ent, _, _ in cert_anchors[:max_anchors]:
            anchor_fids.add(a_ent.frame_idx)
        n_recent_cap = 6
    else:
        n_recent_cap = 6

    rec_items = {k: v for k, v in recent_dict.items() if k not in anchor_fids}
    if abs_ent is not None and abs_ent.frame_idx not in anchor_fids:
        # Guard against orphan NO_OBJ abs_slot dominating an empty positive recent bank
        if len(rec_items) > 0 or not getattr(abs_ent, "_require_pos", False):
            rec_items[abs_ent.frame_idx] = abs_ent

    rec_fis = sorted(rec_items.keys())[-n_recent_cap:]
    n_r = len(rec_fis)
    for idx_r, rfi in enumerate(rec_fis):
        t_pos = 7 - n_r + idx_r  # newest gets 6
        sp.append((t_pos, rec_items[rfi]))

    # Up to 15 pointers from surviving non-cond anchors + surviving recent history (newest first!)
    # Exact SAM3 in-distribution temporal offset td = 1, 2, ..., len(all_ents)
    ptr_pool: Dict[int, MemEntry] = {}
    for a_ent in non_cond_anchors:
        ptr_pool[a_ent.frame_idx] = a_ent
    for rfi in sorted(rec_items.keys())[-max_ptrs:]:
        ptr_pool[rfi] = rec_items[rfi]
    all_ents = sorted(ptr_pool.values(), key=lambda e: e.frame_idx, reverse=True)[:max_ptrs]
    pt = [(td, all_ents[td - 1]) for td in range(1, len(all_ents) + 1)]
    return sp, pt


@dataclass
class CycleDualConfig:
    anchor_mode: str = "tpos"        # "none" | "notpe" | "tpos" | "cond2"
    max_anchors: int = 2             # 2 for 4+2, 3 for 3+3, 2 for cond2
    ring_cap: int = 0                # 0 = keep clean history (pop evicted permanently); >0 = hard ring cap
    enable_evict: bool = True
    enable_parachute: bool = False
    audit_cadence: int = 4
    gamma_bank_thr: float = 0.30
    gamma_slot_thr: float = 0.28
    gamma_cert_thr: float = 0.65
    lbg_bank_thr: float = 0.55
    lbg_slot_thr: float = 0.55
    lbg_cert_thr: float = 0.18
    div_cos_max: float = 0.94
    div_cos_min: float = 0.45
    para_evict_min: int = 3          # trigger parachute if recent bank empty OR >= para_evict_min slots evicted
    para_gamma_margin: float = 0.06
    safe_audit_gate: bool = False    # orphan abs_slot guard + Frame-0 self-audit observability gate (n_tok>=10 & gamma_0>=0.60)


CYCLE_PRESETS: Dict[str, CycleDualConfig] = {
    # Rung 1: PODS (per-object decoupling + kappa + K_abs=1, no cycle audit)
    "pods_clean": CycleDualConfig(anchor_mode="none", max_anchors=0, enable_evict=False),
    # Rung 2A: Surgical Eviction ONLY (no dual anchors)
    "evict_only": CycleDualConfig(anchor_mode="none", max_anchors=0, enable_evict=True),
    # Rung 2B/C: Dual-Bank ONLY (no surgical eviction)
    "dual33_tpos": CycleDualConfig(anchor_mode="tpos", max_anchors=3, enable_evict=False),
    "dual33_notpe": CycleDualConfig(anchor_mode="notpe", max_anchors=3, enable_evict=False),
    "dual42_tpos": CycleDualConfig(anchor_mode="tpos", max_anchors=2, enable_evict=False),
    # Rung 3: Flagship Candidates (Dual-Bank + Surgical Cycle Eviction)
    "cdual42_evict_tpos": CycleDualConfig(anchor_mode="tpos", max_anchors=2, enable_evict=True),
    "cdual42_evict_notpe": CycleDualConfig(anchor_mode="notpe", max_anchors=2, enable_evict=True),
    "cdual33_evict_tpos": CycleDualConfig(anchor_mode="tpos", max_anchors=3, enable_evict=True),
    "cdual33_evict_safe": CycleDualConfig(anchor_mode="tpos", max_anchors=3, enable_evict=True, safe_audit_gate=True),
    "cdual33_evict_notpe": CycleDualConfig(anchor_mode="notpe", max_anchors=3, enable_evict=True),
    "cdual_evict_cond2": CycleDualConfig(anchor_mode="cond2", max_anchors=2, enable_evict=True),
    # Echo-chamber rescue variants (+ Safe Parachute when eviction empties or purges >=3 slots)
    "cdual42_evict_para": CycleDualConfig(
        anchor_mode="tpos", max_anchors=2, enable_evict=True, enable_parachute=True,
        gamma_bank_thr=0.35, gamma_slot_thr=0.30, lbg_bank_thr=0.50,
    ),
    "cdual42_notpe_para": CycleDualConfig(
        anchor_mode="notpe", max_anchors=2, enable_evict=True, enable_parachute=True,
        gamma_bank_thr=0.35, gamma_slot_thr=0.30, lbg_bank_thr=0.50,
    ),
    "evict_only_para": CycleDualConfig(
        anchor_mode="none", max_anchors=0, enable_evict=True, enable_parachute=True,
        gamma_bank_thr=0.35, gamma_slot_thr=0.30, lbg_bank_thr=0.50,
    ),
}


@torch.inference_mode()
def _run_cycle_dual_core(
    engine: SharedBackboneEngine,
    get_feat: Callable[[int], FrameFeatures],
    n_frames: int,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    cfg: CycleDualConfig,
    replay_delete_per_obj: Optional[List[Set[int]]] = None,
) -> Tuple[RunOutput, float]:
    """Unified core stepper for both streaming and feature-cached execution."""
    device = engine.device
    feat0 = get_feat(0)
    obj_ids, cond_entries, gt_masks_1008 = engine.encode_init_gt_masks(feat0, init_masks, non_overlap_mem=True)
    obj_protos, _ = engine.compute_pre_mem_prototypes(feat0, gt_masks_1008)
    B = len(obj_ids)

    gt0_288 = (F.interpolate(gt_masks_1008.float(), size=(288, 288), mode="nearest") > 0.5)[:, 0]
    area_hist: List[List[float]] = [[float(gt0_288[b].sum().item())] for b in range(B)]

    # Optional Frame-0 Self-Audit Observability Gate (1 batched 7ms call at fi=0!)
    # Disables noisy backward eviction for sub-resolution Frame-0 specks (<10 ViT tokens or self-gamma < 0.60)
    auditable_obj = [True] * B
    if cfg.safe_audit_gate:
        self0 = engine.run_slots_caca_batch(feat0, gt_masks_1008, [(b, cond_entries[b]) for b in range(B)])
        for b in range(B):
            frac0 = float(gt0_288[b].sum().item()) / float(288 * 288)
            toks0 = frac0 * (72 * 72)
            if toks0 < 10.0 or float(self0["gamma"][b]) < 0.60:
                auditable_obj[b] = False

    init_map = np.zeros((vid_h, vid_w), dtype=np.uint8)
    for oid in obj_ids:
        init_map[init_masks[oid].astype(bool)] = oid
    preds = {0: init_map}

    kept_pos: List[Dict[int, MemEntry]] = [{} for _ in range(B)]
    score_hist: List[List[float]] = [[] for _ in range(B)]
    abs_slot: List[Optional[MemEntry]] = [None] * B
    cert_anchors: List[List[Tuple[MemEntry, torch.Tensor, float]]] = [[] for _ in range(B)]

    tested_per_obj: List[List[int]] = [[] for _ in range(B)]
    deleted_per_obj: List[Set[int]] = [set() for _ in range(B)]
    evicted_per_obj: List[Set[int]] = [set() for _ in range(B)]

    last_para = [-999] * B
    n_resets = 0
    n_evictions = 0
    n_anchors = 0
    n_bwd_calls = 0

    t0 = time.perf_counter()

    for fi in range(1, n_frames):
        feat_t = get_feat(fi)

        # ---- 1. Gather slots ----
        if cfg.anchor_mode == "cond2":
            use_cond_all = [[cond_entries[b]] + [x[0] for x in cert_anchors[b][:cfg.max_anchors]] for b in range(B)]
        else:
            use_cond_all = [[cond_entries[b]] for b in range(B)]

        sp_all, pt_all = [], []
        for b in range(B):
            sb, pb = gather_dual_slots(
                kept_pos[b], abs_slot[b], cert_anchors[b],
                cfg.anchor_mode, cfg.max_anchors, fi,
            )
            sp_all.append(sb)
            pt_all.append(pb)

        anchor_fids_all = [
            {a_ent.frame_idx for a_ent, _, _ in cert_anchors[b][:cfg.max_anchors]}
            for b in range(B)
        ]
        used_recent_fids = [
            {e.frame_idx for _, e in sp_all[b] if e.frame_idx not in anchor_fids_all[b]}
            for b in range(B)
        ]

        # ---- 2. Forward decode ----
        res = engine.decode_step(
            feat_t, fi, n_frames,
            cond_per_obj=use_cond_all,
            spatial_per_obj=sp_all, ptr_per_obj=pt_all,
            multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
        )
        entries = engine.make_entries(fi, res)
        out_low_masks = res.low_res_masks.clone()
        res_obj_logits = res.obj_score_logits
        res_r_obj = res.r_obj

        # ---- Control replay short-circuit ----
        if replay_delete_per_obj is not None:
            for b in range(B):
                s_logit = float(res_obj_logits[b, 0].item())
                if s_logit > 0.0:
                    tested_per_obj[b].append(fi)
                    if fi not in replay_delete_per_obj[b]:
                        kept_pos[b][fi] = entries[b]
                        abs_slot[b] = None
                    else:
                        deleted_per_obj[b].add(fi)
                elif s_logit < -1.0:
                    abs_slot[b] = entries[b]
            preds[fi] = engine.masks_to_type_map(out_low_masks, obj_ids, vid_h, vid_w)
            continue

        # ---- 3. Periodic Bank-Level Backward-Cycle Audit + Batched Surgical Recent Eviction ----
        purged_this_frame = [False] * B
        if cfg.enable_evict and (fi % cfg.audit_cadence == 0):
            n_rec_audit = 6 - (len(cert_anchors[0][:cfg.max_anchors]) if cfg.anchor_mode in ("notpe", "tpos") else 0)
            audit_lists = []
            for b in range(B):
                if not auditable_obj[b]:
                    audit_lists.append([])
                    continue
                cap_b = 6 - (len(cert_anchors[b][:cfg.max_anchors]) if cfg.anchor_mode in ("notpe", "tpos") else 0)
                rec_keys = [k for k in sorted(kept_pos[b].keys()) if k not in anchor_fids_all[b]][-max(cap_b, 1):]
                rec_list = [kept_pos[b][k] for k in rec_keys]
                if len(rec_list) >= 1 and float(res_obj_logits[b, 0].item()) > 0.0:
                    audit_lists.append(rec_list)
                else:
                    audit_lists.append([])

            if any(len(al) >= 1 for al in audit_lists):
                n_bwd_calls += 1
                bc = engine.run_bank_caca_probe(feat0, gt_masks_1008, audit_lists)

                failing_objs = []
                bank_gamma = {}
                for b in range(B):
                    if len(audit_lists[b]) < 1:
                        continue
                    cs_b, cr_b, lb_b, br_b = float(bc["C_self"][b]), float(bc["C_rival"][b]), float(bc["L_bg"][b]), float(bc["bwd_r"][b])
                    gam_b = br_b * max(0.0, cs_b - cr_b)
                    bank_gamma[b] = gam_b
                    if gam_b < cfg.gamma_bank_thr or lb_b > cfg.lbg_bank_thr or cr_b > cs_b + 0.08:
                        failing_objs.append(b)

                redecode_objs = []
                need_parachute = []
                if failing_objs:
                    slot_queries = [(b, ent) for b in failing_objs for ent in audit_lists[b]]
                    n_bwd_calls += 1
                    sr = engine.run_slots_caca_batch(feat0, gt_masks_1008, slot_queries)

                    ev_count_b = {b: 0 for b in failing_objs}
                    evicted_active = {b: False for b in failing_objs}
                    for qi, (b, ent) in enumerate(slot_queries):
                        g_q, lb_q, cr_q, cs_q = float(sr["gamma"][qi]), float(sr["L_bg"][qi]), float(sr["C_rival"][qi]), float(sr["C_self"][qi])
                        if g_q < cfg.gamma_slot_thr or lb_q > cfg.lbg_slot_thr or cr_q > cs_q + 0.05:
                            kept_pos[b].pop(ent.frame_idx, None)
                            deleted_per_obj[b].add(ent.frame_idx)
                            evicted_per_obj[b].add(ent.frame_idx)
                            n_evictions += 1
                            ev_count_b[b] += 1
                            if ent.frame_idx in used_recent_fids[b]:
                                evicted_active[b] = True

                    for b in failing_objs:
                        if len(kept_pos[b]) == 0 or ev_count_b[b] >= cfg.para_evict_min:
                            if cfg.enable_parachute and (fi - last_para[b]) >= 8:
                                need_parachute.append(b)
                            elif evicted_active[b]:
                                redecode_objs.append(b)
                        elif evicted_active[b]:
                            redecode_objs.append(b)

                if need_parachute:
                    res_para = engine.decode_step(
                        feat_t, fi, n_frames,
                        cond_per_obj=use_cond_all,
                        spatial_per_obj=[
                            ([(1 + idx_a, a_ent) for idx_a, (a_ent, _, _) in enumerate(cert_anchors[b][:cfg.max_anchors])]
                             if cfg.anchor_mode in ("notpe", "tpos") else [])
                            for b in range(B)
                        ],
                        ptr_per_obj=[
                            ([(td, cert_anchors[b][td - 1][0]) for td in range(1, len(cert_anchors[b][:cfg.max_anchors]) + 1)]
                             if cfg.anchor_mode in ("notpe", "tpos") else [])
                            for b in range(B)
                        ],
                        multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
                    )
                    para_ents = engine.make_entries(fi, res_para)
                    n_bwd_calls += 1
                    pr = engine.run_slots_caca_batch(feat0, gt_masks_1008, [(b, para_ents[b]) for b in need_parachute])
                    for qi, b in enumerate(need_parachute):
                        g_para = float(pr["gamma"][qi])
                        g_old = bank_gamma.get(b, 0.0)
                        para_area = float((res_para.low_res_masks[b, 0] > 0.0).sum().item())
                        med_area = float(np.median(area_hist[b][-15:])) if area_hist[b] else para_area
                        bleed_jump = (len(cert_anchors[b]) == 0 and med_area > 50.0 and para_area > 2.2 * med_area)
                        if float(res_para.r_obj[b].item()) > 0.55 and g_para > g_old + cfg.para_gamma_margin and not bleed_jump:
                            # Clear poisoned recent bank and jump cleanly to anchor-reconstructed state!
                            kept_pos[b].clear()
                            abs_slot[b] = None
                            out_low_masks[b:b+1] = res_para.low_res_masks[b:b+1]
                            entries[b] = para_ents[b]
                            last_para[b] = fi
                            n_resets += 1
                            purged_this_frame[b] = False  # allow the clean parachute frame to seed fresh memory!
                        else:
                            # Parachute declined -> still re-decode from cleaned bank if active slots evicted
                            if b not in redecode_objs and len(kept_pos[b]) > 0:
                                redecode_objs.append(b)

                if redecode_objs:
                    sp_re, pt_re = [], []
                    for b in range(B):
                        sb, pb = gather_dual_slots(
                            kept_pos[b], abs_slot[b], cert_anchors[b],
                            cfg.anchor_mode, cfg.max_anchors, fi,
                        )
                        sp_re.append(sb)
                        pt_re.append(pb)
                    res_re = engine.decode_step(
                        feat_t, fi, n_frames,
                        cond_per_obj=use_cond_all,
                        spatial_per_obj=sp_re, ptr_per_obj=pt_re,
                        multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
                    )
                    re_ents = engine.make_entries(fi, res_re)
                    for b in redecode_objs:
                        out_low_masks[b:b+1] = res_re.low_res_masks[b:b+1]
                        entries[b] = re_ents[b]
                        if cfg.safe_audit_gate:
                            res_obj_logits = res_obj_logits.clone()
                            res_r_obj = res_r_obj.clone()
                            res_obj_logits[b:b+1] = res_re.obj_score_logits[b:b+1]
                            res_r_obj[b:b+1] = res_re.r_obj[b:b+1]

        # ---- 4. Per-Object Memory Admission + Certified Diverse View Anchor Promotion ----
        kappa = compute_kappa(out_low_masks)
        cert_res = None
        cert_objs = []
        if cfg.anchor_mode != "none" and cfg.max_anchors > 0 and (fi % 4 == 0):
            for b in range(B):
                if float(res_obj_logits[b, 0].item()) > 0.0 and not purged_this_frame[b]:
                    if float(res_r_obj[b].item()) >= 0.80 and float(kappa[b]) >= 0.98:
                        cert_objs.append(b)
            if cert_objs:
                n_bwd_calls += 1
                cert_res = engine.run_slots_caca_batch(feat0, gt_masks_1008, [(b, entries[b]) for b in cert_objs])
        cert_map = {b: qi for qi, b in enumerate(cert_objs)}

        for b in range(B):
            s_logit = float(res_obj_logits[b, 0].item())
            r_raw = float(res_r_obj[b].item())
            r_eff = r_raw * float(kappa[b])

            if s_logit > 0.0:
                tested_per_obj[b].append(fi)
                cur_bin = out_low_masks[b, 0] > 0.0
                ca = float(cur_bin.sum().item())
                if ca >= 25.0:
                    area_hist[b].append(ca)

                if purged_this_frame[b]:
                    deleted_per_obj[b].add(fi)
                else:
                    admit = True if len(score_hist[b]) == 0 else (r_eff >= float(np.quantile(score_hist[b], 0.5)))
                    score_hist[b].append(r_eff)
                    if admit and r_eff > 0.01:
                        kept_pos[b][fi] = entries[b]
                        abs_slot[b] = None
                        if cfg.ring_cap > 0 and len(kept_pos[b]) > cfg.ring_cap:
                            for old_k in sorted(kept_pos[b].keys())[:-cfg.ring_cap]:
                                kept_pos[b].pop(old_k, None)
                    else:
                        deleted_per_obj[b].add(fi)

                    if b in cert_map and cert_res is not None:
                        qi = cert_map[b]
                        gam_c = float(cert_res["gamma"][qi])
                        lbg_c = float(cert_res["L_bg"][qi])
                        cr_c = float(cert_res["C_rival"][qi])
                        if gam_c >= cfg.gamma_cert_thr and lbg_c <= cfg.lbg_cert_thr and cr_c <= 0.05:
                            C_f, H_f, W_f = feat_t.pre_mem_map.shape
                            m_low = F.interpolate(cur_bin.float()[None, None], size=(H_f, W_f), mode="area")[0, 0].reshape(-1)
                            if m_low.sum() > 1e-4:
                                p_vec = F.normalize((feat_t.pre_mem_map.reshape(C_f, -1) * m_low.unsqueeze(0)).sum(dim=1), dim=0)
                                ref_vecs = [obj_protos[b]] + [x[1] for x in cert_anchors[b]]
                                max_sim = max(float(torch.dot(p_vec, rv).item()) for rv in ref_vecs)
                                sim_to_0 = float(torch.dot(p_vec, obj_protos[b]).item())
                                if max_sim < cfg.div_cos_max and sim_to_0 >= cfg.div_cos_min:
                                    anc_ent = copy.copy(entries[b])
                                    if cfg.anchor_mode == "notpe":
                                        anc_ent.use_temporal_pe = False
                                        anc_ent.is_cond = False
                                    elif cfg.anchor_mode == "tpos":
                                        anc_ent.use_temporal_pe = True
                                        anc_ent.is_cond = False
                                    else:
                                        anc_ent.use_temporal_pe = True
                                        anc_ent.is_cond = True

                                    if len(cert_anchors[b]) < cfg.max_anchors:
                                        cert_anchors[b].append((anc_ent, p_vec, gam_c))
                                        n_anchors += 1
                                    else:
                                        sims0 = [float(torch.dot(x[1], obj_protos[b]).item()) for x in cert_anchors[b]]
                                        rep_idx = int(np.argmax(sims0))
                                        if sim_to_0 < sims0[rep_idx]:
                                            cert_anchors[b][rep_idx] = (anc_ent, p_vec, gam_c)
                                            n_anchors += 1
            else:
                if s_logit < -1.0:
                    ae = entries[b]
                    if cfg.safe_audit_gate:
                        ae._require_pos = True
                    abs_slot[b] = ae

        preds[fi] = engine.masks_to_type_map(out_low_masks, obj_ids, vid_h, vid_w)

    dt = time.perf_counter() - t0
    decisions = {
        "obj_ids": obj_ids,
        "tested_per_obj": tested_per_obj,
        "deleted_per_obj": [sorted(d) for d in deleted_per_obj],
        "evicted_per_obj": [sorted(e) for e in evicted_per_obj],
    }
    stats = {
        "n_resets": n_resets,
        "n_evictions": n_evictions,
        "n_anchors": n_anchors,
        "n_caca_probes": n_bwd_calls,
        "n_anchor_probes": 0,
    }
    return RunOutput(preds=preds, decisions=decisions, stats=stats), dt


@torch.inference_mode()
def run_cycle_dual_streaming(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    cfg: CycleDualConfig,
    replay_delete_per_obj: Optional[List[Set[int]]] = None,
) -> RunOutput:
    out, _ = _run_cycle_dual_core(
        engine,
        lambda fi: engine.extract_features(images, fi),
        len(images), vid_h, vid_w, init_masks, cfg,
        replay_delete_per_obj=replay_delete_per_obj,
    )
    return out


@torch.inference_mode()
def run_cycle_dual_cached(
    engine: SharedBackboneEngine,
    feats_cpu: List[FrameFeatures],
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    cfg: CycleDualConfig,
) -> Tuple[RunOutput, float]:
    device = engine.device

    def _get(fi: int) -> FrameFeatures:
        fc = feats_cpu[fi]
        return FrameFeatures(
            frame_idx=fc.frame_idx,
            image=fc.image.to(device, non_blocking=True),
            vision_feats=[x.to(device, non_blocking=True) for x in fc.vision_feats],
            vision_pos=[x.to(device, non_blocking=True) for x in fc.vision_pos],
            feat_sizes=fc.feat_sizes,
            pre_mem_map=fc.pre_mem_map.to(device, non_blocking=True).float(),
        )

    return _run_cycle_dual_core(engine, _get, len(feats_cpu), vid_h, vid_w, init_masks, cfg)
