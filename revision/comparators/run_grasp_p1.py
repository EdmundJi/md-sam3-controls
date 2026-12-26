"""Turbo Single-Pass Shared-Backbone Protocol P1 Runner for GraSP 1fps (Strict Train/Test Guard).

High-efficiency GPU architecture (targets 90-99% RTX 5090 utilization, ~4-5x faster):
  1. Batched ViT backbone extraction (batch_size=8) saturating Tensor Cores.
  2. 100% GPU-resident bf16 feature cache (~6.4 GB for 600f, shared vision_pos ONCE, zero unused
     image copies for SimpleMaskEncoder) -> ZERO CPU<->GPU H2D/D2H stalls across all methods!
  3. Parallel 8-thread bit-exact JPEG decoding overlapped in a background prefetch thread with
     GPU computation -> ZERO 0% GPU idle valleys between segments!
  4. Async background PNG/NPZ/JSON writer thread -> ZERO disk stalls!
  5. Optional sharding (--shard-idx / --num-shards) to run 2 concurrent workers on 32GB GPU 1
     (~26GB VRAM, 98% flatline util) + --finalize-only to compile unified outputs.

SAFETY GUARD:
  Refuses split="test" unless --confirm-prereg-locked is explicitly passed!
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
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from cycle_methods import gather_dual_slots
from cyclegov_lab import (
    VARIANTS as CG_VARIANTS,
    CycleGovConfig,
    encode_counterfactual_absence,
    gather_cyclegov_slots,
)
from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_p1_dev import (
    FALSE_ALARM_SHARE,
    compute_kappa_with_new,
    compute_p1_absent_summary,
    first_appearances,
    select_slots_sam3_p1,
)
from src.data.extra_datasets import extract_class_masks

GRASP_TEST_CASES = {"CASE041", "CASE047", "CASE050", "CASE051", "CASE053"}
GRASP_SEGMENT = 600


def _resize_nn(m: np.ndarray, H: int, W: int) -> np.ndarray:
    return m if m.shape == (H, W) else cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)


def grasp_sequences_exact(root: str, split: str = "train") -> List[Dict]:
    """Exact replica of src/data/extra_datasets.py::grasp_sequences (read-only)."""
    root_p = Path(root)
    out = []
    for i, case in enumerate(sorted(p.name for p in (root_p / "frames").glob("CASE*"))):
        gt_only = split.endswith("_gt")
        if (split.split("_")[0] == "test") != (case in GRASP_TEST_CASES):
            continue
        frames = sorted(int(p.stem) for p in (root_p / "frames" / case).glob("*.jpg"))
        masks = root_p / "annotations" / "segmentations" / case

        def gt(fid, H, W, masks=masks):
            p = masks / f"{fid:05d}.png"
            if not p.exists():
                return None
            return _resize_nn(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), H, W)

        for k in range(0, len(frames), GRASP_SEGMENT):
            ids = frames[k:k + GRASP_SEGMENT]
            start = next(
                (j for j, fid in enumerate(ids) if (masks / f"{fid:05d}.png").exists() and gt(fid, 800, 1280).any()),
                None,
            )
            if start is None or len(ids) - start < 40:
                continue
            ids = ids[start:]
            if gt_only:
                ids = [fid for fid in ids if (masks / f"{fid:05d}.png").exists()]
            out.append({
                "seq_tag": f"{case}_s{k // GRASP_SEGMENT:02d}",
                "dataset_id": 3000 + 100 * i + k // GRASP_SEGMENT,
                "frame_files": [str(root_p / "frames" / case / f"{fid:05d}.jpg") for fid in ids],
                "frame_ids": ids,
                "init_frame_id": ids[0],
                "gt": gt,
            })
    return out


def resolve_method_cfg(name: str) -> CycleGovConfig:
    cg_by_name = {v.name: v for v in CG_VARIANTS}
    if name in cg_by_name:
        return copy.copy(cg_by_name[name])
    aliases = {
        "sam3": CycleGovConfig(name="sam3", mode="sam3"),
        "q50": CycleGovConfig(name="q50", mode="q50"),
        "pods_clean": CycleGovConfig(name="pods_clean", mode="pods", passive_abs_thr=-1.0),
        "pods_abs0": CycleGovConfig(name="pods_abs0", mode="pods", passive_abs_thr=0.0),
        "cdual33_evict_tpos": CycleGovConfig(name="cdual33_evict_tpos", mode="cyclemem", passive_abs_thr=-1.0),
        "cdual33_evict_safe": CycleGovConfig(
            name="cdual33_evict_safe", mode="cyclegov",
            max_anchors_multi=3, max_anchors_single=3, passive_abs_thr=-1.0,
            enable_cycle_admit_gate=False, enable_cf_abs=False, k_abs_slots=1,
            use_hysteresis=False, enable_withdraw=False,
        ),
        "cyclegov_mem": CycleGovConfig(
            name="cyclegov_mem", mode="cyclegov",
            max_anchors_multi=2, max_anchors_single=0, passive_abs_thr=0.0,
            enable_cycle_admit_gate=True, enable_cf_abs=False, k_abs_slots=1,
            use_hysteresis=False, enable_withdraw=False,
            gamma_fail_thr=0.18, lbg_fail_thr=0.62, rival_margin_thr=0.06,
        ),
    }
    if name in aliases:
        return aliases[name]
    raise ValueError(f"Unknown method: {name}")


def compute_kappa_fast(
    active_low_masks: torch.Tensor,
    new_gt_masks_288: Optional[List[torch.Tensor]] = None,
) -> np.ndarray:
    """Bit-exact vectorized cross-class exclusivity kappa (1 single GPU->CPU sync vs B^2)."""
    B_act = active_low_masks.shape[0]
    n_extra = len(new_gt_masks_288) if new_gt_masks_288 else 0
    if B_act + n_extra <= 1:
        return np.ones(B_act, dtype=np.float32)
    m_act = (active_low_masks[:, 0] > 0.0).to(torch.float32).reshape(B_act, -1)
    if n_extra > 0:
        m_ext = torch.stack([g.to(torch.float32).reshape(-1) for g in new_gt_masks_288], dim=0)
        m_all = torch.cat([m_act, m_ext], dim=0)
    else:
        m_all = m_act
    inter = m_act @ m_all.T  # [B_act, B_all]
    areas = m_act.sum(dim=1)  # [B_act]
    # Zero out self-overlap diagonal
    inter.fill_diagonal_(0.0)
    max_ov = inter.max(dim=1).values
    kap = torch.where(areas > 0.0, torch.clamp(1.0 - max_ov / areas.clamp_min(1.0), min=0.0), torch.ones_like(areas))
    return kap.cpu().numpy()


@torch.inference_mode()
def run_one_method_cached(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cached: List[FrameFeatures],
    vid_h: int,
    vid_w: int,
    first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
    cfg: CycleGovConfig,
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[int, np.ndarray]], Dict[str, Dict], List[Dict], List[Tuple], Dict]:
    """Run one method on cached FrameFeatures (zero-copy when already GPU-resident!)."""
    device = engine.device
    n_frames = len(feats_cached)
    frame_ids = seq["frame_ids"]
    sorted_cids = sorted(first.keys())
    starts_at: Dict[int, List[int]] = {}
    for c, (li0, _) in first.items():
        starts_at.setdefault(li0, []).append(c)

    save_lis = set(gts.keys()) | {0} | {li0 for li0, _ in first.values()}
    feats_on_gpu = feats_cached[0].vision_feats[0].is_cuda

    def _get_feat(fi: int) -> FrameFeatures:
        fc = feats_cached[fi]
        if feats_on_gpu:
            return fc
        vf = [x.to(device, non_blocking=True) for x in fc.vision_feats]
        vp = [x.to(device, non_blocking=True) for x in fc.vision_pos]
        H_top, W_top = fc.feat_sizes[-1]
        pm = vf[-1].squeeze(1).transpose(0, 1).view(-1, H_top, W_top)
        return FrameFeatures(
            frame_idx=fc.frame_idx,
            image=fc.image.to(device, non_blocking=True),
            vision_feats=vf,
            vision_pos=vp,
            feat_sizes=fc.feat_sizes,
            pre_mem_map=pm,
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

    init_feat_gpu: Dict[int, FrameFeatures] = {}   # always GPU-resident (1-7 frames total!)
    init_gt_1008_gpu: Dict[int, torch.Tensor] = {} # always GPU-resident!
    init_self_idx: Dict[int, int] = {}
    obj_proto: Dict[int, torch.Tensor] = {}
    auditable_cls: Dict[int, bool] = {c: True for c in sorted_cids}
    absent_state: Dict[int, bool] = {c: False for c in sorted_cids}
    consec_fail: Dict[int, int] = {c: 0 for c in sorted_cids}

    per_class_bits: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in sorted_cids}
    obj_logs: Dict[str, Dict] = {str(c): {"frames": [], "obj_score_logits": []} for c in sorted_cids}
    score_rows: List[Dict] = []
    preds_gt: Dict[int, np.ndarray] = {}
    absent_rows: List[Tuple] = []
    n_cf_inj, n_withdraw, n_evictions = 0, 0, 0

    for fi in range(n_frames):
        fid = int(frame_ids[fi])
        feat_t = _get_feat(fi)
        need_save = fi in save_lis

        new_cids = sorted(starts_at.get(fi, []))
        new_gt_288_list: List[torch.Tensor] = []
        if new_cids:
            init_dict = {c: first[c][1] for c in new_cids}
            enc_ids, enc_entries, gt_1008_new = engine.encode_init_gt_masks(feat_t, init_dict, non_overlap_mem=False)
            for idx, c in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi
                cond_entry[c] = ent0
                m_bool = first[c][1].astype(bool)
                if need_save:
                    per_class_bits[c][fi] = np.packbits(m_bool.ravel())
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(float(ent0.obj_score_logit), 3))
                if need_save:
                    score_rows.append({
                        "seq_tag": seq["seq_tag"], "fi": fi, "fid": fid, "class_id": c, "init_fi": fi,
                        "obj_score_logit": round(float(ent0.obj_score_logit), 4),
                        "r_obj": 1.0, "kappa": 1.0, "pred_area": int(m_bool.sum()),
                    })
                m_288 = (F.interpolate(gt_1008_new[idx:idx+1].float(), size=(288, 288), mode="nearest")[0, 0] > 0.5)
                new_gt_288_list.append(m_288)

            if use_bwd:
                gt_fi = gts.get(fi)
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
                    init_feat_gpu[c] = feat_t
                    init_gt_1008_gpu[c] = gt_all_1008
                    init_self_idx[c] = sidx
                    obj_proto[c] = protos_all[sidx].clone()
                    if is_cg:
                        frac0 = float((gt_all_1008[sidx, 0] > 0.5).float().mean().item())
                        toks0 = frac0 * (72 * 72)
                        s0 = engine.run_slots_caca_batch(feat_t, gt_all_1008, [(sidx, cond_entry[c])])
                        if toks0 < 10.0 or float(s0["gamma"][0]) < 0.60:
                            auditable_cls[c] = False

        active_cids = [c for c in sorted_cids if first[c][0] < fi]
        frame_masks_bool: Dict[int, np.ndarray] = {c: first[c][1].astype(bool) for c in new_cids} if need_save else {}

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
                    f0_gpu = init_feat_gpu[c]
                    gt0_gpu = init_gt_1008_gpu[c]
                    sidx = init_self_idx[c]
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
                        if is_cg:
                            res_obj_logits[idx:idx+1] = res_re.obj_score_logits[idx:idx+1]
                            res_r_obj[idx:idx+1] = res_re.r_obj[idx:idx+1]

            kappa = compute_kappa_fast(out_low_masks, new_gt_288_list)
            s_logits_list = res_obj_logits[:, 0].tolist()
            r_raw_list = res_r_obj.tolist()
            withdrawn_set: Set[int] = set()
            cf_failed_set: Set[int] = set()

            if is_cg and (cfg.enable_cycle_admit_gate or cfg.enable_cf_abs or cfg.enable_withdraw):
                for idx, c in enumerate(active_cids):
                    if not auditable_cls[c]:
                        continue
                    s_logit = float(s_logits_list[idx])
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
                        consec_fail[c] = 0
                        continue

                    f0_gpu = init_feat_gpu[c]
                    gt0_gpu = init_gt_1008_gpu[c]
                    sidx = init_self_idx[c]
                    cr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, entries[idx])])
                    gam_c, cs_c, cr_c, lbg_c = float(cr["gamma"][0]), float(cr["C_self"][0]), float(cr["C_rival"][0]), float(cr["L_bg"][0])

                    cos_self, rm_val = 1.0, 1.0
                    if cfg.enable_dual_echo:
                        cur_bin = out_low_masks[idx, 0] > 0.0
                        C_f, H_f, W_f = feat_t.pre_mem_map.shape
                        m_low = F.interpolate(cur_bin.float()[None, None], size=(H_f, W_f), mode="area")[0, 0].reshape(-1)
                        if m_low.sum() > 1e-4 and c in obj_proto:
                            p_vec = F.normalize((feat_t.pre_mem_map.float().reshape(C_f, -1) * m_low.unsqueeze(0)).sum(dim=1), dim=0)
                            cos_self = float(torch.dot(p_vec, obj_proto[c]).item())
                            rivals = [obj_proto[rc] for rc in obj_proto if rc != c]
                            if rivals:
                                rm_val = cos_self - max(float(torch.dot(p_vec, rv).item()) for rv in rivals)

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
                            wd_h = is_hijack and (s_logit < cfg.withdraw_hijack_slogit)
                            wd_b = is_bg_hall and (consec_fail[c] >= cfg.withdraw_consec_fail) and (s_logit < cfg.withdraw_max_slogit)
                            wd_e = is_dual_echo and (consec_fail[c] >= cfg.echo_consec_fail)
                            if wd_h or wd_b or wd_e:
                                withdrawn_set.add(c)
                                n_withdraw += 1
                    else:
                        if absent_state[c] and cfg.use_hysteresis:
                            if gam_c >= cfg.gamma_reentry_thr and lbg_c <= cfg.lbg_reentry_thr and cs_c > cr_c:
                                absent_state[c] = False
                                consec_fail[c] = 0
                                abs_slots[c].clear()
                            elif cfg.enable_withdraw and s_logit < cfg.withdraw_max_slogit:
                                withdrawn_set.add(c)
                                n_withdraw += 1
                        else:
                            absent_state[c] = False
                            consec_fail[c] = 0

            up_masks = F.interpolate(out_low_masks.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False) if need_save else None

            for idx, c in enumerate(active_cids):
                s_logit = float(s_logits_list[idx])
                r_raw = float(r_raw_list[idx])
                kap_v = float(kappa[idx])

                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(s_logit, 3))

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
                            if max_anc > 0 and (fi % 4 == 0) and r_raw >= 0.80 and kap_v >= 0.98:
                                f0_gpu = init_feat_gpu[c]
                                gt0_gpu = init_gt_1008_gpu[c]
                                sidx = init_self_idx[c]
                                cr = engine.run_slots_caca_batch(f0_gpu, gt0_gpu, [(sidx, entries[idx])])
                                if float(cr["gamma"][0]) >= 0.65 and float(cr["L_bg"][0]) <= 0.18 and float(cr["C_rival"][0]) <= 0.05:
                                    cur_bin = out_low_masks[idx, 0] > 0.0
                                    C_f, H_f, W_f = feat_t.pre_mem_map.shape
                                    m_low = F.interpolate(cur_bin.float()[None, None], size=(H_f, W_f), mode="area")[0, 0].reshape(-1)
                                    if m_low.sum() > 1e-4:
                                        p_vec = F.normalize((feat_t.pre_mem_map.float().reshape(C_f, -1) * m_low.unsqueeze(0)).sum(dim=1), dim=0)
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
                        if is_cg:
                            ae._allow_empty = False
                            absent_state[c] = True
                        abs_slots[c].append(ae)
                        if len(abs_slots[c]) > cfg.k_abs_slots:
                            abs_slots[c] = abs_slots[c][-cfg.k_abs_slots:]

                if need_save:
                    if c in withdrawn_set:
                        mb = np.zeros((vid_h, vid_w), dtype=bool)
                    else:
                        mb = (up_masks[idx, 0] > 0.0).cpu().numpy()
                    frame_masks_bool[c] = mb
                    per_class_bits[c][fi] = np.packbits(mb.ravel())
                    score_rows.append({
                        "seq_tag": seq["seq_tag"], "fi": fi, "fid": fid, "class_id": c, "init_fi": first[c][0],
                        "obj_score_logit": round(s_logit, 4), "r_obj": round(r_raw, 4),
                        "kappa": round(kap_v, 4), "pred_area": int(mb.sum()),
                    })

        if need_save:
            label = np.zeros((vid_h, vid_w), dtype=np.uint8)
            for c in sorted(frame_masks_bool):
                label[frame_masks_bool[c]] = c
            preds_gt[fi] = label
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

    return preds_gt, per_class_bits, obj_logs, score_rows, absent_rows, {
        "n_cf_inj": n_cf_inj, "n_withdraw": n_withdraw, "n_evictions": n_evictions
    }


def _save_clip_outputs(
    out_root: str,
    m: str,
    st: str,
    frame_ids: List[int],
    vid_h: int,
    vid_w: int,
    preds_gt: Dict[int, np.ndarray],
    per_cls_bits: Dict[int, Dict[int, np.ndarray]],
    seq_logs: Dict,
    seq_scores: List[Dict],
    seq_abs: List[Tuple],
    pv: Dict,
):
    mdir = os.path.join(out_root, m)
    pdir = os.path.join(mdir, "preds", st)
    os.makedirs(pdir, exist_ok=True)
    for li, pm in preds_gt.items():
        cv2.imwrite(os.path.join(pdir, f"{frame_ids[li]:05d}.png"), pm)

    cmdir = os.path.join(mdir, "class_masks")
    os.makedirs(cmdir, exist_ok=True)
    arrays = {}
    for c, tracked in per_cls_bits.items():
        fc = sorted(tracked)
        arrays[f"c{c}_frame_ids"] = np.array([frame_ids[li] for li in fc])
        arrays[f"c{c}_bits"] = np.stack([tracked[li] for li in fc])
    np.savez_compressed(os.path.join(cmdir, f"{st}.npz"), shape=np.array([vid_h, vid_w]), **arrays)

    cdir = os.path.join(mdir, "_seq_cache")
    os.makedirs(cdir, exist_ok=True)
    tmp_p = os.path.join(cdir, f"{st}.json.tmp")
    fin_p = os.path.join(cdir, f"{st}.json")
    with open(tmp_p, "w") as f:
        json.dump({"obj_logs": seq_logs, "score_rows": seq_scores, "absent_rows": seq_abs, "per_video": pv}, f)
    os.replace(tmp_p, fin_p)


def finalize_all_methods(seqs: List[Dict], method_names: List[str], out_root: str, split: str):
    """Compile final Claude-compatible metrics.json / object_logs.json / obj_scores.csv from _seq_cache."""
    for m in method_names:
        mdir = os.path.join(out_root, m)
        ev = FastExactEvaluator(is_ev18=False)
        all_abs, all_scores, all_rows = [], [], []
        all_logs = {}
        missing = 0
        for s in seqs:
            st = s["seq_tag"]
            cpath = os.path.join(mdir, "_seq_cache", f"{st}.json")
            if not os.path.exists(cpath):
                missing += 1
                continue
            cached = json.load(open(cpath))
            all_logs[st] = cached["obj_logs"]
            all_scores.extend(cached["score_rows"])
            all_abs.extend([tuple(x) for x in cached["absent_rows"]])
            all_rows.append(cached["per_video"])
            H, W = cv2.imread(s["frame_files"][0]).shape[:2]
            gts = {li: s["gt"](fid, H, W) for li, fid in enumerate(s["frame_ids"]) if s["gt"](fid, H, W) is not None}
            pdir = os.path.join(mdir, "preds", st)
            preds_gt = {}
            for li in gts:
                pp = os.path.join(pdir, f"{s['frame_ids'][li]:05d}.png")
                if os.path.exists(pp):
                    preds_gt[li] = cv2.imread(pp, cv2.IMREAD_GRAYSCALE)
            ev.add_sequence(s["dataset_id"], st, cached["per_video"]["classes"], preds_gt, gts)

        met = ev.compute()
        met["protocol"] = "P1"
        met["method"] = m
        met["dataset"] = f"grasp_{split}"
        met["missing_segments"] = missing
        met["p1_absent"] = compute_p1_absent_summary(all_abs)
        ab = met["p1_absent"]
        with open(os.path.join(mdir, "metrics.json"), "w") as f:
            json.dump(met, f, indent=2, default=float)
        with open(os.path.join(mdir, "per_video.json"), "w") as f:
            json.dump(all_rows, f, indent=1, default=float)
        with open(os.path.join(mdir, "object_logs.json"), "w") as f:
            json.dump(all_logs, f)
        if all_scores:
            with open(os.path.join(mdir, "obj_scores.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(all_scores[0].keys()))
                w.writeheader()
                w.writerows(all_scores)
        print(f"[GRASP-SUMMARY] {split} / {m:20s} (miss={missing}): bIoU={met['challenge_iou']:.2f} mcIoU*={met['mciou_instantiable']:.2f} "
              f"cls_gt={met['ciou_cls_gt']:.2f} cls_un={met['ciou_cls_union']:.2f} | "
              f"Err={ab['errors']} (FP={ab['false_presence']}, Vis={ab['visible_errors']}) | PresBA={ab['presence_ba']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/root/autodl-tmp/claude/data_new/GraSP")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--confirm-prereg-locked", action="store_true",
                    help="REQUIRED for split=test! Prevents accidental test peek before pre-registration.")
    ap.add_argument("--methods", default="sam3,pods_clean,pods_abs0,cdual33_evict_safe,cyclegov_mem")
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--out-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/p1_dev/grasp_train")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8, help="ViT backbone batch size")
    ap.add_argument("--io-workers", type=int, default=6, help="Parallel JPEG decode threads per worker")
    ap.add_argument("--gpu-cache-max-frames", type=int, default=750, help="Keep bf16 features resident on GPU up to this length")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--skip-finalize", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    args = ap.parse_args()

    if args.split == "test" and not args.confirm_prereg_locked:
        raise SystemExit("BLOCKED: split=test requires --confirm-prereg-locked after joint pre-registration!")

    method_names = [m.strip() for m in args.methods.split(",") if m.strip()]
    seqs = grasp_sequences_exact(args.data_root, args.split)

    if args.finalize_only:
        finalize_all_methods(seqs, method_names, args.out_root, args.split)
        return

    cfgs = {m: resolve_method_cfg(m) for m in method_names}
    my_seqs = [s for idx, s in enumerate(seqs) if (idx % args.num_shards) == args.shard_idx]
    print(f"[GRASP-TURBO] split={args.split} shard={args.shard_idx}/{args.num_shards} ({len(my_seqs)}/{len(seqs)} segs), "
          f"bs={args.batch_size}, io={args.io_workers}, methods={method_names}", flush=True)

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    # Filter to segments that still have at least one uncached method
    pending_items = []
    for s in my_seqs:
        st = s["seq_tag"]
        todo = [m for m in method_names if not os.path.exists(os.path.join(args.out_root, m, "_seq_cache", f"{st}.json"))]
        if todo:
            pending_items.append((s, todo))

    print(f"[GRASP-TURBO] shard={args.shard_idx}: {len(pending_items)} segments pending ({len(my_seqs)-len(pending_items)} already cached)", flush=True)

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

            # Immediately launch prefetch of segment idx_p + 1 while GPU processes current segment!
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
                preds_gt, per_cls_bits, seq_logs, seq_scores, seq_abs, st_stats = run_one_method_cached(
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
                    _save_clip_outputs, args.out_root, m, st, s["frame_ids"], vid_h, vid_w,
                    preds_gt, per_cls_bits, seq_logs, seq_scores, seq_abs, pv,
                ))
                msg_parts.append(f"{m}:FP={n_fp}/Vis={n_vis}({time.perf_counter()-tm:.1f}s)")

            del feats_cached
            torch.cuda.empty_cache()
            # Drain completed write futures to keep RAM bounded
            write_futs = [f for f in write_futs if not f.done()]
            vram_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
            print(f"  [S{args.shard_idx} {idx_p+1}/{len(pending_items)}] {st:14s} ({n_f:3d}f,{len(gts):2d}gt): "
                  f"io_wait={dt_wait:.1f}s bb={dt_bb:.1f}s peak={vram_gb:.1f}G | " + " ".join(msg_parts), flush=True)
    finally:
        prefetch_pool.shutdown(wait=True)
        for f in write_futs:
            f.result()
        writer_pool.shutdown(wait=True)

    print(f"[GRASP-TURBO-SHARD{args.shard_idx}-DONE] Elapsed {(time.perf_counter()-t_all)/60:.1f} min", flush=True)

    if not args.skip_finalize and args.num_shards == 1:
        finalize_all_methods(seqs, method_names, args.out_root, args.split)


if __name__ == "__main__":
    main()
