"""All baseline, SOTA comparator, control, and novel memory methods on frozen SAM3.

Implemented on top of SharedBackboneEngine (single ViT backbone forward per frame):
  Baselines & Controls:
    - sam3, dm, ffo, rank, rank_fixslot, topk, stride5
    - twopath_shared (returns BOTH offline & online variants in ONE shared-backbone run!)
    - perm, shift (exact rate-matched random & temporally-matched circular-shift controls)
  SOTA Training-Free Comparators (faithful ports to frozen SAM3):
    - sam2long (Ding et al., ICCV 2025: P=3 tree, 3-multimask + exact obj_ptr, uncertainty pruning, key scaling [0.95, 1.05])
    - dam4sam  (Videnovic et al., CVPR 2025: 1 init + 3 RAM w/ tPE + 3 DRM w/o tPE, distractor bbox ratio <= 0.7)
    - samurai  (Yang et al., arXiv 2024: 8-D linear KF, alpha_kf=0.15 rerank, motion+score memory gate)
  Novel Method Family (strictly modular for DEV ablation E1 / E3 / E4):
    - pods     (Per-Object Decoupled, Occlusion-Safe & Non-Overlap Rank Memory)
    - tasa     (Log-Horizon Stratified + Free Multimask Epistemic Split Gate)
    - scar     (Single-Backbone Counterfactual Anchor Reset with CUSUM hysteresis)
    - scar_caca(SCAR + Event-Triggered Normalized 2-Frame CACA Backward Verification)
"""
from __future__ import annotations

import copy
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from engine_core import (
    DecodeResult,
    FrameFeatures,
    MemEntry,
    SharedBackboneEngine,
    calc_obj_reliability,
)


# =====================================================================
#  Helper utilities
# =====================================================================

def mask_iou_tensor(a: torch.Tensor, b: torch.Tensor) -> float:
    inter = float((a & b).sum().item())
    union = float((a | b).sum().item())
    if union == 0.0:
        return 1.0
    return inter / union


def mask_bbox(mask_bool: np.ndarray) -> Optional[np.ndarray]:
    """Return [x1, y1, x2, y2] tight bbox or None if empty."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    return np.array([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], dtype=np.float64)


def bbox_iou(b1: Optional[np.ndarray], b2: Optional[np.ndarray]) -> float:
    if b1 is None or b2 is None:
        return 0.0
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    u = a1 + a2 - inter
    return float(inter / u) if u > 0 else 0.0


def largest_cc(mask_bool: np.ndarray) -> Optional[np.ndarray]:
    if not mask_bool.any():
        return None
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if n_labels <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return labels == best


class LinearKalmanBBox:
    """8-D constant-velocity linear Kalman Filter for SAMURAI: [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, init_bbox_xyxy: Optional[np.ndarray]):
        self._std_pos = 1.0 / 20.0
        self._std_vel = 1.0 / 160.0
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float64)
        self.mean = None
        self.cov = None
        if init_bbox_xyxy is not None:
            self.initiate(init_bbox_xyxy)

    @staticmethod
    def xyxy_to_xywh(b: np.ndarray) -> np.ndarray:
        w = max(1.0, b[2] - b[0])
        h = max(1.0, b[3] - b[1])
        return np.array([b[0] + 0.5 * w, b[1] + 0.5 * h, w, h], dtype=np.float64)

    @staticmethod
    def xywh_to_xyxy(z: np.ndarray) -> np.ndarray:
        w = max(1.0, z[2])
        h = max(1.0, z[3])
        return np.array([z[0] - 0.5 * w, z[1] - 0.5 * h, z[0] + 0.5 * w, z[1] + 0.5 * h], dtype=np.float64)

    def initiate(self, bbox_xyxy: np.ndarray):
        z = self.xyxy_to_xywh(bbox_xyxy)
        self.mean = np.r_[z, np.zeros(4, dtype=np.float64)]
        scale = max(z[2], z[3], 10.0)
        std = [
            2 * self._std_pos * scale, 2 * self._std_pos * scale,
            2 * self._std_pos * scale, 2 * self._std_pos * scale,
            10 * self._std_vel * scale, 10 * self._std_vel * scale,
            10 * self._std_vel * scale, 10 * self._std_vel * scale,
        ]
        self.cov = np.diag(np.square(std))

    def predict(self) -> Optional[np.ndarray]:
        if self.mean is None:
            return None
        scale = max(self.mean[2], self.mean[3], 10.0)
        std_pos = [self._std_pos * scale] * 4
        std_vel = [self._std_vel * scale] * 4
        Q = np.diag(np.square(np.r_[std_pos, std_vel]))
        self.mean = self.F @ self.mean
        self.mean[2] = max(1.0, self.mean[2])
        self.mean[3] = max(1.0, self.mean[3])
        self.cov = self.F @ self.cov @ self.F.T + Q
        return self.xywh_to_xyxy(self.mean[:4])

    def update(self, bbox_xyxy: np.ndarray):
        if self.mean is None:
            self.initiate(bbox_xyxy)
            return
        z = self.xyxy_to_xywh(bbox_xyxy)
        scale = max(self.mean[2], self.mean[3], 10.0)
        R = np.diag(np.square([self._std_pos * scale] * 4))
        S = self.H @ self.cov @ self.H.T + R
        K = self.cov @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ self.mean
        self.mean = self.mean + K @ y
        self.mean[2] = max(1.0, self.mean[2])
        self.mean[3] = max(1.0, self.mean[3])
        self.cov = (np.eye(8) - K @ self.H) @ self.cov


def select_slots_from_dict(
    kept_dict: Dict[int, MemEntry],
    frame_idx: int,
    *,
    num_maskmem: int = 7,
    max_obj_ptrs: int = 16,
    mf_threshold: float = 0.01,
    must_include_prev: bool = True,
    stride: int = 1,
    score_override: Optional[Dict[int, float]] = None,
) -> Tuple[List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """Select spatial (up to 6) and pointer (up to 15) entries from kept_dict."""
    valid = []
    if stride == 1:
        for i in range(frame_idx - 1, 0, -1):
            ent = kept_dict.get(i)
            if ent is None:
                continue
            sc = score_override[i] if score_override is not None else ent.r_score
            if sc > mf_threshold:
                valid.insert(0, i)
            if len(valid) >= max_obj_ptrs - 1:
                break
        if must_include_prev:
            mi = frame_idx - 1
            if mi > 0 and mi not in valid:
                valid.append(mi)
    else:
        # Fixed temporal stride (XMem/Cutie style: frame_idx-1 + every r-th frame)
        cand = []
        if frame_idx - 1 > 0:
            cand.append(frame_idx - 1)
        first_r = ((frame_idx - 2) // stride) * stride
        cur = first_r
        while cur > 0 and len(cand) < max_obj_ptrs - 1:
            if cur not in cand:
                cand.append(cur)
            cur -= stride
        cand.sort()
        valid = [i for i in cand if i in kept_dict]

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


def select_slots_tasa(
    kept_dict: Dict[int, MemEntry],
    score_map: Dict[int, float],
    frame_idx: int,
    num_maskmem: int = 7,
    max_obj_ptrs: int = 16,
) -> Tuple[List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """Log-horizon stratified spatial selection (Direction 4: TASA).

    Partitions past lags into 6 exponential strata matching maskmem_tpos_enc[0..5]:
      t_pos=6 (newest): lag in [1, 2]
      t_pos=5:          lag in [3, 5]
      t_pos=4:          lag in [6, 11]
      t_pos=3:          lag in [12, 23]
      t_pos=2:          lag in [24, 47]
      t_pos=1 (oldest): lag in [48, 95]
    Within each non-empty stratum, selects the highest-scoring surviving entry.
    Also falls back to filling empty strata with most recent unused surviving entries
    so early frames use full capacity cleanly.
    """
    strata = [(48, 95), (24, 47), (12, 23), (6, 11), (3, 5), (1, 2)]  # t_pos = 1..6
    spatial = []
    used = set()
    for s_idx, (lo, hi) in enumerate(strata):
        t_pos = s_idx + 1
        cands = [
            fi for fi in kept_dict.keys()
            if lo <= (frame_idx - fi) <= hi and fi not in used
        ]
        if cands:
            best_fi = max(cands, key=lambda fi: (score_map.get(fi, kept_dict[fi].r_score), fi))
            spatial.append((t_pos, kept_dict[best_fi]))
            used.add(best_fi)

    # Pointers: up to max_obj_ptrs-1 most recent surviving frames
    recent_fis = sorted([fi for fi in kept_dict.keys() if fi < frame_idx], reverse=True)[:max_obj_ptrs - 1]
    ptrs = [(t_diff, kept_dict[fi]) for t_diff, fi in enumerate(recent_fis, start=1)]
    return spatial, ptrs


@dataclass
class RunOutput:
    """Standardized output of running any method on one video sequence."""
    preds: Dict[int, np.ndarray]                 # {local_idx: (H, W) uint8}
    extra_preds: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)  # e.g. online variant
    decisions: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)


# =====================================================================
#  1. Standard Joint Rules + Controls (sam3, dm, ffo, rank, topk, stride5, perm, shift)
# =====================================================================

def run_joint_rule(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    mode: str = "rank",
    *,
    tau_rel: float = 0.95,
    rho: float = 0.5,
    topk_size: int = 6,
    stride: int = 1,
    must_include_prev: bool = True,
    replay_delete_set: Optional[set] = None,
) -> RunOutput:
    """Run coupled/joint retention rules or rate-matched controls (perm/shift)."""
    n_frames = len(images)
    feat0 = engine.extract_features(images, 0)
    obj_ids, cond_entries, _ = engine.encode_init_gt_masks(feat0, init_masks, non_overlap_mem=True)
    B = len(obj_ids)

    preds = {0: np.zeros((vid_h, vid_w), dtype=np.uint8)}
    for oid in obj_ids:
        preds[0][init_masks[oid].astype(bool)] = oid

    kept_by_obj: List[Dict[int, MemEntry]] = [{} for _ in range(B)]
    group_scores: Dict[int, float] = {}
    score_hist: List[float] = []
    topk_heap: List[Tuple[float, int]] = []
    tested, deleted, scores_log = [], [], []

    for fi in range(1, n_frames):
        feat_t = engine.extract_features(images, fi)
        if mode == "ffo":
            res = engine.decode_anchor_probe(feat_t, fi, n_frames, cond_entries)
            tested.append(fi)
            deleted.append(fi)
            scores_log.append(round(res.G_group, 6))
            preds[fi] = engine.masks_to_type_map(res.low_res_masks, obj_ids, vid_h, vid_w)
            continue

        sp_all, pt_all = [], []
        for b in range(B):
            sb, pb = select_slots_from_dict(
                kept_by_obj[b], fi,
                must_include_prev=must_include_prev,
                stride=stride if mode == "stride5" else 1,
                score_override=group_scores,
            )
            sp_all.append(sb)
            pt_all.append(pb)

        res = engine.decode_step(
            feat_t, fi, n_frames,
            cond_per_obj=[[cond_entries[b]] for b in range(B)],
            spatial_per_obj=sp_all, ptr_per_obj=pt_all,
            multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
        )
        entries = engine.make_entries(fi, res)
        G = res.G_group
        tested.append(fi)
        scores_log.append(round(G, 6))

        evict_list = []
        if mode in ("sam3", "stride5"):
            keep_cur = True
        elif mode == "dm":
            keep_cur = G >= tau_rel
            if not keep_cur:
                evict_list.append(fi)
        elif mode in ("rank", "rank_fixslot"):
            if len(score_hist) == 0:
                keep_cur = True
            else:
                thr = float(np.quantile(score_hist, rho))
                keep_cur = G >= thr
            score_hist.append(G)
            if not keep_cur:
                evict_list.append(fi)
        elif mode == "topk":
            keep_cur = True
            topk_heap.append((G, fi))
            while len(topk_heap) > topk_size:
                j = min(range(len(topk_heap)), key=lambda idx: topk_heap[idx])
                _, ev_fi = topk_heap.pop(j)
                evict_list.append(ev_fi)
                if ev_fi == fi:
                    keep_cur = False
                else:
                    for b in range(B):
                        kept_by_obj[b].pop(ev_fi, None)
                    group_scores.pop(ev_fi, None)
        elif mode in ("perm", "shift", "replay"):
            assert replay_delete_set is not None
            keep_cur = fi not in replay_delete_set
            if not keep_cur:
                evict_list.append(fi)
        else:
            raise ValueError(f"Unknown joint mode: {mode}")

        if keep_cur:
            for b in range(B):
                kept_by_obj[b][fi] = entries[b]
            group_scores[fi] = G
        for ev_fi in evict_list:
            deleted.append(ev_fi)

        preds[fi] = engine.masks_to_type_map(res.low_res_masks, obj_ids, vid_h, vid_w)

    return RunOutput(
        preds=preds,
        decisions={"tested": tested, "deleted": deleted, "scores": scores_log},
        stats={"del_rate": len(deleted) / max(len(tested), 1), "n_switches": 0},
    )


# =====================================================================
#  2. Shared-Backbone Two-Path Tracker (exact parity at ~1.12x runtime!)
# =====================================================================

def run_twopath_shared(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    rho: float = 0.5,
) -> RunOutput:
    """Runs FFO (Path A, run_mem_encoder=False) + Rank (Path B) on ONE shared backbone pass."""
    n_frames = len(images)
    feat0 = engine.extract_features(images, 0)
    obj_ids, cond_entries, _ = engine.encode_init_gt_masks(feat0, init_masks, non_overlap_mem=True)
    B = len(obj_ids)

    init_map = np.zeros((vid_h, vid_w), dtype=np.uint8)
    for oid in obj_ids:
        init_map[init_masks[oid].astype(bool)] = oid

    preds_a = {0: init_map.copy()}
    preds_b = {0: init_map.copy()}
    preds_online = {0: init_map.copy()}
    kept_b: List[Dict[int, MemEntry]] = [{} for _ in range(B)]
    group_scores_b: Dict[int, float] = {}
    score_hist_b: List[float] = []
    g_a_list, g_b_list = [], []
    online_choices = []

    for fi in range(1, n_frames):
        feat_t = engine.extract_features(images, fi)
        # Path A: stateless anchor probe
        res_a = engine.decode_anchor_probe(feat_t, fi, n_frames, cond_entries)
        # Path B: causal rank rule
        sp_b, pt_b = [], []
        for b in range(B):
            sb, pb = select_slots_from_dict(kept_b[b], fi, must_include_prev=True, score_override=group_scores_b)
            sp_b.append(sb)
            pt_b.append(pb)
        res_b = engine.decode_step(
            feat_t, fi, n_frames,
            cond_per_obj=[[cond_entries[b]] for b in range(B)],
            spatial_per_obj=sp_b, ptr_per_obj=pt_b,
            multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
        )
        entries_b = engine.make_entries(fi, res_b)
        G_b = res_b.G_group
        G_a = res_a.G_group
        if len(score_hist_b) == 0 or G_b >= float(np.quantile(score_hist_b, rho)):
            for b in range(B):
                kept_b[b][fi] = entries_b[b]
            group_scores_b[fi] = G_b
        score_hist_b.append(G_b)

        g_a_list.append(G_a)
        g_b_list.append(G_b)
        map_a = engine.masks_to_type_map(res_a.low_res_masks, obj_ids, vid_h, vid_w)
        map_b = engine.masks_to_type_map(res_b.low_res_masks, obj_ids, vid_h, vid_w)
        preds_a[fi] = map_a
        preds_b[fi] = map_b
        pick_b = G_b > G_a
        online_choices.append(1 if pick_b else 0)
        preds_online[fi] = map_b if pick_b else map_a

    # Offline per-video selector (ties keep A, matching Eq. 3)
    pick_b_vid = float(np.mean(g_b_list)) > float(np.mean(g_a_list))
    preds_offline = preds_b if pick_b_vid else preds_a
    n_sw = sum(1 for i in range(1, len(online_choices)) if online_choices[i] != online_choices[i - 1])
    return RunOutput(
        preds=preds_offline,
        extra_preds={"online": preds_online, "ffo": preds_a, "rank": preds_b},
        stats={
            "picked_path": "B" if pick_b_vid else "A",
            "mean_G_a": float(np.mean(g_a_list)),
            "mean_G_b": float(np.mean(g_b_list)),
            "online_switches": n_sw,
            "online_switches_per_100": 100.0 * n_sw / max(len(online_choices), 1),
        },
    )


# =====================================================================
#  3. SOTA Training-Free Comparators (SAM2Long, DAM4SAM, SAMURAI)
# =====================================================================

def run_sam2long(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    *,
    num_pathways: int = 3,
    delta_iou: float = 0.1,
    delta_conf: float = 2.0,
    w_low: float = 0.95,
    w_high: float = 1.05,
) -> RunOutput:
    """Faithful port of SAM2Long (Ding et al., ICCV 2025) on frozen SAM3 with shared backbone."""
    n_frames = len(images)
    feat0 = engine.extract_features(images, 0)
    obj_ids, cond_entries, _ = engine.encode_init_gt_masks(feat0, init_masks, non_overlap_mem=True)
    B = len(obj_ids)

    init_map = np.zeros((vid_h, vid_w), dtype=np.uint8)
    for oid in obj_ids:
        init_map[init_masks[oid].astype(bool)] = oid

    # Maintain P pathways independently per object (sharing backbone features!)
    # Each pathway: {"score": float, "entries": {fi: MemEntry}, "masks": {fi: np.ndarray(bool 288x288)}}
    obj_pathways: List[List[Dict[str, Any]]] = [
        [{"score": 0.0, "entries": {}, "masks": {}}] for _ in range(B)
    ]
    online_masks_per_obj: List[Dict[int, np.ndarray]] = [{} for _ in range(B)]

    for fi in range(1, n_frames):
        feat_t = engine.extract_features(images, fi)

        for b in range(B):
            pws = obj_pathways[b]
            cands = []
            max_abs_occ = 0.0

            for pw in pws:
                # 1. Object-aware memory filter: backward scan iou > 0.1 and occ_logit > 0, up to 6
                valid_ents = []
                for prev_fi in sorted(pw["entries"].keys(), reverse=True):
                    ent = pw["entries"][prev_fi]
                    if ent.iou_score > delta_iou and ent.obj_score_logit > 0.0:
                        valid_ents.append(ent)
                        if len(valid_ents) == 6:
                            break
                valid_ents.reverse()  # oldest -> newest

                # 2. Memory attention modulation: sort [cond_0] + valid_ents ascending by occ_logit,
                #    assign linearly spaced weights in [0.95, 1.05]
                all_mem = [cond_entries[b]] + valid_ents
                # Compute rank order by obj_score_logit ascending
                order = np.argsort([e.obj_score_logit for e in all_mem])
                if len(all_mem) > 1:
                    lin_w = np.linspace(w_low, w_high, len(all_mem))
                else:
                    lin_w = np.array([1.0])
                scales = [1.0] * len(all_mem)
                for rank_i, orig_i in enumerate(order):
                    scales[orig_i] = float(lin_w[rank_i])

                # Spatial slots: oldest gets smaller t_pos, newest gets t_pos=6
                n_v = len(valid_ents)
                sp_list = [(7 - n_v + idx, valid_ents[idx]) for idx in range(n_v)]
                # Pointer slots: up to 15 valid entries
                ptr_ents = []
                for prev_fi in sorted(pw["entries"].keys(), reverse=True):
                    ent = pw["entries"][prev_fi]
                    if ent.iou_score > delta_iou and ent.obj_score_logit > 0.0:
                        ptr_ents.append(ent)
                        if len(ptr_ents) == 15:
                            break
                pt_list = [(td, ptr_ents[td - 1]) for td in range(1, len(ptr_ents) + 1)]

                # 3. Decode all 3 multimasks + exact matching 3 obj_ptrs
                low_mm, high_mm, ious_mm, ptrs_mm, occ_logit = engine.decode_all_multimask_ptrs(
                    feat_t, fi, n_frames,
                    cond_per_obj=[[cond_entries[b]]],
                    spatial_per_obj=[sp_list],
                    ptr_per_obj=[pt_list],
                    key_scales_per_obj=[scales],
                )
                occ_val = float(occ_logit[0, 0].item())
                max_abs_occ = max(max_abs_occ, abs(occ_val))

                for k in range(ious_mm.shape[1]):
                    iou_k = float(ious_mm[0, k].item())
                    new_score = pw["score"] + math.log(max(iou_k, 0.0) + 1e-6)
                    cands.append({
                        "score": new_score,
                        "iou": iou_k,
                        "occ_logit": occ_logit,
                        "parent": pw,
                        "low_m": low_mm[0, k].detach().cpu(),     # [288, 288]
                        "high_m": high_mm[0:1, k:k+1],            # [1, 1, 1008, 1008]
                        "ptr": ptrs_mm[0:1, k],                   # [1, 256]
                    })

            # 4. Constrained pruning: 3P -> P
            cands.sort(key=lambda c: c["score"], reverse=True)
            if max_abs_occ < delta_conf:
                chosen, chosen_ids, seen = [], set(), set()
                for c in cands:
                    key = round(c["iou"], 2)
                    if key not in seen:
                        chosen.append(c)
                        chosen_ids.add(id(c))
                        seen.add(key)
                    if len(chosen) == num_pathways:
                        break
                if len(chosen) < num_pathways:
                    for c in cands:
                        if id(c) not in chosen_ids:
                            chosen.append(c)
                            chosen_ids.add(id(c))
                        if len(chosen) == num_pathways:
                            break
            else:
                chosen = cands[:num_pathways]

            new_pws = []
            for c in chosen:
                ent_new = engine.encode_single_obj_memory(
                    feat_t, c["high_m"], c["occ_logit"], c["ptr"], fi, c["iou"], use_temporal_pe=True
                )
                # Shallow-copy entry dict (entries are immutable tensors)
                new_ents = dict(c["parent"]["entries"])
                new_ents[fi] = ent_new
                new_masks = dict(c["parent"]["masks"])
                new_masks[fi] = (c["low_m"] > 0.0).numpy()
                new_pws.append({"score": c["score"], "entries": new_ents, "masks": new_masks})

            obj_pathways[b] = new_pws
            # Online causal adaptation: best current pathway at frame fi
            online_masks_per_obj[b][fi] = new_pws[0]["masks"][fi]

    # Offline backtracking: pick argmax score pathway per object at end of video
    preds_offline = {0: init_map.copy()}
    preds_online = {0: init_map.copy()}
    best_pws = [max(obj_pathways[b], key=lambda pw: pw["score"]) for b in range(B)]
    for fi in range(1, n_frames):
        m_off = np.zeros((vid_h, vid_w), dtype=np.uint8)
        m_on = np.zeros((vid_h, vid_w), dtype=np.uint8)
        for b, oid in enumerate(obj_ids):
            bm_off = cv2.resize(best_pws[b]["masks"][fi].astype(np.uint8), (vid_w, vid_h), interpolation=cv2.INTER_LINEAR) > 0
            bm_on = cv2.resize(online_masks_per_obj[b][fi].astype(np.uint8), (vid_w, vid_h), interpolation=cv2.INTER_LINEAR) > 0
            m_off[bm_off] = oid
            m_on[bm_on] = oid
        preds_offline[fi] = m_off
        preds_online[fi] = m_on

    return RunOutput(preds=preds_offline, extra_preds={"online": preds_online}, stats={"num_pathways": num_pathways})


def run_dam4sam(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    *,
    delta: int = 5,
    theta_anc: float = 0.7,
    theta_iou: float = 0.8,
    theta_area: float = 0.2,
    n_area_hist: int = 10,
) -> RunOutput:
    """Faithful port of DAM4SAM (Videnovic et al., CVPR 2025) on frozen SAM3.

    Memory layout per object (7 total):
      - 1 permanently fixed init slot (with tPE)
      - up to 3 DRM anchor slots (FIFO, WITHOUT temporal PE)
      - up to 3 RAM slots (latest valid + 2 FIFO updated every Delta=5 frames, WITH temporal PE)
    """
    n_frames = len(images)
    feat0 = engine.extract_features(images, 0)
    obj_ids, cond_entries, _ = engine.encode_init_gt_masks(feat0, init_masks, non_overlap_mem=True)
    B = len(obj_ids)

    preds = {0: np.zeros((vid_h, vid_w), dtype=np.uint8)}
    for oid in obj_ids:
        preds[0][init_masks[oid].astype(bool)] = oid

    ram_fifo = [deque(maxlen=2) for _ in range(B)]      # updated every Delta=5
    ram_latest: List[Optional[MemEntry]] = [None] * B   # always latest valid frame
    drm_fifo = [deque(maxlen=3) for _ in range(B)]      # time-less distractor-resolving anchors
    recent_areas = [deque(maxlen=n_area_hist) for _ in range(B)]
    last_ram_t = [0] * B
    last_drm_t = [0] * B
    n_drm_adds = 0

    for fi in range(1, n_frames):
        feat_t = engine.extract_features(images, fi)
        sp_all, pt_all = [], []
        for b in range(B):
            # Assemble up to 3 DRM (no tPE) + up to 3 RAM (with tPE, newest gets t_pos=6)
            sp_b: List[Tuple[int, MemEntry]] = []
            # DRM anchors first (use_temporal_pe=False so t_pos is ignored/zeroed)
            for idx_d, ent_d in enumerate(drm_fifo[b]):
                sp_b.append((1 + idx_d, ent_d))
            # RAM slots: [older fifo..., latest] with recency t_pos ending at 6
            ram_items = list(ram_fifo[b])
            if ram_latest[b] is not None and (not ram_items or ram_items[-1].frame_idx != ram_latest[b].frame_idx):
                ram_items.append(ram_latest[b])
            ram_items = ram_items[-3:]
            n_r = len(ram_items)
            for idx_r, ent_r in enumerate(ram_items):
                t_pos = 7 - n_r + idx_r  # newest gets 6
                sp_b.append((t_pos, ent_r))
            sp_all.append(sp_b)

            # Object pointers: combine RAM + DRM ordered by recency
            all_ents = sorted(
                {e.frame_idx: e for e in (list(drm_fifo[b]) + ram_items)}.values(),
                key=lambda e: e.frame_idx, reverse=True,
            )[:15]
            pt_all.append([(td, all_ents[td - 1]) for td in range(1, len(all_ents) + 1)])

        res = engine.decode_step(
            feat_t, fi, n_frames,
            cond_per_obj=[[cond_entries[b]] for b in range(B)],
            spatial_per_obj=sp_all, ptr_per_obj=pt_all,
            multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
        )
        entries = engine.make_entries(fi, res, use_temporal_pe=True)
        preds[fi] = engine.masks_to_type_map(res.low_res_masks, obj_ids, vid_h, vid_w)

        for b in range(B):
            best_i = int(res.best_inds[b].item())
            m_out = (res.low_res_multimasks[b, best_i] > 0.0).cpu().numpy()
            area = int(m_out.sum())
            if area == 0 or float(res.obj_score_logits[b, 0].item()) <= 0.0:
                continue  # skip RAM/DRM updates when target absent

            recent_areas[b].append(area)
            ram_latest[b] = entries[b]
            if (fi - last_ram_t[b]) >= delta:
                ram_fifo[b].append(entries[b])
                last_ram_t[b] = fi

            # DRM introspection trigger
            m_iou = float(res.best_ious[b].item())
            if (fi - last_drm_t[b]) >= delta and m_iou > theta_iou and len(recent_areas[b]) >= 1:
                med_area = float(np.median(recent_areas[b]))
                ratio_area = area / max(med_area, 1e-6)
                if (1.0 - theta_area) <= ratio_area <= (1.0 + theta_area):
                    box_out = mask_bbox(m_out)
                    if box_out is not None:
                        a_out = (box_out[2] - box_out[0]) * (box_out[3] - box_out[1])
                        ratios = []
                        for k in range(res.low_res_multimasks.shape[1]):
                            if k == best_i:
                                continue
                            m_alt = (res.low_res_multimasks[b, k] > 0.0).cpu().numpy()
                            lcc = largest_cc(m_alt)
                            if lcc is None:
                                continue
                            box_u = mask_bbox(m_out | lcc)
                            if box_u is not None:
                                a_u = (box_u[2] - box_u[0]) * (box_u[3] - box_u[1])
                                ratios.append(a_out / max(a_u, 1e-6))
                        if ratios and min(ratios) <= theta_anc:
                            drm_ent = copy.copy(entries[b])
                            drm_ent.use_temporal_pe = False  # time-less DRM anchor!
                            drm_fifo[b].append(drm_ent)
                            last_drm_t[b] = fi
                            n_drm_adds += 1

    return RunOutput(preds=preds, stats={"n_drm_adds": n_drm_adds})


def run_samurai(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    *,
    alpha_kf: float = 0.15,
    tau_mask: float = 0.5,
    tau_obj: float = 0.0,
    tau_kf: float = 0.0,
    stable_frames_thr: int = 15,
    stable_iou_thr: float = 0.3,
    min_obj_logit: float = -1.0,
) -> RunOutput:
    """Faithful port of SAMURAI (Yang et al., arXiv 2024) on frozen SAM3."""
    n_frames = len(images)
    feat0 = engine.extract_features(images, 0)
    obj_ids, cond_entries, gt_masks_1008 = engine.encode_init_gt_masks(feat0, init_masks, non_overlap_mem=True)
    B = len(obj_ids)

    preds = {0: np.zeros((vid_h, vid_w), dtype=np.uint8)}
    for oid in obj_ids:
        preds[0][init_masks[oid].astype(bool)] = oid

    # Initialize per-object KF in 288x288 mask coordinates
    gt_288 = F.interpolate(gt_masks_1008.float(), size=(288, 288), mode="nearest")[:, 0].cpu().numpy() > 0.5
    kfs = [LinearKalmanBBox(mask_bbox(gt_288[b])) for b in range(B)]
    stable_cnt = [0] * B
    hist: List[Dict[int, Tuple[MemEntry, float, float, float]]] = [{} for _ in range(B)]  # fi -> (ent, s_mask, s_obj, s_kf)
    n_admitted, n_total = 0, 0

    for fi in range(1, n_frames):
        feat_t = engine.extract_features(images, fi)
        sp_all, pt_all = [], []
        for b in range(B):
            valid_ents = []
            for prev_fi in sorted(hist[b].keys(), reverse=True):
                ent, sm, so, sk = hist[b][prev_fi]
                if sm > tau_mask and so > tau_obj and sk > tau_kf:
                    valid_ents.append(ent)
                    if len(valid_ents) == 15:
                        break
            sp_ents = list(reversed(valid_ents[:6]))
            n_s = len(sp_ents)
            sp_all.append([(7 - n_s + idx, sp_ents[idx]) for idx in range(n_s)])
            pt_all.append([(td, valid_ents[td - 1]) for td in range(1, len(valid_ents) + 1)])

        low_mm, high_mm, ious_mm, ptrs_mm, occ_logits = engine.decode_all_multimask_ptrs(
            feat_t, fi, n_frames,
            cond_per_obj=[[cond_entries[b]] for b in range(B)],
            spatial_per_obj=sp_all, ptr_per_obj=pt_all,
        )

        chosen_low = []
        for b in range(B):
            pred_box = kfs[b].predict()
            M = ious_mm.shape[1]
            s_masks = [float(ious_mm[b, k].item()) for k in range(M)]
            kf_ious = []
            for k in range(M):
                mk = (low_mm[b, k] > 0.0).cpu().numpy()
                kf_ious.append(bbox_iou(mask_bbox(mk), pred_box))
            if stable_cnt[b] >= stable_frames_thr and pred_box is not None:
                comb = [alpha_kf * kf_ious[k] + (1.0 - alpha_kf) * s_masks[k] for k in range(M)]
                best_k = int(np.argmax(comb))
            else:
                best_k = int(np.argmax(s_masks))

            m_star_np = (low_mm[b, best_k] > 0.0).cpu().numpy()
            s_mask = s_masks[best_k]
            s_kf = kf_ious[best_k]
            s_obj = float(occ_logits[b, 0].item())
            box_star = mask_bbox(m_star_np)
            if s_obj >= min_obj_logit and box_star is not None:
                kfs[b].update(box_star)
                stable_cnt[b] = (stable_cnt[b] + 1) if s_mask >= stable_iou_thr else 0
            else:
                stable_cnt[b] = 0

            ent = engine.encode_single_obj_memory(
                feat_t, high_mm[b:b+1, best_k:best_k+1], occ_logits[b:b+1], ptrs_mm[b:b+1, best_k],
                fi, s_mask, use_temporal_pe=True,
            )
            hist[b][fi] = (ent, s_mask, s_obj, s_kf)
            n_total += 1
            if s_mask > tau_mask and s_obj > tau_obj and s_kf > tau_kf:
                n_admitted += 1
            chosen_low.append(low_mm[b:b+1, best_k:best_k+1])

        preds[fi] = engine.masks_to_type_map(torch.cat(chosen_low, dim=0), obj_ids, vid_h, vid_w)

    return RunOutput(preds=preds, stats={"del_rate": 1.0 - n_admitted / max(n_total, 1)})


# =====================================================================
#  4. Novel Method Family: PODS, TASA-MM, SCAR, SCAR+CACA
# =====================================================================

@dataclass
class NovelConfig:
    """Clean modular knobs for our novel method family (ablated strictly on DEV)."""
    # Direction 1: PODS (Per-Object Decoupled & Occlusion-Safe Memory)
    per_object: bool = True              # independent per-object memory queues
    fix_slot6: bool = True               # fix must_include_prev slot-6 gap bug
    pos_only_rank: bool = True           # rank strictly among positive claims (s_logit > 0)
    keep_1_abs: bool = True              # retain at most 1 recent confident absence slot
    abs_logit_thr: float = -1.0          # absence confidence threshold for K_abs=1 slot
    non_overlap_mem: bool = False        # enforce non-overlap masks in memory encoder
    use_kappa: bool = True               # penalize inter-object mask containment before ranking
    rho: float = 0.5                     # causal quantile threshold

    # Direction 4: TASA-MM
    use_tasa: bool = False               # log-horizon slot stratification
    use_psi: bool = False                # free 3-mask epistemic split penalty

    # Direction 2: SCAR (Single-Backbone Counterfactual Anchor Reset)
    enable_scar: bool = False
    probe_stride: int = 4                # lazy anchor probe every K frames (or immediately on margin trigger)
    margin_trigger: float = 0.05         # trigger anchor probe early if A_{t,i} < margin_trigger
    disagree_iou: float = 0.55           # trigger drift scoring when IoU(M_mem, M_anc) < disagree_iou
    scar_w_ptr: float = 0.5              # weight on pointer cosine difference in drift evidence
    scar_w_conf: float = 0.0             # optional weight on forward confidence difference
    scar_beta: float = 0.08              # CUSUM slack parameter
    scar_h: float = 0.25                 # CUSUM reset threshold
    scar_cooldown: int = 8               # minimum frames between consecutive resets per object
    scar_mode: str = "reset"             # "reset" (purge memory & resume) | "fallback_only" (no purge)

    # Direction 3: CACA (Event-Triggered Backward Anchor Cycle Verification)
    enable_caca: bool = False
    caca_reencode: bool = True           # normalized binary conditioning re-encode
    caca_lbg_thr: float = 0.65           # confirm tissue drift if L_{i->bg} > thr
    caca_require_caca_for_reset: bool = True  # require CACA confirmation before purging memory
    caca_gate_admission: bool = False    # standalone ablation: also use CACA for memory admission

    # Optional: continuous anchor-vs-memory score-based fallback without reset
    anchor_output_on_reset: bool = True


@torch.inference_mode()
def run_novel_method(
    engine: SharedBackboneEngine,
    images: torch.Tensor,
    vid_h: int,
    vid_w: int,
    init_masks: Dict[int, np.ndarray],
    cfg: NovelConfig,
    replay_delete_per_obj: Optional[List[set]] = None,
) -> RunOutput:
    """Unified, modular runner for PODS, TASA-MM, SCAR, and SCAR+CACA."""
    n_frames = len(images)
    feat0 = engine.extract_features(images, 0)
    obj_ids, cond_entries, gt_masks_1008 = engine.encode_init_gt_masks(feat0, init_masks, non_overlap_mem=True)
    B = len(obj_ids)

    obj_protos, bg_proto = engine.compute_pre_mem_prototypes(feat0, gt_masks_1008)
    p0_norm = F.normalize(torch.cat([e.obj_ptr for e in cond_entries], dim=0).float(), dim=-1)  # [B, 256]

    preds = {0: np.zeros((vid_h, vid_w), dtype=np.uint8)}
    for oid in obj_ids:
        preds[0][init_masks[oid].astype(bool)] = oid

    # Per-object memory state
    kept_pos: List[Dict[int, MemEntry]] = [{} for _ in range(B)]
    score_pos: List[Dict[int, float]] = [{} for _ in range(B)]
    score_hist: List[List[float]] = [[] for _ in range(B)]
    abs_slot: List[Optional[MemEntry]] = [None] * B

    # SCAR CUSUM state per object
    cusum = [0.0] * B
    last_reset_fi = [-999] * B
    n_resets = 0
    n_anchor_probes = 0
    n_caca_probes = 0
    reset_events = []

    # Decision logs (for rate-matched perm/shift controls!)
    tested_per_obj: List[List[int]] = [[] for _ in range(B)]
    deleted_per_obj: List[List[int]] = [[] for _ in range(B)]
    scores_per_obj: List[List[float]] = [[] for _ in range(B)]

    for fi in range(1, n_frames):
        feat_t = engine.extract_features(images, fi)

        # 1. Build memory slots per object
        sp_all, pt_all = [], []
        for b in range(B):
            if cfg.use_tasa:
                sb, pb = select_slots_tasa(kept_pos[b], score_pos[b], fi)
            else:
                # Merge optional single absence slot if newer than latest positive
                d_cur = dict(kept_pos[b])
                sc_cur = dict(score_pos[b])
                if cfg.keep_1_abs and abs_slot[b] is not None:
                    d_cur[abs_slot[b].frame_idx] = abs_slot[b]
                    sc_cur[abs_slot[b].frame_idx] = 1.0  # pass mf_threshold so SAM3 reads no_obj_ptr!
                sb, pb = select_slots_from_dict(
                    d_cur, fi,
                    must_include_prev=not cfg.fix_slot6,
                    mf_threshold=0.01,
                    score_override=sc_cur,
                )
            sp_all.append(sb)
            pt_all.append(pb)

        # 2. Memory-conditioned decode
        res_m = engine.decode_step(
            feat_t, fi, n_frames,
            cond_per_obj=[[cond_entries[b]] for b in range(B)],
            spatial_per_obj=sp_all, ptr_per_obj=pt_all,
            multimask_output=True, run_mem_encoder=True,
            non_overlap_mem=cfg.non_overlap_mem,
        )
        entries_m = engine.make_entries(fi, res_m)
        out_low_masks = res_m.low_res_masks.clone()

        # 3. Compute fast pre-memory signals (0.05 ms!)
        marg_m, cself_m, cbg_m = engine.pre_mem_margin(feat_t, res_m.low_res_masks, obj_protos, bg_proto)
        pm_norm = F.normalize(res_m.obj_ptr.float(), dim=-1)
        ptr_cos_m = (pm_norm * p0_norm).sum(dim=-1)  # [B]
        psi_m = engine.multimask_split_score(res_m.low_res_multimasks, res_m.ious_all) if cfg.use_psi else np.ones(B)

        # Mutual-exclusion containment kappa_{i,t}
        kappa = np.ones(B, dtype=np.float32)
        if cfg.use_kappa and B > 1:
            raw_bins = [(res_m.low_res_masks[b, 0] > 0.0) for b in range(B)]
            for b in range(B):
                ab = float(raw_bins[b].sum().item())
                if ab > 0:
                    max_ov = 0.0
                    for j in range(B):
                        if j == b:
                            continue
                        ov = float((raw_bins[b] & raw_bins[j]).sum().item()) / ab
                        if ov > max_ov:
                            max_ov = ov
                    kappa[b] = max(0.0, 1.0 - max_ov)

        # 4. SCAR + CACA Drift Detection & Active Memory Purge
        reset_mask = [False] * B
        if cfg.enable_scar:
            # Decide if we should run lazy stateless Anchor Probe on this frame
            need_probe = (fi % cfg.probe_stride == 0)
            if not need_probe:
                for b in range(B):
                    if float(res_m.obj_score_logits[b, 0].item()) > 0.0 and float(marg_m[b].item()) < cfg.margin_trigger:
                        need_probe = True
                        break
                    if cusum[b] > 0.0:
                        need_probe = True  # track active drift suspicion every frame!
                        break

            if need_probe:
                n_anchor_probes += 1
                res_a = engine.decode_anchor_probe(feat_t, fi, n_frames, cond_entries)
                marg_a, _, _ = engine.pre_mem_margin(feat_t, res_a.low_res_masks, obj_protos, bg_proto)
                pa_norm = F.normalize(res_a.obj_ptr.float(), dim=-1)
                ptr_cos_a = (pa_norm * p0_norm).sum(dim=-1)

                caca_m = None
                caca_a = None
                caca_needed_objs = []

                for b in range(B):
                    m_mem_b = res_m.low_res_masks[b, 0] > 0.0
                    m_anc_b = res_a.low_res_masks[b, 0] > 0.0
                    iou_am = mask_iou_tensor(m_mem_b, m_anc_b)
                    anc_present = float(res_a.obj_score_logits[b, 0].item()) > 0.0
                    mem_present = float(res_m.obj_score_logits[b, 0].item()) > 0.0

                    if iou_am < cfg.disagree_iou and anc_present and len(kept_pos[b]) > 0:
                        d_b = (
                            (float(marg_a[b].item()) - float(marg_m[b].item()))
                            + cfg.scar_w_ptr * (float(ptr_cos_a[b].item()) - float(ptr_cos_m[b].item()))
                            + cfg.scar_w_conf * (float(res_a.r_obj[b].item()) - float(res_m.r_obj[b].item()))
                            - cfg.scar_beta
                        )
                        # If memory predicted absence while anchor strongly sees object with positive margin
                        if not mem_present and float(marg_a[b].item()) > 0.05 and float(res_a.r_obj[b].item()) > 0.70:
                            d_b = max(d_b, 0.15)
                        cusum[b] = max(0.0, cusum[b] + d_b)
                    else:
                        # Agreement or anchor absent -> decay suspicion cleanly
                        cusum[b] = max(0.0, cusum[b] - cfg.scar_beta)

                    if cusum[b] >= cfg.scar_h and (fi - last_reset_fi[b]) >= cfg.scar_cooldown:
                        caca_needed_objs.append(b)

                # Event-triggered CACA verification (only on candidate reset frames!)
                if caca_needed_objs and cfg.enable_caca and cfg.caca_require_caca_for_reset:
                    n_caca_probes += 1
                    caca_m = engine.run_caca_probe(
                        feat0, gt_masks_1008, feat_t, res_m.high_res_masks,
                        res_m.obj_score_logits, cand_entries=entries_m, reencode_binary=cfg.caca_reencode,
                    )
                    caca_a = engine.run_caca_probe(
                        feat0, gt_masks_1008, feat_t, res_a.high_res_masks,
                        res_a.obj_score_logits, cand_entries=None, reencode_binary=cfg.caca_reencode,
                    )

                for b in caca_needed_objs:
                    confirmed = True
                    if cfg.enable_caca and cfg.caca_require_caca_for_reset:
                        # Confirm drift if memory leaks to bg OR swaps to rival OR anchor reconstructs frame-0 much better
                        lbg_m = float(caca_m["L_bg"][b])
                        cself_m_c = float(caca_m["C_self"][b])
                        criv_m_c = float(caca_m["C_rival"][b])
                        cself_a_c = float(caca_a["C_self"][b])
                        lbg_a = float(caca_a["L_bg"][b])
                        confirmed = (
                            (lbg_m > cfg.caca_lbg_thr and lbg_a < lbg_m - 0.10)
                            or (criv_m_c > cself_m_c + 0.10)
                            or (cself_a_c > cself_m_c + 0.15)
                        )
                    if confirmed:
                        reset_mask[b] = True
                        n_resets += 1
                        last_reset_fi[b] = fi
                        cusum[b] = 0.0
                        reset_events.append({"fi": fi, "obj_idx": b, "oid": int(obj_ids[b])})
                        if cfg.scar_mode == "reset":
                            kept_pos[b].clear()
                            score_pos[b].clear()
                            abs_slot[b] = None
                        if cfg.anchor_output_on_reset:
                            out_low_masks[b:b+1] = res_a.low_res_masks[b:b+1]
                    else:
                        # CACA vetoed false reset -> reset CUSUM
                        cusum[b] = 0.0

        # 5. Memory Admission Update (PODS / Rank / CACA-Gate)
        caca_adm = None
        if cfg.caca_gate_admission and cfg.enable_caca:
            n_caca_probes += 1
            caca_adm = engine.run_caca_probe(
                feat0, gt_masks_1008, feat_t, res_m.high_res_masks,
                res_m.obj_score_logits, cand_entries=entries_m, reencode_binary=cfg.caca_reencode,
            )

        for b in range(B):
            if reset_mask[b]:
                # Do not admit the drifted memory entry we just purged!
                tested_per_obj[b].append(fi)
                deleted_per_obj[b].append(fi)
                scores_per_obj[b].append(0.0)
                continue

            s_logit = float(res_m.obj_score_logits[b, 0].item())
            r_raw = float(res_m.r_obj[b].item())
            r_eff = r_raw * float(kappa[b]) * float(psi_m[b])
            if caca_adm is not None and s_logit > 0.0:
                # Weight by frame-0 non-background fidelity (1 - L_bg) * max(C_self, 1 - L_bg)
                r_eff = r_eff * max(0.0, 1.0 - float(caca_adm["L_bg"][b]))

            tested_per_obj[b].append(fi)
            scores_per_obj[b].append(round(r_eff, 6))

            if replay_delete_per_obj is not None:
                if fi not in replay_delete_per_obj[b]:
                    kept_pos[b][fi] = entries_m[b]
                    score_pos[b][fi] = r_eff
                else:
                    deleted_per_obj[b].append(fi)
                continue

            if s_logit > 0.0:
                # Present claim -> causal quantile gate strictly among positive claims (if pos_only_rank)
                if len(score_hist[b]) == 0:
                    admit = True
                else:
                    thr = float(np.quantile(score_hist[b], cfg.rho))
                    admit = r_eff >= thr
                score_hist[b].append(r_eff)
                if admit and r_eff > 0.01:
                    kept_pos[b][fi] = entries_m[b]
                    score_pos[b][fi] = r_eff
                    abs_slot[b] = None  # positive reappearance clears absence slot
                else:
                    deleted_per_obj[b].append(fi)
            else:
                # Predicted absence
                if not cfg.pos_only_rank:
                    score_hist[b].append(r_eff)
                deleted_per_obj[b].append(fi)
                if cfg.keep_1_abs and s_logit < cfg.abs_logit_thr:
                    abs_slot[b] = entries_m[b]

        preds[fi] = engine.masks_to_type_map(out_low_masks, obj_ids, vid_h, vid_w)

    total_tested = sum(len(x) for x in tested_per_obj)
    total_deleted = sum(len(x) for x in deleted_per_obj)
    return RunOutput(
        preds=preds,
        decisions={
            "tested_per_obj": tested_per_obj,
            "deleted_per_obj": deleted_per_obj,
            "scores_per_obj": scores_per_obj,
        },
        stats={
            "del_rate": total_deleted / max(total_tested, 1),
            "n_resets": n_resets,
            "n_anchor_probes": n_anchor_probes,
            "n_caca_probes": n_caca_probes,
            "reset_events": reset_events,
        },
    )
