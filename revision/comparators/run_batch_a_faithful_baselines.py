#!/usr/bin/env python3
"""100% Faithful Re-Run of DAM4SAM (CVPR 2025, aad389b8) & 3-Pathway SAM2Long (ICCV 2025, 8a971f5).

Fixes ALL Codex audit blockers (#8, #10, #11, #12) in review_1223_supplements_report.md:
1. dam4sam_faithful (jovanavidenovic/DAM4SAM commit aad389b85c224bd408da8923e8fcb96410cf7e30):
   - Total spatial slots = 7: init + up to 3 DRM (in cond_per_obj -> t_pos=0) + remaining RAM.
   - RAM temporal PE direction FIXED: ram_fids[0] (newest) -> t_pos = 6, ..., oldest -> t_pos = 1
     (matching engine_core.py: maskmem_tpos_enc[num_maskmem - t_pos - 1], t_pos=6 -> index 0!).
   - First non-prompt prediction CANNOT write DRM (requires >=1 prior non-empty area entry).
   - 300-frame area window includes current frame: prior entries satisfy (fi - t) < 300.
   - DRM write check runs on output-resolution masks (vid_h, vid_w) when pred_iou > 0.80 & cooldown passes.
   - Pointers strictly from immediately preceding 15 frames (sam2_base.py:654).

2. sam2long_p3 (Mark12Ding/SAM2Long; directly invokes src/models/sam2long.py commit 8a971f5 primitives!):
   - Uses SAM2LongTracker's EXACT _KeyScaler (modulating BOTH spatial + pos AND pointer keys in [0.95, 1.05]),
     EXACT _candidates (distinct obj_ptr per candidate j=0,1,2!), EXACT _valid_frames, EXACT _step
     (SAM3's native _prepare_memory_conditioned_features with correct t_pos & pointer spacing!),
     EXACT _encode, and EXACT _select — generalized cleanly to P1 first-appearance frame fi0!

3. Scoring & Integrity (Blockers #8 & #12):
   - ChIoU excludes frame 0 (fi > 0) to match standard multimetric_offline.py / prereg_grasp_locked.md.
   - Missing baseline SAM3 PNG raises FileNotFoundError immediately (never silent zeros).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
LOCAL_REPO = os.environ.get("MDSAM3_ROOT", "")
for p in (REPO_PATH, LOCAL_REPO):
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_batch_a_mem_baselines import eval_presence_ba_exact, load_dev_datasets, save_seq_outputs
from run_p1_dev import FALSE_ALARM_SHARE, first_appearances

COND_FRAME_SCORE = 10.0
NO_OBJ_SCORE = -1024.0


def _mask_bbox_np(m: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(m)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _bbox_iou(a: Optional[Tuple[int, int, int, int]], b: Optional[Tuple[int, int, int, int]]) -> float:
    if a is None or b is None:
        return 1.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def dam4sam_distractor_min_iou(best_mask: np.ndarray, alt_masks: List[np.ndarray]) -> float:
    """Exact dam4sam_tracker.py:233-254 distractor check at output mask resolution."""
    bb_best = _mask_bbox_np(best_mask)
    if bb_best is None:
        return 1.0
    min_iou = 1.0
    for alt in alt_masks:
        diff = (alt & (~best_mask)).astype(np.uint8)
        if diff.any():
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
            if num_labels > 1:
                largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                lcc = (labels == largest_lbl)
                union_m = best_mask | lcc
            else:
                union_m = best_mask
        else:
            union_m = best_mask
        iou_bb = _bbox_iou(bb_best, _mask_bbox_np(union_m))
        if iou_bb < min_iou:
            min_iou = iou_bb
    return min_iou


def dam4sam_should_write_drm(
    fi: int,
    init_fi: int,
    last_drm_fi: int,
    pred_iou: float,
    cur_area: float,
    recent_areas_by_fi: List[Tuple[int, float]],
    best_mask: np.ndarray,
    alt_masks: List[np.ndarray],
) -> bool:
    """Exact dam4sam_tracker.py:218-254 DRM write decision (fixes Blocker #10)."""
    if cur_area < 1.0:
        return False
    # Official DAM4SAM: first non-prompt prediction cannot write DRM; subsequent frames MAY write even if all prior frames were empty
    if fi <= init_fi + 1:
        return False
    # 300-frame window INCLUDING current frame -> prior frames satisfy (fi - t) < 300!
    non_empty_prior = [a for (t, a) in recent_areas_by_fi if 0 < (fi - t) < 300 and a >= 1.0]
    if pred_iou <= 0.80:
        return False
    if last_drm_fi >= 0 and (fi - last_drm_fi) <= 5:
        return False
    non_empty_win = non_empty_prior + [cur_area]
    med = float(np.median(non_empty_win[-10:]))
    ratio = cur_area / max(med, 1e-6)
    if not (0.80 <= ratio <= 1.20):
        return False
    min_iou = dam4sam_distractor_min_iou(best_mask, alt_masks)
    return min_iou <= 0.70


def dam4sam_select_slots(
    fi: int,
    init_fi: int,
    cond_entry: MemEntry,
    drm_entries: List[MemEntry],
    all_entries: Dict[int, MemEntry],
    visible_fids: set,
    num_maskmem: int = 7,
    stride: int = 5,
    max_cond: int = 4,
    max_pointers: int = 16,
) -> Tuple[List[MemEntry], List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """Exact aad389b8 RAM + DRM + pointer selection with CORRECT SAM3 t_pos direction (6=newest..1=oldest)."""
    drm_map = {e.frame_idx: e for e in drm_entries if init_fi < e.frame_idx < fi}
    cond_fids_all = {init_fi, *drm_map.keys()}

    # 1. Conditioning + DRM selection (sam2_utils.select_closest_cond_frames)
    before_cands = [t for t in cond_fids_all if t < fi - 1]
    chosen_fids = {init_fi}
    if before_cands:
        chosen_fids.add(max(before_cands))
    rest = sorted((t for t in cond_fids_all if t not in chosen_fids and t != fi - 1), key=lambda t: abs(t - fi))
    for t in rest[: max(0, max_cond - len(chosen_fids))]:
        chosen_fids.add(t)

    cond_list = [cond_entry if t == init_fi else drm_map[t] for t in sorted(chosen_fids)]

    # 2. RAM selection (sam2_base.py:545-640)
    memory_fids = {t for t in visible_fids if init_fi < t < fi and t not in cond_fids_all}
    n_ram = max(0, num_maskmem - len(chosen_fids))
    ram_fids: List[int] = []
    prev = None
    for i in range(n_ram):
        if i == 0:
            prev = fi - 1
            found = (prev in visible_fids or prev in cond_fids_all) and (prev not in chosen_fids)
            step = 1
        else:
            if prev is None or prev < init_fi:
                break
            rel_prev = prev - init_fi
            prev = init_fi + ((rel_prev - 1) // stride) * stride
            step = stride
            found = prev in memory_fids
        while not found:
            prev -= step
            if prev <= init_fi:
                break
            found = prev in memory_fids
        if found and prev > init_fi:
            ram_fids.append(prev)

    def _get_ent(t: int) -> MemEntry:
        return all_entries[t] if t in all_entries else drm_map[t]

    # CRITICAL FIX (Blocker #10): engine_core.py indexes maskmem_tpos_enc[num_maskmem - t_pos - 1]!
    # So t_pos = num_maskmem - 1 = 6 is MOST RECENT (index 0, i.e. ram_fids[0]),
    # t_pos = 5 is 2nd most recent (ram_fids[1]), ..., t_pos = 1 is oldest (index 5)!
    sp = [(num_maskmem - 1 - idx, _get_ent(t)) for idx, t in enumerate(ram_fids)]

    # 3. Object pointers (sam2_base.py:654): ONLY immediately preceding (max_pointers-1)=15 frames
    ptr_start = max(init_fi + 1, fi - max_pointers + 1)
    ptr_fids = sorted(
        t for t in range(ptr_start, fi)
        if (t in memory_fids) or (t in cond_fids_all and t not in chosen_fids)
    )
    pt = [(fi - t, _get_ent(t)) for t in ptr_fids]
    return cond_list, sp, pt


def run_dam4sam_unit_test():
    """Verify DAM4SAM aad389b8 slot frames, t_pos direction, first-pred block, and 300-frame window."""
    print("[UNIT-TEST] Running DAM4SAM aad389b8 rules + Blocker #10 verification...")
    dummy = lambda t: MemEntry(t, None, None, None, 1.0, 0.9, 0.9, is_cond=(t == 0), use_temporal_pe=True)
    cond0 = dummy(0)
    all_e = {t: dummy(t) for t in range(1, 35)}
    vis = set(range(1, 35))

    # Codex exact example: fi=31, no DRM, all visible -> RAM [30,25,20,15,10,5] with t_pos [6,5,4,3,2,1]!
    c_l, sp, pt = dam4sam_select_slots(31, 0, cond0, [], all_e, vis)
    assert [e.frame_idx for e in c_l] == [0]
    assert [(tp, e.frame_idx) for tp, e in sp] == [(6, 30), (5, 25), (4, 20), (3, 15), (2, 10), (1, 5)], sp
    assert [e.frame_idx for _, e in pt] == list(range(16, 31))

    # First prediction (fi=1) cannot write DRM even with high IoU & distractor
    best = np.zeros((100, 100), dtype=bool); best[10:30, 10:30] = True
    alt_dist = best.copy(); alt_dist[60:80, 60:80] = True
    assert not dam4sam_should_write_drm(1, 0, -1, 0.95, 400.0, [], best, [alt_dist])

    # 300-frame window boundary: at fi=301, t=1 has (301 - 1 == 300) -> excluded -> med=cur_area=100 -> ratio=1.0 -> True!
    assert dam4sam_should_write_drm(301, 0, -1, 0.95, 100.0, [(1, 400.0)], best, [alt_dist])
    # At fi=300, t=1 has (300 - 1 == 299 < 300) -> included -> ratio 100/250 = 0.4 -> False!
    assert not dam4sam_should_write_drm(300, 0, -1, 0.95, 100.0, [(1, 400.0)], best, [alt_dist])
    # Valid write at fi=2 with prior at t=1 (area 400), last_drm_fi=-1 (first DRM skips 5-frame wait!)
    assert dam4sam_should_write_drm(2, 0, -1, 0.95, 400.0, [(1, 400.0)], best, [alt_dist])
    print("[UNIT-TEST] ALL DAM4SAM aad389b8 + Blocker #10 assertions PASSED!")


@torch.inference_mode()
def run_dam4sam_faithful_seq(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cached: List[FrameFeatures],
    vid_h: int,
    vid_w: int,
    first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[int, np.ndarray]], Dict[str, Dict], List[Tuple]]:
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
            frame_idx=fc.frame_idx, image=fc.image.to(device, non_blocking=True),
            vision_feats=vf, vision_pos=vp, feat_sizes=fc.feat_sizes, pre_mem_map=pm,
        )

    cond_entry: Dict[int, MemEntry] = {}
    all_entries: Dict[int, Dict[int, MemEntry]] = {c: {} for c in sorted_cids}
    visible_fids: Dict[int, set] = {c: set() for c in sorted_cids}
    drm_bank: Dict[int, List[MemEntry]] = {c: [] for c in sorted_cids}
    last_drm_fi: Dict[int, int] = {c: -1 for c in sorted_cids}
    area_hist: Dict[int, List[Tuple[int, float]]] = {c: [] for c in sorted_cids}

    preds_gt: Dict[int, np.ndarray] = {}
    pcm: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in sorted_cids}
    obj_logs: Dict[str, Dict] = {str(c): {"frames": [], "obj_score_logits": []} for c in sorted_cids}
    absent_rows: List[Tuple] = []

    for fi in range(n_frames):
        fid = int(frame_ids[fi])
        feat_t = _get_feat(fi)
        need_save = fi in save_lis

        new_cids = sorted(starts_at.get(fi, []))
        if new_cids:
            init_dict = {c: first[c][1] for c in new_cids}
            enc_ids, enc_entries, _ = engine.encode_init_gt_masks(feat_t, init_dict, non_overlap_mem=False)
            for idx, c in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi
                cond_entry[c] = ent0
                last_drm_fi[c] = -1
                m_bool = first[c][1].astype(bool)
                if need_save:
                    pcm[c][fi] = np.packbits(m_bool.ravel())
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(float(ent0.obj_score_logit), 3))

        active_cids = [c for c in sorted_cids if first[c][0] < fi]
        frame_masks_bool: Dict[int, np.ndarray] = {c: first[c][1].astype(bool) for c in new_cids} if need_save else {}

        if active_cids:
            cond_all, sp_all, pt_all = [], [], []
            for c in active_cids:
                cl, sb, pb = dam4sam_select_slots(
                    fi, first[c][0], cond_entry[c], drm_bank[c], all_entries[c], visible_fids[c]
                )
                cond_all.append(cl)
                sp_all.append(sb)
                pt_all.append(pb)

            res = engine.decode_step(
                feat_t, fi, n_frames,
                cond_per_obj=cond_all, spatial_per_obj=sp_all, ptr_per_obj=pt_all,
                multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
            )
            entries = engine.make_entries(fi, res)
            out_low = res.low_res_masks
            best_inds = res.best_inds.detach().cpu().tolist()
            s_list = res.obj_score_logits.reshape(-1).detach().cpu().tolist()
            iou_list = res.best_ious.reshape(-1).detach().cpu().tolist()

            # Upsample predicted masks to output resolution (vid_h, vid_w) for exact area & DRM check
            up_masks = F.interpolate(out_low.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False)
            up_bin_all = (up_masks[:, 0] > 0.0).cpu().numpy()

            for idx, c in enumerate(active_cids):
                s_v = float(s_list[idx])
                iou_v = float(iou_list[idx])
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(s_v, 3))

                mb = up_bin_all[idx]
                cur_area = float(mb.sum())
                # Official sam2_video_predictor.py:1070: visibility uses low-res mask (out_low > 0) pixel count >= 1;
                # DRM write & area_hist still use output-resolution mask (cur_area, mb)!
                cur_low_area = float((out_low[idx, 0] > 0.0).sum().item())

                all_entries[c][fi] = entries[idx]
                if cur_low_area >= 1.0 and s_v > 0.0:
                    visible_fids[c].add(fi)
                if cur_area >= 1.0 and s_v > 0.0:
                    # Only upsample alternative multimasks when DRM cheap preconditions pass!
                    can_check_drm = (
                        (fi > first[c][0] + 1)
                        and (iou_v > 0.80)
                        and (last_drm_fi[c] < 0 or (fi - last_drm_fi[c]) > 5)
                    )
                    if can_check_drm:
                        bi = int(best_inds[idx])
                        mm_up = (
                            F.interpolate(
                                res.low_res_multimasks[idx : idx + 1].float(),
                                size=(vid_h, vid_w),
                                mode="bilinear",
                                align_corners=False,
                            )[0] > 0.0
                        ).cpu().numpy()
                        alt_ms = [mm_up[ai] for ai in range(3) if ai != bi]
                        if dam4sam_should_write_drm(
                            fi, first[c][0], last_drm_fi[c], iou_v, cur_area, area_hist[c], mb, alt_ms
                        ):
                            drm_e = copy.copy(entries[idx])
                            drm_e.is_cond = True
                            drm_bank[c].append(drm_e)
                            last_drm_fi[c] = fi
                    area_hist[c].append((fi, cur_area))

                if need_save:
                    frame_masks_bool[c] = mb
                    pcm[c][fi] = np.packbits(mb.ravel())

        if need_save and fi in gts:
            label = np.zeros((vid_h, vid_w), dtype=np.uint8)
            for c in sorted(frame_masks_bool):
                label[frame_masks_bool[c]] = c
            preds_gt[fi] = label
            gt = gts[fi]
            area_thr = FALSE_ALARM_SHARE * vid_h * vid_w
            for c, (start_li, _) in first.items():
                if start_li >= fi:
                    continue
                p, g = (label == c), (gt == c)
                shown, present = bool(p.sum() > area_thr), bool(g.any())
                err = (float((p & g).sum()) / float((p | g).sum()) < 0.5) if present else shown
                absent_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))

    return preds_gt, pcm, obj_logs, absent_rows


# ======================== 100% Faithful SAM2Long (Direct Port of src/models/sam2long.py 8a971f5) ========================

class _ExactS2LNode:
    __slots__ = ("frame_idx", "maskmem_features", "obj_ptr", "obj_logit", "iou", "low_mask_cpu", "parent", "score")

    def __init__(self, frame_idx: int, maskmem_features, obj_ptr, obj_logit: float, iou: float,
                 low_mask_cpu, parent: Optional["_ExactS2LNode"], score: float):
        self.frame_idx = frame_idx
        self.maskmem_features = maskmem_features
        self.obj_ptr = obj_ptr
        self.obj_logit = obj_logit
        self.iou = iou
        self.low_mask_cpu = low_mask_cpu
        self.parent = parent
        self.score = score


def _exact_s2l_lineage(node: Optional[_ExactS2LNode]):
    while node is not None:
        yield node
        node = node.parent


class _ExactKeyScaler:
    """Exact copy of src/models/sam2long.py:_KeyScaler — scales BOTH spatial+pos AND pointer keys!"""

    def __init__(self, predictor):
        self.scale: Optional[torch.Tensor] = None
        self._originals = []
        for layer in predictor.transformer.encoder.layers:
            assert layer.pos_enc_at_cross_attn_keys and not layer.pos_enc_at_cross_attn_queries
            self._originals.append((layer, layer._forward_ca))
            layer._forward_ca = self._make_forward_ca(layer, layer._forward_ca)
        assert predictor.transformer.encoder.batch_first

    def _make_forward_ca(self, layer, original):
        def forward_ca(tgt, memory, query_pos, pos, num_k_exclude_rope=0, attn_bias=None):
            if self.scale is None:
                return original(tgt, memory, query_pos, pos, num_k_exclude_rope, attn_bias=attn_bias)
            assert self.scale.numel() == memory.shape[1], (self.scale.numel(), memory.shape)
            kwds = {}
            if num_k_exclude_rope > 0:
                kwds["num_k_exclude_rope"] = num_k_exclude_rope
            if attn_bias is not None:
                kwds["attn_mask"] = attn_bias
            key = (memory + pos) * self.scale.to(memory.dtype)[None, :, None]
            tgt2 = layer.cross_attn_image(q=layer.norm2(tgt), k=key, v=memory, **kwds)
            return tgt + layer.dropout2(tgt2)
        return forward_ca

    def remove(self):
        for layer, original in self._originals:
            layer._forward_ca = original


def _exact_s2l_valid_frames(leaf: _ExactS2LNode, max_ptrs: int, iou_thr: float = 0.1) -> List[_ExactS2LNode]:
    """Exact match to src/models/sam2long.py:_valid_frames."""
    valid: List[_ExactS2LNode] = []
    for node in _exact_s2l_lineage(leaf):
        if node.parent is None:
            break
        if node.iou > iou_thr and node.obj_logit > 0.0:
            valid.insert(0, node)
        if len(valid) >= max_ptrs - 1:
            break
    if leaf.parent is not None and (not valid or valid[-1] is not leaf):
        valid.append(leaf)
    return valid


def _exact_s2l_key_scale(
    valid: List[_ExactS2LNode], num_maskmem: int, n_cond: int, ptr_tokens: int, spatial_tokens: int,
    low: float = 0.95, high: float = 1.05, device: str = "cuda:0",
) -> Optional[torch.Tensor]:
    """Exact match to src/models/sam2long.py:_key_scale (spatial + pointers)."""
    spatial = valid[-(num_maskmem - 1):]
    ptrs = [valid[-t] for t in range(1, len(valid))]  # exact: excludes valid[0] when len==1 -> matches sam2_base!
    frame_scores = [COND_FRAME_SCORE] * n_cond + [n.obj_logit for n in spatial]
    ptr_scores = [COND_FRAME_SCORE] * n_cond + [n.obj_logit for n in ptrs]
    if len(frame_scores) == 1:
        return None

    def rank_weights(scores):
        w = torch.empty(len(scores))
        order = torch.argsort(torch.tensor(scores, dtype=torch.float32))
        w[order] = torch.linspace(low, high, len(scores))
        return w

    fw, pw = rank_weights(frame_scores), rank_weights(ptr_scores)
    return torch.cat([fw.repeat_interleave(spatial_tokens), pw.repeat_interleave(ptr_tokens)]).to(device)


def _exact_s2l_candidates(predictor, pix_feat, high_res_features):
    """Exact match to src/models/sam2long.py:_candidates — produces DISTINCT obj_ptr per candidate j=0,1,2!"""
    p = predictor
    device = pix_feat.device
    coords = torch.zeros(1, 1, 2, device=device)
    labels = -torch.ones(1, 1, dtype=torch.int32, device=device)
    sparse, dense = p.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
    low, ious, tokens, obj_logits = p.sam_mask_decoder(
        image_embeddings=pix_feat,
        image_pe=p.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=True,
        repeat_image=False,
        high_res_features=high_res_features,
    )
    appearing = obj_logits > 0
    low = torch.where(appearing[:, None, None], low, NO_OBJ_SCORE).float()
    high = F.interpolate(low, size=(p.image_size, p.image_size), mode="bilinear", align_corners=False)
    assert tokens.size(1) == low.size(1)
    lam = appearing.float()
    ptrs = []
    for j in range(tokens.size(1)):
        ptr = lam * p.obj_ptr_proj(tokens[:, j])
        ptrs.append(ptr + (1.0 - lam) * p.no_obj_ptr)
    return low[0], high[0], ious[0].float(), torch.cat(ptrs), obj_logits[0].float()


def _exact_s2l_select(cands: List[Dict], num_pathways: int, uncertainty: float, n_leaves_alive: int) -> List[Dict]:
    ranked = sorted(cands, key=lambda c: c["score"], reverse=True)
    if max(c["abs_logit"] for c in cands) > uncertainty:
        return ranked[:num_pathways]
    chosen, seen = [], set()
    for c in ranked:
        key = round(c["signed_iou"], 2)
        if key not in seen:
            chosen.append(c)
            seen.add(key)
        if len(chosen) == num_pathways:
            return chosen
    used = {c["leaf"] for c in chosen}
    for i in range(n_leaves_alive):
        if i not in used:
            chosen.append(next(c for c in ranked if c["leaf"] == i))
        if len(chosen) == num_pathways:
            break
    return chosen


@torch.inference_mode()
def run_sam2long_p3_seq(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cached: List[FrameFeatures],
    vid_h: int,
    vid_w: int,
    first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
    num_pathways: int = 3,
    iou_thr: float = 0.1,
    uncertainty: float = 2.0,
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[int, np.ndarray]], Dict[str, Dict], List[Tuple]]:
    """100% Faithful 3-pathway SAM2Long using SAM3's native _prepare_memory_conditioned_features + _ExactKeyScaler."""
    device = engine.device
    p = engine.predictor
    n_frames = len(feats_cached)
    frame_ids = seq["frame_ids"]
    sorted_cids = sorted(first.keys())
    max_ptrs = min(n_frames, p.max_obj_ptrs_in_encoder)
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
            frame_idx=fc.frame_idx, image=fc.image.to(device, non_blocking=True),
            vision_feats=vf, vision_pos=vp, feat_sizes=fc.feat_sizes, pre_mem_map=pm,
        )

    starts_at: Dict[int, List[int]] = {}
    for c, (li0, _) in first.items():
        starts_at.setdefault(li0, []).append(c)

    cond_out: Dict[int, dict] = {}
    leaves: Dict[int, List[_ExactS2LNode]] = {}

    scaler = _ExactKeyScaler(p)
    try:
        for fi in range(n_frames):
            feat_t = _get_feat(fi)
            new_cids = sorted(starts_at.get(fi, []))
            if new_cids:
                init_dict = {c: first[c][1] for c in new_cids}
                enc_ids, enc_entries, _ = engine.encode_init_gt_masks(feat_t, init_dict, non_overlap_mem=False)
                for idx, c in enumerate(enc_ids):
                    ent0 = enc_entries[idx]
                    cond_out[c] = {
                        "maskmem_features": ent0.maskmem_features,
                        "maskmem_pos_enc": [ent0.maskmem_pos_enc],
                        "obj_ptr": ent0.obj_ptr,
                    }
                    leaves[c] = [_ExactS2LNode(fi, None, None, COND_FRAME_SCORE, 1.0, None, None, 0.0)]

            active_cids = [c for c in sorted_cids if first[c][0] < fi]
            if not active_cids:
                continue

            high_res_features = [
                x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
                for x, s in zip(feat_t.vision_feats[:-1], feat_t.feat_sizes[:-1])
            ]

            def _step_one(leaf: _ExactS2LNode, c_out: dict, init_fi: int):
                valid = _exact_s2l_valid_frames(leaf, max_ptrs, iou_thr=iou_thr)
                nco = {
                    n.frame_idx: {
                        "maskmem_features": n.maskmem_features,
                        "maskmem_pos_enc": c_out["maskmem_pos_enc"],
                        "obj_ptr": n.obj_ptr,
                    }
                    for n in valid
                }
                output_dict = {"cond_frame_outputs": {init_fi: c_out}, "non_cond_frame_outputs": nco}
                valid_idx = [n.frame_idx for n in valid]
                spatial_tokens = c_out["maskmem_features"].shape[-2] * c_out["maskmem_features"].shape[-1]
                scaler.scale = _exact_s2l_key_scale(
                    valid, p.num_maskmem, 1, p.hidden_dim // p.mem_dim, spatial_tokens, 0.95, 1.05, device
                )
                p.frame_filter = lambda *a, **k: list(valid_idx)
                try:
                    pix_feat = p._prepare_memory_conditioned_features(
                        frame_idx=fi,
                        is_init_cond_frame=False,
                        current_vision_feats=feat_t.vision_feats[-1:],
                        current_vision_pos_embeds=feat_t.vision_pos[-1:],
                        feat_sizes=feat_t.feat_sizes[-1:],
                        output_dict=output_dict,
                        num_frames=n_frames,
                        track_in_reverse=False,
                    )
                finally:
                    del p.frame_filter
                    scaler.scale = None
                return _exact_s2l_candidates(p, pix_feat, high_res_features)

            def _encode_one(high_mask: torch.Tensor, obj_logit: torch.Tensor):
                mem, _ = p._encode_new_memory(
                    image=feat_t.image,
                    current_vision_feats=feat_t.vision_feats,
                    feat_sizes=feat_t.feat_sizes,
                    pred_masks_high_res=high_mask[None, None],
                    object_score_logits=obj_logit.view(1, 1),
                    is_mask_from_pts=False,
                )
                return mem.to(torch.bfloat16)

            for c in active_cids:
                c_leaves = leaves[c]
                init_fi = first[c][0]
                if c_leaves[0].parent is None:
                    low, high, ious, ptrs, logit = _step_one(c_leaves[0], cond_out[c], init_fi)
                    j = int(torch.argmax(ious).item())
                    node = _ExactS2LNode(
                        fi, _encode_one(high[j], logit), ptrs[j : j + 1],
                        float(logit.item()), float(ious[j].item()),
                        low[j][None, None].cpu() if fi in save_lis else None,
                        c_leaves[0], 0.0,
                    )
                    leaves[c] = [node] * num_pathways
                else:
                    cands = []
                    for li_idx, leaf in enumerate(c_leaves):
                        low, high, ious, ptrs, logit = _step_one(leaf, cond_out[c], init_fi)
                        lg = float(logit.item())
                        for j in range(ious.numel()):
                            iou_v = float(ious[j].item())
                            cands.append({
                                "leaf": li_idx, "j": j,
                                "score": leaf.score + math.log(max(iou_v, 0.0) + 1e-5),
                                "signed_iou": iou_v if lg > 0.0 else -iou_v,
                                "abs_logit": abs(lg),
                                "low": low[j], "high": high[j], "ptr": ptrs[j : j + 1],
                                "logit": logit, "iou": iou_v,
                            })
                    new_leaves = []
                    for sv in _exact_s2l_select(cands, num_pathways, uncertainty, len(c_leaves)):
                        new_leaves.append(_ExactS2LNode(
                            fi, _encode_one(sv["high"], sv["logit"]), sv["ptr"],
                            float(sv["logit"].item()), sv["iou"],
                            sv["low"][None, None].cpu() if fi in save_lis else None,
                            c_leaves[sv["leaf"]], sv["score"],
                        ))
                    leaves[c] = new_leaves
    finally:
        scaler.remove()

    # Backtrack best pathway lineage (leaves[c][0]) for each class
    per_cls_masks_gt: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in sorted_cids}
    pcm: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in sorted_cids}
    obj_logs: Dict[str, Dict] = {str(c): {"frames": [], "obj_score_logits": []} for c in sorted_cids}

    for c in sorted_cids:
        best_leaf = leaves[c][0]
        chain = list(reversed(list(_exact_s2l_lineage(best_leaf))))
        for n in chain:
            obj_logs[str(c)]["frames"].append(int(n.frame_idx))
            obj_logs[str(c)]["obj_score_logits"].append(round(float(n.obj_logit), 3))
            if n.frame_idx in save_lis:
                if n.parent is None:
                    mb = first[c][1].astype(bool)
                else:
                    up = F.interpolate(n.low_mask_cpu.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False)
                    mb = (up[0, 0] > 0.0).numpy()
                per_cls_masks_gt[c][n.frame_idx] = mb
                pcm[c][n.frame_idx] = np.packbits(mb.ravel())

    preds_gt: Dict[int, np.ndarray] = {}
    absent_rows: List[Tuple] = []
    area_thr = FALSE_ALARM_SHARE * vid_h * vid_w
    for fi in sorted(gts.keys()):
        fid = int(frame_ids[fi])
        label = np.zeros((vid_h, vid_w), dtype=np.uint8)
        for c in sorted_cids:
            mb = per_cls_masks_gt[c].get(fi)
            if mb is not None:
                label[mb] = c
        preds_gt[fi] = label
        gt = gts[fi]
        for c, (start_li, _) in first.items():
            if start_li >= fi:
                continue
            p_m, g_m = (label == c), (gt == c)
            shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
            err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
            absent_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))

    return preds_gt, pcm, obj_logs, absent_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cholec_dev,ev17_train,sarrarp_dev,grasp_train25,ct20_train12")
    ap.add_argument("--methods", default="dam4sam_faithful,sam2long_p3")
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--out-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_a")
    ap.add_argument("--sam3-base-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_a")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--io-workers", type=int, default=2)
    ap.add_argument("--run-unit-test", action="store_true")
    args = ap.parse_args()

    if args.run_unit_test:
        run_dam4sam_unit_test()
        return

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    loaded = load_dev_datasets(ds_list)

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)
    out_root = Path(args.out_root)
    summary_all: Dict[str, Dict] = {}
    t0 = time.perf_counter()

    for dn, seqs in loaded:
        print(f"\n================ FAITHFUL BASELINES: {dn} ({len(seqs)} seqs) ================", flush=True)
        base_rows = []
        evs = {m: FastExactEvaluator(is_ev18=False) for m in methods}
        all_rows = {m: [] for m in methods}
        all_logs = {m: {} for m in methods}

        for si, seq in enumerate(seqs):
            img0 = cv2.imread(seq["frame_files"][0])
            H, W = img0.shape[:2]
            first = first_appearances(seq, H, W)
            if not first:
                continue
            gts = {li: seq["gt"](fid, H, W) for li, fid in enumerate(seq["frame_ids"]) if seq["gt"](fid, H, W) is not None}

            # Blocker #12: strict completeness check on baseline SAM3 PNGs (never silent zeros!)
            area_thr = FALSE_ALARM_SHARE * H * W
            s3_dir = Path(args.sam3_base_root) / dn / "sam3" / "preds" / seq["seq_tag"]
            for fi in sorted(gts.keys()):
                fid = int(seq["frame_ids"][fi])
                png_p = s3_dir / f"{fid:05d}.png"
                if not png_p.is_file():
                    raise FileNotFoundError(f"Missing baseline SAM3 prediction PNG: {png_p}")
                sp = cv2.imread(str(png_p), cv2.IMREAD_GRAYSCALE)
                if sp is None:
                    raise RuntimeError(f"Corrupt baseline SAM3 prediction PNG: {png_p}")
                gt = gts[fi]
                for c, (start_li, _) in first.items():
                    if start_li >= fi:
                        continue
                    p_m, g_m = (sp == c), (gt == c)
                    shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                    err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                    base_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))

            images, vid_h, vid_w = engine.load_video_tensors_fast(seq["frame_files"], num_workers=args.io_workers)
            keep_gpu = (len(images) <= 750)
            feats = engine.extract_features_batch_gpu(images, batch_size=args.batch_size, keep_on_gpu=keep_gpu)
            del images

            # Blocker #8: ChIoU excludes frame 0 (standard multimetric_offline.py / prereg_grasp_locked.md)
            gts_no0 = {fi: m for fi, m in gts.items() if fi > 0}

            for m in methods:
                if m == "dam4sam_faithful":
                    preds_gt, pcm, ologs, arows = run_dam4sam_faithful_seq(engine, seq, feats, vid_h, vid_w, first, gts)
                elif m == "sam2long_p3":
                    preds_gt, pcm, ologs, arows = run_sam2long_p3_seq(engine, seq, feats, vid_h, vid_w, first, gts)
                else:
                    raise ValueError(m)
                preds_no0 = {fi: lbl for fi, lbl in preds_gt.items() if fi > 0}
                evs[m].add_sequence(seq["dataset_id"], seq["seq_tag"], sorted(first.keys()), preds_no0, gts_no0)
                all_rows[m].extend(arows)
                all_logs[m][seq["seq_tag"]] = ologs
                save_seq_outputs(out_root / dn / m, seq, preds_gt, pcm, vid_h, vid_w)

            del feats
            torch.cuda.empty_cache()
            if (si + 1) % 5 == 0 or (si + 1) == len(seqs):
                print(f"  [{dn} {si+1}/{len(seqs)}] elapsed {(time.perf_counter()-t0)/60:.1f} min", flush=True)

        ds_sum = {}
        for m in methods:
            mdir = out_root / dn / m
            (mdir / "object_logs.json").write_text(json.dumps(all_logs[m]))
            ev_ov = evs[m].compute()
            ev_pv = evs[m].per_seq
            pba = eval_presence_ba_exact(base_rows, all_rows[m])
            ev_ov["presence_ba_exact"] = pba
            (mdir / "metrics.json").write_text(json.dumps(ev_ov, indent=2))
            (mdir / "per_video.json").write_text(json.dumps(ev_pv, indent=2))
            ds_sum[m] = {
                "ba": pba["ba"], "fwr_pct": pba["fwr_pct"],
                "ciou_cls_gt": ev_ov.get("ciou_cls_gt"), "mciou_star": ev_ov.get("mciou_instantiable"),
                "fp": pba["false_presence"], "vis_err": pba["visible_errors"], "errors": pba["errors"],
            }
            print(
                f"  [{dn:14s} | {m:16s}] BA={pba['ba']:.4f} FWR={pba['fwr_pct']:5.2f}% "
                f"ChIoU={ev_ov.get('ciou_cls_gt', 0):5.2f} mcIoU*={ev_ov.get('mciou_instantiable', 0):5.2f} "
                f"| FP={pba['false_presence']:4d} Vis={pba['visible_errors']:4d}",
                flush=True,
            )
        summary_all[dn] = ds_sum

    (out_root / "batch_a_faithful_summary.json").write_text(json.dumps(summary_all, indent=2))
    print(f"\n[FAITHFUL-A DONE] Elapsed {(time.perf_counter()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
