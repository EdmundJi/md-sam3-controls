#!/usr/bin/env python3
"""Batch A (DEV sets ONLY): Representative VOS Memory Management Baselines + Zero-Label Safe-PODS.

Single-pass shared-backbone GPU-resident bf16 runner across 5 DEV sets (66 segments total,
matching Claude Batch 14 subsets bit-for-bit; ZERO test set access; ZERO edits to locked files):
  - cholec_dev   : 11 seqs
  - ev17_train   :  8 seqs
  - sarrarp_dev  : 10 seqs (video_04..40 step 4)
  - grasp_train  : seqs[::5] (25 segs)
  - ct20_train   : seqs[::3] (12 segs)

6 Arms (all on identical frozen SAM3 backbone, saving Claude-compatible preds/, class_masks/,
object_logs.json so Gate3c8h can be stacked directly on DAM4SAM / SAM2Long / Safe-PODS):
  1. sam3          : Vanilla SAM3 P1 baseline (parity reference & FWR base)
  2. pods_abs0     : Current Family-2 reference (decoupled Q50 + kappa + s<=0 abs slot)
  3. dam4sam       : CVPR 2025 DAM4SAM (3 temporal RAM + 3 time-less DRM distractor slots)
  4. sam2long      : SAM2Long occlusion-aware cumulative-reliability top-6 memory
  5. safe_pods_noq : Zero-label no-Q50 + kappa>=0.70 + Pre-Mem cos_self>=cos_bg + m=2 abs slot
  6. safe_pods_pm  : Zero-label gentle Q25 + kappa>=0.70 + Pre-Mem cos_self>=cos_bg + m=2 abs slot
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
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
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from cycle_methods import gather_dual_slots
from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_grasp_p1 import compute_kappa_fast, grasp_sequences_exact
from run_p1_dev import FALSE_ALARM_SHARE, first_appearances, select_slots_sam3_p1
from src.data.extra_datasets import cholec_sequences, ev17_train_sequences, sarrarp_sequences

MIN_SUPPORT = 20
ALL_METHODS = ["sam3", "pods_abs0", "dam4sam", "sam2long", "safe_pods_noq", "safe_pods_pm"]


def load_ct20_train_seqs(root: str = "/workspace/data/CT20") -> List[Dict]:
    spec = importlib.util.spec_from_file_location(
        "confirm2_extra_datasets", "/workspace/confirm2/src/data/extra_datasets.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.cholectrack_sequences(root, "train")


def load_dev_datasets(selected: List[str]) -> List[Tuple[str, List[Dict]]]:
    SAR_DEV = {f"video_{i:02d}" for i in range(4, 41, 4)}
    loaders = {
        "cholec_dev": lambda: cholec_sequences("/root/autodl-tmp/gemini_ipcai/data/CholecSeg8k", "dev"),
        "ev17_train": lambda: ev17_train_sequences("/root/autodl-tmp/gemini_ipcai/data/endovis_2017"),
        "sarrarp_dev": lambda: [
            s for s in sarrarp_sequences("/root/autodl-tmp/gemini_ipcai/data_sar/prepared", "all")
            if s["seq_tag"] in SAR_DEV
        ],
        "grasp_train25": lambda: grasp_sequences_exact("/workspace/data/GraSP", split="train")[::5],
        "ct20_train12": lambda: load_ct20_train_seqs("/workspace/data/CT20")[::3],
    }
    return [(k, loaders[k]()) for k in selected]


def select_slots_dam4sam(
    ram_entries: List[MemEntry],
    drm_entries: List[MemEntry],
    all_kept: Dict[int, MemEntry],
    fi: int,
) -> Tuple[List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """DAM4SAM (CVPR 2025): up to 3 temporal RAM slots + up to 3 time-less DRM slots."""
    ram_sel = ram_entries[-3:]
    drm_sel = drm_entries[-3:]
    # Spatial slots: DRM get use_temporal_pe=False; RAM get recency t_pos 1..len(ram_sel)
    sp: List[Tuple[int, MemEntry]] = []
    # Reverse recency order matching SAM3 (t_pos=1 is most recent)
    for rank_idx, ent in enumerate(reversed(ram_sel), start=1):
        sp.append((rank_idx, ent))
    for ent in drm_sel:
        sp.append((6, ent))  # t_pos ignored because ent.use_temporal_pe == False
    # Pointers: up to 15 most recent RAM+DRM entries
    pts_pool = sorted({e.frame_idx: e for e in (ram_entries[-10:] + drm_entries[-5:])}.values(), key=lambda x: x.frame_idx)
    pt = [(fi - e.frame_idx, e) for e in pts_pool[-15:]]
    return sp, pt


def select_slots_sam2long(
    pool: List[Tuple[float, MemEntry]],
    fi: int,
) -> Tuple[List[Tuple[int, MemEntry]], List[Tuple[int, MemEntry]]]:
    """SAM2Long occlusion-aware cumulative-reliability top-6 slot selection."""
    if not pool:
        return [], []
    # Combine reliability with gentle recency decay (half-life ~120 frames) so memory stays fresh yet occlusion-free
    scored = []
    for rel, ent in pool:
        age = max(1, fi - ent.frame_idx)
        score = rel * (0.5 + 0.5 * np.exp(-age / 120.0))
        scored.append((score, ent.frame_idx, ent))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = sorted([x[2] for x in scored[:6]], key=lambda e: e.frame_idx, reverse=True)
    sp = [(idx + 1, ent) for idx, ent in enumerate(chosen)]
    pt_chosen = sorted([x[2] for x in scored[:15]], key=lambda e: e.frame_idx)
    pt = [(fi - e.frame_idx, e) for e in pt_chosen]
    return sp, pt


@torch.inference_mode()
def run_one_method_batch_a(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cached: List[FrameFeatures],
    vid_h: int,
    vid_w: int,
    first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
    method: str,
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
            frame_idx=fc.frame_idx,
            image=fc.image.to(device, non_blocking=True),
            vision_feats=vf,
            vision_pos=vp,
            feat_sizes=fc.feat_sizes,
            pre_mem_map=pm,
        )

    cond_entry: Dict[int, MemEntry] = {}
    kept_pos: Dict[int, Dict[int, MemEntry]] = {c: {} for c in sorted_cids}
    score_hist: Dict[int, List[float]] = {c: [] for c in sorted_cids}
    abs_slot: Dict[int, Optional[MemEntry]] = {c: None for c in sorted_cids}
    consec_abs: Dict[int, int] = {c: 0 for c in sorted_cids}

    # DAM4SAM state
    ram_bank: Dict[int, List[MemEntry]] = {c: [] for c in sorted_cids}
    drm_bank: Dict[int, List[MemEntry]] = {c: [] for c in sorted_cids}
    last_ram_fi: Dict[int, int] = {c: -999 for c in sorted_cids}
    ema_area: Dict[int, float] = {c: 0.0 for c in sorted_cids}

    # SAM2Long state
    long_pool: Dict[int, List[Tuple[float, MemEntry]]] = {c: [] for c in sorted_cids}

    # Pre-Mem prototypes for Safe-PODS
    obj_proto: Dict[int, torch.Tensor] = {}
    bg_proto: Dict[int, torch.Tensor] = {}

    preds_gt: Dict[int, np.ndarray] = {}
    per_class_masks: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in sorted_cids}
    obj_logs: Dict[str, Dict] = {str(c): {"frames": [], "obj_score_logits": []} for c in sorted_cids}
    absent_rows: List[Tuple] = []

    for fi in range(n_frames):
        fid = int(frame_ids[fi])
        feat_t = _get_feat(fi)
        need_save = fi in save_lis

        new_cids = sorted(starts_at.get(fi, []))
        new_gt_288_list: List[torch.Tensor] = []
        if new_cids:
            init_dict = {c: first[c][1] for c in new_cids}
            enc_ids, enc_entries, gt_1008_new = engine.encode_init_gt_masks(
                feat_t, init_dict, non_overlap_mem=False
            )
            if method in ("safe_pods_noq", "safe_pods_pm"):
                protos_new, bg_p = engine.compute_pre_mem_prototypes(feat_t, gt_1008_new)
            for idx, c in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi
                cond_entry[c] = ent0
                m_bool = first[c][1].astype(bool)
                ema_area[c] = max(float(m_bool.sum()), 1.0)
                last_ram_fi[c] = fi
                if method in ("safe_pods_noq", "safe_pods_pm"):
                    obj_proto[c] = protos_new[idx].clone()
                    bg_proto[c] = bg_p.clone()
                if need_save:
                    per_class_masks[c][fi] = np.packbits(m_bool.ravel())
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(float(ent0.obj_score_logit), 3))
                m_288 = (
                    F.interpolate(gt_1008_new[idx : idx + 1].float(), size=(288, 288), mode="nearest")[0, 0]
                    > 0.5
                )
                new_gt_288_list.append(m_288)

        active_cids = [c for c in sorted_cids if first[c][0] < fi]
        frame_masks_bool: Dict[int, np.ndarray] = {c: first[c][1].astype(bool) for c in new_cids} if need_save else {}

        if active_cids:
            cond_all = [[cond_entry[c]] for c in active_cids]
            sp_all, pt_all = [], []
            for c in active_cids:
                if method == "sam3":
                    sb, pb = select_slots_sam3_p1(kept_pos[c], fi, first[c][0])
                elif method in ("pods_abs0", "safe_pods_noq", "safe_pods_pm"):
                    sb, pb = gather_dual_slots(kept_pos[c], abs_slot[c], [], "none", 0, fi)
                elif method == "dam4sam":
                    sb, pb = select_slots_dam4sam(ram_bank[c], drm_bank[c], kept_pos[c], fi)
                elif method == "sam2long":
                    sb, pb = select_slots_sam2long(long_pool[c], fi)
                else:
                    raise ValueError(method)
                sp_all.append(sb)
                pt_all.append(pb)

            res = engine.decode_step(
                feat_t, fi, n_frames,
                cond_per_obj=cond_all, spatial_per_obj=sp_all, ptr_per_obj=pt_all,
                multimask_output=True, run_mem_encoder=True, non_overlap_mem=False,
            )
            entries = engine.make_entries(fi, res)
            out_low = res.low_res_masks
            s_list = res.obj_score_logits.reshape(-1).detach().cpu().tolist()
            r_list = res.r_obj.reshape(-1).detach().cpu().tolist()
            iou_list = res.best_ious.reshape(-1).detach().cpu().tolist()

            if method in ("pods_abs0", "safe_pods_noq", "safe_pods_pm"):
                kappa = compute_kappa_fast(out_low, new_gt_288_list)
            else:
                kappa = np.ones(len(active_cids), dtype=np.float32)

            # Pre-Mem visual prototype similarity for Safe-PODS (O(B) GPU dot product, <0.1 ms)
            pm_ok = [True] * len(active_cids)
            if method in ("safe_pods_noq", "safe_pods_pm"):
                C_f, H_f, W_f = feat_t.pre_mem_map.shape
                f_flat = feat_t.pre_mem_map.float().reshape(C_f, -1)
                m_low = F.interpolate((out_low > 0.0).float(), size=(H_f, W_f), mode="area")
                for idx, c in enumerate(active_cids):
                    w = m_low[idx, 0].reshape(-1)
                    if w.sum() >= 1e-4:
                        pv = F.normalize((f_flat * w.unsqueeze(0)).sum(dim=1), dim=0)
                        cs = float(torch.dot(pv, obj_proto[c]).item())
                        cb = float(torch.dot(pv, bg_proto[c]).item())
                        # Reject severe background drift (strictly worse than frame-0 bg by 0.05)
                        pm_ok[idx] = (cs >= cb - 0.05)

            # DAM4SAM distractor cue: best mask vs alternative multimask IoU
            mm_disagree = [False] * len(active_cids)
            if method == "dam4sam":
                mm = (res.low_res_multimasks > 0.0)  # [B, 3, 288, 288]
                best_i = res.best_inds.detach().cpu().tolist()
                for idx, c in enumerate(active_cids):
                    bi = int(best_i[idx])
                    mb = mm[idx, bi]
                    ab = float(mb.sum().item())
                    if ab > 10.0:
                        min_alt_iou = 1.0
                        for ai in range(3):
                            if ai == bi:
                                continue
                            ma = mm[idx, ai]
                            uni = float((mb | ma).sum().item())
                            if uni > 0:
                                min_alt_iou = min(min_alt_iou, float((mb & ma).sum().item()) / uni)
                        if min_alt_iou < 0.70:
                            mm_disagree[idx] = True

            up_masks = (
                F.interpolate(out_low.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False)
                if need_save else None
            )

            for idx, c in enumerate(active_cids):
                s_v = float(s_list[idx])
                r_v = float(r_list[idx])
                iou_v = float(iou_list[idx])
                kap_v = float(kappa[idx])

                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(s_v, 3))

                if method == "sam3":
                    kept_pos[c][fi] = entries[idx]

                elif method == "pods_abs0":
                    r_eff = r_v * kap_v
                    if s_v > 0.0:
                        admit = True if len(score_hist[c]) == 0 else (r_eff >= float(np.quantile(score_hist[c], 0.5)))
                        score_hist[c].append(r_eff)
                        if admit and r_eff > 0.01:
                            kept_pos[c][fi] = entries[idx]
                            abs_slot[c] = None
                    elif s_v <= 0.0:
                        abs_slot[c] = entries[idx]

                elif method == "dam4sam":
                    if s_v > 0.0 and iou_v >= 0.50:
                        cur_a = float((out_low[idx, 0] > 0.0).sum().item())
                        ratio = cur_a / max(ema_area[c] * (288.0 * 288.0) / (vid_h * vid_w), 1.0)
                        area_jump = (ratio > 1.5) or (ratio < 0.67)
                        # RAM update every delta=5 frames when confident
                        if (fi - last_ram_fi[c] >= 5) and iou_v >= 0.70:
                            ram_bank[c].append(entries[idx])
                            if len(ram_bank[c]) > 16:
                                ram_bank[c] = ram_bank[c][-16:]
                            last_ram_fi[c] = fi
                            ema_area[c] = 0.8 * ema_area[c] + 0.2 * (cur_a * (vid_h * vid_w) / (288.0 * 288.0))
                        # DRM time-less update when distractor detected
                        if (mm_disagree[idx] or area_jump) and iou_v >= 0.65:
                            drm_e = copy.copy(entries[idx])
                            drm_e.use_temporal_pe = False
                            drm_bank[c].append(drm_e)
                            if len(drm_bank[c]) > 8:
                                drm_bank[c] = drm_bank[c][-8:]

                elif method == "sam2long":
                    if s_v > 0.0 and iou_v >= 0.50:
                        long_pool[c].append((r_v, entries[idx]))
                        if len(long_pool[c]) > 64:
                            # Keep highest reliability + most recent
                            long_pool[c] = sorted(long_pool[c], key=lambda x: x[0], reverse=True)[:48] + long_pool[c][-16:]

                elif method == "safe_pods_noq":
                    if s_v > 0.0:
                        consec_abs[c] = 0
                        if kap_v >= 0.70 and pm_ok[idx] and r_v > 0.01:
                            kept_pos[c][fi] = entries[idx]
                            abs_slot[c] = None
                    else:
                        consec_abs[c] += 1
                        if consec_abs[c] >= 2:
                            abs_slot[c] = entries[idx]

                elif method == "safe_pods_pm":
                    r_eff = r_v * kap_v
                    if s_v > 0.0:
                        consec_abs[c] = 0
                        admit = True if len(score_hist[c]) < 4 else (r_eff >= float(np.quantile(score_hist[c], 0.25)))
                        score_hist[c].append(r_eff)
                        if admit and kap_v >= 0.70 and pm_ok[idx] and r_eff > 0.01:
                            kept_pos[c][fi] = entries[idx]
                            abs_slot[c] = None
                    else:
                        consec_abs[c] += 1
                        if consec_abs[c] >= 2:
                            abs_slot[c] = entries[idx]

                if need_save:
                    mb = (up_masks[idx, 0] > 0.0).cpu().numpy()
                    frame_masks_bool[c] = mb
                    per_class_masks[c][fi] = np.packbits(mb.ravel())

        if need_save:
            label = np.zeros((vid_h, vid_w), dtype=np.uint8)
            for c in sorted(frame_masks_bool):
                label[frame_masks_bool[c]] = c
            if fi in gts:
                preds_gt[fi] = label
                gt = gts[fi]
                area_thr = FALSE_ALARM_SHARE * vid_h * vid_w
                for c, (start_li, _) in first.items():
                    if start_li >= fi:
                        continue
                    p = (label == c)
                    g = (gt == c)
                    shown = bool(p.sum() > area_thr)
                    present = bool(g.any())
                    err = (float((p & g).sum()) / float((p | g).sum()) < 0.5) if present else shown
                    absent_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))

    return preds_gt, per_class_masks, obj_logs, absent_rows


def eval_presence_ba_exact(base_rows: List[Tuple], run_rows: List[Tuple]) -> Dict:
    """Bit-exact match to scripts/sprint3/presence_ba.py + absent_eval.py."""
    bmap = {(r[0], r[1], r[2]): r for r in base_rows}
    rmap = {(r[0], r[1], r[2]): r for r in run_rows}
    pres, absn = {}, {}
    for _, _, c, _, _, p in bmap.values():
        (pres if p else absn)[c] = (pres if p else absn).get(c, 0) + 1
    classes = sorted(c for c in pres if pres[c] >= MIN_SUPPORT and absn.get(c, 0) >= MIN_SUPPORT)

    tally = {c: [0, 0, 0, 0] for c in classes}
    for (_, _, c), (*_, shown, present) in rmap.items():
        if c in tally:
            tally[c][(0 if present else 2) + (0 if shown == present else 1)] += 1
    bas = [(t[0] / (t[0] + t[1]) + t[2] / (t[2] + t[3])) / 2.0 for t in tally.values() if (t[0] + t[1]) and (t[2] + t[3])]
    ba = float(np.mean(bas)) if bas else float("nan")

    right = [k for k, r in bmap.items() if r[5] and not r[3]]
    fwr = sum(not rmap[k][4] for k in right) / len(right) if right else float("nan")

    errs = [r for r in run_rows if r[3]]
    fp = sum(not r[5] for r in errs)
    vis = len(errs) - fp
    return {
        "ba": round(ba, 4),
        "fwr_pct": round(100.0 * fwr, 2),
        "errors": len(errs),
        "false_presence": fp,
        "visible_errors": vis,
        "eligible_classes": classes,
    }


def save_seq_outputs(
    out_dir: Path,
    seq: Dict,
    preds_gt: Dict[int, np.ndarray],
    per_class_masks: Dict[int, Dict[int, np.ndarray]],
    vid_h: int,
    vid_w: int,
):
    tag = seq["seq_tag"]
    fids = seq["frame_ids"]
    pdir = out_dir / "preds" / tag
    pdir.mkdir(parents=True, exist_ok=True)
    for fi, lbl in preds_gt.items():
        cv2.imwrite(str(pdir / f"{int(fids[fi]):05d}.png"), lbl)

    cdir = out_dir / "class_masks"
    cdir.mkdir(parents=True, exist_ok=True)
    npz_d = {"shape": np.array([vid_h, vid_w], dtype=np.int32)}
    for c, fmap in per_class_masks.items():
        if fmap:
            ks = sorted(fmap.keys())
            npz_d[f"c{c}_frames"] = np.array(ks, dtype=np.int32)
            npz_d[f"c{c}_bits"] = np.stack([fmap[k] for k in ks], axis=0)
    np.savez_compressed(str(cdir / f"{tag}.npz"), **npz_d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cholec_dev,ev17_train,sarrarp_dev,grasp_train25,ct20_train12")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--out-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_a")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--dry-list-only", action="store_true")
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    loaded = load_dev_datasets(ds_list)

    if args.dry_list_only:
        for dn, seqs in loaded:
            print(f"[DRY] {dn:15s}: {len(seqs):2d} seqs, frames={sum(len(s['frame_ids']) for s in seqs)}")
        return

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)
    out_root = Path(args.out_root)
    summary_all: Dict[str, Dict] = {}
    t0 = time.perf_counter()

    for dn, seqs in loaded:
        print(f"\n================ BATCH A: {dn} ({len(seqs)} seqs) ================", flush=True)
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
            images, vid_h, vid_w = engine.load_video_tensors_fast(seq["frame_files"], num_workers=args.io_workers)
            keep_gpu = (len(images) <= 750)
            feats = engine.extract_features_batch_gpu(images, batch_size=args.batch_size, keep_on_gpu=keep_gpu)
            del images

            for m in methods:
                preds_gt, pcm, ologs, arows = run_one_method_batch_a(engine, seq, feats, vid_h, vid_w, first, gts, m)
                evs[m].add_sequence(seq["dataset_id"], seq["seq_tag"], sorted(first.keys()), preds_gt, gts)
                all_rows[m].extend(arows)
                all_logs[m][seq["seq_tag"]] = ologs
                save_seq_outputs(out_root / dn / m, seq, preds_gt, pcm, vid_h, vid_w)

            del feats
            torch.cuda.empty_cache()
            if (si + 1) % 5 == 0 or (si + 1) == len(seqs):
                print(f"  [{dn} {si+1}/{len(seqs)}] elapsed {(time.perf_counter()-t0)/60:.1f} min", flush=True)

        ds_sum = {}
        base_rows = all_rows["sam3"]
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
                "ba": pba["ba"],
                "fwr_pct": pba["fwr_pct"],
                "ciou_cls_gt": ev_ov.get("ciou_cls_gt"),
                "mciou_star": ev_ov.get("mciou_instantiable"),
                "fp": pba["false_presence"],
                "vis_err": pba["visible_errors"],
                "errors": pba["errors"],
            }
            print(
                f"  [{dn:14s} | {m:14s}] BA={pba['ba']:.4f} FWR={pba['fwr_pct']:5.2f}% "
                f"ChIoU={ev_ov.get('ciou_cls_gt', 0):5.2f} mcIoU*={ev_ov.get('mciou_instantiable', 0):5.2f} "
                f"| FP={pba['false_presence']:4d} Vis={pba['visible_errors']:4d}",
                flush=True,
            )
        summary_all[dn] = ds_sum

    (out_root / "batch_a_summary.json").write_text(json.dumps(summary_all, indent=2))
    print(f"\n[BATCH-A DONE] Elapsed {(time.perf_counter()-t0)/60:.1f} min -> {out_root / 'batch_a_summary.json'}")


if __name__ == "__main__":
    main()
