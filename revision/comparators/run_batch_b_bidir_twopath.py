#!/usr/bin/env python3
"""Batch B (DEV sets ONLY): Strong Frozen-FPN Dense Semantic Head (S_theta) + Bidirectional Two-Path Tracker.

Addresses ALL Codex audit blockers (#4, #5, #6, #7, #8, #9) & consult recommendations:
  - 7 arms on exact Claude Batch-14 DEV subsets (66 segments total; ZERO test access):
      1. sam3_p1                : 100% untouched native SAM3 P1 baseline (ZERO 3-px filter! Fixes #9)
      2. dense_s_only           : Standalone per-frame DenseHead S_theta (raw argmax, ZERO tracker)
      3. s_vm50_gate            : One-way S_theta-verified memory (no Q50) + S_theta output gate
      4. s_output_fallback_only : [Codex Ablation] Same as s_vm50_gate + output-only S_theta patch
                                  on empty/gated frames WITHOUT writing back to SAM3 memory!
      5. bidir_twopath_p1       : Full Bidirectional Closed-Loop (SAM3 <-> S_theta): verified memory +
                                  output gate + <1ms semantic re-prompting written back to SAM3 memory
      6. bidir_twopath_box      : Same as bidir_twopath_p1 using Claude box-init masks; NO silent GT
                                  fallback (missing file raises error; missing class logged & uninit! Fixes #4)
      7. bidir_twopath_auto     : Zero-prompt fully automatic using unified single-frame connected-component
                                  detector; scores exact init-frame IoU >= 0.5 precision, recall & delay (Fixes #5 & #6)
  - Unified connected-component helper find_high_conf_region used identically in inner OOF selection,
    wake re-prompting, output-only fallback, and auto-init (Fixes #6).
  - Pure fp32 training (autocast disabled), uniform 25 epochs everywhere (inner, outer, few-shot),
    few-shot uses exact first-k sorted surgeries on eval_seqs at original (H, W) GT resolution (Fixes #7).
  - ChIoU excludes frame 0 (fi > 0) for all arms (Fixes #8); full_ba retains frame 0.
  - Records total-frame-weighted end-to-end closed-loop overhead (S_theta + gate + CC wake + mask encode/write).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from engine_core import FrameFeatures, MemEntry, SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_batch_a_mem_baselines import (
    MIN_SUPPORT,
    eval_presence_ba_exact,
    load_ct20_train_seqs,
    save_seq_outputs,
)
from run_grasp_p1 import grasp_sequences_exact
from run_p1_dev import FALSE_ALARM_SHARE, first_appearances, select_slots_sam3_p1
from src.data.extra_datasets import cholec_sequences, ev17_train_sequences, sarrarp_sequences

INIT_DIR_MAP = {
    "cholec_dev": "cholecdev",
    "ev17_train": "ev17train",
    "sarrarp_dev": "sardev",
    "grasp_train": "grasptrain",
    "ct20_train": "ct20train",
}


def load_claude_box_inits_strict(
    ds_name: str,
    seq_tag: str,
    gt_first: Dict[int, Tuple[int, np.ndarray]],
) -> Tuple[Dict[int, Tuple[int, np.ndarray]], int]:
    """Strict box-init loader (Fixes Blocker #4):
    - CT20 keeps pre-registered exception (GT masks are already box-prompted via SAM3).
    - Non-CT20: missing file raises FileNotFoundError; missing/empty class box is NOT replaced by GT
      (counted in box_init_failures and omitted from initialized classes).
    """
    if ds_name == "ct20_train":
        return gt_first, 0
    p = Path("/workspace/initexp/inits") / INIT_DIR_MAP[ds_name] / "masks" / f"{seq_tag}.npz"
    if not p.is_file():
        raise FileNotFoundError(f"Missing Claude box-init mask file: {p}")
    d = np.load(str(p))
    H, W = int(d["shape"][0]), int(d["shape"][1])
    out: Dict[int, Tuple[int, np.ndarray]] = {}
    n_fail = 0
    for c in sorted(gt_first.keys()):
        k_li = f"box_{c}_li"
        k_bits = f"box_{c}_bits"
        if k_li in d and k_bits in d:
            li = int(d[k_li])
            m = np.unpackbits(d[k_bits])[: H * W].reshape(H, W).astype(np.uint8)
            if m.any():
                out[c] = (li, m)
            else:
                n_fail += 1
        else:
            n_fail += 1
    return out, n_fail


def find_high_conf_region(
    pr_144: np.ndarray,
    am_144: np.ndarray,
    c: int,
    thr: float,
    min_area_frac: float = 0.002,
) -> Tuple[Optional[np.ndarray], float]:
    """UNIFIED connected-component candidate detector (Fixes Blocker #6).

    Used identically across inner OOF tau_wake selection, wake re-prompting, output-only fallback,
    and single-frame automatic initialization:
      1. cand = (am_144 == c) & (pr_144[c] >= thr)
      2. Keep ONLY 8-connected components whose individual area >= min_area_frac * 144 * 144.
      3. Return (valid_bool_mask_144, mean_prob_on_valid) or (None, 0.0) if none qualifies.
    """
    cand = ((am_144 == c) & (pr_144[c] >= thr)).astype(np.uint8)
    min_px = min_area_frac * (pr_144.shape[1] * pr_144.shape[2])
    if cand.sum() < min_px:
        return None, 0.0
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if num_lbl <= 1:
        return None, 0.0
    keep_mask = np.zeros_like(cand, dtype=bool)
    any_kept = False
    for lbl in range(1, num_lbl):
        if float(stats[lbl, cv2.CC_STAT_AREA]) >= min_px:
            keep_mask |= (labels == lbl)
            any_kept = True
    if not any_kept:
        return None, 0.0
    return keep_mask, float(pr_144[c][keep_mask].mean())


def surgery_id(ds_name: str, seq_tag: str) -> str:
    if ds_name in ("grasp_train", "ct20_train", "cholec_dev"):
        return seq_tag.split("_")[0]
    return seq_tag


def load_full_and_eval_dev(ds_name: str) -> Tuple[List[Dict], List[Dict], int]:
    SAR_DEV = {f"video_{i:02d}" for i in range(4, 41, 4)}
    if ds_name == "cholec_dev":
        seqs = cholec_sequences("/root/autodl-tmp/gemini_ipcai/data/CholecSeg8k", "dev")
        return seqs, seqs, 7
    if ds_name == "ev17_train":
        seqs = ev17_train_sequences("/root/autodl-tmp/gemini_ipcai/data/endovis_2017")
        return seqs, seqs, 7
    if ds_name == "sarrarp_dev":
        seqs = [
            s for s in sarrarp_sequences("/root/autodl-tmp/gemini_ipcai/data_sar/prepared", "all")
            if s["seq_tag"] in SAR_DEV
        ]
        return seqs, seqs, 9
    if ds_name == "grasp_train":
        full = grasp_sequences_exact("/workspace/data/GraSP", split="train")
        return full, full[::5], 7
    if ds_name == "ct20_train":
        full = load_ct20_train_seqs("/workspace/data/CT20")
        return full, full[::3], 7
    raise ValueError(ds_name)


class DenseFPNHead(nn.Module):
    """Lightweight multi-scale semantic segmentation head on frozen SAM3 FPN features (L2 + L1)."""

    def __init__(self, c_l2: int, c_l1: int, num_fg_classes: int):
        super().__init__()
        self.proj_l1 = nn.Conv2d(c_l1, 64, kernel_size=1, bias=False)
        self.block1 = nn.Sequential(
            nn.Conv2d(c_l2 + 64, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Dropout2d(0.10),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(64, num_fg_classes + 1, kernel_size=1)

    def forward(self, l2: torch.Tensor, l1: torch.Tensor) -> torch.Tensor:
        l2_up = F.interpolate(l2, size=l1.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([l2_up, self.proj_l1(l1)], dim=1)
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)


def extract_l2_l1_from_feat(feat_t: FrameFeatures) -> Tuple[torch.Tensor, torch.Tensor]:
    h2, w2 = feat_t.feat_sizes[-1]
    h1, w1 = feat_t.feat_sizes[-2]
    l2 = feat_t.vision_feats[-1][:, 0, :].transpose(0, 1).view(1, -1, h2, w2)
    l1 = feat_t.vision_feats[-2][:, 0, :].transpose(0, 1).view(1, -1, h1, w1)
    return l2, l1


def cache_gt_features_dataset(
    engine: SharedBackboneEngine,
    ds_name: str,
    all_seqs: List[Dict],
    eval_seq_tags: set,
    batch_size: int = 12,
) -> Tuple[
    Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    Dict[str, List[Tuple[torch.Tensor, torch.Tensor, np.ndarray]]],
]:
    """Extract compact bf16 (L2, L1) + uint8 GT@144 for ALL training surgeries,
    AND original-resolution (H, W) GT for eval_seqs only (for aligned few-shot eval; Fixes #7)."""
    by_op: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = defaultdict(list)
    eval_by_op: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, np.ndarray]]] = defaultdict(list)
    t0 = time.perf_counter()
    n_tot = 0
    for seq in all_seqs:
        op = surgery_id(ds_name, seq["seq_tag"])
        is_eval_seq = seq["seq_tag"] in eval_seq_tags
        img0 = cv2.imread(seq["frame_files"][0])
        H, W = img0.shape[:2]
        gt_files = []
        gt_masks_144 = []
        gt_masks_orig = []
        for li, fid in enumerate(seq["frame_ids"]):
            m = seq["gt"](fid, H, W)
            if m is not None:
                gt_files.append(seq["frame_files"][li])
                m144 = cv2.resize(m, (144, 144), interpolation=cv2.INTER_NEAREST)
                gt_masks_144.append(torch.from_numpy(m144.astype(np.uint8)))
                if is_eval_seq:
                    gt_masks_orig.append(m.astype(np.uint8))
        if not gt_files:
            continue
        imgs, _, _ = engine.load_video_tensors_fast(gt_files, num_workers=2)
        feats = engine.extract_features_batch_gpu(imgs, batch_size=batch_size, keep_on_gpu=False)
        del imgs
        for fi, fc in enumerate(feats):
            h2, w2 = fc.feat_sizes[-1]
            h1, w1 = fc.feat_sizes[-2]
            l2 = fc.vision_feats[-1][:, 0, :].transpose(0, 1).view(-1, h2, w2).to(torch.bfloat16).clone().contiguous()
            l1 = fc.vision_feats[-2][:, 0, :].transpose(0, 1).view(-1, h1, w1).to(torch.bfloat16).clone().contiguous()
            by_op[op].append((l2, l1, gt_masks_144[fi]))
            if is_eval_seq:
                eval_by_op[op].append((l2, l1, gt_masks_orig[fi]))
            n_tot += 1
        del feats
    print(
        f"  [CACHE {ds_name}] {n_tot} train GT frames ({len(by_op)} ops), "
        f"{sum(len(v) for v in eval_by_op.values())} eval-subset GT frames in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return by_op, eval_by_op


def soft_multiclass_dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(targets.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
    p_fg = probs[:, 1:]
    t_fg = oh[:, 1:]
    inter = (p_fg * t_fg).sum(dim=(0, 2, 3))
    denom = p_fg.sum(dim=(0, 2, 3)) + t_fg.sum(dim=(0, 2, 3))
    present = (t_fg.sum(dim=(0, 2, 3)) > 0).float()
    dice = (2.0 * inter + 1.0) / (denom + 1.0)
    if present.sum() < 1:
        return torch.tensor(0.0, device=logits.device)
    return (1.0 - dice[present > 0]).mean()


def train_dense_head(
    train_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_fg_classes: int,
    device: str,
    epochs: int = 25,
    batch_size: int = 64,
    seed: int = 0,
) -> DenseFPNHead:
    """Pure fp32 training (autocast disabled), fixed 25 epochs, AdamW lr=3e-3, wd=1e-4."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    c_l2 = train_samples[0][0].shape[0]
    c_l1 = train_samples[0][1].shape[0]
    with torch.amp.autocast("cuda", enabled=False):
        model = DenseFPNHead(c_l2, c_l1, num_fg_classes).to(device=device, dtype=torch.float32)

        counts = np.zeros(num_fg_classes + 1, dtype=np.float64)
        for _, _, gt in train_samples:
            bc = np.bincount(gt.numpy().ravel(), minlength=num_fg_classes + 1)[: num_fg_classes + 1]
            counts += bc
        freq = counts / max(counts.sum(), 1.0)
        w = np.ones(num_fg_classes + 1, dtype=np.float32)
        for c in range(1, num_fg_classes + 1):
            if freq[c] > 0:
                w[c] = float(np.clip(np.sqrt(freq[0] / freq[c]) * 0.5, 1.0, 5.0))
        ce_weight = torch.tensor(w, device=device, dtype=torch.float32)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n = len(train_samples)
        rng = np.random.default_rng(seed)

        model.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for st in range(0, n, batch_size):
                idxs = perm[st : st + batch_size]
                if len(idxs) < 2:
                    continue
                l2_b = torch.stack([train_samples[i][0] for i in idxs]).to(device, dtype=torch.float32, non_blocking=True)
                l1_b = torch.stack([train_samples[i][1] for i in idxs]).to(device, dtype=torch.float32, non_blocking=True)
                gt_b = torch.stack([train_samples[i][2] for i in idxs]).long().to(device, non_blocking=True)
                gt_b = gt_b.clamp(0, num_fg_classes)

                if rng.random() < 0.5:
                    l2_b = torch.flip(l2_b, dims=[-1])
                    l1_b = torch.flip(l1_b, dims=[-1])
                    gt_b = torch.flip(gt_b, dims=[-1])

                opt.zero_grad(set_to_none=True)
                logits = model(l2_b, l1_b)
                loss = F.cross_entropy(logits, gt_b, weight=ce_weight) + soft_multiclass_dice_loss(
                    logits, gt_b, num_fg_classes + 1
                )
                loss.backward()
                opt.step()
            sched.step()

    model.eval()
    return model


def _atomic_torch_save(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(obj, str(tmp))
    os.replace(str(tmp), str(path))


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(str(tmp), str(path))


def _load_dense_head_ckpt(path: Path, device: str) -> Tuple[DenseFPNHead, Dict]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    head = DenseFPNHead(int(ckpt["c_l2"]), int(ckpt["c_l1"]), int(ckpt["num_fg_classes"])).to(
        device=device, dtype=torch.float32
    )
    head.load_state_dict(ckpt["state_dict"], strict=True)
    head.eval()
    return head, ckpt


def select_inner_thresholds(
    inner_ops: List[str],
    by_op: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    num_fg_classes: int,
    device: str,
    epochs: int = 25,
    fold_cache_dir: Optional[Path] = None,
    dataset_name: str = "",
    heldout_op: str = "",
) -> Tuple[float, float]:
    """Strictly inner-fold 2-split OOF selection (Fixes Blockers #6 & #7):
    - Uses EXACT same epochs=25 as outer training.
    - Uses EXACT same find_high_conf_region connected-component detector for tau_wake!
    """
    if len(inner_ops) < 2:
        return 0.0, 2.0

    split_a = inner_ops[0::2]
    split_b = inner_ops[1::2]
    gate_records = []  # (gt_present: bool, p_proxy: float)
    wake_counts = {tw: [0, 0, 0] for tw in (0.60, 0.75, 0.85)}  # [tp, fp, fn]

    for split_idx, (val_ops, trn_ops) in enumerate([(split_a, split_b), (split_b, split_a)]):
        trn_s = [x for op in trn_ops for x in by_op[op]]
        val_s = [x for op in val_ops for x in by_op[op]]
        if not trn_s or not val_s:
            continue
        inner_ckpt = (
            fold_cache_dir / f"{dataset_name}__{heldout_op}__inner{split_idx}__seed42__ep{epochs}.pt"
            if fold_cache_dir is not None
            else None
        )
        if inner_ckpt is not None and inner_ckpt.is_file():
            m, _ = _load_dense_head_ckpt(inner_ckpt, device)
        else:
            m = train_dense_head(trn_s, num_fg_classes, device, epochs=epochs, batch_size=64, seed=42)
            if inner_ckpt is not None:
                _atomic_torch_save(
                    {
                        "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                        "dataset": dataset_name,
                        "heldout_op": heldout_op,
                        "stage": f"inner{split_idx}",
                        "seed": 42,
                        "epochs": int(epochs),
                        "c_l2": int(trn_s[0][0].shape[0]),
                        "c_l1": int(trn_s[0][1].shape[0]),
                        "num_fg_classes": int(num_fg_classes),
                    },
                    inner_ckpt,
                )
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            for st in range(0, len(val_s), 64):
                chunk = val_s[st : st + 64]
                l2_b = torch.stack([x[0] for x in chunk]).to(device, dtype=torch.float32)
                l1_b = torch.stack([x[1] for x in chunk]).to(device, dtype=torch.float32)
                probs = F.softmax(m(l2_b, l1_b).float(), dim=1).cpu().numpy()
                argmax_p = probs.argmax(axis=1)
                for bi, (_, _, gt_t) in enumerate(chunk):
                    gt = gt_t.numpy()
                    pr = probs[bi]
                    am = argmax_p[bi]
                    for c in range(1, num_fg_classes + 1):
                        g_mask = (gt == c)
                        g_pres = bool(g_mask.any())
                        p_mask = (am == c)
                        p_abs_proxy = float(pr[c][p_mask].mean()) if p_mask.any() else float(np.percentile(pr[c], 99.5))
                        p_proxy = float(pr[c][g_mask].mean()) if g_pres else p_abs_proxy
                        gate_records.append((g_pres, p_proxy))
                        for tw in (0.60, 0.75, 0.85):
                            rmask, _ = find_high_conf_region(pr, am, c, tw, min_area_frac=0.002)
                            fired = rmask is not None
                            if fired and g_pres:
                                wake_counts[tw][0] += 1
                            elif fired and not g_pres:
                                wake_counts[tw][1] += 1
                            elif (not fired) and g_pres:
                                wake_counts[tw][2] += 1
        del m
        torch.cuda.empty_cache()

    # 1. tau_gate: {0.15..0.55}, inner tracker-free proxy FWR <= 3.5%, net = tn - 8*fn > 0; else 0.0 (disabled)
    best_gate = 0.0
    best_score = 0.0
    for tg in (0.15, 0.25, 0.35, 0.45, 0.55):
        tp_keep = sum(1 for g, p in gate_records if g and p >= tg)
        fn_drop = sum(1 for g, p in gate_records if g and p < tg)
        tn_drop = sum(1 for g, p in gate_records if (not g) and p < tg)
        fwr_proxy = fn_drop / max(tp_keep + fn_drop, 1)
        net = tn_drop - 8.0 * fn_drop
        if fwr_proxy <= 0.035 and net > best_score:
            best_score = net
            best_gate = tg

    # 2. tau_wake: {0.60, 0.75, 0.85}, exact CC detector precision >= 0.85; else 2.0 (disabled)
    best_wake = 2.0
    best_wf1 = -1.0
    for tw in (0.60, 0.75, 0.85):
        tp, fp, fn = wake_counts[tw]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        if prec >= 0.85 and f1 > best_wf1:
            best_wf1 = f1
            best_wake = tw

    return best_gate, best_wake


def eval_fewshot_s_curve(
    all_ops: List[str],
    eval_ops: List[str],
    by_op: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    eval_by_op: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, np.ndarray]]],
    num_fg_classes: int,
    device: str,
    epochs: int = 25,
) -> Dict[str, Dict]:
    """Aligned few-shot S_theta curve (Fixes Blocker #7):
    - Exact first-k sorted surgeries cands[:k] (matches plan!).
    - Exact 25 epochs (matches outer!).
    - Evaluated ONLY on eval_seqs at ORIGINAL (H, W) GT resolution!
    """
    out = {}
    max_avail = len(all_ops) - 1
    ks = [k for k in (1, 3) if k < max_avail] + [max_avail]
    for k in ks:
        label = "all" if k == max_avail else f"k{k}"
        tally = {c: [0, 0, 0, 0] for c in range(1, num_fg_classes + 1)}
        inter_tot = {c: 0 for c in range(1, num_fg_classes + 1)}
        union_tot = {c: 0 for c in range(1, num_fg_classes + 1)}
        for op in eval_ops:
            cands = [u for u in all_ops if u != op]
            sel_ops = cands[:k]  # Exact first-k sorted surgeries (matches plan!)
            trn_s = [x for u in sel_ops for x in by_op[u]]
            val_s = eval_by_op.get(op, [])
            if not trn_s or not val_s:
                continue
            m = train_dense_head(trn_s, num_fg_classes, device, epochs=epochs, batch_size=64, seed=0)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                for st in range(0, len(val_s), 64):
                    chunk = val_s[st : st + 64]
                    l2_b = torch.stack([x[0] for x in chunk]).to(device, dtype=torch.float32)
                    l1_b = torch.stack([x[1] for x in chunk]).to(device, dtype=torch.float32)
                    am = m(l2_b, l1_b).argmax(dim=1).cpu().numpy().astype(np.uint8)
                    for bi, (_, _, gt_orig) in enumerate(chunk):
                        H, W = gt_orig.shape[:2]
                        pr = cv2.resize(am[bi], (W, H), interpolation=cv2.INTER_NEAREST)
                        area_thr = FALSE_ALARM_SHARE * H * W
                        for c in range(1, num_fg_classes + 1):
                            g = (gt_orig == c)
                            p = (pr == c)
                            shown = bool(p.sum() > area_thr)
                            present = bool(g.any())
                            tally[c][(0 if present else 2) + (0 if shown == present else 1)] += 1
                            inter_tot[c] += int((p & g).sum())
                            union_tot[c] += int((p | g).sum())
            del m
            torch.cuda.empty_cache()
        elig = [c for c, t in tally.items() if (t[0] + t[1]) >= MIN_SUPPORT and (t[2] + t[3]) >= MIN_SUPPORT]
        bas = [(tally[c][0] / (tally[c][0] + tally[c][1]) + tally[c][2] / (tally[c][2] + tally[c][3])) / 2.0 for c in elig]
        ious = [100.0 * inter_tot[c] / union_tot[c] for c in range(1, num_fg_classes + 1) if union_tot[c] > 0]
        out[label] = {
            "n_train_ops": k,
            "full_ba_orig_res": round(float(np.mean(bas)), 4) if bas else None,
            "mc_iou_orig_res": round(float(np.mean(ious)), 2) if ious else None,
            "n_elig_classes": len(elig),
        }
    return out


@torch.inference_mode()
def run_dense_head_on_feats(
    head: DenseFPNHead,
    feats_cached: List[FrameFeatures],
    device: str,
) -> Tuple[List[np.ndarray], float]:
    n_frames = len(feats_cached)
    probs_out: List[np.ndarray] = []
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=False):
        for fi in range(n_frames):
            fc = feats_cached[fi]
            l2, l1 = extract_l2_l1_from_feat(fc)
            l2 = l2.to(device, dtype=torch.float32, non_blocking=True)
            l1 = l1.to(device, dtype=torch.float32, non_blocking=True)
            pr = F.softmax(head(l2, l1).float(), dim=1)[0]
            probs_out.append(pr.cpu().numpy().astype(np.float16))
    torch.cuda.synchronize(device)
    head_s = time.perf_counter() - t0
    return probs_out, head_s


@torch.inference_mode()
def run_bidir_seq(
    engine: SharedBackboneEngine,
    seq: Dict,
    feats_cached: List[FrameFeatures],
    probs_144: List[np.ndarray],
    vid_h: int,
    vid_w: int,
    gt_first: Dict[int, Tuple[int, np.ndarray]],
    init_first: Dict[int, Tuple[int, np.ndarray]],
    gts: Dict[int, np.ndarray],
    num_fg_classes: int,
    arm: str,
    tau_gate: float,
    tau_wake: float,
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[int, np.ndarray]], Dict[str, Dict], List[Tuple], List[Tuple], Dict]:
    """Run one Batch-B arm cleanly; records end-to-end wall time, wakes, and exact auto-init IoU@0.5."""
    device = engine.device
    n_frames = len(feats_cached)
    frame_ids = seq["frame_ids"]
    gt_cids_sorted = sorted(gt_first.keys())
    init_cids_sorted = sorted(init_first.keys())
    all_dataset_cids = list(range(1, num_fg_classes + 1))

    save_lis = set(gts.keys()) | {0} | {li0 for li0, _ in gt_first.values()}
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

    # Pure per-frame DenseHead S_theta (ZERO tracker, NO extra pixel deletion!)
    if arm == "dense_s_only":
        preds_gt: Dict[int, np.ndarray] = {}
        pcm: Dict[int, Dict[int, np.ndarray]] = {c: {} for c in all_dataset_cids}
        p1_rows, full_rows = [], []
        area_thr = FALSE_ALARM_SHARE * vid_h * vid_w
        t0 = time.perf_counter()
        for fi in sorted(gts.keys()):
            fid = int(frame_ids[fi])
            pr = probs_144[fi].astype(np.float32)
            am = pr.argmax(axis=0).astype(np.uint8)
            lbl = cv2.resize(am, (vid_w, vid_h), interpolation=cv2.INTER_NEAREST)
            for c in all_dataset_cids:
                mb = (lbl == c)
                if mb.any():
                    pcm[c][fi] = np.packbits(mb.ravel())
            preds_gt[fi] = lbl
            gt = gts[fi]
            for c, (start_li, _) in gt_first.items():
                if start_li >= fi:
                    continue
                p_m, g_m = (lbl == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                p1_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))
            for c in all_dataset_cids:
                p_m, g_m = (lbl == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                full_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))
        loop_s = time.perf_counter() - t0
        return preds_gt, pcm, {}, p1_rows, full_rows, {
            "n_wakes": 0, "n_auto_inits": 0, "n_gt_classes": len(gt_first),
            "n_auto_true_iou05": 0, "n_auto_false_iou05": 0, "auto_delays": [],
            "wake_frames": {}, "loop_s": loop_s, "n_frames": n_frames,
        }

    is_auto = (arm == "bidir_twopath_auto")
    use_s_vm = arm in ("s_vm50_gate", "s_output_fallback_only", "bidir_twopath_p1", "bidir_twopath_box", "bidir_twopath_auto")
    use_s_gate = arm in ("s_vm50_gate", "s_output_fallback_only", "bidir_twopath_p1", "bidir_twopath_box", "bidir_twopath_auto")
    use_fallback = arm in ("s_output_fallback_only", "bidir_twopath_p1", "bidir_twopath_box", "bidir_twopath_auto")
    write_wake_mem = arm in ("bidir_twopath_p1", "bidir_twopath_box", "bidir_twopath_auto")

    track_cids = all_dataset_cids if is_auto else init_cids_sorted
    starts_at: Dict[int, List[int]] = {}
    if not is_auto:
        for c, (li0, _) in init_first.items():
            starts_at.setdefault(li0, []).append(c)

    cond_entry: Dict[int, MemEntry] = {}
    init_fi_map: Dict[int, int] = {}
    auto_init_records: Dict[int, Tuple[int, np.ndarray]] = {}  # c -> (fi, mask_hw)
    kept_pos: Dict[int, Dict[int, MemEntry]] = {c: {} for c in track_cids}

    preds_gt = {}
    pcm = {c: {} for c in track_cids}
    obj_logs = {str(c): {"frames": [], "obj_score_logits": []} for c in track_cids}
    p1_rows, full_rows = [], []
    n_wakes = 0
    n_auto_inits = 0
    wake_frames: Dict[str, List[int]] = defaultdict(list)

    torch.cuda.synchronize(device)
    t_loop0 = time.perf_counter()

    for fi in range(n_frames):
        fid = int(frame_ids[fi])
        feat_t = _get_feat(fi)
        need_save = fi in save_lis
        pr_144 = probs_144[fi].astype(np.float32)
        am_144 = pr_144.argmax(axis=0)

        # 1. Initialize new classes (GT/Box for P1, or unified single-frame CC trigger for auto)
        new_init_dict: Dict[int, np.ndarray] = {}
        if not is_auto:
            for c in sorted(starts_at.get(fi, [])):
                new_init_dict[c] = init_first[c][1]
        elif tau_wake <= 1.0:
            for c in track_cids:
                if c in cond_entry:
                    continue
                rmask, _ = find_high_conf_region(pr_144, am_144, c, tau_wake, min_area_frac=0.002)
                if rmask is not None:
                    m_hw = cv2.resize(rmask.astype(np.uint8), (vid_w, vid_h), interpolation=cv2.INTER_NEAREST)
                    if m_hw.any():
                        new_init_dict[c] = m_hw
                        auto_init_records[c] = (fi, m_hw.astype(bool))
                        n_auto_inits += 1

        frame_masks_bool: Dict[int, np.ndarray] = {}
        if new_init_dict:
            enc_ids, enc_entries, _ = engine.encode_init_gt_masks(feat_t, new_init_dict, non_overlap_mem=False)
            for idx, c in enumerate(enc_ids):
                ent0 = enc_entries[idx]
                ent0.frame_idx = fi
                cond_entry[c] = ent0
                init_fi_map[c] = fi
                mb = new_init_dict[c].astype(bool)
                frame_masks_bool[c] = mb
                if need_save:
                    pcm[c][fi] = np.packbits(mb.ravel())
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(float(ent0.obj_score_logit), 3))

        # 2. Track active classes initialized strictly before fi
        active_cids = [c for c in track_cids if (c in init_fi_map) and (init_fi_map[c] < fi)]
        if active_cids:
            cond_all = [[cond_entry[c]] for c in active_cids]
            sp_all, pt_all = [], []
            for c in active_cids:
                sb, pb = select_slots_sam3_p1(kept_pos[c], fi, init_fi_map[c])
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

            # Compute 144x144 binary mask ONLY for S_theta verification (NEVER deletes sam3_p1 masks! Fixes #9)
            m_144_batch = (
                (F.interpolate((out_low > 0.0).float(), size=(144, 144), mode="area")[:, 0] > 0.5).cpu().numpy()
                if use_s_vm else None
            )
            up_masks = (
                F.interpolate(out_low.float(), size=(vid_h, vid_w), mode="bilinear", align_corners=False)
                if need_save else None
            )

            wake_inject_dict: Dict[int, np.ndarray] = {}

            for idx, c in enumerate(active_cids):
                s_v = float(s_list[idx])
                obj_logs[str(c)]["frames"].append(int(fi))
                obj_logs[str(c)]["obj_score_logits"].append(round(s_v, 3))

                raw_non_empty = bool((out_low[idx, 0] > 0.0).any().item())

                if arm == "sam3_p1":
                    # 100% untouched native SAM3 (Fixes Blocker #9!)
                    kept_pos[c][fi] = entries[idx]
                    if need_save:
                        frame_masks_bool[c] = (up_masks[idx, 0] > 0.0).cpu().numpy()
                    continue

                m144 = m_144_batch[idx]
                verifiable = bool(m144.sum() >= 3)
                p_s_track = float(pr_144[c][m144].mean()) if verifiable else 0.0

                gated_off = False
                if use_s_gate and (tau_gate > 0.0) and verifiable and (p_s_track < tau_gate):
                    gated_off = True

                # Memory admission (VM50 via S_theta, NO Q50)
                if use_s_vm:
                    if (not gated_off) and s_v > 0.0 and verifiable and (p_s_track >= 0.50):
                        kept_pos[c][fi] = entries[idx]

                trk_empty = (not raw_non_empty) or gated_off
                if need_save:
                    mb = np.zeros((vid_h, vid_w), dtype=bool) if gated_off else (up_masks[idx, 0] > 0.0).cpu().numpy()
                    frame_masks_bool[c] = mb

                # Fallback / Wake using unified connected-component detector (Fixes #6 & Codex Ablation #1!)
                if use_fallback and (tau_wake <= 1.0) and trk_empty:
                    rmask, _ = find_high_conf_region(pr_144, am_144, c, tau_wake, min_area_frac=0.002)
                    if rmask is not None:
                        w_hw = cv2.resize(rmask.astype(np.uint8), (vid_w, vid_h), interpolation=cv2.INTER_NEAREST)
                        if w_hw.any():
                            n_wakes += 1
                            wake_frames[str(c)].append(int(fid))
                            if need_save:
                                frame_masks_bool[c] = w_hw.astype(bool)
                            if write_wake_mem:
                                wake_inject_dict[c] = w_hw

            # Write wake masks back into SAM3 memory ONLY for bidirectional arms (NOT s_output_fallback_only!)
            if write_wake_mem and wake_inject_dict:
                w_ids, w_entries, _ = engine.encode_init_gt_masks(feat_t, wake_inject_dict, non_overlap_mem=False)
                for wi, wc in enumerate(w_ids):
                    we = w_entries[wi]
                    we.frame_idx = fi
                    we.is_cond = False
                    kept_pos[wc][fi] = we

            if need_save:
                for c in active_cids:
                    if c in frame_masks_bool:
                        pcm[c][fi] = np.packbits(frame_masks_bool[c].ravel())

        if need_save and fi in gts:
            label = np.zeros((vid_h, vid_w), dtype=np.uint8)
            for c in sorted(frame_masks_bool):
                label[frame_masks_bool[c]] = c
            preds_gt[fi] = label
            gt = gts[fi]
            area_thr = FALSE_ALARM_SHARE * vid_h * vid_w
            for c, (start_li, _) in gt_first.items():
                if start_li >= fi:
                    continue
                p_m, g_m = (label == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                p1_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))
            for c in all_dataset_cids:
                p_m, g_m = (label == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                full_rows.append((seq["seq_tag"], fid, c, bool(err), shown, present))

    torch.cuda.synchronize(device)
    loop_s = time.perf_counter() - t_loop0

    # Blocker #5: Exact init-frame IoU >= 0.5 evaluation & delay for bidir_twopath_auto!
    n_auto_true_iou05 = 0
    n_auto_false_iou05 = 0
    auto_delays: List[int] = []
    if is_auto:
        gt_lis = sorted(gts.keys())
        for c, (fi_init, m_init) in auto_init_records.items():
            # Evaluate on fi_init if annotated, else nearest annotated frame by REAL frame ID (frame_ids[x])
            if fi_init in gts:
                eval_fi = fi_init
            else:
                fid_init = int(frame_ids[fi_init])
                eval_fi = min(gt_lis, key=lambda x: abs(int(frame_ids[x]) - fid_init))
            g_c = (gts[eval_fi] == c)
            if g_c.any():
                iou_init = float((m_init & g_c).sum()) / max(float((m_init | g_c).sum()), 1.0)
            else:
                iou_init = 0.0
            if iou_init >= 0.50:
                n_auto_true_iou05 += 1
                if c in gt_first:
                    auto_delays.append(int(fi_init - gt_first[c][0]))
            else:
                n_auto_false_iou05 += 1

    return preds_gt, pcm, obj_logs, p1_rows, full_rows, {
        "n_wakes": n_wakes,
        "n_auto_inits": n_auto_inits,
        "n_gt_classes": len(gt_first),
        "n_auto_true_iou05": n_auto_true_iou05,
        "n_auto_false_iou05": n_auto_false_iou05,
        "auto_delays": auto_delays,
        "wake_frames": {k: v for k, v in wake_frames.items()},
        "loop_s": loop_s,
        "n_frames": n_frames,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cholec_dev,ev17_train,sarrarp_dev,grasp_train,ct20_train")
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--out-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--io-workers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--skip-fewshot", action="store_true")
    ap.add_argument("--fewshot-json", default="")
    ap.add_argument("--fold-cache-dir", default="")
    ap.add_argument("--dry-list-only", action="store_true")
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    if args.dry_list_only:
        for dn in ds_list:
            full, evs, nc = load_full_and_eval_dev(dn)
            ops = sorted({surgery_id(dn, s["seq_tag"]) for s in full})
            ev_ops = sorted({surgery_id(dn, s["seq_tag"]) for s in evs})
            print(f"[DRY-B] {dn:12s}: full={len(full):3d} ({len(ops):2d} ops), eval={len(evs):2d} ({len(ev_ops):2d} ops), C={nc}")
        return

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)
    out_root = Path(args.out_root)
    arms = [
        "sam3_p1",
        "dense_s_only",
        "s_vm50_gate",
        "s_output_fallback_only",
        "bidir_twopath_p1",
        "bidir_twopath_box",
        "bidir_twopath_auto",
    ]
    summary_all = {}
    t_all = time.perf_counter()

    for dn in ds_list:
        print(f"\n==================== BATCH B: {dn} ====================", flush=True)
        full_seqs, eval_seqs, num_fg = load_full_and_eval_dev(dn)
        eval_tags = {s["seq_tag"] for s in eval_seqs}
        eval_ops = sorted({surgery_id(dn, s["seq_tag"]) for s in eval_seqs})
        fold_cache_dir = Path(args.fold_cache_dir) if args.fold_cache_dir else None
        if fold_cache_dir is not None:
            fold_cache_dir.mkdir(parents=True, exist_ok=True)

        need_train = (not args.skip_fewshot) or any(
            (fold_cache_dir is None)
            or (not (fold_cache_dir / f"{dn}__{op}__outer__seed0__ep{args.epochs}.pt").is_file())
            for op in eval_ops
        )
        if need_train:
            by_op, eval_by_op = cache_gt_features_dataset(engine, dn, full_seqs, eval_tags, batch_size=12)
            all_ops = sorted(by_op.keys())
        else:
            by_op, eval_by_op = {}, {}
            all_ops = sorted({surgery_id(dn, s["seq_tag"]) for s in full_seqs})
            print(f"  [CACHE {dn}] All {len(eval_ops)} outer fold checkpoints cached; skipped GT feature caching.", flush=True)

        # Aligned few-shot curve (first-k surgeries, 25 epochs, eval_seqs orig-res GT)
        if args.skip_fewshot:
            if args.fewshot_json:
                fs_p = Path(args.fewshot_json)
                fewshot_curve = json.loads(fs_p.read_text()) if fs_p.is_file() else json.loads(args.fewshot_json)
            else:
                fewshot_curve = {"skipped": True}
            print(f"  [FEWSHOT-S {dn}] (skipped/reused) {json.dumps(fewshot_curve)}", flush=True)
        else:
            fewshot_curve = eval_fewshot_s_curve(all_ops, eval_ops, by_op, eval_by_op, num_fg, args.device, epochs=args.epochs)
            print(f"  [FEWSHOT-S {dn}] {json.dumps(fewshot_curve)}", flush=True)
        eval_by_op.clear()

        # Train each LOVO fold and IMMEDIATELY evaluate & persist its sequences to disk (resumable per fold!)
        evs_p1 = {a: FastExactEvaluator(is_ev18=False) for a in arms}
        p1_rows_all = {a: [] for a in arms}
        full_rows_all = {a: [] for a in arms}
        all_logs = {a: {} for a in arms}
        all_wakes = {a: {} for a in arms}
        extra_stats = {
            a: {
                "n_wakes": 0, "n_auto_inits": 0, "n_gt_classes": 0,
                "n_auto_true_iou05": 0, "n_auto_false_iou05": 0,
                "auto_delays": [], "loop_s": 0.0, "n_frames": 0,
            }
            for a in arms
        }
        tot_head_s = 0.0
        tot_eval_frames = 0
        box_init_failures = 0

        seq_eval_records: Dict[str, Dict] = {}
        seqs_by_op: Dict[str, List[Dict]] = defaultdict(list)
        for seq in eval_seqs:
            seqs_by_op[surgery_id(dn, seq["seq_tag"])].append(seq)

        t_tr = time.perf_counter()
        done_seqs = 0
        for op in eval_ops:
            op_seqs = seqs_by_op[op]

            # Check if every sequence in this fold is already evaluated and cached on disk
            all_op_eval_cached = (fold_cache_dir is not None) and all(
                (fold_cache_dir / f"{dn}__{op}__{s['seq_tag']}__eval.json").is_file() for s in op_seqs
            )

            outer_ckpt = (
                fold_cache_dir / f"{dn}__{op}__outer__seed0__ep{args.epochs}.pt"
                if fold_cache_dir is not None
                else None
            )
            head = None
            tau_gate, tau_wake = 0.0, 2.0
            if not all_op_eval_cached:
                if outer_ckpt is not None and outer_ckpt.is_file():
                    head, ck = _load_dense_head_ckpt(outer_ckpt, args.device)
                    tau_gate = float(ck["tau_gate"])
                    tau_wake = float(ck["tau_wake"])
                    print(
                        f"  [FOLD {dn}/{op}] LOADED cached outer ckpt, tau_gate={tau_gate:.2f}, tau_wake={tau_wake:.2f}",
                        flush=True,
                    )
                else:
                    inner_ops = [u for u in all_ops if u != op]
                    tau_gate, tau_wake = select_inner_thresholds(
                        inner_ops,
                        by_op,
                        num_fg,
                        args.device,
                        epochs=args.epochs,
                        fold_cache_dir=fold_cache_dir,
                        dataset_name=dn,
                        heldout_op=op,
                    )
                    trn_samples = [x for u in inner_ops for x in by_op[u]]
                    head = train_dense_head(trn_samples, num_fg, args.device, epochs=args.epochs, batch_size=64, seed=0)
                    if outer_ckpt is not None:
                        _atomic_torch_save(
                            {
                                "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                                "tau_gate": float(tau_gate),
                                "tau_wake": float(tau_wake),
                                "dataset": dn,
                                "heldout_op": op,
                                "stage": "outer",
                                "seed": 0,
                                "epochs": int(args.epochs),
                                "c_l2": int(trn_samples[0][0].shape[0]),
                                "c_l1": int(trn_samples[0][1].shape[0]),
                                "num_fg_classes": int(num_fg),
                            },
                            outer_ckpt,
                        )
                    print(
                        f"  [FOLD {dn}/{op}] inner_ops={len(inner_ops)}, trn={len(trn_samples)}, "
                        f"tau_gate={tau_gate:.2f}, tau_wake={tau_wake:.2f}",
                        flush=True,
                    )

            for seq in op_seqs:
                tag = seq["seq_tag"]
                eval_cache_p = (
                    fold_cache_dir / f"{dn}__{op}__{tag}__eval.json"
                    if fold_cache_dir is not None
                    else None
                )
                img0 = cv2.imread(seq["frame_files"][0])
                H, W = img0.shape[:2]
                gt_first = first_appearances(seq, H, W)
                if not gt_first:
                    done_seqs += 1
                    continue
                gts = {li: seq["gt"](fid, H, W) for li, fid in enumerate(seq["frame_ids"]) if seq["gt"](fid, H, W) is not None}
                gts_no0 = {fi: m for fi, m in gts.items() if fi > 0}  # Blocker #8: ChIoU excludes frame 0!

                loaded_from_cache = False
                if eval_cache_p is not None and eval_cache_p.is_file():
                    fids = seq["frame_ids"]
                    pngs_ok = all(
                        (out_root / dn / a / "preds" / tag / f"{int(fids[fi]):05d}.png").is_file()
                        for a in arms
                        for fi in gts_no0
                    )
                    if pngs_ok:
                        rec = json.loads(eval_cache_p.read_text())
                        preds_no0_by_arm = {}
                        for a in arms:
                            pdir = out_root / dn / a / "preds" / tag
                            preds_no0_by_arm[a] = {
                                fi: cv2.imread(str(pdir / f"{int(fids[fi]):05d}.png"), cv2.IMREAD_UNCHANGED)
                                for fi in gts_no0
                            }
                        seq_eval_records[tag] = {
                            "head_s": float(rec["head_s"]),
                            "n_eval_frames": int(rec["n_eval_frames"]),
                            "box_init_failures": int(rec["box_init_failures"]),
                            "gt_first_keys": sorted(gt_first.keys()),
                            "gts_no0": gts_no0,
                            "preds_no0_by_arm": preds_no0_by_arm,
                            "arms": rec["arms"],
                        }
                        loaded_from_cache = True
                        done_seqs += 1
                        print(f"  [EVAL {dn} {done_seqs}/{len(eval_seqs)}] {tag} LOADED from fold cache.", flush=True)

                if not loaded_from_cache:
                    if head is None:
                        if outer_ckpt is not None and outer_ckpt.is_file():
                            head, ck = _load_dense_head_ckpt(outer_ckpt, args.device)
                            tau_gate = float(ck["tau_gate"])
                            tau_wake = float(ck["tau_wake"])
                        else:
                            raise RuntimeError(f"Fold {dn}/{op} cache incomplete (missing PNGs and outer ckpt {outer_ckpt})")
                    box_first, n_bfail = load_claude_box_inits_strict(dn, tag, gt_first)
                    images, vid_h, vid_w = engine.load_video_tensors_fast(seq["frame_files"], num_workers=args.io_workers)
                    keep_gpu = (len(images) <= 750)
                    feats = engine.extract_features_batch_gpu(images, batch_size=args.batch_size, keep_on_gpu=keep_gpu)
                    del images

                    probs_144, head_s = run_dense_head_on_feats(head, feats, args.device)
                    n_ev_f = len(feats)
                    preds_no0_by_arm = {}
                    arm_cache_payload = {}
                    for a in arms:
                        init_use = box_first if a == "bidir_twopath_box" else gt_first
                        preds_gt, pcm, ologs, p1r, flr, st = run_bidir_seq(
                            engine, seq, feats, probs_144, vid_h, vid_w, gt_first, init_use, gts, num_fg, a, tau_gate, tau_wake
                        )
                        preds_no0 = {fi: lbl for fi, lbl in preds_gt.items() if fi > 0}
                        save_seq_outputs(out_root / dn / a, seq, preds_gt, pcm, vid_h, vid_w)
                        preds_no0_by_arm[a] = preds_no0
                        arm_cache_payload[a] = {
                            "p1r": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in p1r],
                            "flr": [[str(r[0]), int(r[1]), int(r[2]), bool(r[3]), bool(r[4]), bool(r[5])] for r in flr],
                            "ologs": ologs,
                            "st": st,
                        }
                    if eval_cache_p is not None:
                        _atomic_write_text(
                            json.dumps(
                                {
                                    "dataset": dn,
                                    "heldout_op": op,
                                    "seq_tag": tag,
                                    "head_s": float(head_s),
                                    "n_eval_frames": int(n_ev_f),
                                    "box_init_failures": int(n_bfail),
                                    "arms": arm_cache_payload,
                                }
                            ),
                            eval_cache_p,
                        )
                    seq_eval_records[tag] = {
                        "head_s": float(head_s),
                        "n_eval_frames": int(n_ev_f),
                        "box_init_failures": int(n_bfail),
                        "gt_first_keys": sorted(gt_first.keys()),
                        "gts_no0": gts_no0,
                        "preds_no0_by_arm": preds_no0_by_arm,
                        "arms": arm_cache_payload,
                    }
                    del feats, probs_144
                    torch.cuda.empty_cache()
                    done_seqs += 1
                    print(
                        f"  [EVAL {dn} {done_seqs}/{len(eval_seqs)}] {tag} SAVED | "
                        f"elapsed {(time.perf_counter()-t_all)/60:.1f} min",
                        flush=True,
                    )

            if head is not None:
                del head
                torch.cuda.empty_cache()

        print(f"  [FOLD+EVAL {dn}] {len(eval_ops)} LOVO folds done in {time.perf_counter()-t_tr:.1f}s", flush=True)
        by_op.clear()
        torch.cuda.empty_cache()

        # Aggregate in EXACT original eval_seqs order for deterministic per_video.json & metrics
        for seq in eval_seqs:
            tag = seq["seq_tag"]
            if tag not in seq_eval_records:
                continue
            rec = seq_eval_records[tag]
            tot_head_s += rec["head_s"]
            tot_eval_frames += rec["n_eval_frames"]
            box_init_failures += rec["box_init_failures"]
            for a in arms:
                ar = rec["arms"][a]
                evs_p1[a].add_sequence(
                    seq["dataset_id"], tag, rec["gt_first_keys"], rec["preds_no0_by_arm"][a], rec["gts_no0"]
                )
                p1_rows_all[a].extend([tuple(r) for r in ar["p1r"]])
                full_rows_all[a].extend([tuple(r) for r in ar["flr"]])
                all_logs[a][tag] = ar["ologs"]
                st = ar["st"]
                if st.get("wake_frames"):
                    all_wakes[a][tag] = st["wake_frames"]
                for k_st in ("n_wakes", "n_auto_inits", "n_gt_classes", "n_auto_true_iou05", "n_auto_false_iou05", "n_frames"):
                    extra_stats[a][k_st] += st.get(k_st, 0)
                extra_stats[a]["loop_s"] += st.get("loop_s", 0.0)
                extra_stats[a]["auto_delays"].extend(st.get("auto_delays", []))
        seq_eval_records.clear()

        head_ms_weighted = round(tot_head_s * 1000.0 / max(tot_eval_frames, 1), 3)
        sam3_loop_ms = extra_stats["sam3_p1"]["loop_s"] * 1000.0 / max(extra_stats["sam3_p1"]["n_frames"], 1)
        ds_sum = {
            "total_eval_frames": tot_eval_frames,
            "head_ms_per_frame_weighted": head_ms_weighted,
            "box_init_failures": box_init_failures,
            "fewshot_s_curve": fewshot_curve,
            "arms": {},
        }
        base_p1 = p1_rows_all["sam3_p1"]
        base_full = full_rows_all["sam3_p1"]
        for a in arms:
            adir = out_root / dn / a
            (adir / "object_logs.json").write_text(json.dumps(all_logs[a]))
            (adir / "wake_frames.json").write_text(json.dumps(all_wakes[a], indent=2))
            ev_ov = evs_p1[a].compute()
            ev_pv = evs_p1[a].per_seq
            p1_m = eval_presence_ba_exact(base_p1, p1_rows_all[a])
            full_m = eval_presence_ba_exact(base_full, full_rows_all[a])
            st_a = extra_stats[a]
            arm_loop_ms = st_a["loop_s"] * 1000.0 / max(st_a["n_frames"], 1)
            # True end-to-end overhead vs sam3_p1 = (arm_loop_ms - sam3_loop_ms) + head_ms (for S_theta arms)
            e2e_overhead_ms = round((arm_loop_ms - sam3_loop_ms) + (head_ms_weighted if a != "sam3_p1" else 0.0), 3)
            auto_prec = round(st_a["n_auto_true_iou05"] / max(st_a["n_auto_inits"], 1), 4) if a == "bidir_twopath_auto" else None
            auto_rec = round(st_a["n_auto_true_iou05"] / max(st_a["n_gt_classes"], 1), 4) if a == "bidir_twopath_auto" else None
            auto_med_delay = round(float(np.median(st_a["auto_delays"])), 1) if st_a["auto_delays"] else None

            arm_info = {
                "p1_ba": p1_m["ba"],
                "p1_fwr_pct": p1_m["fwr_pct"],
                "p1_fp": p1_m["false_presence"],
                "p1_vis_err": p1_m["visible_errors"],
                "full_ba": full_m["ba"],
                "ciou_cls_gt_no0": ev_ov.get("ciou_cls_gt"),
                "mciou_star_no0": ev_ov.get("mciou_instantiable"),
                "n_wakes": st_a["n_wakes"],
                "loop_ms_per_frame": round(arm_loop_ms, 3),
                "e2e_overhead_ms_vs_sam3": e2e_overhead_ms,
                "n_auto_inits": st_a["n_auto_inits"],
                "n_gt_classes": st_a["n_gt_classes"],
                "n_auto_true_iou05": st_a["n_auto_true_iou05"],
                "auto_init_precision": auto_prec,
                "auto_init_recall": auto_rec,
                "auto_median_delay_frames": auto_med_delay,
            }
            ev_ov["p1_exact"] = p1_m
            ev_ov["full_exact"] = full_m
            ev_ov["extra"] = arm_info
            (adir / "metrics.json").write_text(json.dumps(ev_ov, indent=2))
            (adir / "per_video.json").write_text(json.dumps(ev_pv, indent=2))
            ds_sum["arms"][a] = arm_info
            print(
                f"  [{dn:12s} | {a:22s}] P1_BA={p1_m['ba']:.4f} FWR={p1_m['fwr_pct']:5.2f}% "
                f"Full_BA={full_m['ba']:.4f} ChIoU={ev_ov.get('ciou_cls_gt', 0):5.2f} "
                f"| FP={p1_m['false_presence']:4d} Vis={p1_m['visible_errors']:4d} "
                f"wakes={st_a['n_wakes']:4d} +ms={e2e_overhead_ms:+.2f}",
                flush=True,
            )
            if a == "bidir_twopath_auto":
                print(
                    f"    [AUTO-INIT {dn}] inits={st_a['n_auto_inits']} (true@IoU0.5={st_a['n_auto_true_iou05']}/{st_a['n_gt_classes']}) "
                    f"prec={auto_prec} rec={auto_rec} med_delay={auto_med_delay}f",
                    flush=True,
                )
        summary_all[dn] = ds_sum
        torch.cuda.empty_cache()

    _atomic_write_text(json.dumps(summary_all, indent=2), out_root / "batch_b_summary.json")
    print(f"\n[BATCH-B DONE] Elapsed {(time.perf_counter()-t_all)/60:.1f} min -> {out_root / 'batch_b_summary.json'}")


if __name__ == "__main__":
    main()
