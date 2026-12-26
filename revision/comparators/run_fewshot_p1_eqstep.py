#!/usr/bin/env python3
"""Batch 22 (Pre-registered Equal-Update Control): Paired 3-draw P1 few-shot DenseFPNHead (S_theta)
with matched optimizer update count to full-LOVO 25-epoch training.

Strictly identical to run_fewshot_p1_5sets.py (24106cdc) in draws (surgery_draws.json 07dcc445),
architecture, lr=3e-3, wd=1e-4, loss, seed=0, flip augmentation, and P1/ChIoU/FWR scoring.
ONLY change:
  - For each held-out surgery op and k in {1, 3}:
      b_full = batches_per_epoch(n_full_lovo(op), 64)
      b_cur  = batches_per_epoch(n_cur_k(op, draw), 64)
      epochs_eq = round(25 * b_full / b_cur)
      CosineAnnealingLR(opt, T_max=epochs_eq)
  - GPU-resident bf16 feature tensor indexing during training (bit-for-bit identical batches,
    casts, and RNG draws to CPU stacking, ~8-10x faster).
  - Final-epoch weights only (NO intermediate checkpoint selection); atomic save with actual
    epochs and optimizer update counts recorded in filename, checkpoint dict, and summary JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from engine_core import SharedBackboneEngine, build_frozen_sam3
from fast_eval import FastExactEvaluator
from run_batch_a_mem_baselines import eval_presence_ba_exact
from run_batch_b_bidir_twopath import (
    DenseFPNHead,
    _atomic_torch_save,
    _atomic_write_text,
    _load_dense_head_ckpt,
    load_full_and_eval_dev,
    soft_multiclass_dice_loss,
    surgery_id,
)
from run_fewshot_p1_5sets import (
    DRAWS_DS_MAP,
    _summarize_draws,
    cache_gt_features_with_meta,
    load_sam3_p1_baseline_rows,
)
from run_p1_dev import FALSE_ALARM_SHARE


def batches_per_epoch(n: int, batch_size: int = 64) -> int:
    """Exact number of optimizer updates per epoch in train_dense_head (skips trailing len < 2)."""
    return sum(1 for st in range(0, n, batch_size) if min(batch_size, n - st) >= 2)


def train_dense_head_gpu_resident(
    train_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_fg_classes: int,
    device: str,
    epochs: int,
    batch_size: int = 64,
    seed: int = 0,
) -> DenseFPNHead:
    """Numerically identical to train_dense_head (fp32, AdamW lr=3e-3, wd=1e-4, CosineAnnealingLR
    T_max=epochs, seed=0), keeping compact bf16 (l2, l1) + long gt on GPU across epochs."""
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

        l2_all = torch.stack([s[0] for s in train_samples]).to(device, non_blocking=True)
        l1_all = torch.stack([s[1] for s in train_samples]).to(device, non_blocking=True)
        gt_all = torch.stack([s[2] for s in train_samples]).long().to(device, non_blocking=True).clamp(0, num_fg_classes)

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
                idxs_t = torch.as_tensor(idxs, device=device, dtype=torch.long)
                l2_b = l2_all.index_select(0, idxs_t).float()
                l1_b = l1_all.index_select(0, idxs_t).float()
                gt_b = gt_all.index_select(0, idxs_t)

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

        del l2_all, l1_all, gt_all

    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cholec_dev,ev17_train,sarrarp_dev,grasp_train,ct20_train")
    ap.add_argument("--levels", default="k1,k3", help="Comma-separated subset of k1,k3")
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--draws-json", default="/workspace/initexp/controls/surgery_draws.json")
    ap.add_argument("--batch-b-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b")
    ap.add_argument("--batch-b-ct20-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b_ct20")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base-epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--save-preds", action="store_true", default=True)
    args = ap.parse_args()

    draws_p = Path(args.draws_json)
    if not draws_p.is_file():
        raise FileNotFoundError(f"Missing surgery_draws.json: {draws_p}")
    draws_raw = draws_p.read_bytes()
    draws_md5 = hashlib.md5(draws_raw).hexdigest()
    draws_all = json.loads(draws_raw.decode("utf-8"))
    print(f"[DRAWS] Loaded {draws_p} (md5={draws_md5})", flush=True)

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    req_levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    for lv in req_levels:
        assert lv in ("k1", "k3"), f"Unsupported level {lv}; expected k1 or k3"

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    batch_b_root = Path(args.batch_b_root)
    batch_b_ct20_root = Path(args.batch_b_ct20_root)

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    summary_all: Dict[str, Dict] = {
        "_meta": {
            "control": "equal_optimizer_updates_to_full_25ep",
            "draws_json": str(draws_p),
            "draws_md5": draws_md5,
            "base_epochs_full": int(args.base_epochs),
            "batch_size": int(args.batch_size),
            "seed": 0,
            "levels": req_levels,
        }
    }
    t_all = time.perf_counter()

    for dn in ds_list:
        print(f"\n==================== FEWSHOT-P1 EQSTEP ({','.join(req_levels)}): {dn} ====================", flush=True)
        ds_draws = draws_all[DRAWS_DS_MAP[dn]]
        full_seqs, eval_seqs, num_fg = load_full_and_eval_dev(dn)
        eval_tags = {s["seq_tag"] for s in eval_seqs}
        by_op, eval_seq_data = cache_gt_features_with_meta(engine, dn, full_seqs, eval_tags, batch_size=12)
        all_ops = sorted(by_op.keys())
        eval_ops = sorted({surgery_id(dn, s["seq_tag"]) for s in eval_seqs})
        all_dataset_cids = list(range(1, num_fg + 1))

        base_p1_rows, base_full_rows, gt_first_by_seq = load_sam3_p1_baseline_rows(
            dn, eval_seqs, eval_seq_data, num_fg, batch_b_root, batch_b_ct20_root
        )
        base_p1_m = eval_presence_ba_exact(base_p1_rows, base_p1_rows)
        print(f"  [SAM3-P1 REF {dn}] P1_BA={base_p1_m['ba']:.4f} FP={base_p1_m['false_presence']} Vis={base_p1_m['visible_errors']}", flush=True)

        seqs_by_op: Dict[str, List[Dict]] = defaultdict(list)
        for seq in eval_seqs:
            seqs_by_op[surgery_id(dn, seq["seq_tag"])].append(seq)

        ds_out: Dict[str, Dict] = {
            "sam3_p1_ref": base_p1_m,
            "n_total_ops": len(all_ops),
            "n_eval_ops": len(eval_ops),
            "n_eval_seqs": len(eval_seqs),
            "levels": {},
        }

        w_dir = out_root / "weights" / dn
        w_dir.mkdir(parents=True, exist_ok=True)

        for label in req_levels:
            k = 1 if label == "k1" else 3
            k_str = str(k)
            if k_str not in ds_draws:
                raise KeyError(f"Missing k={k_str} for {dn} in surgery_draws.json")
            draw_ids = sorted(ds_draws[k_str].keys(), key=int)
            draw_results: Dict[str, Dict] = {}

            for draw_id in draw_ids:
                t_draw = time.perf_counter()
                draw_map = ds_draws[k_str][draw_id]
                ev_p1 = FastExactEvaluator(is_ev18=False)
                run_p1_rows: List[Tuple] = []
                run_full_rows: List[Tuple] = []
                inter_full = {c: 0 for c in all_dataset_cids}
                union_full = {c: 0 for c in all_dataset_cids}

                seq_preds_cache: Dict[str, Dict[int, np.ndarray]] = {}
                schedule_log: Dict[str, Dict] = {}

                for op in eval_ops:
                    if op not in draw_map:
                        raise KeyError(f"Missing op={op} in surgery_draws[{dn}][{k_str}][{draw_id}]")
                    sel_ops = list(draw_map[op])
                    assert op not in sel_ops, f"Leakage: heldout {op} in sel_ops={sel_ops}"
                    assert len(sel_ops) == k, f"Expected k={k} ops, got {len(sel_ops)}"

                    full_n = sum(len(by_op[u]) for u in all_ops if u != op)
                    cur_n = sum(len(by_op[u]) for u in sel_ops)
                    b_full = batches_per_epoch(full_n, args.batch_size)
                    b_cur = batches_per_epoch(cur_n, args.batch_size)
                    assert b_full > 0 and b_cur > 0, f"Invalid batch counts b_full={b_full}, b_cur={b_cur}"
                    epochs_eq = int(round(args.base_epochs * b_full / b_cur))
                    actual_updates = int(epochs_eq * b_cur)
                    target_updates = int(args.base_epochs * b_full)

                    schedule_log[op] = {
                        "sel_ops": sel_ops,
                        "cur_n": cur_n,
                        "full_n": full_n,
                        "b_cur": b_cur,
                        "b_full": b_full,
                        "epochs_eq": epochs_eq,
                        "actual_updates": actual_updates,
                        "target_full_updates": target_updates,
                    }

                    ckpt_p = w_dir / f"{dn}__{op}__{label}_k{k}__draw{draw_id}__seed0__ep{epochs_eq}__upd{actual_updates}.pt"
                    if ckpt_p.is_file():
                        head, _ = _load_dense_head_ckpt(ckpt_p, args.device)
                    else:
                        trn_s = [x for u in sel_ops for x in by_op[u]]
                        head = train_dense_head_gpu_resident(
                            trn_s, num_fg, args.device, epochs=epochs_eq, batch_size=args.batch_size, seed=0
                        )
                        _atomic_torch_save(
                            {
                                "state_dict": {kk: vv.detach().cpu() for kk, vv in head.state_dict().items()},
                                "dataset": dn,
                                "heldout_op": op,
                                "stage": f"eqstep_{label}_k{k}_draw{draw_id}",
                                "sel_ops": sel_ops,
                                "seed": 0,
                                "epochs": int(epochs_eq),
                                "batches_per_epoch": int(b_cur),
                                "actual_updates": int(actual_updates),
                                "full_batches_per_epoch": int(b_full),
                                "target_full_updates": int(target_updates),
                                "cur_n_samples": int(cur_n),
                                "full_n_samples": int(full_n),
                                "c_l2": int(trn_s[0][0].shape[0]),
                                "c_l1": int(trn_s[0][1].shape[0]),
                                "num_fg_classes": int(num_fg),
                            },
                            ckpt_p,
                        )

                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                        for seq in seqs_by_op[op]:
                            tag = seq["seq_tag"]
                            if not gt_first_by_seq.get(tag):
                                continue
                            s_frames = eval_seq_data[tag]
                            fis = sorted(s_frames.keys())
                            preds_gt: Dict[int, np.ndarray] = {}
                            for st in range(0, len(fis), 64):
                                sub_fis = fis[st : st + 64]
                                l2_b = torch.stack([s_frames[fi][1] for fi in sub_fis]).to(args.device, dtype=torch.float32)
                                l1_b = torch.stack([s_frames[fi][2] for fi in sub_fis]).to(args.device, dtype=torch.float32)
                                pr_b = F.softmax(head(l2_b, l1_b).float(), dim=1).to(torch.float16).cpu().numpy()
                                for bi, fi in enumerate(sub_fis):
                                    fid, _, _, gt = s_frames[fi]
                                    H, W = gt.shape[:2]
                                    am = pr_b[bi].astype(np.float32).argmax(axis=0).astype(np.uint8)
                                    lbl = cv2.resize(am, (W, H), interpolation=cv2.INTER_NEAREST)
                                    preds_gt[fi] = lbl
                            seq_preds_cache[tag] = preds_gt

                            if args.save_preds:
                                pdir = out_root / dn / f"dense_s_eqstep_{label}_draw{draw_id}" / "preds" / tag
                                pdir.mkdir(parents=True, exist_ok=True)
                                for fi, lbl in preds_gt.items():
                                    fid = s_frames[fi][0]
                                    cv2.imwrite(str(pdir / f"{int(fid):05d}.png"), lbl)

                    del head
                    torch.cuda.empty_cache()

                # Aggregate in EXACT eval_seqs order
                for seq in eval_seqs:
                    tag = seq["seq_tag"]
                    gt_first = gt_first_by_seq.get(tag, {})
                    if not gt_first:
                        continue
                    s_frames = eval_seq_data[tag]
                    preds_gt = seq_preds_cache[tag]
                    gts_no0 = {fi: s_frames[fi][3] for fi in s_frames if fi > 0}
                    preds_no0 = {fi: preds_gt[fi] for fi in preds_gt if fi > 0}
                    ev_p1.add_sequence(seq["dataset_id"], tag, sorted(gt_first.keys()), preds_no0, gts_no0)

                    for fi in sorted(s_frames.keys()):
                        fid, _, _, gt = s_frames[fi]
                        H, W = gt.shape[:2]
                        area_thr = FALSE_ALARM_SHARE * H * W
                        lbl = preds_gt[fi]
                        for c, (start_li, _) in gt_first.items():
                            if start_li >= fi:
                                continue
                            p_m, g_m = (lbl == c), (gt == c)
                            shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                            err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                            run_p1_rows.append((tag, int(fid), int(c), bool(err), shown, present))
                        for c in all_dataset_cids:
                            p_m, g_m = (lbl == c), (gt == c)
                            shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                            err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                            run_full_rows.append((tag, int(fid), int(c), bool(err), shown, present))
                            inter_full[c] += int((p_m & g_m).sum())
                            union_full[c] += int((p_m | g_m).sum())

                ev_ov = ev_p1.compute()
                p1_m = eval_presence_ba_exact(base_p1_rows, run_p1_rows)
                full_m = eval_presence_ba_exact(base_full_rows, run_full_rows)
                mc_ious = [100.0 * inter_full[c] / union_full[c] for c in all_dataset_cids if union_full[c] > 0]
                ep_vals = [v["epochs_eq"] for v in schedule_log.values()]
                upd_vals = [v["actual_updates"] for v in schedule_log.values()]
                d_info = {
                    "n_train_ops": int(k),
                    "draw_id": str(draw_id),
                    "p1_ba": p1_m["ba"],
                    "p1_fwr_pct": p1_m["fwr_pct"],
                    "p1_fp": p1_m["false_presence"],
                    "p1_vis_err": p1_m["visible_errors"],
                    "ciou_cls_gt_no0": ev_ov.get("ciou_cls_gt"),
                    "mciou_star_no0": ev_ov.get("mciou_instantiable"),
                    "full_ba": full_m["ba"],
                    "full_mc_iou_orig_res": round(float(np.mean(mc_ious)), 2) if mc_ious else None,
                    "epochs_min_max": [int(min(ep_vals)), int(max(ep_vals))],
                    "updates_min_max": [int(min(upd_vals)), int(max(upd_vals))],
                    "per_op_schedule": schedule_log,
                }
                draw_results[str(draw_id)] = d_info
                run_dir = out_root / dn / f"dense_s_eqstep_{label}_draw{draw_id}"
                _atomic_write_text(
                    json.dumps({"overall": ev_ov, "p1_exact": p1_m, "full_exact": full_m, "summary": d_info}, indent=2),
                    run_dir / "metrics.json",
                )
                _atomic_write_text(json.dumps(ev_p1.per_seq, indent=2), run_dir / "per_video.json")
                print(
                    f"  [{dn:12s} | eq {label:2s} d{draw_id} (ep={min(ep_vals)}..{max(ep_vals)}, upd={min(upd_vals)}..{max(upd_vals)})] "
                    f"P1_BA={p1_m['ba']:.4f} FWR={p1_m['fwr_pct']:5.2f}% ChIoU={ev_ov.get('ciou_cls_gt', 0):5.2f} "
                    f"| FP={p1_m['false_presence']:4d} Vis={p1_m['visible_errors']:4d} ({time.perf_counter()-t_draw:.1f}s)",
                    flush=True,
                )

            agg = _summarize_draws(draw_results)
            agg["n_train_ops"] = int(k)
            ds_out["levels"][label] = agg
            m = agg["mean"]
            s = agg["std"]
            print(
                f"  >>> [{dn:12s} | eq {label:2s} MEAN({agg['n_draws']} draws)] "
                f"P1_BA={m['p1_ba']:.4f}±{s['p1_ba']:.4f} FWR={m['p1_fwr_pct']:.2f}±{s['p1_fwr_pct']:.2f}% "
                f"ChIoU={m['ciou_cls_gt_no0']:.2f}±{s['ciou_cls_gt_no0']:.2f}",
                flush=True,
            )

        summary_all[dn] = ds_out
        _atomic_write_text(json.dumps(summary_all, indent=2), out_root / "fewshot_p1_eqstep_summary.json")
        by_op.clear()
        eval_seq_data.clear()
        torch.cuda.empty_cache()

    print(f"\n[FEWSHOT-P1 EQSTEP DONE] Elapsed {(time.perf_counter()-t_all)/60:.1f} min -> {out_root / 'fewshot_p1_eqstep_summary.json'}")


if __name__ == "__main__":
    main()
