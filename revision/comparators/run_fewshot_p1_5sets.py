#!/usr/bin/env python3
"""Aligned 5-dataset few-shot DenseFPNHead (S_theta) evaluation under EXACT P1 metrics,
using Claude's exact 3-draw surgery_draws.json (md5 07dcc445) for paired apples-to-apples
comparison with SAM3 + Gate few-shot curves.

Matches run_batch_b_bidir_twopath.py (3158635f) identically in training, seeds, and inference
(ZERO hyperparameter/threshold changes):
  - Splits: exact draws from /workspace/initexp/controls/surgery_draws.json:
      * k=1 ("k1"): 3 random draws ("0", "1", "2"), mean +/- std reported
      * k=3 ("k3"): 3 random draws ("0", "1", "2"), mean +/- std reported
      * k=max_avail ("all"): 1 draw (full LOVO pool; sorted to match Batch-B outer fold bit-for-bit;
        reuses ct20_train outer checkpoints from batch_b_ct20_foldcache directly)
  - Training: train_dense_head(..., epochs=25, batch_size=64, seed=0), pure fp32 (autocast disabled).
  - Atomic checkpoint save (tmp + os.replace) for all k1/k3/all draws with dataset/op/stage/draw/
    seed/ep in filename; loads with strict=True.
  - Scoring: EXACT P1 metrics (BA, FWR vs saved sam3_p1 PNGs, FP, Vis, ChIoU excluding fi=0) AND
    Full BA / Full mIoU cross-check, plus saves predicted label PNGs per draw for independent audit.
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
    _atomic_torch_save,
    _atomic_write_text,
    _load_dense_head_ckpt,
    load_full_and_eval_dev,
    surgery_id,
    train_dense_head,
)
from run_p1_dev import FALSE_ALARM_SHARE, first_appearances

DRAWS_DS_MAP = {
    "cholec_dev": "cholecdev",
    "ev17_train": "ev17train",
    "sarrarp_dev": "sardev",
    "grasp_train": "grasptrain",
    "ct20_train": "ct20train",
}


def cache_gt_features_with_meta(
    engine: SharedBackboneEngine,
    ds_name: str,
    all_seqs: List[Dict],
    eval_seq_tags: set,
    batch_size: int = 12,
) -> Tuple[
    Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    Dict[str, Dict[int, Tuple[int, torch.Tensor, torch.Tensor, np.ndarray]]],
]:
    """Identical GT feature extraction to run_batch_b_bidir_twopath.cache_gt_features_dataset,
    also indexing eval_seqs by (seq_tag -> fi -> (fid, l2, l1, gt_orig)) for exact P1 scoring."""
    by_op: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = defaultdict(list)
    eval_seq_data: Dict[str, Dict[int, Tuple[int, torch.Tensor, torch.Tensor, np.ndarray]]] = {}
    t0 = time.perf_counter()
    n_tot = 0
    for seq in all_seqs:
        op = surgery_id(ds_name, seq["seq_tag"])
        is_eval_seq = seq["seq_tag"] in eval_seq_tags
        img0 = cv2.imread(seq["frame_files"][0])
        H, W = img0.shape[:2]
        gt_files = []
        gt_lis = []
        gt_fids = []
        gt_masks_144 = []
        gt_masks_orig = []
        for li, fid in enumerate(seq["frame_ids"]):
            m = seq["gt"](fid, H, W)
            if m is not None:
                gt_files.append(seq["frame_files"][li])
                gt_lis.append(int(li))
                gt_fids.append(int(fid))
                m144 = cv2.resize(m, (144, 144), interpolation=cv2.INTER_NEAREST)
                gt_masks_144.append(torch.from_numpy(m144.astype(np.uint8)))
                if is_eval_seq:
                    gt_masks_orig.append(m.astype(np.uint8))
        if not gt_files:
            continue
        imgs, _, _ = engine.load_video_tensors_fast(gt_files, num_workers=2)
        feats = engine.extract_features_batch_gpu(imgs, batch_size=batch_size, keep_on_gpu=False)
        del imgs
        if is_eval_seq:
            eval_seq_data[seq["seq_tag"]] = {}
        for idx_f, fc in enumerate(feats):
            h2, w2 = fc.feat_sizes[-1]
            h1, w1 = fc.feat_sizes[-2]
            l2 = fc.vision_feats[-1][:, 0, :].transpose(0, 1).view(-1, h2, w2).to(torch.bfloat16).clone().contiguous()
            l1 = fc.vision_feats[-2][:, 0, :].transpose(0, 1).view(-1, h1, w1).to(torch.bfloat16).clone().contiguous()
            by_op[op].append((l2, l1, gt_masks_144[idx_f]))
            if is_eval_seq:
                eval_seq_data[seq["seq_tag"]][gt_lis[idx_f]] = (gt_fids[idx_f], l2, l1, gt_masks_orig[idx_f])
            n_tot += 1
        del feats
    print(
        f"  [CACHE {ds_name}] {n_tot} train GT frames ({len(by_op)} ops), "
        f"{len(eval_seq_data)} eval seqs in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return by_op, eval_seq_data


def load_sam3_p1_baseline_rows(
    dn: str,
    eval_seqs: List[Dict],
    eval_seq_data: Dict[str, Dict[int, Tuple[int, torch.Tensor, torch.Tensor, np.ndarray]]],
    num_fg: int,
    batch_b_root: Path,
    batch_b_ct20_root: Path,
) -> Tuple[List[Tuple], List[Tuple], Dict[str, Dict[int, Tuple[int, np.ndarray]]]]:
    """Compute exact sam3_p1 P1 & Full reference rows from saved Batch-B sam3_p1 PNG predictions."""
    root = batch_b_ct20_root if dn == "ct20_train" else batch_b_root
    sam3_pred_root = root / dn / "sam3_p1" / "preds"
    if not sam3_pred_root.is_dir():
        raise FileNotFoundError(f"Missing saved sam3_p1 predictions directory: {sam3_pred_root}")

    all_dataset_cids = list(range(1, num_fg + 1))
    base_p1_rows: List[Tuple] = []
    base_full_rows: List[Tuple] = []
    gt_first_by_seq: Dict[str, Dict[int, Tuple[int, np.ndarray]]] = {}

    for seq in eval_seqs:
        tag = seq["seq_tag"]
        img0 = cv2.imread(seq["frame_files"][0])
        H, W = img0.shape[:2]
        gt_first = first_appearances(seq, H, W)
        gt_first_by_seq[tag] = gt_first
        if not gt_first:
            continue
        area_thr = FALSE_ALARM_SHARE * H * W
        s_frames = eval_seq_data[tag]
        for fi in sorted(s_frames.keys()):
            fid, _, _, gt = s_frames[fi]
            p_png = sam3_pred_root / tag / f"{int(fid):05d}.png"
            if not p_png.is_file():
                raise FileNotFoundError(f"Missing sam3_p1 pred PNG: {p_png}")
            lbl = cv2.imread(str(p_png), cv2.IMREAD_UNCHANGED)
            for c, (start_li, _) in gt_first.items():
                if start_li >= fi:
                    continue
                p_m, g_m = (lbl == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                base_p1_rows.append((tag, int(fid), int(c), bool(err), shown, present))
            for c in all_dataset_cids:
                p_m, g_m = (lbl == c), (gt == c)
                shown, present = bool(p_m.sum() > area_thr), bool(g_m.any())
                err = (float((p_m & g_m).sum()) / float((p_m | g_m).sum()) < 0.5) if present else shown
                base_full_rows.append((tag, int(fid), int(c), bool(err), shown, present))

    return base_p1_rows, base_full_rows, gt_first_by_seq


def _summarize_draws(draw_results: Dict[str, Dict]) -> Dict:
    keys = ["p1_ba", "p1_fwr_pct", "p1_fp", "p1_vis_err", "ciou_cls_gt_no0", "mciou_star_no0", "full_ba", "full_mc_iou_orig_res"]
    mean_d, std_d = {}, {}
    for k in keys:
        vals = [float(r[k]) for r in draw_results.values() if r.get(k) is not None and not np.isnan(float(r[k]))]
        if vals:
            mean_d[k] = round(float(np.mean(vals)), 4 if "ba" in k else 2)
            std_d[k] = round(float(np.std(vals, ddof=0)), 4 if "ba" in k else 2)
        else:
            mean_d[k] = None
            std_d[k] = None
    return {"mean": mean_d, "std": std_d, "n_draws": len(draw_results), "draws": draw_results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cholec_dev,ev17_train,sarrarp_dev,grasp_train,ct20_train")
    ap.add_argument("--model-path", default="/root/autodl-tmp/gemini_ipcai/weights/sam3/sam3.pt")
    ap.add_argument("--draws-json", default="/workspace/initexp/controls/surgery_draws.json")
    ap.add_argument("--batch-b-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b")
    ap.add_argument("--batch-b-ct20-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b_ct20")
    ap.add_argument("--ct20-foldcache-dir", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/batch_b_ct20_foldcache")
    ap.add_argument("--out-root", default="/root/autodl-tmp/gemini_ipcai/results/for_claude/fewshot_p1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=25)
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
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    batch_b_root = Path(args.batch_b_root)
    batch_b_ct20_root = Path(args.batch_b_ct20_root)
    ct20_fc_dir = Path(args.ct20_foldcache_dir) if args.ct20_foldcache_dir else None

    predictor = build_frozen_sam3(args.model_path, device=args.device)
    engine = SharedBackboneEngine(predictor)

    summary_all: Dict[str, Dict] = {
        "_meta": {
            "draws_json": str(draws_p),
            "draws_md5": draws_md5,
            "epochs": int(args.epochs),
            "seed": 0,
        }
    }
    t_all = time.perf_counter()

    for dn in ds_list:
        print(f"\n==================== FEWSHOT-P1 (3-DRAW PAIRED): {dn} ====================", flush=True)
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

        max_avail = len(all_ops) - 1
        ks = [k for k in (1, 3) if k < max_avail] + [max_avail]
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

        for k in ks:
            label = "all" if k == max_avail else f"k{k}"
            k_str = str(k)
            if k_str not in ds_draws:
                raise KeyError(f"Missing k={k_str} for {dn} ({DRAWS_DS_MAP[dn]}) in surgery_draws.json")
            draw_ids = sorted(ds_draws[k_str].keys(), key=int)
            draw_results: Dict[str, Dict] = {}

            for draw_id in draw_ids:
                draw_map = ds_draws[k_str][draw_id]
                ev_p1 = FastExactEvaluator(is_ev18=False)
                run_p1_rows: List[Tuple] = []
                run_full_rows: List[Tuple] = []
                inter_full = {c: 0 for c in all_dataset_cids}
                union_full = {c: 0 for c in all_dataset_cids}

                seq_preds_cache: Dict[str, Dict[int, np.ndarray]] = {}
                for op in eval_ops:
                    if op not in draw_map:
                        raise KeyError(f"Missing op={op} in surgery_draws[{dn}][{k_str}][{draw_id}]")
                    sel_ops = list(draw_map[op])
                    assert op not in sel_ops, f"Leakage: heldout {op} in sel_ops={sel_ops}"
                    assert len(sel_ops) == k, f"Expected k={k} ops, got {len(sel_ops)}"
                    if k == max_avail:
                        # Sort full LOVO pool to match Batch-B outer fold bit-for-bit
                        sel_ops = sorted(sel_ops)
                        assert sel_ops == [u for u in all_ops if u != op]

                    ckpt_p = w_dir / f"{dn}__{op}__{label}_k{k}__draw{draw_id}__seed0__ep{args.epochs}.pt"
                    reuse_p = (
                        ct20_fc_dir / f"{dn}__{op}__outer__seed0__ep{args.epochs}.pt"
                        if (dn == "ct20_train" and k == max_avail and ct20_fc_dir is not None)
                        else None
                    )

                    if ckpt_p.is_file():
                        head, _ = _load_dense_head_ckpt(ckpt_p, args.device)
                    elif reuse_p is not None and reuse_p.is_file():
                        head, _ = _load_dense_head_ckpt(reuse_p, args.device)
                        _atomic_torch_save(
                            {
                                "state_dict": {kk: vv.detach().cpu() for kk, vv in head.state_dict().items()},
                                "dataset": dn,
                                "heldout_op": op,
                                "stage": f"{label}_k{k}_draw{draw_id}",
                                "sel_ops": sel_ops,
                                "seed": 0,
                                "epochs": int(args.epochs),
                                "c_l2": int(by_op[sel_ops[0]][0][0].shape[0]),
                                "c_l1": int(by_op[sel_ops[0]][0][1].shape[0]),
                                "num_fg_classes": int(num_fg),
                                "reused_from": str(reuse_p.name),
                            },
                            ckpt_p,
                        )
                    else:
                        trn_s = [x for u in sel_ops for x in by_op[u]]
                        head = train_dense_head(trn_s, num_fg, args.device, epochs=args.epochs, batch_size=64, seed=0)
                        _atomic_torch_save(
                            {
                                "state_dict": {kk: vv.detach().cpu() for kk, vv in head.state_dict().items()},
                                "dataset": dn,
                                "heldout_op": op,
                                "stage": f"{label}_k{k}_draw{draw_id}",
                                "sel_ops": sel_ops,
                                "seed": 0,
                                "epochs": int(args.epochs),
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
                                pdir = out_root / dn / f"dense_s_{label}_draw{draw_id}" / "preds" / tag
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
                }
                draw_results[str(draw_id)] = d_info
                run_dir = out_root / dn / f"dense_s_{label}_draw{draw_id}"
                _atomic_write_text(
                    json.dumps({"overall": ev_ov, "p1_exact": p1_m, "full_exact": full_m, "summary": d_info}, indent=2),
                    run_dir / "metrics.json",
                )
                _atomic_write_text(json.dumps(ev_p1.per_seq, indent=2), run_dir / "per_video.json")
                print(
                    f"  [{dn:12s} | {label:4s} d{draw_id} (k={k:2d})] P1_BA={p1_m['ba']:.4f} FWR={p1_m['fwr_pct']:5.2f}% "
                    f"ChIoU={ev_ov.get('ciou_cls_gt', 0):5.2f} | FP={p1_m['false_presence']:4d} Vis={p1_m['visible_errors']:4d} "
                    f"| Full_BA={full_m['ba']:.4f} Full_mIoU={d_info['full_mc_iou_orig_res']:5.2f}",
                    flush=True,
                )

            agg = _summarize_draws(draw_results)
            agg["n_train_ops"] = int(k)
            ds_out["levels"][label] = agg
            m = agg["mean"]
            s = agg["std"]
            print(
                f"  >>> [{dn:12s} | {label:4s} MEAN({agg['n_draws']} draws)] "
                f"P1_BA={m['p1_ba']:.4f}±{s['p1_ba']:.4f} FWR={m['p1_fwr_pct']:.2f}±{s['p1_fwr_pct']:.2f}% "
                f"ChIoU={m['ciou_cls_gt_no0']:.2f}±{s['ciou_cls_gt_no0']:.2f}",
                flush=True,
            )

        summary_all[dn] = ds_out
        _atomic_write_text(json.dumps(summary_all, indent=2), out_root / "fewshot_p1_summary.json")
        by_op.clear()
        eval_seq_data.clear()
        torch.cuda.empty_cache()

    print(f"\n[FEWSHOT-P1 DONE] Elapsed {(time.perf_counter()-t_all)/60:.1f} min -> {out_root / 'fewshot_p1_summary.json'}")


if __name__ == "__main__":
    main()
