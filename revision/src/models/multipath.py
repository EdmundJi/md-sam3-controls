"""Several memory paths over one SAM3 tracking pass, sharing each frame's image encoding.

Each path is an MDSam3Inferencer used only for its retention policy (_should_prune,
its decisions log and, for controls, its planned deletions); every path keeps its own
memory bank (output_dict) and runs SAM3's track_step on the same image features, so
each path's predictions and scores are those of a separate joint-path run. A path's
entry is memory-encoded only if the path keeps it. The output of a sequence is the
path with the highest mean entry score (ties: the first path), the per-video selector
of scripts/fuse_paths.py; only that path is rendered at video resolution.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
import torch

PATH_SPECS = {
    "delall": ("C2", {"tau_rel": 2.0}),
    "Q50": ("C2-quant", {"prune_rate": 0.5}),
}


def build_paths(predictor, names: List[str]):
    from src.models.md_sam3 import CONFIG_PRESETS, MDSam3Inferencer
    paths = []
    for name in names:
        base, overrides = PATH_SPECS[name]
        paths.append((name, MDSam3Inferencer(predictor, replace(CONFIG_PRESETS[base], **overrides))))
    return paths


class MultiPathTracker:
    def __init__(self, predictor, paths: List[Tuple[str, object]]):
        self.p = predictor
        self.paths = paths

    def _compact(self, state, current_out):
        p = self.p
        mem = current_out["maskmem_features"]
        if mem is not None:
            mem = mem.to(torch.bfloat16).to(state["storage_device"], non_blocking=True)
        return {
            "maskmem_features": mem,
            "maskmem_pos_enc": p._get_maskmem_pos_enc(state, current_out),
            "pred_masks": current_out["pred_masks"].to(state["storage_device"], non_blocking=True),
            "obj_ptr": current_out["obj_ptr"],
            "object_score_logits": current_out["object_score_logits"],
            "iou_score": current_out["iou_score"],
            "eff_iou_score": current_out["eff_iou_score"],
        }

    def _step(self, state, feats, path, out_dict, frame_idx, n_frames):
        p = self.p
        image, _, vision_feats, vision_pos, feat_sizes = feats
        current_out = p.track_step(
            frame_idx=frame_idx, is_init_cond_frame=False,
            current_vision_feats=vision_feats, current_vision_pos_embeds=vision_pos,
            feat_sizes=feat_sizes, image=image, point_inputs=None, mask_inputs=None,
            output_dict=out_dict, num_frames=n_frames, track_in_reverse=False,
            run_mem_encoder=False, prev_sam_mask_logits=None, use_prev_mem_frame=True,
        )
        eff = float(current_out["eff_iou_score"].mean().item())
        hit = path._should_prune(eff, path.cfg.tau_rel, frame_idx)
        path._log_obj_scores(current_out)
        if hit:
            current_out["maskmem_pos_enc"] = None
        else:
            mem, pos = p._encode_new_memory(
                image=image, current_vision_feats=vision_feats, feat_sizes=feat_sizes,
                pred_masks_high_res=current_out["pred_masks_high_res"],
                object_score_logits=current_out["object_score_logits"],
                is_mask_from_pts=False, output_dict=out_dict, is_init_cond_frame=False,
            )
            current_out["maskmem_features"], current_out["maskmem_pos_enc"] = mem, pos
            out_dict["non_cond_frame_outputs"][frame_idx] = self._compact(state, current_out)
        return current_out["pred_masks"]

    def _label_map(self, state, obj_ids, low_res, H, W):
        _, video_res = self.p._get_orig_video_res_output(state, low_res)
        pred = np.zeros((H, W), dtype=np.uint8)
        for idx, oid in enumerate(obj_ids):
            pred[(video_res[idx, 0] > 0.0).cpu().numpy()] = oid
        return pred

    @torch.inference_mode()
    def track(self, video_dir, H, W, n_frames, init_masks) -> Tuple[str, Dict[int, np.ndarray]]:
        p = self.p
        state = p.init_state(video_path=video_dir)
        for cls_id, mask in init_masks.items():
            if mask.any():
                p.add_new_mask(state, 0, cls_id, torch.from_numpy(mask.astype(bool)))
        obj_ids = list(state["obj_ids"])
        if not obj_ids:
            return self.paths[0][0], {}
        p.propagate_in_video_preflight(state)
        cond = state["output_dict"]["cond_frame_outputs"]
        out_dicts = [{"cond_frame_outputs": cond, "non_cond_frame_outputs": {}} for _ in self.paths]
        low_res = {name: {0: cond[0]["pred_masks"]} for name, _ in self.paths}
        for frame_idx in range(1, n_frames):
            feats = p._get_image_feature(state, frame_idx, len(obj_ids))
            for (name, path), out_dict in zip(self.paths, out_dicts):
                low_res[name][frame_idx] = self._step(state, feats, path, out_dict, frame_idx, n_frames).cpu()
        means = [np.mean(path.decisions[path.seq_tag]["scores"]) for _, path in self.paths]
        chosen = self.paths[int(np.argmax(means))][0]
        preds = {t: self._label_map(state, obj_ids, m, H, W) for t, m in low_res[chosen].items()}
        del state
        return chosen, preds
