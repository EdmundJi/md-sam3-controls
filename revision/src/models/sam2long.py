"""SAM2Long (Ding et al., ICCV 2025) ported to the frozen SAM3 tracker.

Port of github.com/Mark12Ding/SAM2Long (sam2_video_predictor.py, sam2_base.py,
memory_attention.py). Each object keeps `num_pathways` memory pathways; every
pathway proposes SAM3's three candidate masks, a candidate's cumulative score is
its parent's score plus log(predicted IoU + 1e-5), and the top `num_pathways`
candidates survive. When every pathway is uncertain (max |object-score logit| <=
`uncertainty`) the survivors are chosen to have distinct rounded signed IoUs.
Memory frames are the latest ones with predicted IoU > `iou_threshold` and a
positive object score (plus the previous frame), and their attention keys are
scaled from 0.95 to 1.05 by the rank of their object score. The output of each
object is the lineage of its best pathway at the last frame.

The image is encoded once per frame and shared by every object and pathway.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

NO_OBJ_SCORE = -1024.0
COND_FRAME_SCORE = 10.0


@dataclass
class SAM2LongConfig:
    num_pathways: int = 3
    iou_threshold: float = 0.1
    uncertainty: float = 2.0
    key_scale_low: float = 0.95
    key_scale_high: float = 1.05
    modulate_keys: bool = True
    # 'sam2long': IoU > iou_threshold and object score > 0;
    # 'sam3': SAM3's own rule (eff_iou_score > mf_threshold), used to check the
    # port against SAM3's per-object tracker (num_pathways=1, modulate_keys=False)
    memory_selection: str = "sam2long"


class Node:
    __slots__ = ("frame_idx", "maskmem_features", "obj_ptr", "obj_logit",
                 "iou", "eff_score", "mask", "parent", "score")

    def __init__(self, frame_idx, maskmem_features, obj_ptr, obj_logit, iou,
                 eff_score, mask, parent, score):
        self.frame_idx = frame_idx
        self.maskmem_features = maskmem_features
        self.obj_ptr = obj_ptr
        self.obj_logit = obj_logit
        self.iou = iou
        self.eff_score = eff_score
        self.mask = mask
        self.parent = parent
        self.score = score


def _lineage(node: Optional[Node]):
    while node is not None:
        yield node
        node = node.parent


class _KeyScaler:
    """Scales the cross-attention keys of SAM3's memory attention per memory token."""

    def __init__(self, predictor):
        self.scale: Optional[torch.Tensor] = None
        self._originals = []
        for layer in predictor.transformer.encoder.layers:
            assert layer.pos_enc_at_cross_attn_keys and not layer.pos_enc_at_cross_attn_queries
            self._originals.append((layer, layer._forward_ca))
            layer._forward_ca = self._make_forward_ca(layer, layer._forward_ca)
        assert predictor.transformer.encoder.batch_first

    def _make_forward_ca(self, layer, original):
        def forward_ca(tgt, memory, query_pos, pos, num_k_exclude_rope=0):
            if self.scale is None:
                return original(tgt, memory, query_pos, pos, num_k_exclude_rope)
            assert self.scale.numel() == memory.shape[1], (self.scale.numel(), memory.shape)
            kwds = {"num_k_exclude_rope": num_k_exclude_rope} if num_k_exclude_rope > 0 else {}
            key = (memory + pos) * self.scale.to(memory.dtype)[None, :, None]
            tgt2 = layer.cross_attn_image(q=layer.norm2(tgt), k=key, v=memory, **kwds)
            return tgt + layer.dropout2(tgt2)
        return forward_ca

    def remove(self):
        for layer, original in self._originals:
            layer._forward_ca = original


class SAM2LongTracker:
    def __init__(self, predictor, cfg: SAM2LongConfig):
        self.p = predictor
        self.cfg = cfg

    def _valid_frames(self, leaf: Node, n_frames: int) -> List[Node]:
        p, cfg = self.p, self.cfg
        max_ptrs = min(n_frames, p.max_obj_ptrs_in_encoder)
        valid: List[Node] = []
        for node in _lineage(leaf):
            if node.parent is None:
                break
            if cfg.memory_selection == "sam2long":
                keep = node.iou > cfg.iou_threshold and node.obj_logit > 0
            else:
                keep = node.eff_score > p.mf_threshold
            if keep:
                valid.insert(0, node)
            if len(valid) >= max_ptrs - 1:
                break
        if leaf.parent is not None and (not valid or valid[-1] is not leaf):
            valid.append(leaf)
        return valid

    def _key_scale(self, valid: List[Node], n_cond: int, ptr_tokens: int,
                   spatial_tokens: int) -> Optional[torch.Tensor]:
        """Rank-based key weights of SAM2Long's memory_attention._forward_ca, laid
        out in the token order of SAM3's _prepare_memory_conditioned_features:
        conditioning frames, then the last (num_maskmem - 1) valid frames oldest
        first; then pointers of the conditioning frames, then valid[-1], valid[-2], ..."""
        p, cfg = self.p, self.cfg
        spatial = valid[-(p.num_maskmem - 1):]
        ptrs = [valid[-t] for t in range(1, len(valid))]
        frame_scores = [COND_FRAME_SCORE] * n_cond + [n.obj_logit for n in spatial]
        ptr_scores = [COND_FRAME_SCORE] * n_cond + [n.obj_logit for n in ptrs]
        if len(frame_scores) == 1:
            return None

        def rank_weights(scores):
            w = torch.empty(len(scores))
            order = torch.argsort(torch.tensor(scores, dtype=torch.float32))
            w[order] = torch.linspace(cfg.key_scale_low, cfg.key_scale_high, len(scores))
            return w

        fw, pw = rank_weights(frame_scores), rank_weights(ptr_scores)
        return torch.cat([fw.repeat_interleave(spatial_tokens),
                          pw.repeat_interleave(ptr_tokens)]).cuda()

    def _candidates(self, pix_feat, high_res_features):
        """SAM3's mask heads with all three candidates and one object pointer each."""
        p = self.p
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
        high = F.interpolate(low, size=(p.image_size, p.image_size),
                             mode="bilinear", align_corners=False)
        assert tokens.size(1) == low.size(1), "expected one output token per candidate"
        lam = appearing.float()
        ptrs = []
        for j in range(tokens.size(1)):
            ptr = lam * p.obj_ptr_proj(tokens[:, j])
            ptrs.append(ptr + (1 - lam) * p.no_obj_ptr)
        return low[0], high[0], ious[0].float(), torch.cat(ptrs), obj_logits[0].float()

    def _step(self, leaf: Node, cond_out: dict, frame_idx: int, n_frames: int, feats):
        p = self.p
        image, _, vision_feats, vision_pos, feat_sizes = feats
        valid = self._valid_frames(leaf, n_frames)
        nco = {n.frame_idx: {"maskmem_features": n.maskmem_features,
                             "maskmem_pos_enc": cond_out["maskmem_pos_enc"],
                             "obj_ptr": n.obj_ptr} for n in valid}
        output_dict = {"cond_frame_outputs": {0: cond_out}, "non_cond_frame_outputs": nco}
        valid_idx = [n.frame_idx for n in valid]
        if self.scaler is not None:
            spatial_tokens = cond_out["maskmem_features"].shape[-2] * cond_out["maskmem_features"].shape[-1]
            self.scaler.scale = self._key_scale(valid, 1, p.hidden_dim // p.mem_dim, spatial_tokens)
        p.frame_filter = lambda *a, **k: list(valid_idx)
        try:
            pix_feat = p._prepare_memory_conditioned_features(
                frame_idx=frame_idx, is_init_cond_frame=False,
                current_vision_feats=vision_feats[-1:], current_vision_pos_embeds=vision_pos[-1:],
                feat_sizes=feat_sizes[-1:], output_dict=output_dict, num_frames=n_frames,
                track_in_reverse=False,
            )
        finally:
            del p.frame_filter
            if self.scaler is not None:
                self.scaler.scale = None
        high_res_features = [x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
                             for x, s in zip(vision_feats[:-1], feat_sizes[:-1])]
        return self._candidates(pix_feat, high_res_features)

    def _encode(self, feats, high_mask, obj_logit):
        image, _, vision_feats, _, feat_sizes = feats
        mem, _ = self.p._encode_new_memory(
            image=image, current_vision_feats=vision_feats, feat_sizes=feat_sizes,
            pred_masks_high_res=high_mask[None, None], object_score_logits=obj_logit.view(1, 1),
            is_mask_from_pts=False,
        )
        return mem.to(torch.bfloat16)

    def _select(self, cands, n_leaves_alive: int):
        P = self.cfg.num_pathways
        ranked = sorted(cands, key=lambda c: c["score"], reverse=True)
        if max(c["abs_logit"] for c in cands) > self.cfg.uncertainty:
            return ranked[:P]
        chosen, seen = [], set()
        for c in ranked:
            key = round(c["signed_iou"], 2)
            if key not in seen:
                chosen.append(c)
                seen.add(key)
            if len(chosen) == P:
                return chosen
        used = {c["leaf"] for c in chosen}
        for i in range(n_leaves_alive):
            if i not in used:
                chosen.append(next(c for c in ranked if c["leaf"] == i))
            if len(chosen) == P:
                break
        return chosen

    @torch.inference_mode()
    def track(self, video_dir: str, init_masks: Dict[int, np.ndarray], H: int, W: int,
              n_frames: int) -> Dict[int, Dict[int, np.ndarray]]:
        p, cfg = self.p, self.cfg
        obj_ids = [cls for cls, mask in init_masks.items() if mask.any()]
        if not obj_ids:
            return {}
        cond = {cls: self._cond_output(video_dir, cls, init_masks[cls]) for cls in obj_ids}
        state = p.init_state(video_path=video_dir)
        roots = {cls: Node(0, None, None, COND_FRAME_SCORE, 1.0, 1.0, cond[cls]["pred_masks"].cpu(), None, 0.0)
                 for cls in obj_ids}
        leaves = {cls: [roots[cls]] for cls in obj_ids}
        self.scaler = _KeyScaler(p) if cfg.modulate_keys else None
        try:
            for frame_idx in range(1, n_frames):
                feats = p._get_image_feature(state, frame_idx, 1)
                for cls in obj_ids:
                    leaves[cls] = self._advance(leaves[cls], cond[cls], frame_idx, n_frames, feats)
        finally:
            if self.scaler is not None:
                self.scaler.remove()
        out = {}
        for cls in obj_ids:
            best = leaves[cls][0]
            masks = {}
            for node in _lineage(best):
                _, video_res = p._get_orig_video_res_output(state, node.mask)
                masks[node.frame_idx] = (video_res[0, 0] > 0).cpu().numpy().astype(np.uint8)
            out[cls] = masks
        del state
        return out

    def _cond_output(self, video_dir: str, cls: int, mask: np.ndarray) -> dict:
        """The prompted frame's output with the object alone in its state, as in the
        per-object (decoupled) SAM3 runs: a joint state encodes this memory differently."""
        p = self.p
        state = p.init_state(video_path=video_dir)
        p.add_new_mask(state, 0, cls, torch.from_numpy(mask.astype(bool)))
        p.propagate_in_video_preflight(state)
        out = state["output_dict_per_obj"][0]["cond_frame_outputs"][0]
        del state
        return out

    def _advance(self, leaves: List[Node], cond_out: dict, frame_idx: int, n_frames: int, feats):
        cfg = self.cfg
        first = leaves[0].parent is None
        if first:
            low, high, ious, ptrs, logit = self._step(leaves[0], cond_out, frame_idx, n_frames, feats)
            j = int(torch.argmax(ious))
            node = Node(frame_idx, self._encode(feats, high[j], logit), ptrs[j:j + 1],
                        float(logit), float(ious[j]), float(self.p.cal_mem_score(logit, ious[j])),
                        low[j][None, None].cpu(), leaves[0], 0.0)
            return [node] * cfg.num_pathways
        cands = []
        for i, leaf in enumerate(leaves):
            low, high, ious, ptrs, logit = self._step(leaf, cond_out, frame_idx, n_frames, feats)
            lg = float(logit)
            for j in range(ious.numel()):
                iou = float(ious[j])
                cands.append({"leaf": i, "j": j, "score": leaf.score + math.log(iou + 1e-5),
                              "signed_iou": iou if lg > 0 else -iou, "abs_logit": abs(lg),
                              "low": low[j], "high": high[j], "ptr": ptrs[j:j + 1],
                              "logit": logit, "iou": iou, "iou_t": ious[j]})
        new_leaves = []
        for c in self._select(cands, len(leaves)):
            new_leaves.append(Node(
                frame_idx, self._encode(feats, c["high"], c["logit"]), c["ptr"],
                float(c["logit"]), c["iou"], float(self.p.cal_mem_score(c["logit"], c["iou_t"])),
                c["low"][None, None].cpu(), leaves[c["leaf"]], c["score"]))
        return new_leaves
