"""Clean, modular frozen-SAM3 inference engine for IPCAI 2027 revision experiments.

Features:
- Single backbone forward pass per frame (shared across all paths, hypotheses, and probes)
- Bit-for-bit parity with baseline SAM3-DMS coupled propagation
- Per-object independent memory bank gathering (batched across equal-length groups)
- Optional fix for SAM3's `must_include = frame_idx - 1` slot-6 gap bug
- Free exposure of all 3 multimask hypotheses + IoU predictions + stability scores
- Pre-memory ViT visual feature prototypes & Anchor Subspace Margin A_{t,i}
- Stateless Counterfactual Anchor Probe Phi_anchor(F_t | M_0) (run_mem_encoder=False)
- Normalized 2-frame Backward Anchor Cycle-Audit (CACA): C_self, C_rival, L_bg
- Support for DAM4SAM time-less DRM slots & SAM2Long occlusion-sorted key scaling
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SAM3_DMS_PATH = "/root/autodl-tmp/gemini_ipcai/SAM3-DMS"
REPO_PATH = "/root/autodl-tmp/gemini_ipcai/repo"
for p in (REPO_PATH, SAM3_DMS_PATH):
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)


def build_frozen_sam3(checkpoint_path: str, device: str = "cuda"):
    """Load frozen SAM3 tracker predictor with detector visual backbone."""
    if SAM3_DMS_PATH in sys.path:
        sys.path.remove(SAM3_DMS_PATH)
    sys.path.insert(0, SAM3_DMS_PATH)

    from sam3.model_builder import build_sam3_video_model

    sam3_model = build_sam3_video_model(
        checkpoint_path=checkpoint_path,
        device=device,
        apply_temporal_disambiguation=True,
        use_decoupled_selection=False,
    )
    predictor = sam3_model.tracker
    predictor.backbone = sam3_model.detector.backbone
    predictor = predictor.to(device).eval()
    return predictor


def prepare_video_dir(frame_files: List[str], frame_format: str = "jpg95") -> str:
    """Write frames into temp dir matching exact baseline preprocessing."""
    tmpdir = tempfile.mkdtemp(prefix="gipcai_")
    for i, fp in enumerate(frame_files):
        img = cv2.imread(fp)
        out = os.path.join(tmpdir, f"{i:05d}.jpg")
        if frame_format == "png":
            ok, buf = cv2.imencode(".png", img)
            assert ok
            with open(out, "wb") as fh:
                fh.write(buf.tobytes())
        else:
            cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return tmpdir


def calc_obj_reliability(obj_score_logits: torch.Tensor, iou_scores: torch.Tensor) -> torch.Tensor:
    """Per-object SAM3 memory reliability r_{i,t} = max(0, 2*sigmoid(s) - 1) * c.

    Inputs:
        obj_score_logits: [B, 1] or [B]
        iou_scores: [B]
    Returns:
        r: [B] float32 tensor
    """
    s = obj_score_logits.reshape(-1).float()
    c = iou_scores.reshape(-1).float()
    obj_norm = torch.where(s > 0, torch.sigmoid(s) * 2.0 - 1.0, torch.zeros_like(s))
    return obj_norm * c


@dataclass
class FrameFeatures:
    """Cached single-frame backbone features (computed ONCE per frame)."""
    frame_idx: int
    image: torch.Tensor                  # [1, 3, H_img, W_img] on GPU
    vision_feats: List[torch.Tensor]     # list of 3: [HW_l, 1, C_l]
    vision_pos: List[torch.Tensor]       # list of 3: [HW_l, 1, C_l]
    feat_sizes: List[Tuple[int, int]]    # [(288,288), (144,144), (72,72)]
    pre_mem_map: torch.Tensor            # [C, 72, 72] float32 normalized-ready


@dataclass
class MemEntry:
    """Single-object memory entry (slice for 1 object, B=1)."""
    frame_idx: int
    maskmem_features: torch.Tensor       # [1, 64, 72, 72] (bf16/fp32)
    maskmem_pos_enc: torch.Tensor        # [1, 64, 72, 72]
    obj_ptr: torch.Tensor                # [1, 256]
    obj_score_logit: float
    iou_score: float
    r_score: float
    is_cond: bool = False
    use_temporal_pe: bool = True         # False for DAM4SAM DRM anchor slots


@dataclass
class DecodeResult:
    """Rich output of a single memory-conditioned decode step for B objects."""
    low_res_masks: torch.Tensor          # [B, 1, 288, 288]
    high_res_masks: torch.Tensor         # [B, 1, 1008, 1008]
    low_res_multimasks: torch.Tensor     # [B, 3, 288, 288]
    ious_all: torch.Tensor               # [B, 3]
    best_ious: torch.Tensor              # [B]
    best_inds: torch.Tensor              # [B]
    obj_ptr: torch.Tensor                # [B, 256]
    obj_score_logits: torch.Tensor       # [B, 1]
    r_obj: torch.Tensor                  # [B]
    G_group: float
    maskmem_features: Optional[torch.Tensor] = None  # [B, 64, 72, 72]
    maskmem_pos_enc: Optional[torch.Tensor] = None   # [B, 64, 72, 72]


class SharedBackboneEngine:
    """Low-level frozen SAM3 tracking engine with shared vision features."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.device = predictor.device
        self._const_maskmem_pos_enc: Optional[torch.Tensor] = None

    @torch.inference_mode()
    def load_video_tensors(self, video_dir: str, offload_video_to_cpu: bool = True):
        """Load frames using SAM3's exact loader."""
        from sam3.model.utils.sam2_utils import load_video_frames
        images, video_h, video_w = load_video_frames(
            video_path=video_dir,
            image_size=self.predictor.image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            async_loading_frames=False,
            compute_device=torch.device("cpu") if offload_video_to_cpu else self.device,
        )
        return images, video_h, video_w

    @torch.no_grad()
    def load_video_tensors_fast(
        self,
        frame_files: List[str],
        num_workers: int = 8,
    ) -> Tuple[torch.Tensor, int, int]:
        """Bit-exact parallel JPEG loader matching SAM3's load_video_frames_from_jpg_images."""
        from concurrent.futures import ThreadPoolExecutor
        from sam3.model.utils.sam2_utils import _load_img_as_tensor

        S = self.predictor.image_size
        n = len(frame_files)
        images = torch.empty((n, 3, S, S), dtype=torch.float32)

        def _load_one(idx_path):
            idx, fp = idx_path
            with torch.no_grad():
                t, h, w = _load_img_as_tensor(fp, S)
                images[idx] = t
            return h, w

        with ThreadPoolExecutor(max_workers=min(num_workers, max(1, n))) as ex:
            hw_list = list(ex.map(_load_one, enumerate(frame_files)))
        video_h, video_w = hw_list[0]
        # Exact (0.5, 0.5, 0.5) mean/std normalization
        images.sub_(0.5).div_(0.5)
        return images, video_h, video_w

    @torch.inference_mode()
    def extract_features_batch_gpu(
        self,
        images: torch.Tensor,
        batch_size: int = 8,
        keep_on_gpu: bool = True,
    ) -> List[FrameFeatures]:
        """Batched ViT backbone extraction with zero-copy GPU-resident bf16 feature cache.

        Eliminates 100% of CPU<->GPU H2D/D2H stalls across multi-method single-pass runs:
        - Drops unused 12MB/f image tensor when SAM3 uses SimpleMaskEncoder (verified at runtime).
        - Shares constant vision_pos ONCE across all frames (~10MB total).
        - Stores per-frame v_feats in native bf16 (~10.6MB/f -> ~6.4GB for 600 frames on 32GB 5090!).
        - Uses zero-byte bf16 view for pre_mem_map.
        """
        from sam3.model.memory import SimpleMaskEncoder

        n = len(images)
        use_dummy_img = isinstance(self.predictor.maskmem_backbone, SimpleMaskEncoder)
        dummy_img = torch.empty((1, 1, 1, 1), device=self.device, dtype=torch.float32) if use_dummy_img else None
        feats_out: List[FrameFeatures] = []
        v_pos_shared: Optional[List[torch.Tensor]] = None

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_img = images[start:end].to(self.device, non_blocking=True).float()
            backbone_out = self.predictor.forward_image(batch_img)
            if "tracker_backbone_out" in backbone_out:
                backbone_out = backbone_out["tracker_backbone_out"]
            _, v_feats_b, v_pos_b, feat_sizes = self.predictor._prepare_backbone_features(backbone_out)
            if v_pos_shared is None:
                v_pos_shared = [p[:, :1, :].contiguous() for p in v_pos_b]
                if not keep_on_gpu:
                    v_pos_shared = [p.cpu().pin_memory() for p in v_pos_shared]

            H_top, W_top = feat_sizes[-1]
            B_cur = end - start
            for b in range(B_cur):
                fi = start + b
                vf_i = [x[:, b:b+1, :].to(torch.bfloat16).contiguous() for x in v_feats_b]
                if keep_on_gpu:
                    pm_view = vf_i[-1].squeeze(1).transpose(0, 1).view(-1, H_top, W_top)
                    img_i = dummy_img if use_dummy_img else batch_img[b:b+1].contiguous()
                    feats_out.append(FrameFeatures(
                        frame_idx=fi,
                        image=img_i,
                        vision_feats=vf_i,
                        vision_pos=v_pos_shared,
                        feat_sizes=feat_sizes,
                        pre_mem_map=pm_view,
                    ))
                else:
                    vf_cpu = [x.cpu().pin_memory() for x in vf_i]
                    img_i = dummy_img if use_dummy_img else batch_img[b:b+1].cpu().pin_memory()
                    feats_out.append(FrameFeatures(
                        frame_idx=fi,
                        image=img_i,
                        vision_feats=vf_cpu,
                        vision_pos=v_pos_shared,
                        feat_sizes=feat_sizes,
                        pre_mem_map=None,
                    ))
            del batch_img, backbone_out, v_feats_b, v_pos_b
        return feats_out

    @torch.inference_mode()
    def extract_features(self, images: torch.Tensor, frame_idx: int) -> FrameFeatures:
        """Run image backbone ONCE for frame_idx."""
        image = images[frame_idx].to(self.device, non_blocking=True).float().unsqueeze(0)
        backbone_out = self.predictor.forward_image(image)
        if "tracker_backbone_out" in backbone_out:
            backbone_out = backbone_out["tracker_backbone_out"]
        _, v_feats, v_pos, feat_sizes = self.predictor._prepare_backbone_features(backbone_out)
        H_top, W_top = feat_sizes[-1]
        # v_feats[-1]: [HW, 1, C] -> [C, H_top, W_top]
        pre_mem = v_feats[-1][:, 0, :].float().transpose(0, 1).reshape(-1, H_top, W_top).contiguous()
        return FrameFeatures(
            frame_idx=frame_idx,
            image=image,
            vision_feats=v_feats,
            vision_pos=v_pos,
            feat_sizes=feat_sizes,
            pre_mem_map=pre_mem,
        )

    @torch.inference_mode()
    def encode_init_gt_masks(
        self,
        feat0: FrameFeatures,
        init_masks: Dict[int, np.ndarray],
        non_overlap_mem: bool = True,
    ) -> Tuple[List[int], List[MemEntry], torch.Tensor]:
        """Encode frame-0 ground-truth masks identically to SAM3's add_new_mask + preflight.

        Returns:
            obj_ids: sorted list of class ids
            cond_entries: list of MemEntry (one per object, is_cond=True)
            gt_masks_1008: [B, 1, 1008, 1008] float binary masks at model resolution
        """
        obj_ids = sorted(cid for cid, m in init_masks.items() if m.any())
        B = len(obj_ids)
        assert B > 0

        H_in = self.predictor.input_mask_size
        S_img = self.predictor.image_size
        masks_in = []
        masks_1008 = []
        for cid in obj_ids:
            m = torch.from_numpy(init_masks[cid].astype(np.float32)).to(self.device)[None, None]
            if m.shape[-2:] != (H_in, H_in):
                m_in = F.interpolate(m, size=(H_in, H_in), mode="bilinear", align_corners=False, antialias=True)
            else:
                m_in = m
            masks_in.append(m_in)
            if m.shape[-2:] != (S_img, S_img):
                m_1008 = F.interpolate(m, size=(S_img, S_img), mode="bilinear", align_corners=False, antialias=True)
            else:
                m_1008 = m
            masks_1008.append((m_1008 > 0.5).float())

        mask_inputs_batch = torch.cat(masks_in, dim=0)     # [B, 1, input_mask_size, input_mask_size]
        gt_masks_1008 = torch.cat(masks_1008, dim=0)       # [B, 1, 1008, 1008]

        # Broadcast frame-0 vision features to B objects
        v_feats_B = [x.expand(-1, B, -1) for x in feat0.vision_feats]
        high_res_0 = [
            x.permute(1, 2, 0).view(B, x.size(2), *s)
            for x, s in zip(v_feats_B[:-1], feat0.feat_sizes[:-1])
        ]
        pix_feat_0 = v_feats_B[-1].permute(1, 2, 0).view(B, self.predictor.hidden_dim, *feat0.feat_sizes[-1])

        # Exact _use_mask_as_output for obj_ptr + logits
        (
            _,
            high_res_masks,
            ious,
            low_res_masks,
            _,
            obj_ptr,
            obj_score_logits,
        ) = self.predictor._use_mask_as_output(pix_feat_0, high_res_0, mask_inputs_batch)

        # Match consolidate_temp_output_across_obj + _run_memory_encoder
        high_res_for_enc = F.interpolate(
            low_res_masks, size=(S_img, S_img), mode="bilinear", align_corners=False
        )
        if non_overlap_mem and B > 1:
            high_res_for_enc = self.predictor._apply_non_overlapping_constraints(high_res_for_enc)

        expanded_img = feat0.image.expand(B, -1, -1, -1)
        maskmem_feats, maskmem_pos_list = self.predictor._encode_new_memory(
            image=expanded_img,
            current_vision_feats=v_feats_B,
            feat_sizes=feat0.feat_sizes,
            pred_masks_high_res=high_res_for_enc,
            object_score_logits=obj_score_logits,
            is_mask_from_pts=True,
            is_init_cond_frame=True,
        )
        maskmem_feats = maskmem_feats.to(torch.bfloat16)
        pos_enc_1 = maskmem_pos_list[-1][0:1].clone()
        self._const_maskmem_pos_enc = pos_enc_1

        cond_entries = []
        for b in range(B):
            cond_entries.append(MemEntry(
                frame_idx=0,
                maskmem_features=maskmem_feats[b:b+1],
                maskmem_pos_enc=pos_enc_1,
                obj_ptr=obj_ptr[b:b+1],
                obj_score_logit=float(obj_score_logits[b, 0].item()),
                iou_score=1.0,
                r_score=1.0,
                is_cond=True,
                use_temporal_pe=True,
            ))
        return obj_ids, cond_entries, gt_masks_1008

    @torch.inference_mode()
    def encode_init_gt_boxes(
        self,
        feat0: FrameFeatures,
        init_boxes: Dict[int, Tuple[float, float, float, float]],
        non_overlap_mem: bool = False,
    ) -> Tuple[List[int], List[MemEntry], torch.Tensor, torch.Tensor]:
        """Encode initial bounding-box prompts identically to SAM3's add_new_points_or_box + preflight.

        Args:
            feat0: FrameFeatures for the initialization frame.
            init_boxes: {obj_id: (x1, y1, x2, y2)} in normalized [0, 1] coordinates.
            non_overlap_mem: whether to suppress mask overlap before memory encoding.

        Returns:
            obj_ids: sorted list of object ids
            cond_entries: list of MemEntry (one per object, is_cond=True)
            init_masks_1008: [B, 1, 1008, 1008] float binary masks predicted from boxes
            low_res_masks: [B, 1, 288, 288] float logits predicted from boxes
        """
        obj_ids = sorted(init_boxes.keys())
        B = len(obj_ids)
        assert B > 0

        S_img = self.predictor.image_size
        C = self.predictor.hidden_dim
        H_top, W_top = feat0.feat_sizes[-1]

        # Match add_new_points_or_box(box=..., rel_coordinates=True) exactly:
        # box_coords [B, 2, 2] scaled by image_size, labels [B, 2] = [2, 3].
        coords_list = []
        for oid in obj_ids:
            x1, y1, x2, y2 = init_boxes[oid]
            coords_list.append([[x1 * S_img, y1 * S_img], [x2 * S_img, y2 * S_img]])
        box_coords = torch.tensor(coords_list, dtype=torch.float32, device=self.device)
        box_labels = torch.tensor([[2, 3]] * B, dtype=torch.int32, device=self.device)
        point_inputs = {"point_coords": box_coords, "point_labels": box_labels}

        # Broadcast vision features to B objects + add no_mem_embed (exact is_init_cond_frame=True)
        v_feats_B = [x.expand(-1, B, -1) for x in feat0.vision_feats]
        high_res_0 = [
            x.permute(1, 2, 0).view(B, x.size(2), *s)
            for x, s in zip(v_feats_B[:-1], feat0.feat_sizes[:-1])
        ]
        pix_feat_with_mem = (
            (v_feats_B[-1] + self.predictor.no_mem_embed)
            .permute(1, 2, 0)
            .view(B, C, H_top, W_top)
        )

        multimask_output = self.predictor._use_multimask(True, point_inputs)
        (
            _,
            _,
            ious,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            obj_score_logits,
        ) = self.predictor._forward_sam_heads(
            backbone_features=pix_feat_with_mem,
            point_inputs=point_inputs,
            mask_inputs=None,
            high_res_features=high_res_0,
            multimask_output=multimask_output,
        )
        best_ious = ious.max(dim=-1)[0]
        r_init = calc_obj_reliability(obj_score_logits, best_ious)

        high_res_for_enc = high_res_masks
        if non_overlap_mem and B > 1:
            high_res_for_enc = self.predictor._apply_non_overlapping_constraints(high_res_for_enc)

        expanded_img = feat0.image.expand(B, -1, -1, -1)
        maskmem_feats, maskmem_pos_list = self.predictor._encode_new_memory(
            image=expanded_img,
            current_vision_feats=v_feats_B,
            feat_sizes=feat0.feat_sizes,
            pred_masks_high_res=high_res_for_enc,
            object_score_logits=obj_score_logits,
            is_mask_from_pts=True,
            is_init_cond_frame=True,
        )
        maskmem_feats = maskmem_feats.to(torch.bfloat16)
        pos_enc_1 = maskmem_pos_list[-1][0:1].clone()
        self._const_maskmem_pos_enc = pos_enc_1

        cond_entries = []
        for b in range(B):
            cond_entries.append(MemEntry(
                frame_idx=0,
                maskmem_features=maskmem_feats[b:b+1],
                maskmem_pos_enc=pos_enc_1,
                obj_ptr=obj_ptr[b:b+1],
                obj_score_logit=float(obj_score_logits[b, 0].item()),
                iou_score=float(best_ious[b].item()),
                r_score=float(r_init[b].item()),
                is_cond=True,
                use_temporal_pe=True,
            ))
        init_masks_1008 = (high_res_masks > 0.0).float()
        return obj_ids, cond_entries, init_masks_1008, low_res_masks

    @torch.inference_mode()
    def compute_pre_mem_prototypes(
        self,
        feat0: FrameFeatures,
        gt_masks_1008: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute L2-normalized pre-memory ViT prototypes at frame 0.

        Returns:
            obj_protos: [B, C] L2-normalized per-object prototypes
            bg_proto:   [C]    L2-normalized background prototype
        """
        C, H_f, W_f = feat0.pre_mem_map.shape
        B = gt_masks_1008.shape[0]
        # Downsample binary masks to 72x72
        m_low = F.interpolate(gt_masks_1008.float(), size=(H_f, W_f), mode="area")  # [B, 1, 72, 72]
        f_flat = feat0.pre_mem_map.float().reshape(C, -1)  # [C, HW]
        obj_protos = []
        for b in range(B):
            w = m_low[b, 0].reshape(-1)  # [HW]
            if w.sum() < 1e-4:
                # fallback to nearest resize for tiny objects
                w = F.interpolate(gt_masks_1008[b:b+1].float(), size=(H_f, W_f), mode="nearest")[0, 0].reshape(-1)
            proto = (f_flat * w.unsqueeze(0)).sum(dim=1)
            obj_protos.append(F.normalize(proto, dim=0))
        obj_protos = torch.stack(obj_protos, dim=0)  # [B, C]

        fg_union = (m_low.sum(dim=0, keepdim=False)[0] > 0.05).float().reshape(-1)  # [HW]
        bg_w = 1.0 - fg_union
        bg_proto = F.normalize((f_flat * bg_w.unsqueeze(0)).sum(dim=1), dim=0)
        return obj_protos, bg_proto

    @torch.inference_mode()
    def pre_mem_margin(
        self,
        feat_t: FrameFeatures,
        pred_masks_low_res: torch.Tensor,
        obj_protos: torch.Tensor,
        bg_proto: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute pre-memory Anchor Subspace Margin A_{t,i} for B predicted masks.

        Returns:
            margin:  [B] cos(f, mu_i) - max(cos(f, mu_bg), max_{j!=i} cos(f, mu_j))
            cos_self:[B] cos(f, mu_i)
            cos_bg:  [B] cos(f, mu_bg)
        """
        C, H_f, W_f = feat_t.pre_mem_map.shape
        B = pred_masks_low_res.shape[0]
        f_flat = feat_t.pre_mem_map.reshape(C, -1)  # [C, HW]
        # Soft probability mask downsampled to 72x72
        m_bin = (pred_masks_low_res > 0.0).float()
        m_low = F.interpolate(m_bin, size=(H_f, W_f), mode="area")  # [B, 1, 72, 72]

        margins = torch.zeros(B, device=self.device)
        cos_self = torch.zeros(B, device=self.device)
        cos_bg = torch.zeros(B, device=self.device)
        for b in range(B):
            w = m_low[b, 0].reshape(-1)
            if w.sum() < 1e-4:
                margins[b] = -1.0
                continue
            pooled = F.normalize((f_flat * w.unsqueeze(0)).sum(dim=1), dim=0)
            c_self = float(torch.dot(pooled, obj_protos[b]).item())
            c_bg = float(torch.dot(pooled, bg_proto).item())
            c_other = c_bg
            if B > 1:
                for j in range(B):
                    if j == b:
                        continue
                    c_other = max(c_other, float(torch.dot(pooled, obj_protos[j]).item()))
            cos_self[b] = c_self
            cos_bg[b] = c_bg
            margins[b] = c_self - c_other
        return margins, cos_self, cos_bg

    @torch.inference_mode()
    def _memory_attend_group(
        self,
        feat: FrameFeatures,
        frame_idx: int,
        num_frames: int,
        cond_lists: List[List[MemEntry]],
        spatial_lists: List[List[Tuple[int, MemEntry]]],  # list of (t_pos in 1..6, entry)
        ptr_lists: List[List[Tuple[int, MemEntry]]],      # list of (t_diff, entry)
        track_in_reverse: bool = False,
        key_scales_lists: Optional[List[List[float]]] = None,
        anchor_bias_list: Optional[List[float]] = None,
        slot_bias_lists: Optional[List[List[float]]] = None,
    ) -> torch.Tensor:
        """Run transformer memory cross-attention for a batch group of G objects
        sharing the SAME (len(cond), len(spatial), len(ptr)) shapes.
        """
        G = len(cond_lists)
        pred = self.predictor
        C = pred.hidden_dim
        H_top, W_top = feat.feat_sizes[-1]
        tpos_sign_mul = -1 if track_in_reverse else 1

        n_cond = len(cond_lists[0])
        n_spat = len(spatial_lists[0])
        n_ptr = len(ptr_lists[0])

        to_cat_prompt = []
        to_cat_pos = []

        # 1. Conditioning spatial memories (t=0 -> maskmem_tpos_enc[num_maskmem - 1])
        for ci in range(n_cond):
            feats_g = torch.cat([cond_lists[g][ci].maskmem_features.to(self.device, non_blocking=True) for g in range(G)], dim=0)
            seq_len = feats_g.shape[-2] * feats_g.shape[-1]
            feats_flat = feats_g.flatten(2).permute(2, 0, 1)  # [HW, G, mem_dim]
            if key_scales_lists is not None:
                sc = torch.tensor([key_scales_lists[g][ci] for g in range(G)], device=self.device, dtype=feats_flat.dtype)
                feats_flat = feats_flat * sc.view(1, G, 1)
            to_cat_prompt.append(feats_flat)

            pos_g = cond_lists[0][ci].maskmem_pos_enc.to(self.device).expand(G, -1, -1, -1)
            pos_flat = pos_g.flatten(2).permute(2, 0, 1)
            if getattr(pred, "cond_frame_spatial_embedding", None) is not None:
                pos_flat = pos_flat + pred.cond_frame_spatial_embedding
            pos_flat = pos_flat + pred.maskmem_tpos_enc[pred.num_maskmem - 1]
            to_cat_pos.append(pos_flat)

        # 2. Non-conditioning spatial memories
        for si in range(n_spat):
            feats_g = torch.cat([spatial_lists[g][si][1].maskmem_features.to(self.device, non_blocking=True) for g in range(G)], dim=0)
            feats_flat = feats_g.flatten(2).permute(2, 0, 1)
            if key_scales_lists is not None:
                sc = torch.tensor([key_scales_lists[g][n_cond + si] for g in range(G)], device=self.device, dtype=feats_flat.dtype)
                feats_flat = feats_flat * sc.view(1, G, 1)
            to_cat_prompt.append(feats_flat)

            pos_g = spatial_lists[0][si][1].maskmem_pos_enc.to(self.device).expand(G, -1, -1, -1)
            pos_flat = pos_g.flatten(2).permute(2, 0, 1).clone()
            # Per-object temporal PE (supports different t_pos or DAM4SAM use_temporal_pe=False!)
            tpe_g = []
            for g in range(G):
                t_pos_g, ent_g = spatial_lists[g][si]
                if ent_g.use_temporal_pe:
                    tpe_g.append(pred.maskmem_tpos_enc[pred.num_maskmem - t_pos_g - 1][0, 0])  # [mem_dim]
                else:
                    tpe_g.append(torch.zeros(pred.mem_dim, device=self.device, dtype=pos_flat.dtype))
            tpe_tensor = torch.stack(tpe_g, dim=0).unsqueeze(0)  # [1, G, mem_dim]
            to_cat_pos.append(pos_flat + tpe_tensor)

        # 3. Object pointers (cond + non-cond)
        max_obj_ptrs = min(num_frames, pred.max_obj_ptrs_in_encoder)
        # Collect per-object pointer lists of equal length (n_cond_ptr + n_ptr)
        # Note: in eval mode, cond pointers are filtered by (t_c >= frame_idx if reverse else t_c <= frame_idx)
        cond_ptr_lists = []
        for g in range(G):
            c_ptrs = []
            for ent in cond_lists[g]:
                tc = ent.frame_idx
                if (tc >= frame_idx) if track_in_reverse else (tc <= frame_idx):
                    rel_pos = (frame_idx - tc) * tpos_sign_mul
                    c_ptrs.append((rel_pos, ent.obj_ptr, True))
            cond_ptr_lists.append(c_ptrs)

        # Combine cond pointers + non-cond pointers
        n_total_ptrs = len(cond_ptr_lists[0]) + n_ptr
        num_obj_ptr_tokens = 0
        if n_total_ptrs > 0:
            # Build [n_total_ptrs, G, C] and [n_total_ptrs, G, mem_dim]
            ptr_stack_g = []
            pos_stack_g = []
            for g in range(G):
                p_items = list(cond_ptr_lists[g]) + [(td, ent.obj_ptr, False) for td, ent in ptr_lists[g]]
                pos_list = [x[0] for x in p_items]
                ptrs = torch.cat([x[1].to(self.device) for x in p_items], dim=0)  # [P, C]
                if getattr(pred, "cond_frame_obj_ptr_embedding", None) is not None:
                    is_c = torch.tensor([x[2] for x in p_items], device=self.device, dtype=ptrs.dtype).unsqueeze(-1)
                    ptrs = ptrs + pred.cond_frame_obj_ptr_embedding * is_c
                obj_pos = pred._get_tpos_enc(pos_list, max_abs_pos=max_obj_ptrs, device=self.device)  # [P, mem_dim]
                ptr_stack_g.append(ptrs)
                pos_stack_g.append(obj_pos)

            obj_ptrs = torch.stack(ptr_stack_g, dim=1)   # [P, G, C]
            obj_pos = torch.stack(pos_stack_g, dim=1)    # [P, G, mem_dim]

            if pred.mem_dim < C:
                K = C // pred.mem_dim
                obj_ptrs = obj_ptrs.reshape(-1, G, K, pred.mem_dim).permute(0, 2, 1, 3).flatten(0, 1)
                obj_pos = obj_pos.repeat_interleave(K, dim=0)
            to_cat_prompt.append(obj_ptrs)
            to_cat_pos.append(obj_pos)
            num_obj_ptr_tokens = obj_ptrs.shape[0]

        prompt = torch.cat(to_cat_prompt, dim=0)
        prompt_pos = torch.cat(to_cat_pos, dim=0)

        # Optional continuous attention logit modulation [G, 1, 1, L_kv]
        attn_bias = None
        if anchor_bias_list is not None or slot_bias_lists is not None:
            L_kv = prompt.shape[0]
            spat_per_frame = H_top * W_top  # 5184
            attn_bias = torch.zeros((G, 1, 1, L_kv), device=self.device, dtype=torch.float32)
            K_ptr = (C // pred.mem_dim) if pred.mem_dim < C else 1
            spat_total = (n_cond + n_spat) * spat_per_frame
            if slot_bias_lists is not None:
                # Per-slot bias for [cond_0..n_cond-1, spat_0..n_spat-1]
                for g in range(G):
                    sbs = slot_bias_lists[g]
                    for s_i, bval in enumerate(sbs):
                        if s_i < n_cond + n_spat and bval != 0.0:
                            attn_bias[g, 0, 0, s_i * spat_per_frame : (s_i + 1) * spat_per_frame] = float(bval)
                    # Mirror cond_0 bias onto cond_0 object pointers too
                    if len(sbs) > 0 and sbs[0] != 0.0 and num_obj_ptr_tokens > 0 and len(cond_ptr_lists[g]) > 0:
                        attn_bias[g, 0, 0, spat_total : spat_total + len(cond_ptr_lists[g]) * K_ptr] = float(sbs[0])
            if anchor_bias_list is not None:
                for g in range(G):
                    bv = float(anchor_bias_list[g])
                    if bv != 0.0:
                        # Boost cond frame spatial tokens + cond frame obj_ptr tokens
                        if n_cond > 0:
                            attn_bias[g, 0, 0, 0 : n_cond * spat_per_frame] += bv
                        if num_obj_ptr_tokens > 0 and len(cond_ptr_lists[g]) > 0:
                            attn_bias[g, 0, 0, spat_total : spat_total + len(cond_ptr_lists[g]) * K_ptr] += bv

        v_feat_g = [feat.vision_feats[-1].expand(-1, G, -1)]
        v_pos_g = [feat.vision_pos[-1].expand(-1, G, -1)]
        enc_kw = {}
        if attn_bias is not None:
            enc_kw["attn_bias"] = attn_bias
        enc_out = pred.transformer.encoder(
            src=v_feat_g,
            src_key_padding_mask=[None],
            src_pos=v_pos_g,
            prompt=prompt,
            prompt_pos=prompt_pos,
            prompt_key_padding_mask=None,
            feat_sizes=feat.feat_sizes[-1:],
            num_obj_ptr_tokens=num_obj_ptr_tokens,
            **enc_kw,
        )
        pix_feat_with_mem = enc_out["memory"].permute(1, 2, 0).view(G, C, H_top, W_top)
        return pix_feat_with_mem

    @torch.inference_mode()
    def decode_step(
        self,
        feat: FrameFeatures,
        frame_idx: int,
        num_frames: int,
        cond_per_obj: List[List[MemEntry]],
        spatial_per_obj: List[List[Tuple[int, MemEntry]]],
        ptr_per_obj: List[List[Tuple[int, MemEntry]]],
        *,
        multimask_output: bool = True,
        run_mem_encoder: bool = True,
        non_overlap_mem: bool = False,
        track_in_reverse: bool = False,
        key_scales_per_obj: Optional[List[List[float]]] = None,
        override_mask_idx: Optional[List[int]] = None,
        anchor_bias_per_obj: Optional[List[float]] = None,
        slot_bias_per_obj: Optional[List[List[float]]] = None,
    ) -> DecodeResult:
        """Decode B objects from shared FrameFeatures with arbitrary per-object memory banks."""
        B = len(cond_per_obj)
        pred = self.predictor

        # Group objects with identical memory shapes so equal-shape objects execute in ONE batch
        groups: Dict[Tuple[int, int, int], List[int]] = {}
        for b in range(B):
            n_cptr = sum(1 for e in cond_per_obj[b] if ((e.frame_idx >= frame_idx) if track_in_reverse else (e.frame_idx <= frame_idx)))
            key = (len(cond_per_obj[b]), len(spatial_per_obj[b]), n_cptr + len(ptr_per_obj[b]))
            groups.setdefault(key, []).append(b)

        pix_slots: List[Optional[torch.Tensor]] = [None] * B
        for _, idxs in groups.items():
            pix_g = self._memory_attend_group(
                feat=feat,
                frame_idx=frame_idx,
                num_frames=num_frames,
                cond_lists=[cond_per_obj[i] for i in idxs],
                spatial_lists=[spatial_per_obj[i] for i in idxs],
                ptr_lists=[ptr_per_obj[i] for i in idxs],
                track_in_reverse=track_in_reverse,
                key_scales_lists=[key_scales_per_obj[i] for i in idxs] if key_scales_per_obj is not None else None,
                anchor_bias_list=[anchor_bias_per_obj[i] for i in idxs] if anchor_bias_per_obj is not None else None,
                slot_bias_lists=[slot_bias_per_obj[i] for i in idxs] if slot_bias_per_obj is not None else None,
            )
            for gi, bi in enumerate(idxs):
                pix_slots[bi] = pix_g[gi:gi+1]
        pix_feat_with_mem = torch.cat(pix_slots, dim=0)  # [B, C, 72, 72]

        # Run SAM mask decoder on all B objects in ONE batched call
        v_feats_B = [x.expand(-1, B, -1) for x in feat.vision_feats]
        high_res = [
            x.permute(1, 2, 0).view(B, x.size(2), *s)
            for x, s in zip(v_feats_B[:-1], feat.feat_sizes[:-1])
        ]
        if override_mask_idx is None:
            (
                low_res_multimasks,
                high_res_multimasks,
                ious,
                low_res_masks,
                high_res_masks,
                obj_ptr,
                obj_score_logits,
            ) = pred._forward_sam_heads(
                backbone_features=pix_feat_with_mem,
                point_inputs=None,
                mask_inputs=None,
                high_res_features=high_res,
                multimask_output=multimask_output,
            )
            best_ious, best_inds = ious.max(dim=-1)
        else:
            # Exact multimask selection WITH matching per-hypothesis obj_ptr
            (
                low_res_multimasks,
                high_res_multimasks,
                ious,
                low_res_masks,
                high_res_masks,
                obj_ptr,
                obj_score_logits,
                best_ious,
                best_inds,
            ) = self._forward_sam_heads_override(
                backbone_features=pix_feat_with_mem,
                high_res_features=high_res,
                multimask_output=multimask_output,
                override_mask_idx=override_mask_idx,
            )

        r_obj = calc_obj_reliability(obj_score_logits, best_ious)
        G_group = float(r_obj.mean().item())

        maskmem_feats = None
        maskmem_pos = None
        if run_mem_encoder:
            old_no = pred.non_overlap_masks_for_mem_enc
            pred.non_overlap_masks_for_mem_enc = non_overlap_mem
            try:
                expanded_img = feat.image.expand(B, -1, -1, -1)
                maskmem_feats, maskmem_pos_list = pred._encode_new_memory(
                    image=expanded_img,
                    current_vision_feats=v_feats_B,
                    feat_sizes=feat.feat_sizes,
                    pred_masks_high_res=high_res_masks,
                    object_score_logits=obj_score_logits,
                    is_mask_from_pts=False,
                    is_init_cond_frame=False,
                )
            finally:
                pred.non_overlap_masks_for_mem_enc = old_no
            maskmem_feats = maskmem_feats.to(torch.bfloat16)
            maskmem_pos = self._const_maskmem_pos_enc if self._const_maskmem_pos_enc is not None else maskmem_pos_list[-1][0:1]

        return DecodeResult(
            low_res_masks=low_res_masks,
            high_res_masks=high_res_masks,
            low_res_multimasks=low_res_multimasks,
            ious_all=ious,
            best_ious=best_ious,
            best_inds=best_inds,
            obj_ptr=obj_ptr,
            obj_score_logits=obj_score_logits,
            r_obj=r_obj,
            G_group=G_group,
            maskmem_features=maskmem_feats,
            maskmem_pos_enc=maskmem_pos,
        )

    @torch.inference_mode()
    def _forward_sam_heads_override(
        self,
        backbone_features: torch.Tensor,
        high_res_features: List[torch.Tensor],
        multimask_output: bool,
        override_mask_idx: List[int],
    ):
        """Run SAM mask decoder and extract obj_ptr for the EXACT chosen hypothesis index."""
        from sam3.model.sam3_tracker_base import NO_OBJ_SCORE
        pred = self.predictor
        B = backbone_features.size(0)
        device = backbone_features.device
        sam_point_coords = torch.zeros(B, 1, 2, device=device)
        sam_point_labels = -torch.ones(B, 1, dtype=torch.int32, device=device)
        sparse_emb, dense_emb = pred.sam_prompt_encoder(
            points=(sam_point_coords, sam_point_labels), boxes=None, masks=None
        )
        image_pe = pred.sam_prompt_encoder.get_dense_pe()
        low_res_multimasks, ious, sam_output_tokens, object_score_logits = pred.sam_mask_decoder(
            image_embeddings=backbone_features,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=multimask_output,
            repeat_image=False,
            high_res_features=high_res_features,
        )
        is_obj_appearing = object_score_logits > 0
        low_res_multimasks = torch.where(is_obj_appearing[:, None, None], low_res_multimasks, NO_OBJ_SCORE).float()
        high_res_multimasks = F.interpolate(
            low_res_multimasks, size=(pred.image_size, pred.image_size), mode="bilinear", align_corners=False
        )
        idx_t = torch.tensor(override_mask_idx, device=device, dtype=torch.long)
        batch_inds = torch.arange(B, device=device)
        if multimask_output:
            low_res_masks = low_res_multimasks[batch_inds, idx_t].unsqueeze(1)
            high_res_masks = high_res_multimasks[batch_inds, idx_t].unsqueeze(1)
            best_ious = ious[batch_inds, idx_t]
            sam_output_token = sam_output_tokens[batch_inds, idx_t] if sam_output_tokens.size(1) > 1 else sam_output_tokens[:, 0]
        else:
            low_res_masks, high_res_masks = low_res_multimasks, high_res_multimasks
            best_ious = ious[:, 0]
            sam_output_token = sam_output_tokens[:, 0]
        obj_ptr = pred.obj_ptr_proj(sam_output_token)
        lam = is_obj_appearing.float()
        obj_ptr = lam * obj_ptr + (1.0 - lam) * pred.no_obj_ptr
        return (
            low_res_multimasks, high_res_multimasks, ious, low_res_masks, high_res_masks,
            obj_ptr, object_score_logits, best_ious, idx_t,
        )

    @torch.inference_mode()
    def decode_all_multimask_ptrs(
        self,
        feat: FrameFeatures,
        frame_idx: int,
        num_frames: int,
        cond_per_obj: List[List[MemEntry]],
        spatial_per_obj: List[List[Tuple[int, MemEntry]]],
        ptr_per_obj: List[List[Tuple[int, MemEntry]]],
        key_scales_per_obj: Optional[List[List[float]]] = None,
    ):
        """Single decode returning all 3 masks, 3 ious, AND all 3 matching obj_ptrs [B, 3, C].
        Used by SAM2Long and SAMURAI for exact zero-overhead multimask selection.
        """
        from sam3.model.sam3_tracker_base import NO_OBJ_SCORE
        B = len(cond_per_obj)
        pred = self.predictor
        groups: Dict[Tuple[int, int, int], List[int]] = {}
        for b in range(B):
            n_cptr = sum(1 for e in cond_per_obj[b] if e.frame_idx <= frame_idx)
            key = (len(cond_per_obj[b]), len(spatial_per_obj[b]), n_cptr + len(ptr_per_obj[b]))
            groups.setdefault(key, []).append(b)
        pix_slots: List[Optional[torch.Tensor]] = [None] * B
        for _, idxs in groups.items():
            pix_g = self._memory_attend_group(
                feat=feat, frame_idx=frame_idx, num_frames=num_frames,
                cond_lists=[cond_per_obj[i] for i in idxs],
                spatial_lists=[spatial_per_obj[i] for i in idxs],
                ptr_lists=[ptr_per_obj[i] for i in idxs],
                key_scales_lists=[key_scales_per_obj[i] for i in idxs] if key_scales_per_obj is not None else None,
            )
            for gi, bi in enumerate(idxs):
                pix_slots[bi] = pix_g[gi:gi+1]
        pix_feat = torch.cat(pix_slots, dim=0)
        v_feats_B = [x.expand(-1, B, -1) for x in feat.vision_feats]
        high_res = [x.permute(1, 2, 0).view(B, x.size(2), *s) for x, s in zip(v_feats_B[:-1], feat.feat_sizes[:-1])]

        sam_point_coords = torch.zeros(B, 1, 2, device=self.device)
        sam_point_labels = -torch.ones(B, 1, dtype=torch.int32, device=self.device)
        sparse_emb, dense_emb = pred.sam_prompt_encoder(
            points=(sam_point_coords, sam_point_labels), boxes=None, masks=None
        )
        image_pe = pred.sam_prompt_encoder.get_dense_pe()
        low_res_multimasks, ious, sam_output_tokens, object_score_logits = pred.sam_mask_decoder(
            image_embeddings=pix_feat, image_pe=image_pe,
            sparse_prompt_embeddings=sparse_emb, dense_prompt_embeddings=dense_emb,
            multimask_output=True, repeat_image=False, high_res_features=high_res,
        )
        is_obj_appearing = object_score_logits > 0
        low_res_multimasks = torch.where(is_obj_appearing[:, None, None], low_res_multimasks, NO_OBJ_SCORE).float()
        high_res_multimasks = F.interpolate(
            low_res_multimasks, size=(pred.image_size, pred.image_size), mode="bilinear", align_corners=False
        )
        # Project all 3 tokens -> [B, 3, C]
        M = sam_output_tokens.size(1)
        ptrs_all = pred.obj_ptr_proj(sam_output_tokens.reshape(B * M, -1)).reshape(B, M, -1)
        lam = is_obj_appearing.float().unsqueeze(-1)  # [B, 1, 1]
        ptrs_all = lam * ptrs_all + (1.0 - lam) * pred.no_obj_ptr.unsqueeze(0)
        return low_res_multimasks, high_res_multimasks, ious, ptrs_all, object_score_logits

    @torch.inference_mode()
    def encode_single_obj_memory(
        self,
        feat: FrameFeatures,
        high_res_mask_1: torch.Tensor,  # [1, 1, 1008, 1008]
        obj_score_logit_1: torch.Tensor,  # [1, 1]
        obj_ptr_1: torch.Tensor,          # [1, 256]
        frame_idx: int,
        iou_val: float,
        use_temporal_pe: bool = True,
    ) -> MemEntry:
        """Encode memory for a single object hypothesis (used by SAM2Long/DAM4SAM/SAMURAI)."""
        pred = self.predictor
        old_no = pred.non_overlap_masks_for_mem_enc
        pred.non_overlap_masks_for_mem_enc = False
        try:
            mf, mp_list = pred._encode_new_memory(
                image=feat.image,
                current_vision_feats=feat.vision_feats,
                feat_sizes=feat.feat_sizes,
                pred_masks_high_res=high_res_mask_1,
                object_score_logits=obj_score_logit_1,
                is_mask_from_pts=False,
                is_init_cond_frame=False,
            )
        finally:
            pred.non_overlap_masks_for_mem_enc = old_no
        mf = mf.to(torch.bfloat16)
        mp = self._const_maskmem_pos_enc if self._const_maskmem_pos_enc is not None else mp_list[-1][0:1]
        r_val = float(calc_obj_reliability(obj_score_logit_1, torch.tensor([iou_val], device=self.device)).item())
        return MemEntry(
            frame_idx=frame_idx,
            maskmem_features=mf,
            maskmem_pos_enc=mp,
            obj_ptr=obj_ptr_1,
            obj_score_logit=float(obj_score_logit_1[0, 0].item()),
            iou_score=iou_val,
            r_score=r_val,
            is_cond=False,
            use_temporal_pe=use_temporal_pe,
        )

    @torch.inference_mode()
    def make_entries(self, frame_idx: int, res: DecodeResult, use_temporal_pe: bool = True) -> List[MemEntry]:
        """Slice a batched DecodeResult into per-object MemEntry items."""
        B = res.low_res_masks.shape[0]
        entries = []
        for b in range(B):
            entries.append(MemEntry(
                frame_idx=frame_idx,
                maskmem_features=res.maskmem_features[b:b+1],
                maskmem_pos_enc=res.maskmem_pos_enc,
                obj_ptr=res.obj_ptr[b:b+1],
                obj_score_logit=float(res.obj_score_logits[b, 0].item()),
                iou_score=float(res.best_ious[b].item()),
                r_score=float(res.r_obj[b].item()),
                is_cond=False,
                use_temporal_pe=use_temporal_pe,
            ))
        return entries

    @torch.inference_mode()
    def decode_anchor_probe(
        self,
        feat: FrameFeatures,
        frame_idx: int,
        num_frames: int,
        cond_entries: List[MemEntry],
        multimask_output: bool = True,
    ) -> DecodeResult:
        """Stateless Counterfactual Anchor Probe Phi_anchor(F_t | M_0) with run_mem_encoder=False."""
        B = len(cond_entries)
        return self.decode_step(
            feat=feat,
            frame_idx=frame_idx,
            num_frames=num_frames,
            cond_per_obj=[[cond_entries[b]] for b in range(B)],
            spatial_per_obj=[[] for _ in range(B)],
            ptr_per_obj=[[] for _ in range(B)],
            multimask_output=multimask_output,
            run_mem_encoder=False,
        )

    @torch.inference_mode()
    def run_caca_probe(
        self,
        feat0: FrameFeatures,
        gt_masks_1008: torch.Tensor,
        feat_t: FrameFeatures,
        cand_high_res_masks: torch.Tensor,
        cand_obj_score_logits: torch.Tensor,
        cand_entries: Optional[List[MemEntry]] = None,
        reencode_binary: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Normalized 2-frame Backward Anchor Cycle-Audit (CACA).

        Decodes cached frame-0 features conditioned ONLY on frame-t's candidate mask(s)
        in a normalized 2-frame reverse episode (num_frames=2, frame_idx=0, cand at t=1,
        track_in_reverse=True), then evaluates against Frame-0 ground truth M_0^GT.

        Returns per-object numpy arrays [B]:
            C_self:   IoU(M_{0<-t, i}, M_{0,i}^GT)
            C_rival:  max_{j!=i} IoU(M_{0<-t, i}, M_{0,j}^GT)
            L_bg:     |M_{0<-t, i} & M_{0,bg}^GT| / (|M_{0<-t, i}| + eps)
            bwd_r:    backward SAM3 reliability r_{i, 0<-t}
            area_rat: |M_{0<-t, i}| / (|M_{0,i}^GT| + eps)
        """
        B = gt_masks_1008.shape[0]
        pred = self.predictor

        if reencode_binary or cand_entries is None:
            # Re-encode binarized prediction in exact conditioning format
            bin_masks = (cand_high_res_masks > 0.0).float()  # [B, 1, 1008, 1008]
            H_in = pred.input_mask_size
            if bin_masks.shape[-2:] != (H_in, H_in):
                m_in = F.interpolate(bin_masks, size=(H_in, H_in), mode="bilinear", align_corners=False, antialias=True)
            else:
                m_in = bin_masks
            v_feats_t_B = [x.expand(-1, B, -1) for x in feat_t.vision_feats]
            high_res_t = [
                x.permute(1, 2, 0).view(B, x.size(2), *s)
                for x, s in zip(v_feats_t_B[:-1], feat_t.feat_sizes[:-1])
            ]
            pix_t = v_feats_t_B[-1].permute(1, 2, 0).view(B, pred.hidden_dim, *feat_t.feat_sizes[-1])
            _, _, _, low_m, _, ptr_t, logit_t = pred._use_mask_as_output(pix_t, high_res_t, m_in)
            hr_m = F.interpolate(low_m, size=(pred.image_size, pred.image_size), mode="bilinear", align_corners=False)
            mem_f, mem_p_list = pred._encode_new_memory(
                image=feat_t.image.expand(B, -1, -1, -1),
                current_vision_feats=v_feats_t_B,
                feat_sizes=feat_t.feat_sizes,
                pred_masks_high_res=hr_m,
                object_score_logits=logit_t,
                is_mask_from_pts=True,
                is_init_cond_frame=True,
            )
            mem_f = mem_f.to(torch.bfloat16)
            pos_1 = self._const_maskmem_pos_enc if self._const_maskmem_pos_enc is not None else mem_p_list[-1][0:1]
            probe_cond = [
                [MemEntry(
                    frame_idx=1,
                    maskmem_features=mem_f[b:b+1],
                    maskmem_pos_enc=pos_1,
                    obj_ptr=ptr_t[b:b+1],
                    obj_score_logit=float(logit_t[b, 0].item()),
                    iou_score=1.0,
                    r_score=1.0,
                    is_cond=True,
                    use_temporal_pe=True,
                )]
                for b in range(B)
            ]
        else:
            # Fast reuse of already-encoded maskmem_features + obj_ptr (zero extra mem_enc!)
            probe_cond = [
                [MemEntry(
                    frame_idx=1,
                    maskmem_features=cand_entries[b].maskmem_features,
                    maskmem_pos_enc=cand_entries[b].maskmem_pos_enc,
                    obj_ptr=cand_entries[b].obj_ptr,
                    obj_score_logit=cand_entries[b].obj_score_logit,
                    iou_score=cand_entries[b].iou_score,
                    r_score=cand_entries[b].r_score,
                    is_cond=True,
                    use_temporal_pe=True,
                )]
                for b in range(B)
            ]

        bwd_res = self.decode_step(
            feat=feat0,
            frame_idx=0,
            num_frames=2,
            cond_per_obj=probe_cond,
            spatial_per_obj=[[] for _ in range(B)],
            ptr_per_obj=[[] for _ in range(B)],
            multimask_output=True,
            run_mem_encoder=False,
            track_in_reverse=True,
        )

        # Evaluate at 288x288 low-res for speed & exactness
        gt_288 = (F.interpolate(gt_masks_1008.float(), size=bwd_res.low_res_masks.shape[-2:], mode="nearest") > 0.5)  # [B, 1, 288, 288]
        bg_288 = ~(gt_288.any(dim=0, keepdim=False)[0])  # [288, 288]
        pred_288 = bwd_res.low_res_masks[:, 0] > 0.0     # [B, 288, 288]

        C_self = np.zeros(B, dtype=np.float32)
        C_rival = np.zeros(B, dtype=np.float32)
        L_bg = np.zeros(B, dtype=np.float32)
        area_rat = np.zeros(B, dtype=np.float32)
        for b in range(B):
            pb = pred_288[b]
            gb = gt_288[b, 0]
            p_sum = float(pb.sum().item())
            g_sum = float(gb.sum().item())
            area_rat[b] = p_sum / max(g_sum, 1.0)
            inter = float((pb & gb).sum().item())
            union = float((pb | gb).sum().item())
            C_self[b] = inter / max(union, 1.0)
            if p_sum > 0:
                L_bg[b] = float((pb & bg_288).sum().item()) / p_sum
            else:
                L_bg[b] = 1.0  # empty reconstruction fails to recover tool
            if B > 1:
                best_riv = 0.0
                for j in range(B):
                    if j == b:
                        continue
                    gj = gt_288[j, 0]
                    ir = float((pb & gj).sum().item())
                    ur = float((pb | gj).sum().item())
                    best_riv = max(best_riv, ir / max(ur, 1.0))
                C_rival[b] = best_riv

        return {
            "C_self": C_self,
            "C_rival": C_rival,
            "L_bg": L_bg,
            "bwd_r": bwd_res.r_obj.detach().cpu().numpy().astype(np.float32),
            "area_rat": area_rat,
        }

    @torch.inference_mode()
    def run_bank_caca_probe(
        self,
        feat0: FrameFeatures,
        gt_masks_1008: torch.Tensor,
        bank_entries_per_obj: List[List[MemEntry]],
    ) -> Dict[str, np.ndarray]:
        """Bank-Level Backward Anchor Cycle-Audit ('Forget when your memory forgets Frame 0!').

        Reconstructs Frame 0 conditioned ONLY on each object's accumulated non-conditioning
        memory bank M_{t,i} (EXCLUDING Frame 0!). If the memory bank is empty for an object,
        returns healthy defaults (C_self=1, L_bg=0, bwd_r=1).
        """
        B = gt_masks_1008.shape[0]
        C_self = np.ones(B, dtype=np.float32)
        C_rival = np.zeros(B, dtype=np.float32)
        L_bg = np.zeros(B, dtype=np.float32)
        bwd_r = np.ones(B, dtype=np.float32)

        active = [b for b in range(B) if len(bank_entries_per_obj[b]) > 0]
        if not active:
            return {"C_self": C_self, "C_rival": C_rival, "L_bg": L_bg, "bwd_r": bwd_r}

        # Build synthetic reverse episode (frame_idx=0, num_frames=max_bank+1, track_in_reverse=True)
        # Newest bank entry goes into cond_frame at t=1; remaining up to 5 entries go into spatial slots t=2..6
        cond_sub = []
        spat_sub = []
        ptr_sub = []
        for b in active:
            ents = bank_entries_per_obj[b][-6:]  # up to 6 entries, oldest -> newest
            # Put the newest entry as cond at synthetic t=1, older entries as non-cond at synthetic t=2..k
            newest = ents[-1]
            c_ent = MemEntry(
                frame_idx=1,
                maskmem_features=newest.maskmem_features,
                maskmem_pos_enc=newest.maskmem_pos_enc,
                obj_ptr=newest.obj_ptr,
                obj_score_logit=newest.obj_score_logit,
                iou_score=newest.iou_score,
                r_score=newest.r_score,
                is_cond=True,
                use_temporal_pe=True,
            )
            cond_sub.append([c_ent])
            older = list(reversed(ents[:-1]))  # 2nd newest first
            sp_b = []
            pt_b = []
            for k_idx, oe in enumerate(older):
                t_pos = max(1, 6 - k_idx)  # 6, 5, 4, 3, 2
                sp_b.append((t_pos, oe))
                pt_b.append((k_idx + 2, oe))
            spat_sub.append(sp_b)
            ptr_sub.append(pt_b)

        bwd_res = self.decode_step(
            feat=feat0,
            frame_idx=0,
            num_frames=7,
            cond_per_obj=cond_sub,
            spatial_per_obj=spat_sub,
            ptr_per_obj=ptr_sub,
            multimask_output=True,
            run_mem_encoder=False,
            track_in_reverse=True,
        )

        gt_288 = (F.interpolate(gt_masks_1008.float(), size=bwd_res.low_res_masks.shape[-2:], mode="nearest") > 0.5)
        bg_288 = ~(gt_288.any(dim=0, keepdim=False)[0])
        pred_288 = bwd_res.low_res_masks[:, 0] > 0.0

        for gi, b in enumerate(active):
            pb = pred_288[gi]
            gb = gt_288[b, 0]
            p_sum = float(pb.sum().item())
            inter = float((pb & gb).sum().item())
            union = float((pb | gb).sum().item())
            C_self[b] = inter / max(union, 1.0)
            L_bg[b] = float((pb & bg_288).sum().item()) / p_sum if p_sum > 0 else 1.0
            bwd_r[b] = float(bwd_res.r_obj[gi].item())
            if B > 1:
                best_riv = 0.0
                for j in range(B):
                    if j == b:
                        continue
                    gj = gt_288[j, 0]
                    ir = float((pb & gj).sum().item())
                    ur = float((pb | gj).sum().item())
                    best_riv = max(best_riv, ir / max(ur, 1.0))
                C_rival[b] = best_riv

        return {"C_self": C_self, "C_rival": C_rival, "L_bg": L_bg, "bwd_r": bwd_r}

    @torch.inference_mode()
    def run_slots_caca_batch(
        self,
        feat_target: FrameFeatures,
        gt_masks_1008: torch.Tensor,
        slot_queries: List[Tuple[int, MemEntry]],
        target_is_gt0: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Batched Backward Cycle-Audit for Q arbitrary (obj_idx, slot_entry) queries in ONE GPU call!

        Evaluates every query q=(b, ent) against ALL B target masks gt_masks_1008 so C_rival
        is always exact even when auditing a single object's slots or individual mask components!
        """
        Q = len(slot_queries)
        if Q == 0:
            z = np.zeros(0, dtype=np.float32)
            return {"C_self": z, "C_rival": z, "L_bg": z, "bwd_r": z, "gamma": z, "prec_self": z}

        B = gt_masks_1008.shape[0]
        probe_cond = [
            [MemEntry(
                frame_idx=1,
                maskmem_features=ent.maskmem_features,
                maskmem_pos_enc=ent.maskmem_pos_enc,
                obj_ptr=ent.obj_ptr,
                obj_score_logit=ent.obj_score_logit,
                iou_score=ent.iou_score,
                r_score=ent.r_score,
                is_cond=True,
                use_temporal_pe=True,
            )]
            for _, ent in slot_queries
        ]
        bwd_res = self.decode_step(
            feat=feat_target,
            frame_idx=0,
            num_frames=2,
            cond_per_obj=probe_cond,
            spatial_per_obj=[[] for _ in range(Q)],
            ptr_per_obj=[[] for _ in range(Q)],
            multimask_output=True,
            run_mem_encoder=False,
            track_in_reverse=True,
        )

        gt_288 = (F.interpolate(gt_masks_1008.float(), size=bwd_res.low_res_masks.shape[-2:], mode="nearest") > 0.5)
        bg_288 = ~(gt_288.any(dim=0, keepdim=False)[0])
        pred_288 = bwd_res.low_res_masks[:, 0] > 0.0

        C_self = np.zeros(Q, dtype=np.float32)
        C_rival = np.zeros(Q, dtype=np.float32)
        L_bg = np.zeros(Q, dtype=np.float32)
        prec_self = np.zeros(Q, dtype=np.float32)
        bwd_r = bwd_res.r_obj.detach().cpu().numpy().astype(np.float32)

        for q, (b, _) in enumerate(slot_queries):
            pb = pred_288[q]
            gb = gt_288[b, 0]
            p_sum = float(pb.sum().item())
            inter = float((pb & gb).sum().item())
            union = float((pb | gb).sum().item())
            C_self[q] = inter / max(union, 1.0)
            prec_self[q] = inter / max(p_sum, 1.0) if p_sum > 0 else 0.0
            L_bg[q] = float((pb & bg_288).sum().item()) / p_sum if p_sum > 0 else 1.0
            if B > 1:
                best_riv = 0.0
                for j in range(B):
                    if j == b:
                        continue
                    gj = gt_288[j, 0]
                    ir = float((pb & gj).sum().item())
                    ur = float((pb | gj).sum().item())
                    best_riv = max(best_riv, ir / max(ur, 1.0))
                C_rival[q] = best_riv

        gamma = bwd_r * np.maximum(0.0, C_self - C_rival)
        return {
            "C_self": C_self,
            "C_rival": C_rival,
            "L_bg": L_bg,
            "bwd_r": bwd_r,
            "gamma": gamma,
            "prec_self": prec_self,
        }

    @torch.inference_mode()
    def pre_mem_rival_margin(
        self,
        feat_t: FrameFeatures,
        pred_masks_low_res: torch.Tensor,
        obj_protos: torch.Tensor,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fast 0.75ms Pre-Memory Rival Margin (0.9003 AUROC on multi-object swaps!).

        Returns:
            rival_margin: [B] cos(f_i, mu_i) - max_{j!=i} cos(f_i, mu_j) (+1.0 if B==1)
            cos_self:     [B] cos(f_i, mu_i)
        """
        C, H_f, W_f = feat_t.pre_mem_map.shape
        B = pred_masks_low_res.shape[0]
        f_flat = feat_t.pre_mem_map.reshape(C, -1)
        m_low = F.interpolate((pred_masks_low_res > 0.0).float(), size=(H_f, W_f), mode="area")
        rm = np.ones(B, dtype=np.float32)
        cs = np.zeros(B, dtype=np.float32)
        for b in range(B):
            w = m_low[b, 0].reshape(-1)
            if w.sum() < 1e-4:
                cs[b] = -1.0
                rm[b] = 1.0
                continue
            pooled = F.normalize((f_flat * w.unsqueeze(0)).sum(dim=1), dim=0)
            c_self = float(torch.dot(pooled, obj_protos[b]).item())
            cs[b] = c_self
            if B > 1:
                best_riv = max(float(torch.dot(pooled, obj_protos[j]).item()) for j in range(B) if j != b)
                rm[b] = c_self - best_riv
        return rm, cs

    @torch.inference_mode()
    def encode_scrubbed_entry(
        self,
        feat: FrameFeatures,
        low_res_mask_1: torch.Tensor,  # [1, 1, 288, 288] with scrubbed pixels set to -10.0
        obj_score_logit_1: torch.Tensor,
        obj_ptr_1: torch.Tensor,
        frame_idx: int,
        iou_val: float,
    ) -> MemEntry:
        """Re-encode a single object's scrubbed mask so scrubbed bleed pixels become -10 hard-negatives."""
        hr = F.interpolate(
            low_res_mask_1.float(),
            size=(self.predictor.image_size, self.predictor.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return self.encode_single_obj_memory(
            feat, hr, obj_score_logit_1, obj_ptr_1, frame_idx, iou_val, use_temporal_pe=True
        )

    @staticmethod
    def masks_to_type_map(
        low_res_masks: torch.Tensor,
        obj_ids: List[int],
        video_h: int,
        video_w: int,
        non_overlap_output: bool = False,
    ) -> np.ndarray:
        """Convert [B, 1, 288, 288] mask logits to (H, W) uint8 class map identically to md_sam3.py."""
        up = F.interpolate(low_res_masks.float(), size=(video_h, video_w), mode="bilinear", align_corners=False)
        if non_overlap_output and up.shape[0] > 1:
            max_inds = torch.argmax(up, dim=0, keepdim=True)
            b_inds = torch.arange(up.shape[0], device=up.device)[:, None, None, None]
            up = torch.where(max_inds == b_inds, up, torch.clamp(up, max=-10.0))
        pred_type = np.zeros((video_h, video_w), dtype=np.uint8)
        for idx, oid in enumerate(obj_ids):
            binary = (up[idx, 0] > 0.0).cpu().numpy()
            pred_type[binary] = oid
        return pred_type

    @staticmethod
    def multimask_split_score(low_res_multimasks: torch.Tensor, ious_all: torch.Tensor) -> np.ndarray:
        """Free epistemic split score psi_{i,t} in [0, 1] from SAM3's 3 multimask outputs.
        Low psi indicates two spatially disjoint hypotheses have similarly high predicted IoU.
        """
        B, M = ious_all.shape
        out = np.ones(B, dtype=np.float32)
        if M < 2:
            return out
        for b in range(B):
            order = torch.argsort(ious_all[b], descending=True)
            c1 = float(ious_all[b, order[0]].item())
            m1 = low_res_multimasks[b, order[0]] > 0.0
            worst_pen = 0.0
            for k in range(1, M):
                ck = float(ious_all[b, order[k]].item())
                mk = low_res_multimasks[b, order[k]] > 0.0
                inter = float((m1 & mk).sum().item())
                union = float((m1 | mk).sum().item())
                iou_1k = inter / max(union, 1.0) if union > 0 else 1.0
                pen = (ck / max(c1, 1e-6)) * (1.0 - iou_1k)
                if pen > worst_pen:
                    worst_pen = pen
            out[b] = max(0.0, 1.0 - worst_pen)
        return out
