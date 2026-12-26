"""ReMeDI-SAM3 (arXiv 2512.16880v2), memory part, on the first-appearance protocol.
usage: REMEDI_MEMORY=rm|rm_om REMEDI_SLOTS=7|15 python remedi_track.py <arguments of src/inference_extra.py>
Writes the usual run folder plus remedi/<sequence>.npz, the per-frame evidence remedi_identity.py needs.
"""
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src import inference_extra
from src.models import md_sam3

TAU_REL, TAU_OCC = 0.95, 0.75


def expanded_time_codes(codes, slots):
    # Sec. 2.2: p~_k = (1-a) p_floor(u) + a p_ceil(u), u_k = 1 + 4 (k-1)/(M-3); both ends are kept.
    u = 1 + 4 * torch.arange(slots - 2, dtype=torch.float64) / (slots - 3)
    low, high = u.floor().long(), u.ceil().long().clamp(max=5)
    a = (u - low).to(codes).view(-1, *[1] * (codes.dim() - 1))
    return torch.cat([codes[:1], (1 - a) * codes[low] + a * codes[high], codes[-1:]])


class MemoryThenPointers:
    """SAM3 reads one index list for its memory slots (one len() per slot) and then again for its object pointers."""

    def __init__(self, memory, pointers, slots):
        self.lists, self.slot_reads, self.reads = (memory, pointers), slots - 1, 0

    def current(self):
        return self.lists[self.reads > self.slot_reads]

    def __len__(self):
        self.reads += 1
        return len(self.current())

    def __getitem__(self, i):
        return self.current()[i]


class FrameChoice:
    def __init__(self, slots, occlusion_memory, sam3_filter=None):
        self.slots, self.sam3_filter = slots, sam3_filter
        self.half = (slots - 1) // 2
        self.relevant_slots = self.half if occlusion_memory else slots - 1
        self.occlusion_memory = occlusion_memory
        self.bank = None

    def restart(self, bank):
        self.bank, self.next_frame = bank, 0
        self.scores, self.occluded, self.recovered = {}, False, []

    def ingest(self, frame_idx):
        entries = self.bank["non_cond_frame_outputs"]
        for t in range(self.next_frame, frame_idx):
            if t not in entries:
                continue
            visible = float(entries[t]["object_score_logits"].flatten()[0]) > 0
            if visible and self.occluded:
                self.recover()
            self.occluded = not visible
            self.scores[t] = float(entries[t]["eff_iou_score"])
        self.next_frame = max(self.next_frame, frame_idx)

    def recover(self):
        if self.occlusion_memory:
            self.recovered = [s for s, r in self.scores.items() if r >= TAU_OCC][-self.half:]

    def memory(self, output_dict, frame_idx):
        if output_dict is not self.bank:
            self.restart(output_dict)
        self.ingest(frame_idx)
        relevant = [s for s, score in self.scores.items() if score >= TAU_REL][-self.relevant_slots:]
        return sorted({*relevant, *self.recovered})

    def __call__(self, output_dict, track_in_reverse, frame_idx, num_frames, r):
        return MemoryThenPointers(self.memory(output_dict, frame_idx),
                                  self.sam3_filter(output_dict, track_in_reverse, frame_idx, num_frames, r), self.slots)


class RawFeatures(md_sam3.SharedFrameFeatures):
    """Also keeps the two finer backbone maps as they are before SAM3's decoder projects them."""

    def __init__(self, predictor, images):
        super().__init__(predictor, images)
        self.raw = {}

    def get(self, frame_idx, default=None):
        new = frame_idx not in self.fpn
        out = super().get(frame_idx, default)
        if new:
            self.raw[frame_idx] = self.predictor.unprojected
        return out


def boxes_agree(masks):
    boxes = []
    for m in masks > 0:
        ys, xs = torch.where(m)
        if not len(ys):
            return 0.0
        boxes.append([v.item() for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)])
    ious = []
    for a, b in combinations(boxes, 2):
        inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        area = sum((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b))
        ious.append(inter / (area - inter))
    return min(ious, default=1.0)


def pooled(level, mask):
    weights = F.interpolate(mask[None, None].float(), size=level.shape[-2:], mode="area")[0, 0]
    if not weights.sum() > 0:
        return torch.zeros(level.shape[1], device=level.device)
    return F.normalize((level[0].float() * weights).sum((1, 2)) / weights.sum(), dim=0)


class ReMeDITracker(md_sam3.MDSam3Inferencer):
    def __init__(self, predictor, cfg, slots, memory, out_dir):
        super().__init__(predictor, cfg)
        self.out_dir = Path(out_dir) / "remedi"
        self.choice = FrameChoice(slots, memory == "rm_om", predictor.frame_filter)
        if slots > 7:
            codes = predictor.maskmem_tpos_enc.data
            predictor.maskmem_tpos_enc = torch.nn.Parameter(expanded_time_codes(codes, slots), requires_grad=False)
            predictor.num_maskmem = slots
        heads = predictor._forward_sam_heads

        def watched_heads(*args, **kwargs):
            out = heads(*args, **kwargs)
            self.candidates = out[0][0]
            return out

        predictor._forward_sam_heads = watched_heads
        backbone_pass = predictor.backbone.forward_image

        def watched_backbone(images):
            out = backbone_pass(images)
            predictor.unprojected = [level.half().cpu() for level in out["sam2_backbone_out"]["backbone_fpn"][:2]]
            return out

        predictor.backbone.forward_image = watched_backbone
        step = predictor.track_step

        def step_with_recovery(*args, **kwargs):
            out = step(*args, **kwargs)
            reappeared = kwargs["mask_inputs"] is None and self.choice.occluded and float(out["object_score_logits"].flatten()[0]) > 0
            if not (reappeared and self.choice.occlusion_memory):
                return out
            self.choice.recover()
            self.second_passes += 1
            return step(*args, **kwargs)

        predictor.track_step = step_with_recovery

    def run_sequence(self, *args, **kwargs):
        self.evidence, self.second_passes = {}, 0
        self.predictor.frame_filter = self.choice
        preds = super().run_sequence(*args, **kwargs)
        print("SECOND PASSES", self.seq_tag, self.second_passes, flush=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out_dir / f"{self.seq_tag}.npz", **{
            f"c{c}_{name}": np.array([row[i] for row in rows])
            for c, rows in self.evidence.items()
            for i, name in enumerate(("frames", "reliability", "logit", "agreement", "descriptor"))})
        return preds

    def _apply_rank_rule(self, state, frame_idx):
        entry = state["output_dict"]["non_cond_frame_outputs"].get(frame_idx)
        given = entry is None
        if given:
            entry = state["output_dict"]["cond_frame_outputs"][frame_idx]
        mask = entry["pred_masks"][0, 0].cuda().float() > 0
        features = state["cached_features"]
        levels = [*(level.cuda() for level in features.raw[frame_idx]), features.get(frame_idx)[1]["backbone_fpn"][-1]]
        descriptor = torch.cat([pooled(level, mask) for level in levels]).half().cpu().numpy()
        self.evidence.setdefault(int(state["obj_ids"][0]), []).append((
            frame_idx, 1.0 if given else self._get_eff_score(entry), 20.0 if given else self._get_obj_score(entry),
            1.0 if given else boxes_agree(self.candidates), descriptor))


def self_test():
    codes = torch.arange(7.0).view(7, 1, 1, 1)
    assert torch.equal(expanded_time_codes(codes, 7), codes)
    wide = expanded_time_codes(codes, 15).flatten()
    assert len(wide) == 15 and wide[0] == 0 and wide[1] == 1 and wide[13] == 5 and wide[14] == 6
    logits = [5, 5, 5, 5, -5, -5, 5, 5]
    scores = [.96, .97, .80, .70, 0, 0, .90, .96]
    bank = {"non_cond_frame_outputs": {t + 1: {"object_score_logits": torch.tensor([[float(l)]]), "eff_iou_score": torch.tensor(s)}
                                       for t, (l, s) in enumerate(zip(logits, scores))}}
    choice = FrameChoice(7, True)
    assert choice.memory(bank, 7) == [1, 2]
    choice.recover()
    assert choice.memory(bank, 7) == [1, 2, 3]
    assert choice.memory(bank, 8) == [1, 2, 3]
    assert choice.memory(bank, 9) == [1, 2, 3, 8]
    assert FrameChoice(7, False).memory(bank, 9) == [1, 2, 8]
    split = MemoryThenPointers([4, 9], [5, 6, 7], 7)
    assert [split[-r] for r in range(6, 0, -1) if r <= len(split)] == [4, 9]
    pointers = []
    for back in range(1, 16):
        if -back <= -len(split):
            break
        pointers.append(split[-back])
    assert pointers == [7, 6]


if __name__ == "__main__":
    self_test()
    if sys.argv[1:] == ["test"]:
        sys.exit(print("ok"))
    out = sys.argv[sys.argv.index("--output-dir") + 1]
    md_sam3.SharedFrameFeatures = RawFeatures
    build = inference_extra.build_md_sam3
    inference_extra.build_md_sam3 = lambda cfg, *a: ReMeDITracker(
        build(cfg, *a).predictor, cfg, int(os.environ["REMEDI_SLOTS"]), os.environ["REMEDI_MEMORY"], out)
    inference_extra.main()
