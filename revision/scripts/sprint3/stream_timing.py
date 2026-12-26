"""Per-frame latency of the frozen tracker with and without the class-head gate, measured as a true online stream on an
otherwise idle GPU: one backbone pass per frame, then every started class takes one step, nothing is read ahead and
only the current frame's features are held. Image decoding is not included; moving the mask to the CPU is.
Modes: P1 (SAM3 as released), P1_gate (one head score per track and frame), VM50Q_gate (the same score also decides what
enters memory, with the Rank rule). The modes take turns within each sequence. The three frames after a class starts
and the first ten frames of each pass are left out of the statistics. Every streamed mask is compared with the saved
class masks of the offline runs (P1cm or P1, and VM50Q).
usage: python stream_timing.py OUT_JSON DATASET:TAG[,TAG...] ...     (TAG "all" takes the whole set)
"""
import json
import sys
import time

import cv2
import numpy as np
import torch

import assign_p1 as A
import verified_memory as V
from export_heads import CausalHead

MODES = ("P1", "P1_gate", "VM50Q_gate")
LEVEL = 0.5
WARM_FRAMES = 10
SETTLE_FRAMES = 3


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class CurrentFrame:
    def __init__(self, predictor, images):
        self.predictor, self.images, self.li, self.fpn = predictor, images, None, {}

    def get(self, li, default=None):
        if li != self.li:
            with torch.inference_mode():
                self.image = self.images[li].cuda().float().unsqueeze(0)
                out = self.predictor.forward_image(self.image)
            self.li, self.fpn, self.pos = li, {li: out["backbone_fpn"]}, list(out["vision_pos_enc"])
        return self.image, {"backbone_fpn": list(self.fpn[li]), "vision_pos_enc": list(self.pos)}


class ClassTrack:
    def __init__(self, inferencer, video, shared, cls, start, mask, mode, head):
        self.inf, self.cls, self.mode, self.head, self.start = inferencer, cls, mode, head, start
        predictor, n = inferencer.predictor, video["num_frames"]
        self.min_pixels, self.history, self.masks = A.MIN_SHARE * mask.size, [], {}
        self.state = predictor.init_state(video_height=video["video_height"], video_width=video["video_width"],
                                          num_frames=n, cached_features=shared)
        predictor.add_new_mask(self.state, start, cls, torch.from_numpy(mask.astype(bool)))
        self.steps = predictor.propagate_in_video(self.state, start_frame_idx=start, max_frame_num_to_track=n - 1 - start,
                                                  reverse=False, tqdm_disable=True, propagate_preflight=True)

    def step(self, maps):
        li, _, _, masks, _ = next(self.steps)
        mask = self.masks[li] = (masks[0, 0] > 0.0).cpu().numpy()
        if self.mode == "P1" or li == self.start:
            return 0.0
        t0, memory, inf = now(), self.state["output_dict"]["non_cond_frame_outputs"], self.inf
        if self.mode == "VM50Q_gate":
            inf._qhist = self.history
            if li in memory and inf._should_prune(inf._get_eff_score(memory[li]), inf.cfg.tau_rel, li):
                V.forget(memory, li)
            self.history = inf._qhist
        if mask.sum() > self.min_pixels:
            desc = V.pooled(maps[li], mask)
            p = None if desc is None else float(self.head.probabilities(desc, li)[self.cls])
            if self.mode == "VM50Q_gate" and p is not None and p < LEVEL:
                V.forget(memory, li)
        return now() - t0


def stream(inferencer, video, first, mode, head, native_filter):
    predictor = inferencer.predictor
    predictor.frame_filter = V.held_only(predictor) if mode == "VM50Q_gate" else native_filter
    shared, tracks, rows = CurrentFrame(predictor, video["images"]), [], []
    torch.cuda.reset_peak_memory_stats()
    for li in range(video["num_frames"]):
        t0 = now()
        shared.get(li)
        t1 = now()
        tracks += [ClassTrack(inferencer, video, shared, c, start, mask, mode, head)
                   for c, (start, mask) in sorted(first.items()) if start == li]
        maps = V.FrameMaps(shared)
        rule = sum(t.step(maps) for t in tracks)
        t2 = now()
        settled = all(li - t.start >= SETTLE_FRAMES for t in tracks)
        rows.append((settled, len(tracks), t2 - t0, t1 - t0, rule))
    return rows, torch.cuda.max_memory_allocated() / 2**20, {t.cls: t.masks for t in tracks}


def differing(run, seq, masks):
    saved = np.load(A.R / run / "class_masks" / f"{seq['seq_tag']}.npz")
    at = {fid: li for li, fid in enumerate(seq["frame_ids"])}
    compared = different = 0
    for c, tracked in masks.items():
        for fid, bits in zip(saved[f"c{c}_frame_ids"], saved[f"c{c}_bits"]):
            compared += 1
            different += not np.array_equal(np.packbits(tracked[at[int(fid)]].ravel()), bits)
    return np.array([compared, different])


def summary(rows, peak):
    ms = 1000 * np.array([r[2:] for r in rows])
    return {"frames": len(ms), "mean_classes": round(float(np.mean([r[1] for r in rows])), 2),
            "ms_mean": round(float(ms[:, 0].mean()), 2), "ms_median": round(float(np.median(ms[:, 0])), 2),
            "ms_p95": round(float(np.percentile(ms[:, 0], 95)), 2), "fps": round(1000 / float(ms[:, 0].mean()), 2),
            "backbone_ms": round(float(ms[:, 1].mean()), 2), "head_and_rule_ms": round(float(ms[:, 2].mean()), 2),
            "peak_mb": round(peak, 1)}


def main():
    out, *requests = sys.argv[1:]
    cfg = V.MDSam3Config(dms=False, dm=True, dfs=False, prune_mode="quantile", prune_rate=0.5)
    inferencer = V.build_md_sam3(cfg, "/workspace/models/facebook/sam3/sam3.pt", "cuda")
    native_filter = inferencer.predictor.frame_filter
    report, warm = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}, False
    for request in requests:
        dataset, wanted = request.split(":")
        heads = np.load(f"/workspace/sprint2/heads_{dataset}.npz")
        rows, peaks = {m: [] for m in MODES}, dict.fromkeys(MODES, 0.0)
        prefix, agreement = V.SETS[dataset][-1], {m: np.zeros(2, int) for m in MODES}
        base = f"{prefix}_P1cm" if (A.R / f"{prefix}_P1cm").exists() else f"{prefix}_P1"
        for k, seq in enumerate(s for s in V.LOADERS[dataset](V.SETS[dataset][0])
                                if wanted == "all" or s["seq_tag"] in wanted.split(",")):
            H, W = cv2.imread(seq["frame_files"][0]).shape[:2]
            inferencer.seq_tag = seq["seq_tag"]
            first = V.first_appearances(seq, H, W)
            video = V.load_video(inferencer.predictor, seq["frame_files"])
            head = CausalHead(heads, seq["seq_tag"])
            if not warm:
                stream(inferencer, {**video, "num_frames": 30}, {c: f for c, f in first.items() if f[0] < 20}, "VM50Q_gate",
                       head, native_filter)
                warm = True
            for mode in MODES[k % 3:] + MODES[:k % 3]:
                got, peak, masks = stream(inferencer, video, first, mode, head, native_filter)
                rows[mode] += [r for r in got[WARM_FRAMES:] if r[0]]
                peaks[mode] = max(peaks[mode], peak)
                agreement[mode] += differing(f"{prefix}_VM50Q" if mode == "VM50Q_gate" else base, seq, masks)
            print(dataset, seq["seq_tag"], {m: summary(rows[m], peaks[m])["ms_mean"] for m in MODES},
                  {m: agreement[m].tolist() for m in MODES}, flush=True)
        report[dataset] = {m: {**summary(rows[m], peaks[m]), "masks_compared_and_different": agreement[m].tolist()} for m in MODES}
        json.dump(report, open(out, "w"), indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    torch.manual_seed(1)
    main()
