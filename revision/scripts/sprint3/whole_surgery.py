"""Batch 17: CholecTrack20 training surgeries tracked from start to end with one prompt per class and surgery.
usage: python whole_surgery.py base                          pooled head-training samples per surgery (CPU)
       python whole_surgery.py check TAG                     one 600-frame segment against the saved offline runs
       python whole_surgery.py track VIDEO [VIDEO ...]       writes CT20tr_WHOLE-<ARM> (class masks, logs, predictions)
       python whole_surgery.py score                         gate, then readings against the segmented runs (CPU)
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

import absent_gate as G
import assign_p1 as A
import gate_controls as C
import presence_ba as P
import src.data.extra_datasets as E
from export_heads import causal_heads
from init_eval import saved_gates
from multimetric_offline import evaluate_runs, sequence_index, source_video

DATASET = "ct20train"
ROOT, PROBE, FEATURES, BASE_RUN, PREFIX = G.SETS[DATASET]
SAMPLES = Path("/workspace/initexp/whole")
ARMS = {"P1": f"{PREFIX}_P1cm", "VM50Q": f"{PREFIX}_VM50Q"}
KEEP, CHUNK, LEVEL = 40, 200, 0.5
WHOLE = 10 ** 9
BIN_SECONDS, FPS_ID = 600, 25


def load_segment(tag):
    fids, gt, _, (H, W) = sequence_index(DATASET, ROOT)[tag]
    s = A.load_sequence(DATASET, ROOT, PROBE, FEATURES, BASE_RUN, tag, fids, gt, H, W)
    x, y = A.training_set([s], set())
    return s["video"], x, y, max(s["first"], default=0)


def write_base():
    SAMPLES.mkdir(exist_ok=True)
    with Pool(8) as pool:
        found = pool.map(load_segment, list(sequence_index(DATASET, ROOT)), chunksize=1)
    np.savez(SAMPLES / "samples.npz", n_classes=1 + max(f[3] for f in found), video=np.array([f[0] for f in found for _ in f[2]]),
             x=np.array([d for f in found for d in f[1]]), y=np.array([c for f in found for c in f[2]]))


class LazyImages:
    def __init__(self, V, predictor, files):
        self.load, self.files, self.start, self.part = lambda f: V.load_video(predictor, f), files, None, None

    def __getitem__(self, li):
        start = li // CHUNK * CHUNK
        if start != self.start:
            self.part = None
            self.part, self.start = self.load(self.files[start:start + CHUNK]), start
        return self.part["images"][li - start]


class Track:
    """One class under one arm; memory entries that SAM3's filter can no longer reach are dropped."""

    def __init__(self, V, inferencer, size, n, shared, cls, start, mask, arm):
        self.V, self.inf, self.cls, self.arm, self.start = V, inferencer, cls, arm, start
        self.min_pixels, self.history, self.log, self.masks, self.reachable = A.MIN_SHARE * mask.size, [], [], {}, []
        predictor = inferencer.predictor
        self.state = predictor.init_state(video_height=size[0], video_width=size[1], num_frames=n, cached_features=shared)
        predictor.add_new_mask(self.state, start, cls, torch.from_numpy(mask.astype(bool)))
        self.steps = predictor.propagate_in_video(self.state, start_frame_idx=start, max_frame_num_to_track=n - 1 - start,
                                                  reverse=False, tqdm_disable=True, propagate_preflight=True)

    def step(self, maps, head, keep_mask):
        li, _, _, masks, scores = next(self.steps)
        mask, memory, inf = (masks[0, 0] > 0.0).cpu().numpy(), self.state["output_dict"]["non_cond_frame_outputs"], self.inf
        p = None
        if li != self.start:
            entry = memory.get(li)
            score = None if entry is None else inf._get_eff_score(entry)
            if self.arm == "VM50Q" and entry is not None:
                inf._qhist = self.history
                if inf._should_prune(score, inf.cfg.tau_rel, li):
                    self.V.forget(memory, li)
                self.history = inf._qhist
            if mask.sum() > self.min_pixels:
                desc = self.V.pooled(maps[li], mask)
                p = None if desc is None else float(head.probabilities(desc, li)[self.cls])
                if self.arm == "VM50Q" and p is not None and p < LEVEL:
                    self.V.forget(memory, li)
            if li in memory and score > inf.predictor.mf_threshold:
                self.reachable.append(li)
            self.drop_unreachable(memory, li)
        self.log.append((li, round(float(scores.flatten()[0]), 3), p))
        if keep_mask:
            self.masks[li] = mask

    def drop_unreachable(self, memory, li):
        self.reachable = self.reachable[-KEEP:]
        held = set(self.reachable)
        for old in [i for i in memory if i <= li - KEEP and i not in held]:
            memory.pop(old)
        for per_object in self.state["output_dict_per_obj"].values():
            outputs = per_object["non_cond_frame_outputs"]
            for old in [i for i in outputs if i not in memory and i < li]:
                outputs.pop(old)


def cut_surgeries(whole):
    E.GRASP_SEGMENT = WHOLE if whole else 600
    sequence_index.cache_clear()


def sequences(whole):
    cut_surgeries(whole)
    return E.cholectrack_sequences(ROOT, "train")


def open_tracker():
    import verified_memory as V
    cfg = V.MDSam3Config(dms=False, dm=True, dfs=False, prune_mode="quantile", prune_rate=0.5)
    return V, V.build_md_sam3(cfg, "/workspace/models/facebook/sam3/sam3.pt", "cuda")


def fitted_heads(V, seq, first, shared):
    from export_heads import CausalHead
    z = np.load(SAMPLES / "samples.npz")
    others = z["video"] != source_video(DATASET, seq["seq_tag"])
    described = {c: (li, A.pooled(V.FrameMaps(at(shared, li))[li], mask.astype(bool))) for c, (li, mask) in first.items()}
    starts, heads = causal_heads((list(z["x"][others]), list(z["y"][others])), described, int(z["n_classes"]))
    arrays = {f"{seq['seq_tag']}_{k}": np.stack(v) for k, v in zip(("w", "b", "seen"), zip(*heads))}
    return CausalHead({**arrays, f"{seq['seq_tag']}_start": np.array(starts)}, seq["seq_tag"])


def at(shared, li):
    shared.get(li)
    return shared


def track(V, inferencer, seq, arms, keep_all=False):
    from stream_timing import CurrentFrame
    predictor = inferencer.predictor
    inferencer.seq_tag = seq["seq_tag"]
    H, W = cv2.imread(seq["frame_files"][0]).shape[:2]
    first, n = V.first_appearances(seq, H, W), len(seq["frame_files"])
    shared, t0 = CurrentFrame(predictor, LazyImages(V, predictor, seq["frame_files"])), time.time()
    head = fitted_heads(V, seq, first, shared)
    annotated = {li for li, fid in enumerate(seq["frame_ids"]) if keep_all or li == 0 or seq["gt"](fid, H, W) is not None}
    predictor.frame_filter = V.held_only(predictor)
    tracks = []
    for li in range(n):
        at(shared, li)
        tracks += [Track(V, inferencer, (H, W), n, shared, c, li, mask, arm) for c, (start, mask) in sorted(first.items())
                   if start == li for arm in arms]
        maps = V.FrameMaps(shared)
        for t in tracks:
            t.step(maps, head, li in annotated)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"{seq['seq_tag']}: {n} frames, {len(first)} classes, {time.time() - t0:.0f}s, peak {peak:.1f} GiB", flush=True)
    return {a: [t for t in tracks if t.arm == a] for a in arms}, (H, W), peak


def check(tag):
    from stream_timing import differing
    V, inferencer = open_tracker()
    seq = next(s for s in sequences(False) if s["seq_tag"] == tag)
    by_arm, _, _ = track(V, inferencer, seq, ARMS, keep_all=True)
    for arm, tracks in by_arm.items():
        compared, different = differing(ARMS[arm], seq, {t.cls: t.masks for t in tracks})
        print("CHECK", tag, arm, "compared", int(compared), "different", int(different), flush=True)


def run(videos):
    V, inferencer = open_tracker()
    for seq in sequences(True):
        video = source_video(DATASET, seq["seq_tag"])
        if video not in videos:
            continue
        by_arm, size, peak = track(V, inferencer, seq, ARMS)
        for arm, tracks in by_arm.items():
            out = A.R / f"{PREFIX}_WHOLE-{arm}"
            V.save(out, seq, {t.cls: t.masks for t in tracks}, *size)
            (out / "logs").mkdir(exist_ok=True)
            (out / "logs" / f"{seq['seq_tag']}.json").write_text(json.dumps(
                {"peak_gib": peak, "classes": {t.cls: {"start": t.start, "log": t.log} for t in tracks}}))
    print("TRACKED", *videos, flush=True)


def write_gated(tag, arm):
    run_dir = A.R / f"{PREFIX}_WHOLE-{arm}"
    logs = json.load(open(run_dir / "logs" / f"{tag}.json"))["classes"]
    h, o = saved_gates(PREFIX, arm)[source_video(DATASET, tag)]
    withdrawn = {(int(c), li) for c, v in logs.items() for li, obj, p in v["log"] if p is not None and (p < h or (o is not None and obj < o))}
    frame_ids = sequence_index(DATASET, ROOT)[tag][0]
    at_fid = {int(fid): li for li, fid in enumerate(frame_ids)}
    masks, (H, W) = G.class_masks(f"{PREFIX}_WHOLE-{arm}", tag)
    out = A.R / f"{PREFIX}_WHOLE-{arm}_Gate3c8h" / "preds" / tag
    out.mkdir(parents=True, exist_ok=True)
    for path in (run_dir / "preds" / tag).glob("*.png"):
        label = np.zeros((H, W), np.uint8)
        for c, bits in sorted(masks.get(int(path.stem), {}).items()):
            if (c, at_fid[int(path.stem)]) not in withdrawn:
                label[G.unpack(bits, H, W)] = c
        cv2.imwrite(str(out / path.name), label)


def by_video(rows):
    return {(source_video(DATASET, t), fid, c): (source_video(DATASET, t), *r[1:]) for (t, fid, c), r in rows.items()}


def longest_false_run(rows):
    longest, current = 0, {}
    for (v, fid, c), r in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        start = current.get((v, c))
        if r[3] and not r[5]:
            current[v, c] = fid if start is None else start
            longest = max(longest, fid - current[v, c])
        else:
            current[v, c] = None
    return longest / FPS_ID


def score():
    names = {f"{a}{g}": (f"{PREFIX}_WHOLE-{a}{g}", ARMS[a] + g) for a in ARMS for g in ("", "_Gate3c8h")}
    cut_surgeries(False)
    with Pool(8) as pool:
        tags = list(sequence_index(DATASET, ROOT))
        segmented = {n: by_video(P.rows_of(DATASET, ROOT, seg, tags, pool)) for n, (_, seg) in names.items()}
        prompts_segmented = sum(k.endswith("_bits") for t in tags for k in np.load(A.R / ARMS["P1"] / "class_masks" / f"{t}.npz").files)
    cut_surgeries(True)
    with Pool(8) as pool:
        tags = list(sequence_index(DATASET, ROOT))
        pool.starmap(write_gated, [(t, a) for t in tags for a in ARMS], chunksize=1)
        whole = {n: by_video(P.rows_of(DATASET, ROOT, w, tags, pool)) for n, (w, _) in names.items()}
        tables = evaluate_runs(DATASET, ROOT, {n: A.R / w for n, (w, _) in names.items()}, pool)
    logs = {t: json.load(open(A.R / f"{PREFIX}_WHOLE-P1" / "logs" / f"{t}.json")) for t in tags}
    frame_ids = {source_video(DATASET, t): sequence_index(DATASET, ROOT)[t][0] for t in tags}
    prompted = {(source_video(DATASET, t), int(c)): frame_ids[source_video(DATASET, t)][v["start"]] for t in tags for c, v in logs[t]["classes"].items()}
    shared = set(whole["P1"]) & set(segmented["P1"])
    everywhere, both = P.eligible(whole["P1"]), P.eligible({k: whole["P1"][k] for k in shared})
    report = {"surgeries": len(tags), "prompts_whole": len(prompted), "prompts_segmented": prompts_segmented,
              "shared_object_frames": len(shared), "peak_gib": max(v["peak_gib"] for v in logs.values()), "runs": {}}
    for n in names:
        w, s = ({k: r[k] for k in shared} for r in (whole[n], segmented[n]))
        bins = {}
        for (v, fid, c), r in whole[n].items():
            b = bins.setdefault(int((fid - prompted[v, c]) / FPS_ID // BIN_SECONDS), {"present": 0, "absent": 0, "false_presence": 0, "visible_errors": 0})
            b["present" if r[5] else "absent"] += 1
            if r[3]:
                b["visible_errors" if r[5] else "false_presence"] += 1
        base = n.removesuffix("_Gate3c8h")
        report["runs"][n] = {
            "ba_all": P.mean_ba(P.tally_of(whole[n], everywhere)), "ba_shared": P.mean_ba(P.tally_of(w, both)),
            "ba_segmented_shared": P.mean_ba(P.tally_of(s, both)), "fwr_vs_P1": P.false_withdrawal(whole["P1"], whole[n]),
            "fwr_vs_ungated": P.false_withdrawal(whole[base], whole[n]),
            "challenge_iou": 100 * float(np.nanmean(np.concatenate([tables[n][t].challenge for t in tags]))),
            "longest_false_presence_s": longest_false_run(whole[n]), "by_minutes_since_prompt": {str(10 * k): bins[k] for k in sorted(bins)},
            "ba_by_surgery": {v: P.mean_ba(P.tally_of(whole[n], everywhere, lambda x, v=v: int(x == v))) for v in frame_ids}}
        print(n, json.dumps({k: round(v, 4) for k, v in report["runs"][n].items() if not isinstance(v, dict)}), flush=True)
    (C.OUT / "whole_surgery.json").write_text(json.dumps(report, indent=1, default=float))
    print("WHOLE", {k: v for k, v in report.items() if k != "runs"}, flush=True)


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    torch.manual_seed(1)
    {"base": write_base, "check": lambda: check(*args), "track": lambda: run(set(args)), "score": score}[step]()
