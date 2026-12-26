"""Batch 19: the P1 gate deciding on scores averaged over the class's drawn frames of the last WINDOW seconds.
usage: python smooth_gate.py sardev | whole
"""
import json
import sys
from multiprocessing import Pool

import cv2
import numpy as np

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
import gate_controls as C
import init_prompts as I
import presence_ba as P
import whole_surgery as W
from event_readings import FPS, events, tracks_of
from export_heads import score_with_saved_heads
from init_eval import saved_gates
from multimetric_offline import sequence_index, source_video

WINDOW = 5.0
WHOLE_RUN = f"{W.PREFIX}_WHOLE-P1"


def causal_means(seconds, values):
    seconds, values = np.asarray(seconds, float), np.asarray(values, float)
    return [float(values[:i + 1][seconds[:i + 1] > now - WINDOW].mean()) for i, now in enumerate(seconds)]


def smooth_segment(tag):
    dataset, run = "sardev", "SARdev_P1_Igt"
    root, _, feat_run, _, prefix = G.SETS[dataset]
    frame_ids, load_gt, _, (H, W_) = sequence_index(dataset, root)[tag]
    first = {c: (li, None) for c, (li, _) in I.read_starts(dataset, tag, "gt").items()}
    frames = [dict(li=li, fid=int(fid), dets=[]) for li, fid in enumerate(frame_ids) if load_gt(fid) is not None]
    s = dict(tag=tag, video=source_video(dataset, tag), frames=frames, first=first, H=H, W=W_)
    G.attach_tracks(s, dataset, root, feat_run, run)
    G2.attach_scores(s, json.load(open(A.R / run / "object_logs.json")))
    score_with_saved_heads(np.load(I.ROOT / dataset / "heads_gt.npz"), s, "final")
    by_class = {}
    for f in frames:
        for t in f["regions"]:
            if t["final"] is not None:
                by_class.setdefault(t["c"], []).append((f["fid"] / FPS[dataset], t))
    for c, items in by_class.items():
        seconds = [sec for sec, _ in items]
        smoothed = zip(causal_means(seconds, [t["final"][c] for _, t in items]), causal_means(seconds, [t["obj"] for _, t in items]))
        for (_, t), (p, obj) in zip(items, list(smoothed)):
            t["final"], t["obj"] = {c: p}, obj
    s["gate"] = saved_gates(prefix, "P1")[s["video"]]
    G.write([s], run, f"{run}_SmoothGate")


def smooth_surgery(tag):
    logs = json.load(open(A.R / WHOLE_RUN / "logs" / f"{tag}.json"))["classes"]
    h, o = saved_gates(W.PREFIX, "P1")[source_video(W.DATASET, tag)]
    frame_ids = sequence_index(W.DATASET, W.ROOT)[tag][0]
    withdrawn = set()
    for c, v in logs.items():
        drawn = [(li, obj, p) for li, obj, p in v["log"] if p is not None]
        seconds = [int(frame_ids[li]) / W.FPS_ID for li, _, _ in drawn]
        probs, objs = causal_means(seconds, [p for *_, p in drawn]), causal_means(seconds, [obj for _, obj, _ in drawn])
        withdrawn |= {(int(c), int(frame_ids[li])) for (li, *_), p, obj in zip(drawn, probs, objs) if p < h or (o is not None and obj < o)}
    masks, (H, W_) = G.class_masks(WHOLE_RUN, tag)
    out = A.R / f"{WHOLE_RUN}_SmoothGate" / "preds" / tag
    out.mkdir(parents=True, exist_ok=True)
    for path in (A.R / WHOLE_RUN / "preds" / tag).glob("*.png"):
        fid, label = int(path.stem), np.zeros((H, W_), np.uint8)
        for c, bits in sorted(masks.get(fid, {}).items()):
            if (c, fid) not in withdrawn:
                label[G.unpack(bits, H, W_)] = c
        cv2.imwrite(str(out / path.name), label)


def main():
    assert causal_means([0, 1, 2, 9], [1, 0, 0.5, 0.2]) == [1.0, 0.5, 0.5, 0.2]
    which = sys.argv[1]
    if which == "whole":
        W.cut_surgeries(True)
    dataset, root, base, work = {"sardev": ("sardev", G.SETS["sardev"][0], "SARdev_P1_Igt", smooth_segment),
                                 "whole": (W.DATASET, W.ROOT, WHOLE_RUN, smooth_surgery)}[which]
    tags, report = list(sequence_index(dataset, root)), {}
    with Pool(6) as pool:
        pool.map(work, tags, chunksize=1)
        rows = {n: P.rows_of(dataset, root, n, tags, pool) for n in (base, f"{base}_Gate3c8h", f"{base}_SmoothGate")}
    classes = P.eligible(rows[base])
    for n, r in rows.items():
        report[n] = {"ba": round(P.mean_ba(P.tally_of(r, classes)), 4), "fwr": round(P.false_withdrawal(rows[base], r), 4),
                     **events(tracks_of(r, FPS[dataset]))}
        print(n, json.dumps(report[n]), flush=True)
    (C.OUT / f"smooth_{which}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
