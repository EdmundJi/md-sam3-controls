"""CholecInstanceSeg surgeries tracked from the first to the last second with one prompt per class (descriptive arm of prereg_january.md),
with the tracker of whole_surgery.py, the heads of all training surgeries and the gate chosen for the verdict.
usage: python whole_january.py track cisdry|cistest       (GPU; writes <PREFIX>_WHOLE and its fused renderings)
       python whole_january.py score cisdry|cistest       (CPU; writes controls/january_<SET>_whole.json)
"""
import json
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import torch

import absent_gate as G
import assign_p1 as A
import confirm_grasp as C
import presence_ba as P
import whole_surgery as W
from confirm_january import CONTROLS, fix_class_count
from export_heads import CausalHead, causal_heads
from gate_then_fuse import fuse_frame
from multimetric_offline import evaluate_runs, sequence_index, source_video


def track(dataset):
    fix_class_count(dataset)
    train = C.training_sequences(dataset)
    base_xy, n_classes = A.training_set(train, set()), C.class_count(train)

    def heads(V, seq, first, shared):
        described = {c: (li, A.pooled(V.FrameMaps(W.at(shared, li))[li], mask.astype(bool))) for c, (li, mask) in first.items()}
        starts, fitted = causal_heads(base_xy, described, n_classes)
        return CausalHead({"s_start": np.array(starts), **{f"s_{k}": np.stack(v) for k, v in zip(("w", "b", "seen"), zip(*fitted))}}, "s")

    W.fitted_heads = heads
    run = f"{G.SETS[dataset][4]}_WHOLE"
    h, o = json.loads((CONTROLS / f"january_{dataset}.json").read_text())["gate"]
    V, inferencer = W.open_tracker()
    W.cut_surgeries(True)
    for seq in W.E.cholecinstance_sequences(G.SETS[dataset][0], "test" if dataset.endswith("test") else "dry"):
        by_arm, size, peak = W.track(V, inferencer, seq, ["P1"])
        tracks = by_arm["P1"]
        logs = {t.cls: {li: (obj, p) for li, obj, p in t.log} for t in tracks}
        s = {"mask_shape": size, "candidates": {}}
        for li, fid in enumerate(seq["frame_ids"]):
            shown = {t.cls: t for t in tracks if li in t.masks}
            if not shown and seq["gt"](fid, *size) is None:
                continue
            s["candidates"][fid] = {c: (np.packbits(t.masks[li]), 1.0 if li == t.start else 2 / (1 + np.exp(-logs[c][li][0])) - 1) for c, t in shown.items()}
            hidden = {c for c in shown if logs[c][li][1] is not None and (logs[c][li][1] < h or (o is not None and logs[c][li][0] < o))}
            for name, drop in ((f"{run}_Fused", set()), (f"{run}_Gate_Fused", hidden)):
                folder = A.R / name / "preds" / seq["seq_tag"]
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f"{fid:05d}.png"), fuse_frame(s, {"fid": fid}, drop))
            del s["candidates"][fid]
        print(seq["seq_tag"], "peak GiB", round(peak, 1), flush=True)
    print("TRACKED", dataset, flush=True)


def frames_without_instruments(dataset, root, tags):
    empty = set()
    for tag in tags:
        frame_ids, load_gt, *_ = sequence_index(dataset, root)[tag]
        for fid in frame_ids:
            gt = load_gt(fid)
            if gt is not None and not gt.any():
                empty.add((tag, int(fid)))
    return empty


def score(dataset):
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][4]
    W.cut_surgeries(True)
    W.FPS_ID = 1
    tags, runs = list(sequence_index(dataset, root)), [f"{prefix}_WHOLE_Fused", f"{prefix}_WHOLE_Gate_Fused"]
    empty = frames_without_instruments(dataset, root, tags)
    with Pool(len(tags)) as pool:
        rows = {r: P.rows_of(dataset, root, r, tags, pool) for r in runs}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in runs}, pool)
    classes, report = P.eligible(rows[runs[0]]), {"empty_frames": len(empty)}
    for r in runs:
        shown_on_empty = {(k[0], k[1]) for k, v in rows[r].items() if (k[0], k[1]) in empty and v[4]}
        by_video = {(source_video(dataset, t), fid, c): (source_video(dataset, t), *v[1:]) for (t, fid, c), v in rows[r].items()}
        report[r] = {"ba": P.mean_ba(P.tally_of(rows[r], classes)), "fwr": P.false_withdrawal(rows[runs[0]], rows[r]),
                     "challenge_iou": 100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in tags]))),
                     "longest_false_presence_s": W.longest_false_run(by_video), "empty_frames_with_a_mask": len(shown_on_empty)}
    (CONTROLS / f"january_{dataset}_whole.json").write_text(json.dumps(report, indent=1))
    print("WHOLE_SCORED", dataset, flush=True)


if __name__ == "__main__":
    torch.manual_seed(1)
    {"track": track, "score": score}[sys.argv[1]](sys.argv[2])
