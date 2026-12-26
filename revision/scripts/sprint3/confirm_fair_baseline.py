"""Batch 29 (docs/council_20261218/sprint3_lines.md): SAM3 and SAM3 + output gate on a finished confirmation set, with overlaps given to the most confident class instead of the highest class number.
Nothing is fitted: tracks, class heads and the gate chosen at test time are read back, and the published masks of both runs must be reproduced pixel by pixel first.
usage: python confirm_fair_baseline.py graspdry|ct20dry|grasptest|ct20test GATE_LOG     (GATE_LOG: output of "confirm_grasp.py gate SET P1cm"; test sets need their locked preregistration; env EVAL_WORKERS; writes controls/fair_baseline_<SET>.json)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
import confirm_grasp as C
import presence_ba as P
from export_heads import score_with_saved_heads
from gate_curve import CONTROLS
from gate_then_fuse import fuse_frame, logged_candidates
from multimetric_offline import METRICS, evaluate_runs, paired_difference, resampling_weights, sequence_index, source_video


def by_class_number(s, f, hidden):
    label = np.zeros(s["mask_shape"], np.uint8)
    for c, (bits, _) in sorted(s["candidates"][f["fid"]].items()):
        if c not in hidden:
            label[G.unpack(bits, *s["mask_shape"])] = c
    return label


def render(task):
    dataset, tag, gate, base, gated = task
    root, _, feat_run, _, _ = G.SETS[dataset]
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    s = C.unseen_sequence(dataset, feat_run, tag, frame_ids, load_gt, H, W)
    G.attach_tracks(s, dataset, root, feat_run, base)
    G2.attach_scores(s, C.object_logs(base))
    score_with_saved_heads(np.load(C.heads_file(dataset)), s, "final")
    s["candidates"] = logged_candidates(base, s)
    for run in (base, gated):
        (A.R / f"{run}_Fused" / "preds" / tag).mkdir(parents=True, exist_ok=True)
    for f in s["frames"]:
        withdrawn = {t["c"] for t in f["regions"] if G2.withdrawn(t, gate, "final")}
        for run, hidden in ((base, set()), (gated, withdrawn)):
            name = f"preds/{tag}/{f['fid']:05d}.png"
            published = cv2.imread(str(A.R / run / name), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(published, by_class_number(s, f, hidden)), (run, name)
            cv2.imwrite(str(A.R / f"{run}_Fused" / name), fuse_frame(s, f, hidden))
    return len(s["frames"])


def main():
    dataset, gate_log = sys.argv[1:]
    root, *_, prefix = G.SETS[dataset]
    index = sequence_index(dataset, root)
    C.require_complete(dataset, index)
    tags, videos = list(index), sorted({source_video(dataset, t) for t in index})
    gate = json.loads(Path(gate_log).read_text().strip().splitlines()[-1])["gate"]
    base, gated = f"{prefix}_P1cm", f"{prefix}_P1cm_Gate3c8h"
    runs = (base, gated, f"{base}_Fused", f"{gated}_Fused")
    with Pool(C.WORKERS) as pool:
        frames = sum(pool.imap(render, [(dataset, t, gate, base, gated) for t in tags]))
        rows = {r: P.rows_of(dataset, root, r, tags, pool) for r in runs}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in runs}, pool)
    assert all(set(rs) == set(rows[base]) for rs in rows.values()), "runs cover different frames"
    assert not any(s.missing_predictions for t in tables.values() for s in t.values())
    classes = P.eligible(rows[base])
    per_video = {r: np.array([[P.tally_of(rs, classes, lambda t, v=v: int(source_video(dataset, t) == v))[c]
                               for c in classes] for v in videos], float) for r, rs in rows.items()}
    weights, column = resampling_weights(len(videos), 10000, 0), METRICS.index("challenge_iou")
    report = {"gate": gate, "frames_reproduced": frames, "runs": {}, "gains": {}}
    for r in runs:
        report["runs"][r] = {"ba": round(P.ba_of(per_video[r].sum(0)), 4), "fwr": round(P.false_withdrawal(rows[base], rows[r]), 4),
                             "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in tags]))), 2)}
    for main_run, other in ((f"{gated}_Fused", f"{base}_Fused"), (f"{base}_Fused", base), (gated, base)):
        ba = C.compare(per_video, main_run, other)
        point, draws = paired_difference(tables[main_run], tables[other], dataset, weights, videos)
        report["gains"][f"{main_run} - {other}"] = {
            "ba": round(ba["gain"], 4), "ba_ci95": np.round(ba["ci95"], 4).tolist(), "ba_positive": f"{ba['positive']}/{len(videos)}",
            "challenge_iou": round(float(point[column]), 2), "challenge_ci95": np.percentile(draws[:, column], [2.5, 97.5]).round(2).tolist()}
    (CONTROLS / f"fair_baseline_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
