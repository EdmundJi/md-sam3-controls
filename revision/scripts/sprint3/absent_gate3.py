"""Exploratory (development sets only): Gate2 with a safety-weighted choice of (h, o).
Inner objective per held-out video: +1 per withdrawn track whose class is absent, -WRONG_COST per withdrawn track
that was correct (IoU >= 0.5). A candidate gate is eligible only if its objective is positive on at least
MIN_VIDEOS inner held-out videos; among eligible gates the summed objective decides, and with none eligible nothing
is withdrawn. Writes <prefix>_P1Gate3.
usage: python absent_gate3.py ev17train|cholecdev|sardev [BASE_RUN]
(G3_COST overrides WRONG_COST and is added to the run name; BASE_RUN replaces the set's P1 run, written as
<BASE_RUN>_Gate3. G3_SHARED_HEAD=1 trains the head on the detector false alarms left by the set's P1 run for every
BASE_RUN, applies the weights saved by export_heads.py, and adds "h" to the run name. G3_GATES=<report.json> takes the
gates chosen in an earlier run instead of choosing them again.)
"""
import json
import os
import sys
from pathlib import Path

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
import numpy as np
from export_heads import score_with_saved_heads
from multimetric_offline import sequence_index

WRONG_COST = float(os.environ.get("G3_COST", 3))
MIN_VIDEOS = 2
NO_GATE = (0.0, None)
SHARED_HEAD = os.environ.get("G3_SHARED_HEAD") == "1"


def safety_objective(seqs, gate, key):
    return sum((1 if t["absent"] else -WRONG_COST if t["correct"] else 0)
               for s in seqs for f in s["frames"] for t in f["regions"] if G2.withdrawn(t, gate, key))


def choose_gate(seqs, outer, n_classes):
    per_video = {}
    for v in sorted({s["video"] for s in seqs} - {outer}):
        base_xy = A.training_set(seqs, {outer, v})
        held = [s for s in seqs if s["video"] == v]
        for s in held:
            A.score_sequence(base_xy, s, n_classes, "inner")
        per_video[v] = {g: safety_objective(held, g, "inner") for g in G.GATES}
    eligible = [g for g in G.GATES if sum(per_video[v][g] > 0 for v in per_video) >= MIN_VIDEOS]
    if not eligible:
        return NO_GATE
    return max(eligible, key=lambda g: sum(per_video[v][g] for v in per_video))


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = G.SETS[dataset]
    out_run = f"{prefix}_P1Gate3"
    if len(sys.argv) > 2:
        base_run = sys.argv[2]
        out_run = f"{base_run}_Gate3"
    if "G3_COST" in os.environ:
        out_run += f"c{os.environ['G3_COST']}"
    if SHARED_HEAD:
        out_run += "h"
    logs = json.load(open(A.R / base_run / "object_logs.json"))
    head_run = G.SETS[dataset][3] if SHARED_HEAD else base_run
    seqs = [A.load_sequence(dataset, root, probe, feat_run, head_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    for s in seqs:
        G.attach_tracks(s, dataset, root, feat_run, base_run)
        G2.attach_scores(s, logs)
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    heads = np.load(f"/workspace/sprint2/heads_{dataset}.npz") if SHARED_HEAD else None
    earlier = json.load(open(os.environ["G3_GATES"]))["chosen"] if "G3_GATES" in os.environ else None
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        gate = tuple(earlier[outer]) if earlier else choose_gate(seqs, outer, n_classes)
        base_xy = None if SHARED_HEAD else A.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                if SHARED_HEAD:
                    score_with_saved_heads(heads, s, "final")
                else:
                    A.score_sequence(base_xy, s, n_classes, "final")
                s["gate"] = gate
        chosen[outer] = gate
        print(outer, gate, flush=True)
    G.write(seqs, base_run, out_run)
    tracks = [t for s in seqs for f in s["frames"] for t in f["regions"] if G2.withdrawn(t, s["gate"], "final")]
    report = {"chosen": chosen, "withdrawn": len(tracks), "withdrawn_absent": sum(t["absent"] for t in tracks),
              "withdrawn_correct": sum(t["correct"] for t in tracks),
              "absent_tracks": sum(t["absent"] for s in seqs for f in s["frames"] for t in f["regions"])}
    Path(f"/workspace/sprint2/{out_run}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
