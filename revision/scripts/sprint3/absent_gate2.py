"""Exploratory variant of absent_gate.py: a track is withdrawn when the head's probability of its class is below h
OR SAM3's own object-score logit for it is below o (the head catches tracks hijacked onto another instrument, the
object score catches tracks drawn on background). (h, o) is chosen by the same nested leave-one-video-out objective.
Needs the base run's object_logs.json (P1 runs log the per-class object-score logit). Writes <prefix>_P1Gate2.
usage: python absent_gate2.py ev17train|cholecdev|sardev [BASE_RUN]   (BASE_RUN is written as <BASE_RUN>_Gate2)
"""
import json
import sys
from pathlib import Path

import absent_gate as G
import assign_p1 as A
from multimetric_offline import sequence_index

G.GATES = tuple((h, o) for h in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9) for o in (None, 0.5, 1.0, 2.0, 3.0, 4.0))


def withdrawn(track, gate, key):
    h, o = gate
    probs = track[key]
    return probs is not None and (probs[track["c"]] < h or (o is not None and track["obj"] < o))


G.withdrawn = withdrawn


def attach_scores(s, logs):
    by_class = {int(c): dict(zip(l["frames"], l["obj_score_logits"])) for c, l in logs[s["tag"]].items()}
    for f in s["frames"]:
        for t in f["regions"]:
            t["obj"] = by_class[t["c"]][f["li"]]


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = G.SETS[dataset]
    out_run = f"{prefix}_P1Gate2"
    if len(sys.argv) > 2:
        base_run = sys.argv[2]
        out_run = f"{base_run}_Gate2"
    logs = json.load(open(A.R / base_run / "object_logs.json"))
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    for s in seqs:
        G.attach_tracks(s, dataset, root, feat_run, base_run)
        attach_scores(s, logs)
    n_classes = 1 + max(c for s in seqs for c in s["first"])
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        gate = G.choose_gate(seqs, outer, n_classes)
        base_xy = A.training_set(seqs, {outer})
        for s in seqs:
            if s["video"] == outer:
                A.score_sequence(base_xy, s, n_classes, "final")
                s["gate"] = gate
        chosen[outer] = gate
        print(outer, gate, flush=True)
    G.write(seqs, base_run, out_run)
    tracks = [t for s in seqs for f in s["frames"] for t in f["regions"] if withdrawn(t, s["gate"], "final")]
    report = {"chosen": chosen, "withdrawn": len(tracks), "withdrawn_absent": sum(t["absent"] for t in tracks),
              "withdrawn_correct": sum(t["correct"] for t in tracks),
              "absent_tracks": sum(t["absent"] for s in seqs for f in s["frames"] for t in f["regions"])}
    Path(f"/workspace/sprint2/{out_run}.json" if len(sys.argv) > 2 else f"/workspace/sprint2/absent_gate2_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
