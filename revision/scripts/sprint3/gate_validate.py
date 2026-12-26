"""Validation reading of docs/council_20261218/dev_explore_absent.md section 3: the frozen absent_gate2.py rule with the
head trained on the whole SAR labelled pool and one global (h, o) chosen there by leave-one-video-out, applied to the
cached tracks of the 34 other SAR train video files (track_cache.py). Writes SARexp_P1Gate2.
usage: python gate_validate.py CACHE_DIR
"""
import json
import pickle
import sys
from pathlib import Path

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
from multimetric_offline import sequence_index

POOL = "sardev"
P1_RUN = "SARtrain_P1cm"


def load_pool():
    root, probe, feat_run, base_run, _ = G.SETS[POOL]
    logs = json.load(open(A.R / base_run / "object_logs.json"))
    seqs = [A.load_sequence(POOL, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(POOL, root).items()]
    for s in seqs:
        G.attach_tracks(s, POOL, root, feat_run, base_run)
        G2.attach_scores(s, logs)
    return seqs


def main():
    pool = load_pool()
    held = [pickle.load(open(p, "rb")) for p in sorted(Path(sys.argv[1]).glob("*.pkl"))]
    n_classes = 1 + max(c for s in pool + held for c in s["first"])
    gate = G.choose_gate(pool, None, n_classes)
    base_xy = A.training_set(pool, set())
    for s in held:
        s["masks"], s["mask_shape"] = G.class_masks(P1_RUN, s["tag"])
        A.score_sequence(base_xy, s, n_classes, "final")
        s["gate"] = gate
    G.write(held, P1_RUN, "SARexp_P1Gate2")
    tracks = [t for s in held for f in s["frames"] for t in f["regions"]]
    out = [t for t in tracks if G2.withdrawn(t, gate, "final")]
    report = {"gate": gate, "sequences": len(held), "tracks": len(tracks), "withdrawn": len(out),
              "withdrawn_absent": sum(t["absent"] for t in out), "withdrawn_correct": sum(t["correct"] for t in out),
              "absent_tracks": sum(t["absent"] for t in tracks)}
    Path("/workspace/sprint2/gate_validate.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
