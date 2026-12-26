"""Preregistered gate confirmation (docs/council_20261218/prereg_gate.md). On the development set: one global
Gate2 (h, o), one global object-score threshold o and the class prior, all from the count objective of
absent_gate.py, and the class head trained on every development video. On the test set they are applied unchanged;
the head is refitted causally at each first appearance. Writes <prefix>_P1Gate2c, _P1ObjGatec and _P1Priorc.
usage: python gate_confirm.py ev17|cholec|sartest
"""
import json
import sys
from pathlib import Path

import torch

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
from multimetric_offline import sequence_index
from prior_drop import absence_rates

TESTS = {"ev17": ("ev17train", "/workspace/data/endovis_2017", "PROBE_ev17test", "TESTev17_keepFeat", "TESTev17_P1cm", "TESTev17"),
         "cholec": ("cholecdev", "/workspace/data/CholecSeg8k", "PROBE_cholectest", "TESTcholecL_keepFeat", "TESTcholecL_P1cm", "TESTcholecL"),
         "sartest": ("sardev", "/workspace/data/SAR-RARP50", "PROBE_sartest", "TESTsar_keepFeat", "TESTsar_P1cm", "TESTsar")}
OBJ = (None, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
GATE2 = G2.withdrawn


def load(dataset, root, probe, feat_run, base_run):
    logs = json.load(open(A.R / base_run / "object_logs.json"))
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    for s in seqs:
        G.attach_tracks(s, dataset, root, feat_run, base_run)
        G2.attach_scores(s, logs)
    return seqs


def obj_withdrawn(track, o, key):
    return o is not None and track["obj"] < o


def prior_withdrawn(track, drop, key):
    return track["c"] in drop


def count(seqs, rule, gate):
    return sum((1 if t["absent"] else -1 if t["correct"] else 0)
               for s in seqs for f in s["frames"] for t in f["regions"] if rule(t, gate, None))


def write_arm(test, rule, gate, base_run, out_run):
    G.withdrawn = rule
    for s in test:
        s["gate"] = gate
    G.write(test, base_run, out_run)
    out = [t for s in test for f in s["frames"] for t in f["regions"] if rule(t, gate, "final")]
    return {"gate": gate, "withdrawn": len(out), "withdrawn_absent": sum(t["absent"] for t in out),
            "withdrawn_correct": sum(t["correct"] for t in out)}


def main():
    name = sys.argv[1]
    torch.manual_seed(0)
    dev_name, root, probe, feat_run, base_run, prefix = TESTS[name]
    _, dev_probe, dev_feat, dev_base, _ = G.SETS[dev_name]
    dev = load(dev_name, root, dev_probe, dev_feat, dev_base)
    test = load(name, root, probe, feat_run, base_run)
    n_classes = 1 + max(c for s in dev + test for c in s["first"])

    G.withdrawn = GATE2
    gate2 = G.choose_gate(dev, None, n_classes)
    o = max(OBJ, key=lambda v: count(dev, obj_withdrawn, v))
    drop = sorted(c for c, r in absence_rates(dev).items() if r > 0.5)

    base_xy = A.training_set(dev, set())
    for s in test:
        A.score_sequence(base_xy, s, n_classes, "final")
    report = {"Gate2c": write_arm(test, GATE2, gate2, base_run, f"{prefix}_P1Gate2c"),
              "ObjGatec": write_arm(test, obj_withdrawn, o, base_run, f"{prefix}_P1ObjGatec"),
              "Priorc": write_arm(test, prior_withdrawn, drop, base_run, f"{prefix}_P1Priorc")}
    Path(f"/workspace/sprint2/gate_confirm_{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
