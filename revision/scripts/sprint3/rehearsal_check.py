"""The rehearsal treats CASE021 as the test set with the other seven training surgeries, which is exactly the CASE021
fold of the development runs, so every prediction of the confirmation code must equal the development one.
usage: python rehearsal_check.py [GRASP|CT20]
       python rehearsal_check.py CIS|CAT       (VID23 or CASE5057 after confirm_january.py verdict and training)
The development heads of CIS and CAT start from an unseeded random layer and the confirmation from seed 0, so the development fold is
refitted here from seed 0: its weights must equal the confirmation's bit for bit, and so must its masks.
"""
import json
import sys

import cv2
import numpy as np

import torch

import absent_gate as G
import absent_gate2 as G2
import assign_p1 as A
import confirm_grasp as C
from assign_p1 import R
from confirm_january import head_arrays, hidden_by, write_arm
from export_heads import score_with_saved_heads
from gate_curve import CONTROLS
from gate_then_fuse import logged_candidates
from multimetric_offline import sequence_index

RUNS = ("P1cm", "P1Q50cm", "VM50", "VM50Q", "VM50_Gate3c8h", "P1cm_Gate3c8h", "P1Q50cm_Gate3c8h", "VM50Q_Gate3c8h", "P1cm_ObjGate3c8", "P1cm_Prior",
        "P1cm_DetGate3c8", "P1Q50cm_ObjGate3c8", "P1Q50cm_Prior")
JANUARY_RUNS = {"P1cm": "P1cm", "P1cm_Fused": "P1cm_Fused", "P1cm_Gate3c8h": "P1cm_SeededFold", "P1cm_Gate3c8h_Fused": "P1cm_SeededFold_Fused"}
HELD = {"CIS": "VID23", "CAT": "CASE5057"}


def refit_fold(prefix, gate):
    dataset, base = f"{prefix.lower()}train", f"{prefix}tr_P1cm"
    root, probe, feat_run, base_run, _ = G.SETS[dataset]
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    base_xy, held = A.training_set(seqs, {HELD[prefix]}), [s for s in seqs if s["video"] == HELD[prefix]]
    torch.manual_seed(0)
    heads = {k: v for s in held for k, v in head_arrays(base_xy, s, 1 + max(c for s in seqs for c in s["first"])).items()}
    for s in held:
        G.attach_tracks(s, dataset, root, feat_run, base)
        G2.attach_scores(s, C.object_logs(base))
        s["candidates"], s["gate"] = logged_candidates(base, s), gate
        score_with_saved_heads(heads, s, "final")
        write_arm(f"{base}_SeededFold_Fused", s, hidden_by(gate))
    G.write(held, base, f"{base}_SeededFold")
    confirmed = np.load(C.heads_file(f"{prefix.lower()}dry"))
    return set(heads) == set(confirmed.files) and all(np.array_equal(heads[k], confirmed[k]) for k in heads)


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else "GRASP"
    failed, runs = False, {run: run for run in RUNS}
    if prefix in HELD:
        runs = JANUARY_RUNS
        report = lambda name: json.loads((CONTROLS / f"january_{prefix.lower()}{name}.json").read_text())
        gate, chosen = report("dry")["gate"], report("train")["gates"][HELD[prefix]]
        same_heads = refit_fold(prefix, chosen)
        print("gate", gate, "development fold", chosen, "weights identical", same_heads)
        failed = gate != chosen or not same_heads
    for run, development in runs.items():
        new, old = R / f"{prefix}dry_{run}" / "preds", R / f"{prefix}tr_{development}" / "preds"
        files = sorted(p.relative_to(new) for p in new.rglob("*.png"))
        different = [str(f) for f in files if not np.array_equal(cv2.imread(str(new / f), 0), cv2.imread(str(old / f), 0))]
        failed |= bool(different) or not files
        print(run, "frames", len(files), "different", len(different), different[:3])
    print("REHEARSAL", "FAILED" if failed else "IDENTICAL")
    sys.exit(failed)


if __name__ == "__main__":
    main()
