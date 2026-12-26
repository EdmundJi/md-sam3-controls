"""Prior baseline for direction 2: with no look at the frame, withdraw every track of a class whose tracks were absent
from the ground truth on more than half of their frames in the other videos (leave-one-video-out), then re-render
from the per-class masks as absent_gate.py does. Writes <prefix>_P1Prior.
usage: python prior_drop.py ev17train|cholecdev|sardev
"""
import json
import sys
from pathlib import Path

import absent_gate as G
import assign_p1 as A
from multimetric_offline import sequence_index

G.withdrawn = lambda track, gate, key: track["c"] in gate


def absence_rates(seqs):
    counts = {}
    for s in seqs:
        for f in s["frames"]:
            for t in f["regions"]:
                n, a = counts.get(t["c"], (0, 0))
                counts[t["c"]] = (n + 1, a + t["absent"])
    return {c: a / n for c, (n, a) in counts.items()}


def main():
    dataset = sys.argv[1]
    root, probe, feat_run, base_run, prefix = G.SETS[dataset]
    seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
    for s in seqs:
        G.attach_tracks(s, dataset, root, feat_run, base_run)
    chosen = {}
    for outer in sorted({s["video"] for s in seqs}):
        rates = absence_rates([s for s in seqs if s["video"] != outer])
        drop = {c for c, r in rates.items() if r > 0.5}
        for s in seqs:
            if s["video"] == outer:
                s["gate"] = drop
        chosen[outer] = sorted(drop)
        print(outer, chosen[outer], flush=True)
    G.write(seqs, base_run, f"{prefix}_P1Prior")
    Path(f"/workspace/sprint2/prior_drop_{dataset}.json").write_text(json.dumps({"chosen": chosen}, indent=1))


if __name__ == "__main__":
    main()
