"""Independent reading of the partner's memory rules against its own SAM3 arm, without any gate: BA, false withdrawal of
SAM3's correct object-frames, visible errors, and the per-video paired bootstrap of BA (2000 reps, seed 0).
usage: python partner_check.py DATASET ARM ...     (first ARM is the baseline; writes controls/partner_check_<DATASET>.json)
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import absent_gate as G
import gate_controls as C
import presence_ba as P
from gate_partner import FOLDERS
from multimetric_offline import sequence_index, source_video


def main():
    dataset, *arms = sys.argv[1:]
    os.environ["SEQ_EVERY"] = str(FOLDERS[dataset][1])
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][-1]
    tags = list(sequence_index(dataset, root))
    with Pool(int(os.environ.get("EVAL_WORKERS", 3))) as pool:
        rows = {a: P.rows_of(dataset, root, f"{prefix}_PARTNER-{a}", tags, pool) for a in arms}
    base, classes = rows[arms[0]], P.eligible(rows[arms[0]])
    videos = sorted({source_video(dataset, t) for t in tags})
    per_video = {a: np.array([[P.tally_of(r, classes, lambda t, v=v: int(source_video(dataset, t) == v))[c] for c in classes]
                              for v in videos], float) for a, r in rows.items()}
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.choice(len(videos), len(videos)), minlength=len(videos)) for _ in range(P.REPS)]
    report = {"videos": len(videos), "classes": classes}
    for a, r in rows.items():
        report[a] = {"ba": P.mean_ba(P.tally_of(r, classes)), "fwr_vs_first": P.false_withdrawal(base, r),
                     "visible_errors": sum(x[3] and x[5] for x in r.values()), "false_presence": sum(x[3] and not x[5] for x in r.values())}
        for b in arms[:arms.index(a)]:
            d = [P.ba_of(np.tensordot(w, per_video[a], 1)) - P.ba_of(np.tensordot(w, per_video[b], 1)) for w in draws]
            report[a][f"minus_{b}"] = [report[a]["ba"] - report[b]["ba"], *np.nanpercentile(d, [2.5, 97.5])]
    (C.OUT / f"partner_check_{dataset}.json").write_text(json.dumps(report, indent=1, default=float))
    print("CHECK", dataset, json.dumps(report, default=lambda v: float(v)), flush=True)


if __name__ == "__main__":
    main()
