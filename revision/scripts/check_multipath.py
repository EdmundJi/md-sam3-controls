"""Check a shared-encoding multipath run against the separate runs of its paths.

usage: python scripts/check_multipath.py MULTI_RUN NAME=REF_RUN [NAME=REF_RUN ...]
  e.g. R/EV17_TwoPath-shared delall=R/EV17_C2_delall_sp Q50=R/EV17_Q50_sp
Per path: tested frames, deleted frames and logged scores must equal the reference
run's; the multipath run's saved predictions must equal, pixel for pixel, the
chosen path's reference predictions. Exit code 0 only if everything matches.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main(multi: str, refs: dict) -> int:
    multi = Path(multi)
    dec = json.load(open(multi / "retention_decisions.json"))["sequences"]
    sel = json.load(open(multi / "path_selections.json"))
    ref_dec = {n: json.load(open(Path(r) / "retention_decisions.json"))["sequences"] for n, r in refs.items()}
    bad = 0
    for tag, s in sel.items():
        for name in refs:
            d, r = dec[f"{tag}@{name}"], ref_dec[name][tag]
            same = (d["tested"] == r["tested"] and d["deleted"] == r["deleted"] and d["scores"] == r["scores"])
            if not same:
                n = min(len(d["scores"]), len(r["scores"]))
                first = next((i for i in range(n) if d["scores"][i] != r["scores"][i]), n)
                print(f"{tag} {name}: DECISIONS DIFFER (first score mismatch at entry {first})")
                bad += 1
        chosen = s["chosen"]
        pm, pr = multi / "preds" / tag, Path(refs[chosen]) / "preds" / tag
        files = sorted(p.name for p in pm.glob("*.png"))
        diff = sum(int(np.count_nonzero(cv2.imread(str(pm / f), cv2.IMREAD_UNCHANGED)
                                        != cv2.imread(str(pr / f), cv2.IMREAD_UNCHANGED))) for f in files)
        print(f"{tag}: chose {chosen}, {len(files)} frames, {diff} px differ from {refs[chosen]}")
        bad += diff > 0
    print("ALL IDENTICAL" if bad == 0 else f"{bad} MISMATCHES")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])))
