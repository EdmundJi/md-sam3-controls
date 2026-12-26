"""Family 2 of prereg_grasp_snapshot_2108.md and prereg_ct20.md: PODS-abs0 against SAM3, both tracked by the second
engine, read once with the functions of confirm_grasp.py. The descriptive comparison with Q50 crosses engines.
usage: python confirm_family2.py grasptest|ct20test|ct20dry      (test sets need their locked preregistration)
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import absent_gate as G
import confirm_grasp as C
import presence_ba as P
from multimetric_offline import evaluate_runs, sequence_index, source_video

MIN_GAIN = 0.03


def main():
    dataset = sys.argv[1]
    root, *_, prefix = G.SETS[dataset]
    baseline, rule, q50 = f"{prefix}_AGYsam3", f"{prefix}_AGYabs0", f"{prefix}_P1Q50cm"
    index = sequence_index(dataset, root)
    C.require_complete(dataset, index)
    tags = list(index)
    videos = sorted({source_video(dataset, t) for t in tags})
    with Pool(C.WORKERS) as pool:
        rows = {r: P.rows_of(dataset, root, r, tags, pool) for r in (baseline, rule, q50)}
        tables = evaluate_runs(dataset, root, {r: C.R / r for r in (baseline, rule)}, pool)
    assert all(set(rs) == set(rows[baseline]) for rs in rows.values()), "runs cover different frames"
    assert all(set(t) == set(tags) and not any(s.missing_predictions for s in t.values()) for t in tables.values())
    iou = {r: 100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in tags]))) for r in tables}
    classes = P.eligible(rows[baseline])
    per_video = {r: np.array([[P.tally_of(rs, classes, lambda t, v=v: int(source_video(dataset, t) == v))[c]
                               for c in classes] for v in videos], float) for r, rs in rows.items()}
    test, fwr = C.compare(per_video, rule, baseline), P.false_withdrawal(rows[baseline], rows[rule])
    conditions = {"gain": test["gain"] >= MIN_GAIN - C.ROUNDING, "interval": test["ci95"][0] > 0,
                  "direction": test["positive"] >= C.MIN_POSITIVE, "false_withdrawal": fwr <= C.MAX_FWR + C.ROUNDING,
                  "challenge_iou": iou[rule] >= iou[baseline] - C.MAX_IOU_LOSS - C.ROUNDING}
    print(json.dumps({"videos": videos, "ba": {r: P.ba_of(v.sum(0)) for r, v in per_video.items()}, "test": test, "fwr": fwr,
                      "challenge_iou": iou, "conditions": conditions, "passed": all(conditions.values()),
                      "descriptive_minus_q50": C.compare(per_video, rule, q50)}, indent=1))


if __name__ == "__main__":
    main()
