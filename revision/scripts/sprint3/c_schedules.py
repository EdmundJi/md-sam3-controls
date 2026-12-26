"""Preregistered P-C (20261218-2020_sam3seg prereg.md): correction schedules at equal human-seconds budgets.

Cost of correcting object c on frame f (seconds): FIND + EMPTY if c is absent there, else FIND + REDRAW per
ground-truth connected component. Per sequence, corrections are added in each strategy's order until the next one
would exceed the budget (no skipping ahead to cheaper ones, which would need the cost in advance). Strategies: uniform (evenly spaced frames, objects in turn), random (seeds 0-4), lowscore (lowest SAM3
object score first), frisk (highest leave-one-video-out risk of f_triage.py first); the two signal strategies keep
corrections of one object at least SPACING frames apart.
usage: python c_schedules.py dev_object_frames.csv f_triage_risk.csv OUT_DIR
Writes OUT_DIR/<dataset>/<strategy>_b<budget>_r<redraw>.json in the --corrections format plus seconds.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIND, EMPTY = 3.0, 2.0
REDRAWS = (5.0, 10.0, 20.0)
BUDGETS = (60, 120)
SPACING = 15


def cost(row, redraw):
    return FIND + (redraw * max(int(row.gt_components), 1) if row.present else EMPTY)


def fill(order, budget, redraw):
    chosen, spent = [], 0.0
    for row in order:
        c = cost(row, redraw)
        if spent + c > budget:
            break
        chosen.append(row)
        spent += c
    return chosen, spent


def spaced(rows, key, ascending):
    taken, out = {}, []
    for row in rows.sort_values(key, ascending=ascending).itertuples():
        if all(abs(row.t - t) >= SPACING for t in taken.get(row.cls, [])):
            taken.setdefault(row.cls, []).append(row.t)
            out.append(row)
    return out


def uniform_order(rows):
    frames = sorted(rows.t.unique())
    objects = sorted(rows.cls.unique())
    order, seen = [], set()
    for n in (2, 3, 4, 6, 8, 12, 16, 24, 32):
        for i, t in enumerate(np.linspace(frames[0], frames[-1], n + 2)[1:-1].round().astype(int)):
            c = objects[(len(order)) % len(objects)]
            if (t, c) not in seen:
                seen.add((t, c))
                match = rows[(rows.t == t) & (rows.cls == c)]
                if len(match):
                    order.append(next(match.itertuples()))
    return order


def main():
    rows_path, risk_path, out_dir = sys.argv[1:4]
    df = pd.read_csv(rows_path)
    df = df[df.prompted == 1].merge(pd.read_csv(risk_path), on=["dataset", "seq", "frame_id", "t", "cls"])
    out, written = Path(out_dir), {}
    for dataset, d in df.groupby("dataset"):
        (out / dataset).mkdir(parents=True, exist_ok=True)
        seconds = {}
        for budget in BUDGETS:
            for redraw in REDRAWS:
                orders = {}
                for seq, rows in d.groupby("seq"):
                    rng = [np.random.default_rng(s) for s in range(5)]
                    orders.setdefault("uniform", {})[seq] = uniform_order(rows)
                    for s in range(5):
                        orders.setdefault(f"random{s}", {})[seq] = list(rows.iloc[rng[s].permutation(len(rows))].itertuples())
                    orders.setdefault("lowscore", {})[seq] = spaced(rows, "logit", True)
                    orders.setdefault("frisk", {})[seq] = spaced(rows, "risk", False)
                for strategy, per_seq in orders.items():
                    schedule, spent = {}, {}
                    for seq, order in per_seq.items():
                        chosen, spent[seq] = fill(order, budget, redraw)
                        schedule[seq] = sorted([int(r.frame_id), int(r.cls)] for r in chosen)
                    name = f"{strategy}_b{budget}_r{int(redraw)}"
                    (out / dataset / f"{name}.json").write_text(json.dumps(schedule))
                    seconds[name] = {"total": sum(spent.values()), "corrections": sum(len(v) for v in schedule.values()),
                                     "empty": int(sum((d[(d.seq == s) & (d.frame_id == f) & (d.cls == c)].present == 0).sum()
                                                      for s, v in schedule.items() for f, c in v)),
                                     "hash": hashlib.md5(json.dumps(schedule, sort_keys=True).encode()).hexdigest()[:10]}
        (out / dataset / "seconds.json").write_text(json.dumps(seconds, indent=1))
        unique = len({v["hash"] for v in seconds.values()})
        print(dataset, len(seconds), "schedules,", unique, "distinct")
        written[dataset] = seconds
    for dataset, seconds in written.items():
        for name in ("uniform_b60_r10", "lowscore_b60_r10", "frisk_b60_r10", "random0_b60_r10"):
            print(dataset, name, seconds[name])


if __name__ == "__main__":
    main()
