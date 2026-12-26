"""Batch 18: errors as events (runs of consecutive annotated frames of one class in one segment) on the development sets.
usage: python event_readings.py DATASET [RUN ...]   the three arms of the batch by default
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import absent_gate as G
import gate_controls as C
import presence_ba as P
from multimetric_offline import sequence_index

FPS = {"cholecdev": 25, "ev17train": 2, "sardev": 60, "grasptrain": 1, "ct20train": 25}


def runs_of(flags):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


def tracks_of(rows, fps):
    tracks = {}
    for (tag, fid, c), (*_, error, shown, present) in sorted(rows.items()):
        tracks.setdefault((tag, c), []).append((fid / fps, error, shown, present))
    return {k: np.array(v, float).T for k, v in tracks.items()}


def summary(values):
    return {"median": round(float(np.median(values)), 2), "p90": round(float(np.percentile(values, 90)), 2)} if len(values) else None


def events(tracks):
    scored = {tag: np.unique(np.concatenate([v[0] for (other, _), v in tracks.items() if other == tag])) for tag, _ in tracks}
    gaps = {tag: float(np.median(np.diff(t))) if len(t) > 1 else 0.0 for tag, t in scored.items()}
    false_runs, corrections, delays, returns = [], 0, [], 0
    for (tag, _), (t, error, shown, present) in tracks.items():
        gap = gaps[tag]
        false_runs += [t[b] - t[a] + gap for a, b in runs_of((present == 0) & (shown == 1))]
        corrections += len(runs_of(error == 1))
        for a, b in runs_of(present == 1):
            if a == 0:
                continue
            returns += 1
            good = np.flatnonzero(error[a:b + 1] == 0)
            if len(good):
                delays.append(t[a + good[0]] - t[a])
    hours = sum(t[-1] - t[0] for t in scored.values()) / 3600
    return {"hours": round(hours, 3), "false_events": len(false_runs), "false_events_per_hour": round(len(false_runs) / hours, 1),
            "false_seconds": summary(false_runs), "returns": returns,
            "unrecovered_share": round(1 - len(delays) / returns, 3) if returns else None, "recovery_seconds": summary(delays),
            "corrections": corrections, "corrections_per_hour": round(corrections / hours, 1)}


def check():
    t = np.arange(8.0)
    error, shown, present = np.array([[0, 1, 1, 0, 1, 0, 1, 0], [1, 1, 1, 0, 0, 1, 1, 0], [1, 0, 0, 0, 1, 1, 0, 0]], float)
    got = events({("a", 1): np.array([t, error, shown, present])})
    assert (got["false_events"], got["returns"], got["corrections"], got["unrecovered_share"]) == (2, 1, 3, 0.0), got
    assert got["false_seconds"]["median"] == 1.5 and got["recovery_seconds"]["median"] == 1.0, got
    quiet = np.array([[1.0, 2, 3, 4, 14], [0] * 5, [1] * 5, [1] * 5], float)
    late = np.array([[4.0, 14], [0, 1], [0, 1], [0, 0]], float)
    uneven = events({("a", 1): quiet, ("a", 2): late})
    assert uneven["false_seconds"]["median"] == 1.0 and uneven["false_events_per_hour"] == 276.9, uneven


def main():
    check()
    dataset, *suffixes = sys.argv[1:]
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][-1]
    base = G.SETS[dataset][3]
    names = suffixes or [base, f"{prefix}_P1cm_Gate3c8h", f"{prefix}_VM50Q_Gate3c8h"]
    names = [n if (P.R / n / "preds").is_dir() else n.replace("P1cm", "P1") for n in names]
    missing = [n for n in names if not (P.R / n / "preds").is_dir()]
    assert not missing, missing
    tags = list(sequence_index(dataset, root))
    with Pool(3) as pool:
        report = {n: events(tracks_of(P.rows_of(dataset, root, n, tags, pool), FPS[dataset])) for n in names}
    for n, r in report.items():
        print(n, json.dumps(r), flush=True)
    C.OUT.mkdir(exist_ok=True)
    (C.OUT / f"events_{dataset}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
