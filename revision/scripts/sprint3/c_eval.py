"""P-C reading (prereg.md P-C, addendum 2 and 4): P0 object-frame errors of each correction-schedule run against the
keep-all base, per budget and redraw cost. Excess = (reduction of a schedule - reduction of uniform) / reduction of
uniform; random is the mean over its 5 seeds. The leave-out reading drops the source video whose removal lowers the
lowscore excess most.
usage: python c_eval.py
"""
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from correction_schedules import object_errors
from multimetric_offline import sequence_index, source_video

R = Path("/workspace/results/ipcai")
SETS = {"cholecdev": ("/workspace/data/CholecSeg8k", "DEVcholecL"), "ev17train": ("/workspace/data/endovis_2017", "DEVev17tr")}
BUDGETS, REDRAWS = (60, 120), (5, 10, 20)
STRATEGIES = ("uniform", "lowscore", "frisk") + tuple(f"random{i}" for i in range(5))


def errors_by_video(dataset, root, run, pool):
    tags = list(sequence_index(dataset, root))
    counts = defaultdict(int)
    for rows in pool.imap(object_errors, [(dataset, root, str(R / run), t) for t in tags]):
        for tag, _, _, error in rows:
            counts[source_video(dataset, tag)] += error
    return dict(counts)


def excess(reduction, strategy, videos):
    uniform = sum(reduction["uniform"][v] for v in videos)
    other = sum(reduction[strategy][v] for v in videos)
    return (other - uniform) / uniform if uniform else float("nan")


def main():
    report = {}
    with Pool(12) as pool:
        for dataset, (root, prefix) in SETS.items():
            base = errors_by_video(dataset, root, f"{prefix}_keepFeat", pool)
            videos = sorted(base)
            for b in BUDGETS:
                for r in REDRAWS:
                    reduction = {}
                    for s in STRATEGIES:
                        run = errors_by_video(dataset, root, f"{prefix}_C-{s}_b{b}_r{r}", pool)
                        reduction[s] = {v: base[v] - run.get(v, 0) for v in videos}
                    reduction["random"] = {v: sum(reduction[f"random{i}"][v] for i in range(5)) / 5 for v in videos}
                    without = {v: excess(reduction, "lowscore", [u for u in videos if u != v]) for v in videos}
                    top = min(without, key=without.get)
                    key = f"{dataset} b{b} r{r}"
                    report[key] = {"base_errors": sum(base.values()),
                                   "reduction": {s: round(sum(reduction[s].values()), 1) for s in ("uniform", "random", "lowscore", "frisk")},
                                   "excess_lowscore": round(excess(reduction, "lowscore", videos), 3),
                                   "excess_frisk": round(excess(reduction, "frisk", videos), 3),
                                   "excess_random": round(excess(reduction, "random", videos), 3),
                                   "lowscore_without_top": round(without[top], 3), "top": top}
                    print(key, json.dumps(report[key]), flush=True)
    Path("/workspace/sprint2/c_eval.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
