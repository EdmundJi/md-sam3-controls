"""Development-set gate for retention-rule candidates (EndoVis 2017 train, CholecSeg8k dev).

usage: python scripts/dev_gate.py RESULTS_DIR OUT_DIR --ev17train D17 --cholecdev DCH \
           CANDIDATE [CANDIDATE ...] [--reference Q50] [--seen A,B,...] [--workers N] [--resamples 10000]
CANDIDATE  a run suffix: RESULTS_DIR/DEVev17tr_<suffix> and DEVcholecL_<suffix> must hold preds/
           (<suffix>_sp, the same run saved with predictions, is used when <suffix> has none), or
           seq:<a>+<b> / frame:<a>+<b>, the per-video / per-frame rule of scripts/fuse_paths.py on
           two such runs (FUSE-<a>-<b>_seq and FUSE-<a>-<b>_frame are read the same way)
writes OUT_DIR/dev_gate.json and dev_gate.md

Ranking metric: composite = 0.5 trackable bIoU + 0.5 Challenge IoU (scripts/multimetric_offline.py),
the two development sets weighted equally. Against the reference rule each candidate gets its
composite difference, the share of bootstrap resamples of source videos (CholecSeg8k: videoXX;
EndoVis 2017: the sequence) in which that difference is positive, and per development set the
trackable-bIoU and Challenge-IoU differences for the guardrail. bIoU and mcIoU* are listed, not ranked.
Single-path gate: composite difference > 0, positive in >= 90% of the resamples, and neither
guardrail metric more than 0.75 below the reference on either set. A fusion of two paths is held to
a different bar (not below the promoted single-path rule): rerun with that rule as --reference.
"""
import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multimetric_offline import (CLASS_NAMES, METRICS, cell, class_ids_of, difference_summary, evaluate_runs,  # noqa: E402
                                 fuse_runs, paired_difference, reproduction_check, resampling_weights, rounded,
                                 source_video, summarize)

RUN_PREFIX = {"ev17train": "DEVev17tr", "cholecdev": "DEVcholecL"}
SET_TITLES = {"ev17train": "EV17 train", "cholecdev": "CholecSeg8k dev"}
SEEN_BEFORE_GATE = ("keep", "DM", "delall", "SRG", "Q25", "Q50", "Q75", "Q25w16", "Q50w16", "Q75w16", "topk",
                    "FUSE-delall-Q50_seq", "FUSE-delall-Q50_frame")
GUARDRAIL_METRICS = ("trackable_biou", "challenge_iou")
GUARDRAIL = 0.75
MIN_POSITIVE_SHARE = 0.90
TIE_MARGIN = 0.20


@dataclass(frozen=True)
class Candidate:
    name: str
    runs: Tuple[str, ...]
    rule: str = ""

    @property
    def fused(self) -> bool:
        return bool(self.rule)


def run_dir(results: Path, dataset: str, suffix: str) -> Optional[Path]:
    for name in (f"{RUN_PREFIX[dataset]}_{suffix}", f"{RUN_PREFIX[dataset]}_{suffix}_sp"):
        if (results / name / "preds").is_dir():
            return results / name
    return None


def split_run_names(joined: str, is_run) -> Tuple[str, ...]:
    """'delall-Q50' -> ('delall', 'Q50'); run names may themselves contain '-'"""
    if is_run(joined):
        return (joined,)
    parts = joined.split("-")
    for i in range(1, len(parts)):
        head, rest = "-".join(parts[:i]), split_run_names("-".join(parts[i:]), is_run)
        if is_run(head) and rest:
            return (head,) + rest
    return ()


def parse_candidate(spec: str, is_run) -> Candidate:
    if spec.startswith(("seq:", "frame:")):
        rule, runs = spec.split(":", 1)
        return Candidate(spec, tuple(runs.split("+")), rule)
    alias = re.fullmatch(r"FUSE-(.+)_(seq|frame)", spec)
    if alias and not is_run(spec):
        return Candidate(spec, split_run_names(alias.group(1), is_run), alias.group(2))
    return Candidate(spec, (spec,))


def missing_runs(candidate: Candidate, results: Path) -> list:
    if not candidate.runs:
        return [f"cannot read {candidate.name} as a fusion of runs with predictions"]
    return [f"{RUN_PREFIX[dataset]}_{suffix}" for dataset in RUN_PREFIX for suffix in candidate.runs
            if run_dir(results, dataset, suffix) is None]


def candidate_tables(candidate: Candidate, runs: Dict[str, dict]) -> dict:
    paths = [runs[suffix] for suffix in candidate.runs]
    return fuse_runs(paths, candidate.rule) if candidate.fused else paths[0]


def evaluate_set(dataset: str, root: str, results: Path, candidates, reference: Candidate, pool, n_resamples: int) -> dict:
    """{candidate name: (summary, 4 differences from the reference, resamples x 4 differences)}"""
    suffixes = sorted({s for c in [*candidates, reference] for s in c.runs})
    runs = evaluate_runs(dataset, root, {s: run_dir(results, dataset, s) for s in suffixes}, pool)
    reference_tables = candidate_tables(reference, runs)
    clusters = sorted({source_video(dataset, tag) for tag in reference_tables})
    weights = resampling_weights(len(clusters), n_resamples, seed=list(RUN_PREFIX).index(dataset))
    summary_of = lambda tables: summarize(tables, class_ids_of(dataset), CLASS_NAMES[dataset])
    run_dirs = {s: run_dir(results, dataset, s).name for s in suffixes}
    checks = [reproduction_check(results, dataset, "", run_dirs[s], summary_of(runs[s])) for s in suffixes]
    out = {"clusters": len(clusters), "run_dirs": run_dirs, "candidates": {},
           "largest_difference_from_stored_metrics": max(
               (abs(c["recomputed"] - c["stored"]) for check in checks for c in check.values()), default=None)}
    for c in candidates:
        tables = candidate_tables(c, runs)
        out["candidates"][c.name] = (summary_of(tables), *paired_difference(tables, reference_tables, dataset, weights, clusters))
    return out


def gate_row(candidate: Candidate, per_set: Dict[str, tuple], seen: set, reference: Candidate) -> dict:
    points = {dataset: dict(zip(METRICS, point)) for dataset, (_, point, _) in per_set.items()}
    overall = difference_summary(np.mean([point for _, point, _ in per_set.values()], axis=0),
                                 np.mean([draws for _, _, draws in per_set.values()], axis=0))["composite"]
    guardrail_met = all(points[d][m] >= -GUARDRAIL for d in points for m in GUARDRAIL_METRICS)
    passes = bool(overall["diff"] > 0 and overall["share_positive"] >= MIN_POSITIVE_SHARE and guardrail_met)
    return {
        "candidate": candidate.name, "kind": f"fusion ({candidate.rule})" if candidate.fused else "single path",
        "status": "reference" if candidate.name == reference.name else "post hoc" if candidate.name in seen else "new",
        "composite": float(np.mean([summary["composite"] for summary, _, _ in per_set.values()])),
        "composite_diff": overall["diff"], "ci95": overall["ci95"], "positive_resamples_percent": 100 * overall["share_positive"],
        "guardrail_met": guardrail_met, "passes_single_path_gate": None if candidate.fused else passes,
        "per_set": {dataset: {**{k: summary[k] for k in (*METRICS, "mciou_star")}, "diff": points[dataset]}
                    for dataset, (summary, _, _) in per_set.items()},
    }


def gate_table(rows: list, reference: str) -> list:
    sets = list(rows[0]["per_set"])
    lines = [f"| Candidate | Status | Composite | Δ composite vs {reference} [95%] | Resamples > 0 | "
             + " | ".join(f"{SET_TITLES[d]}: Δ trackable bIoU / Δ Challenge IoU" for d in sets)
             + f" | Guardrail (−{GUARDRAIL}) | Single-path gate | Δ bIoU, not ranked ({' / '.join(SET_TITLES[d] for d in sets)}) |",
             "|---|---|---|---|---|" + "---|" * len(sets) + "---|---|---|"]
    for r in rows:
        gate = "fusion: see header" if r["passes_single_path_gate"] is None else "pass" if r["passes_single_path_gate"] else "fail"
        positive = f"{r['positive_resamples_percent']:.2f}%"
        if r["status"] == "reference":
            gate = positive = "reference"
        lines.append(
            f"| {r['candidate']} | {r['status']} | {r['composite']:.2f} | {r['composite_diff']:+.2f} "
            f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {positive} | "
            + " | ".join(" / ".join(cell(r["per_set"][d]["diff"][m], signed=True) for m in GUARDRAIL_METRICS) for d in sets)
            + f" | {'met' if r['guardrail_met'] else 'violated'} | {gate} | "
            + " / ".join(cell(r["per_set"][d]["diff"]["biou"], signed=True) for d in sets) + " |")
    return lines


def absolute_table(rows: list) -> list:
    sets = list(rows[0]["per_set"])
    lines = ["| Candidate | " + " | ".join(f"{SET_TITLES[d]}: trackable bIoU / Challenge IoU / composite / bIoU / mcIoU*" for d in sets) + " |",
             "|---|" + "---|" * len(sets)]
    for r in rows:
        lines.append(f"| {r['candidate']} | " + " | ".join(" / ".join(
            cell(r["per_set"][d][k]) for k in ("trackable_biou", "challenge_iou", "composite", "biou", "mciou_star")) for d in sets) + " |")
    return lines


def report(rows: list, skipped: dict, sets: dict, reference: str, n_resamples: int) -> list:
    passing = [r for r in rows if r["passes_single_path_gate"]]
    near_best = [r["candidate"] for r in passing if passing[0]["composite_diff"] - r["composite_diff"] <= TIE_MARGIN]
    lines = ["# Development-set gate", "",
             f"Reference: {reference}. Composite = 0.5 trackable bIoU + 0.5 Challenge IoU, the development sets weighted "
             f"equally; all values in %. Bootstrap: {n_resamples} resamples of source videos ("
             + ", ".join(f"{SET_TITLES[d]} {s['clusters']}" for d, s in sets.items()) + "). "
             f"Single-path gate: Δ composite > 0, positive in ≥ {100 * MIN_POSITIVE_SHARE:.0f}% of the resamples, and neither "
             f"trackable bIoU nor Challenge IoU more than {GUARDRAIL} below the reference on either set. A fusion is held "
             "to a different bar (not below the promoted single-path rule; rerun with it as the reference). "
             "'post hoc' marks candidates whose development numbers had been seen before the gate was fixed.", ""]
    lines += gate_table(rows, reference) + [""]
    if len(near_best) > 1:
        lines += [f"Passing single-path candidates within {TIE_MARGIN} of the best: {', '.join(near_best)} "
                  "(tie rule: keep the one with a global prototype or the longer window).", ""]
    lines += ["Absolute values:", ""] + absolute_table(rows) + [""]
    if skipped:
        lines += ["Not evaluated: " + "; ".join(f"{name} (no predictions in {', '.join(why)})" for name, why in skipped.items()) + ".", ""]
    lines += ["Runs read: " + "; ".join(f"{SET_TITLES[d]}: {', '.join(sorted(s['run_dirs'].values()))}" for d, s in sets.items()) + ".", "",
              "Check: bIoU, mcIoU* and Challenge IoU of every run against its stored metrics.json, largest absolute difference "
              + ", ".join(f"{SET_TITLES[d]} {cell(s['largest_difference_from_stored_metrics'])}" for d, s in sets.items()) + ".", ""]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--ev17train", required=True, help="EndoVis 2017 data root")
    ap.add_argument("--cholecdev", required=True, help="CholecSeg8k data root")
    ap.add_argument("--reference", default="Q50")
    ap.add_argument("--seen", default=",".join(SEEN_BEFORE_GATE), help="candidates to mark post hoc")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    results, out_dir = Path(a.results), Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_run = lambda suffix: all(run_dir(results, dataset, suffix) is not None for dataset in RUN_PREFIX)
    reference = parse_candidate(a.reference, is_run)
    if missing_runs(reference, results):
        raise SystemExit(f"reference {a.reference}: no predictions in {missing_runs(reference, results)}")
    parsed = [parse_candidate(spec, is_run) for spec in dict.fromkeys([a.reference, *a.candidates])]
    skipped = {c.name: missing_runs(c, results) for c in parsed if missing_runs(c, results)}
    candidates = [c for c in parsed if c.name not in skipped]
    with Pool(a.workers) as pool:
        sets = {dataset: evaluate_set(dataset, getattr(a, dataset), results, candidates, reference, pool, a.resamples)
                for dataset in RUN_PREFIX}
    rows = [gate_row(c, {d: s["candidates"][c.name] for d, s in sets.items()}, set(a.seen.split(",")), reference)
            for c in candidates]
    rows = rounded(sorted(rows, key=lambda r: -r["composite_diff"]))
    described = rounded({d: {k: v for k, v in s.items() if k != "candidates"} for d, s in sets.items()})
    json.dump({"reference": a.reference, "resamples": a.resamples, "sets": described, "rows": rows, "skipped": skipped},
              open(out_dir / "dev_gate.json", "w"), indent=1)
    (out_dir / "dev_gate.md").write_text("\n".join(report(rows, skipped, described, a.reference, a.resamples)))
    print("\n".join(gate_table(rows, a.reference)))


if __name__ == "__main__":
    main()
