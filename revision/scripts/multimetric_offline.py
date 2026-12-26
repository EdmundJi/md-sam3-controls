"""Binary, trackable-only and class-aware metrics of saved predictions on the test sets,
per rule, instrument class and video. Evaluates stored runs only; selects nothing.

usage: python scripts/multimetric_offline.py RESULTS_DIR OUT_DIR --ev17 D17 --ev18 D18 \
           --cholec DCH --sarrarp DSAR [--workers N] [--resamples 10000]
writes OUT_DIR/multimetric.json, summary.md and per_video.md

P is the predicted label map, G the ground truth. A class is "prompted" in a sequence if it
is in the first frame, the only classes a mask-initialized tracker can output there.
Per frame:
  bIoU            |P>0 and G>0| / |P>0 or G>0|, 1 if both are empty
  trackable bIoU  the same after restricting G to the prompted classes and ignoring the
                  pixels of unprompted instruments (dropped from P and from the union)
  Challenge IoU   mean IoU over the classes present in G; a frame without an instrument is
                  skipped (ClassAwareIoU of src/evaluation/metrics.py, the evaluator behind
                  scripts/classaware_offline.py). An unprompted class present in G counts 0.
Per run:
  composite       0.5 trackable bIoU + 0.5 Challenge IoU
  mcIoU*          per class, mean IoU over the frames showing it in sequences where it was
                  prompted; then the mean over classes (mciou_instantiable of the evaluators)
  leak rate       share of unprompted-instrument pixels covered by the prediction
  mislabel rate   share of predicted foreground lying on a prompted instrument of another class
  failure rate    per prompted class, share of the frames showing it with IoU < 0.5
The two-path tracker and the online variant are the per-video and per-frame rules of
scripts/fuse_paths.py on the first-frame-only and rank-rule runs. Differences come with a
bootstrap over source videos (CholecSeg8k: videoXX; SAR-RARP50: operation; else the sequence).
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass, fields
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from classaware_offline import seqs as test_sequences  # noqa: E402
from src.data import endovis17 as e17  # noqa: E402
from src.data import endovis18 as e18  # noqa: E402
from src.data.extra_datasets import (cataract_sequences, cholec_sequences, cholecinstance_sequences, cholectrack_sequences, ev17_train_sequences, extract_class_masks,  # noqa: E402
                                     grasp_sequences, sarrarp_sequences)
from src.evaluation.metrics import ClassAwareIoU, EndoVis17Evaluator, compute_iou  # noqa: E402

CHOLEC_CLASSES = {1: "grasper", 2: "L-hook"}
CLASS_NAMES = {"ev17": e17.CLASS_ABBR, "ev17train": e17.CLASS_ABBR, "ev18": e18.CLASS_ABBR,
               "cholec": CHOLEC_CLASSES, "cholecdev": CHOLEC_CLASSES,
               "sarrarp": {1: "robotic instrument", 2: "suction tool", 3: "needle holder"}}
for _name in ("sardev", "sartest", "sarexp", "sartrain"):
    CLASS_NAMES[_name] = CLASS_NAMES["sarrarp"]
CLASS_NAMES["grasptrain"] = CLASS_NAMES["grasptest"] = CLASS_NAMES["graspdry"] = {
    1: "bipolar forceps", 2: "prograsp forceps", 3: "large needle driver", 4: "monopolar curved scissors",
    5: "suction instrument", 6: "clip applier", 7: "laparoscopic grasper"}
CLASS_NAMES["ct20train"] = CLASS_NAMES["ct20test"] = CLASS_NAMES["ct20dry"] = {
    1: "grasper", 2: "bipolar", 3: "hook", 4: "scissors", 5: "clipper", 6: "irrigator", 7: "specimen bag"}
CLASS_NAMES["cistrain"] = CLASS_NAMES["cistest"] = CLASS_NAMES["cisdry"] = {
    1: "grasper", 2: "bipolar", 3: "hook", 4: "scissors", 5: "clipper", 6: "irrigator", 7: "snare"}
CLASS_NAMES["cattrain"] = CLASS_NAMES["cattest"] = CLASS_NAMES["catdry"] = {
    1: "knife", 2: "gauge", 3: "spatula", 4: "cystotome", 5: "phaco tip", 6: "irrigation-aspiration", 7: "lens injector",
    8: "capsulorhexis forceps", 9: "Katena forceps"}
DEV_SPLITS = {"ev17train": None, "cholecdev": "dev", "sardev": "dev", "sartest": "test", "sarexp": "explore",
              "sartrain": "train", "grasptrain": "train", "grasptest": "test", "graspdry": "dry",
              "ct20train": "train", "ct20test": "test", "ct20dry": "dry", "cistrain": "train", "cistest": "test", "cisdry": "dry",
              "cattrain": "train", "cattest": "test", "catdry": "dry"}
DATASET_TITLES = {"ev17": "EndoVis 2017 test", "ev18": "EndoVis 2018", "cholec": "CholecSeg8k test",
                  "sarrarp": "SAR-RARP50"}
RULE_TITLES = {"SAM3": "SAM3 (keep all)", "DM": "DM", "delall": "First frame only", "Q50": "Rank rule",
               "topk": "Top-6 bank", "two-path": "Two-path tracker", "online": "Online variant"}
TEST_RUNS = {
    "ev17": {"SAM3": "EV17_C0_ref", "DM": "EV17_C2_sp", "delall": "EV17_C2_delall_sp", "Q50": "EV17_Q50_sp",
             "topk": "EV17_topk"},
    "ev18": {"SAM3": "EV18all_C0_ref", "DM": "EV18all_C2_sp", "delall": "EV18all_C2_delall_sp",
             "Q50": "EV18all_Q50_sp", "topk": "EV18all_topk"},
    "cholec": {"SAM3": "TESTcholecL_keep", "DM": "TESTcholecL_DM", "delall": "TESTcholecL_delall",
               "Q50": "TESTcholecL_Q50", "topk": "TESTcholecL_topk"},
    "sarrarp": {"SAM3": "SAR_keep", "DM": "SAR_DM", "delall": "SAR_delall", "Q50": "SAR_Q50", "topk": "SAR_topk"},
}
FUSED_RULES = {"two-path": "seq", "online": "frame"}
FUSED_PATHS = ("delall", "Q50")
REFERENCE_KEYS = {"two-path": "method", "online": "online"}
COMPARISONS = [("two-path", "Q50"), ("two-path", "SAM3"), ("online", "Q50"), ("Q50", "SAM3"), ("topk", "Q50"),
               ("topk", "SAM3"), ("delall", "SAM3")]
METRICS = ("biou", "trackable_biou", "challenge_iou", "composite")
PIXEL_COLUMNS = ("leak", "unprompted", "mislabel", "foreground", "instrument")


@dataclass
class SequenceTable:
    prompted: List[int]
    frames: np.ndarray
    biou: np.ndarray
    trackable: np.ndarray
    challenge: np.ndarray      # nan where the ground truth shows no instrument
    class_iou: np.ndarray      # frames x classes, nan where the class is absent from the ground truth
    pixels: np.ndarray         # frames x PIXEL_COLUMNS
    score: np.ndarray          # logged entry score, -1 where none was logged
    mean_score: float
    missing_predictions: int = 0


def class_ids_of(dataset: str) -> List[int]:
    if dataset in ("cattrain", "cattest", "catdry"):
        return list(CLASS_NAMES[dataset])
    return e18.CLASS_IDS if dataset == "ev18" else EndoVis17Evaluator.CLASS_IDS


def source_video(dataset: str, tag: str) -> str:
    if dataset in ("cholec", "cholecdev"):
        return tag.split("_")[0]
    if dataset.startswith("sar"):
        return "_".join(tag.split("_")[:2])
    if dataset.startswith(("grasp", "ct20", "cis", "cat")):
        return tag.split("_")[0]
    return tag


@lru_cache(maxsize=None)
def sequence_index(dataset: str, root: str) -> Dict[str, tuple]:
    """tag -> (frame ids, ground-truth loader, prompted classes, (H, W))"""
    if dataset not in DEV_SPLITS:
        return {tag: (fids, load, prompted, (H, W)) for _, tag, fids, load, prompted, H, W in test_sequences(dataset, root)}
    index = {}
    seqs = (ev17_train_sequences(root) if dataset == "ev17train"
            else sarrarp_sequences(root, DEV_SPLITS[dataset]) if dataset.startswith("sar")
            else grasp_sequences(root, DEV_SPLITS[dataset]) if dataset.startswith("grasp")
            else cholectrack_sequences(root, DEV_SPLITS[dataset]) if dataset.startswith("ct20")
            else cholecinstance_sequences(root, DEV_SPLITS[dataset]) if dataset.startswith("cis")
            else cataract_sequences(root, DEV_SPLITS[dataset]) if dataset.startswith("cat")
            else cholec_sequences(root, "dev"))
    for s in seqs[::int(os.environ.get("SEQ_EVERY", 1))]:
        H, W = cv2.imread(s["frame_files"][0]).shape[:2]
        load = (lambda s, H, W: lambda fid: s["gt"](fid, H, W))(s, H, W)
        index[s["seq_tag"]] = (s["frame_ids"], load, sorted(extract_class_masks(load(s["init_frame_id"]))), (H, W))
    return index


@lru_cache(maxsize=None)
def logged_scores(run_dir: str) -> Dict[str, Dict[int, float]]:
    path = Path(run_dir) / "retention_decisions.json"
    if not path.exists():
        return {}
    return {tag: dict(zip(d["tested"], d.get("scores", [])))
            for tag, d in json.load(open(path))["sequences"].items()}


def frame_measures(pred: np.ndarray, gt: np.ndarray, prompted: List[int], class_ids: List[int]) -> dict:
    foreground, instrument = pred > 0, gt > 0
    trackable = np.isin(gt, prompted)
    unprompted = instrument & ~trackable
    union = int(((foreground | trackable) & ~unprompted).sum())
    per_class = ClassAwareIoU(class_ids)
    per_class.add(pred, gt)
    return {
        "biou": compute_iou(pred, gt),
        "trackable": 1.0 if union == 0 else int((foreground & trackable).sum()) / union,
        "challenge": per_class.f_gt[0] if per_class.f_gt else np.nan,
        "class_iou": [per_class.inter[c] / per_class.uni[c] if per_class.seen[c] else np.nan for c in class_ids],
        "pixels": [int((foreground & unprompted).sum()), int(unprompted.sum()),
                   int((foreground & trackable & (pred != gt)).sum()), int(foreground.sum()), int(instrument.sum())],
    }


def evaluate_sequence(task) -> tuple:
    dataset, root, tag, run_dirs = task
    frame_ids, load_gt, prompted, (H, W) = sequence_index(dataset, root)[tag]
    class_ids = class_ids_of(dataset)
    rows = {name: [] for name in run_dirs}
    missing = {name: 0 for name in run_dirs}
    evaluated = []
    for t in range(1, len(frame_ids)):
        gt = load_gt(frame_ids[t])
        if gt is None:
            continue
        evaluated.append(t)
        for name, run_dir in run_dirs.items():
            pred = cv2.imread(str(Path(run_dir) / "preds" / tag / f"{frame_ids[t]:05d}.png"), cv2.IMREAD_GRAYSCALE)
            if pred is None:
                pred, missing[name] = np.zeros((H, W), np.uint8), missing[name] + 1
            rows[name].append(frame_measures(pred, gt, prompted, class_ids))
    tables = {}
    for name, run_dir in run_dirs.items():
        scores = logged_scores(run_dir).get(tag, {})
        column = lambda key: np.array([r[key] for r in rows[name]], dtype=float)
        tables[name] = SequenceTable(
            prompted=prompted, frames=np.array(evaluated), biou=column("biou"), trackable=column("trackable"),
            challenge=column("challenge"), class_iou=column("class_iou").reshape(len(evaluated), len(class_ids)),
            pixels=column("pixels").reshape(len(evaluated), len(PIXEL_COLUMNS)),
            score=np.array([scores.get(t, -1.0) for t in evaluated]),
            mean_score=float(np.mean(list(scores.values()))) if scores else float("nan"),
            missing_predictions=missing[name])
    return tag, tables


def evaluate_runs(dataset: str, root: str, run_dirs: Dict[str, Path], pool) -> Dict[str, Dict[str, SequenceTable]]:
    """{run name: {sequence tag: table}} over the sequences every run has predictions for."""
    tags = [tag for tag in sequence_index(dataset, root)
            if any((d / "preds" / tag).is_dir() for d in run_dirs.values())]
    for name, d in run_dirs.items():
        absent = [tag for tag in tags if not (d / "preds" / tag).is_dir()]
        if absent:
            raise ValueError(f"{d} has no predictions for {absent}")
    tasks = [(dataset, root, tag, {name: str(d) for name, d in run_dirs.items()}) for tag in tags]
    by_tag = dict(pool.imap_unordered(evaluate_sequence, tasks))
    missing = {(name, tag): t.missing_predictions for tag, tables in by_tag.items() for name, t in tables.items()
               if t.missing_predictions}
    if missing:
        raise ValueError(f"predictions missing for scored frames: {missing}")
    return {name: {tag: by_tag[tag][name] for tag in tags} for name in run_dirs}


def path_choice(paths: List[SequenceTable], rule: str) -> np.ndarray:
    if rule == "seq":
        return np.full(len(paths[0].frames), int(np.argmax([p.mean_score for p in paths])))
    return np.argmax([p.score for p in paths], axis=0)


def fuse(paths: List[SequenceTable], rule: str) -> SequenceTable:
    if any(np.isnan(p.mean_score) for p in paths):
        raise ValueError("fusion needs logged scores for every path")
    choice = path_choice(paths, rule)
    rows = np.arange(len(choice))
    picked = {f.name: np.stack([getattr(p, f.name) for p in paths])[choice, rows]
              for f in fields(SequenceTable) if f.name in ("biou", "trackable", "challenge", "class_iou", "pixels", "score")}
    return SequenceTable(prompted=paths[0].prompted, frames=paths[0].frames, mean_score=float("nan"),
                         missing_predictions=sum(p.missing_predictions for p in paths), **picked)


def fuse_runs(runs: List[Dict[str, SequenceTable]], rule: str) -> Dict[str, SequenceTable]:
    return {tag: fuse([run[tag] for run in runs], rule) for tag in runs[0]}


def per_class_summary(tables: Dict[str, SequenceTable], class_ids: List[int], names: Dict[int, str]) -> dict:
    out = {}
    for k, c in enumerate(class_ids):
        per_sequence = [t.class_iou[:, k][np.isfinite(t.class_iou[:, k])] for t in tables.values() if c in t.prompted]
        ious = np.concatenate(per_sequence) if per_sequence else np.array([])
        if len(ious):
            out[names[c]] = {"iou": 100 * ious.mean(), "failure_rate": 100 * (ious < 0.5).mean(),
                             "frames": len(ious), "sequences": sum(len(s) > 0 for s in per_sequence)}
    return out


def summarize(tables: Dict[str, SequenceTable], class_ids: List[int], names: Dict[int, str]) -> dict:
    stack = lambda field: np.concatenate([getattr(t, field) for t in tables.values()])
    pixels = dict(zip(PIXEL_COLUMNS, stack("pixels").sum(axis=0)))
    challenge = stack("challenge")
    challenge = 100 * np.nanmean(challenge) if np.isfinite(challenge).any() else None
    trackable = 100 * stack("trackable").mean()
    classes = per_class_summary(tables, class_ids, names)
    return {
        "num_frames": int(len(stack("biou"))),
        "biou": 100 * stack("biou").mean(),
        "trackable_biou": trackable,
        "challenge_iou": challenge,
        "composite": None if challenge is None else (trackable + challenge) / 2,
        "mciou_star": float(np.mean([c["iou"] for c in classes.values()])) if classes else None,
        "leak_rate": 100 * pixels["leak"] / pixels["unprompted"] if pixels["unprompted"] else None,
        "mislabel_rate": 100 * pixels["mislabel"] / pixels["foreground"] if pixels["foreground"] else None,
        "per_class": classes,
    }


def cluster_sums(tables: Dict[str, SequenceTable], dataset: str, clusters: List[str]) -> np.ndarray:
    """clusters x (sum bIoU, sum trackable bIoU, frames, sum Challenge IoU, frames with an instrument)"""
    sums = np.zeros((len(clusters), 5))
    for tag, t in tables.items():
        seen = np.isfinite(t.challenge)
        sums[clusters.index(source_video(dataset, tag))] += [t.biou.sum(), t.trackable.sum(), len(t.biou),
                                                             t.challenge[seen].sum(), seen.sum()]
    return sums


def metrics_from_sums(sums: np.ndarray) -> np.ndarray:
    """(..., 5) cluster-weighted sums -> (..., 4) percentages in the order of METRICS"""
    with np.errstate(invalid="ignore", divide="ignore"):
        biou, trackable, challenge = sums[..., 0] / sums[..., 2], sums[..., 1] / sums[..., 2], sums[..., 3] / sums[..., 4]
    return 100 * np.stack([biou, trackable, challenge, (trackable + challenge) / 2], axis=-1)


def resampling_weights(n_clusters: int, n_resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_resamples)


def resampled_difference(a, b, dataset: str, weights: np.ndarray, clusters: List[str]) -> np.ndarray:
    """resamples x 4 differences a - b, source videos drawn with replacement by `weights`"""
    return (metrics_from_sums(weights @ cluster_sums(a, dataset, clusters))
            - metrics_from_sums(weights @ cluster_sums(b, dataset, clusters)))


def paired_difference(a, b, dataset: str, weights: np.ndarray, clusters: List[str]) -> tuple:
    """(4 differences a - b on all videos, resamples x 4 differences)"""
    everything = np.ones((1, len(clusters)))
    return (resampled_difference(a, b, dataset, everything, clusters)[0],
            resampled_difference(a, b, dataset, weights, clusters))


def difference_summary(point: np.ndarray, draws: np.ndarray) -> dict:
    return {m: {"diff": point[i], "ci95": [np.nanpercentile(draws[:, i], 2.5), np.nanpercentile(draws[:, i], 97.5)],
                "share_positive": float(np.nanmean(draws[:, i] > 0))} for i, m in enumerate(METRICS)}


def mean_over_datasets(differences: Dict[str, Dict[str, tuple]]) -> dict:
    """Per comparison, the mean of the per-set differences; each set resamples its own source videos."""
    pairs = set.intersection(*(set(d) for d in differences.values()))
    return {pair: difference_summary(np.mean([d[pair][0] for d in differences.values()], axis=0),
                                     np.mean([d[pair][1] for d in differences.values()], axis=0))
            for pair in sorted(pairs, key=[f"{a} - {b}" for a, b in COMPARISONS].index)}


def deleted_entries(run_dir: Path):
    path = run_dir / "retention_decisions.json"
    if not path.exists():
        return None
    return sum(len(d["deleted"]) for d in json.load(open(path))["sequences"].values())


def unprompted_classes(tables: Dict[str, SequenceTable], class_ids: List[int], names: Dict[int, str]) -> dict:
    pixels = dict(zip(PIXEL_COLUMNS, np.concatenate([t.pixels for t in tables.values()]).sum(axis=0)))
    classes = {}
    for k, c in enumerate(class_ids):
        shown = {tag: int(np.isfinite(t.class_iou[:, k]).sum()) for tag, t in tables.items()}
        prompted = {tag: n for tag, n in shown.items() if c in tables[tag].prompted}
        late = {tag: n for tag, n in shown.items() if c not in tables[tag].prompted and n}
        if prompted or late:
            classes[names[c]] = {"prompted_sequences": len(prompted), "evaluable_frames": sum(prompted.values()),
                                 "unprompted_sequences": sorted(late), "unevaluable_frames": sum(late.values())}
    return {"unprompted_pixel_share": 100 * pixels["unprompted"] / pixels["instrument"], "classes": classes}


def stored_metrics(results: Path, dataset: str, rule: str, run_name) -> dict:
    path = results / "classaware_offline.json" if rule in FUSED_RULES else results / run_name / "metrics.json"
    if not path.exists():
        return {}
    stored = json.load(open(path))
    return stored.get(dataset, {}).get(REFERENCE_KEYS[rule], {}) if rule in FUSED_RULES else stored


def reproduction_check(results: Path, dataset: str, rule: str, run_name, summary: dict) -> dict:
    stored = stored_metrics(results, dataset, rule, run_name)
    pairs = {"biou": "biou", "mciou_star": "mciou_instantiable", "challenge_iou": "ciou_cls_gt"}
    return {mine: {"recomputed": round(summary[mine], 2), "stored": stored[theirs]}
            for mine, theirs in pairs.items() if theirs in stored and summary[mine] is not None}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 2)
    if isinstance(x, np.integer):
        return int(x)
    return x


def evaluate_dataset(dataset: str, root: str, results: Path, pool, n_resamples: int) -> tuple:
    run_dirs = {rule: results / name for rule, name in TEST_RUNS[dataset].items() if (results / name / "preds").is_dir()}
    tables = evaluate_runs(dataset, root, run_dirs, pool)
    for rule, how in FUSED_RULES.items():
        tables[rule] = fuse_runs([tables[p] for p in FUSED_PATHS], how)
    class_ids, names = class_ids_of(dataset), CLASS_NAMES[dataset]
    clusters = sorted({source_video(dataset, tag) for tag in tables["SAM3"]})
    weights = resampling_weights(len(clusters), n_resamples, seed=list(TEST_RUNS).index(dataset))
    out = {"runs": {**TEST_RUNS[dataset], **{rule: f"{how} rule of fuse_paths.py on {' + '.join(TEST_RUNS[dataset][p] for p in FUSED_PATHS)}"
                                             for rule, how in FUSED_RULES.items()}},
           "sam3_deleted_entries": deleted_entries(run_dirs["SAM3"]),
           "bootstrap_clusters": len(clusters), "rules": {}, "per_video": {}, "differences": {}, "checks": {},
           "unprompted": unprompted_classes(tables["SAM3"], class_ids, names)}
    for rule, per_sequence in tables.items():
        out["rules"][rule] = summarize(per_sequence, class_ids, names)
        out["rules"][rule]["missing_predictions"] = sum(t.missing_predictions for t in per_sequence.values())
        out["checks"][rule] = reproduction_check(results, dataset, rule, TEST_RUNS[dataset].get(rule), out["rules"][rule])
        for tag, table in per_sequence.items():
            video = out["per_video"].setdefault(tag, {"prompted": [names[c] for c in table.prompted], "rules": {}})
            video["rules"][rule] = summarize({tag: table}, class_ids, names)
    for tag in out["per_video"]:
        choice = path_choice([tables[p][tag] for p in FUSED_PATHS], "seq")
        online = path_choice([tables[p][tag] for p in FUSED_PATHS], "frame")
        out["per_video"][tag]["two_path_pick"] = FUSED_PATHS[int(choice[0])] if len(choice) else None
        out["per_video"][tag]["online_first_frame_share"] = 100 * float(np.mean(online == 0)) if len(online) else None
    differences = {f"{a} - {b}": paired_difference(tables[a], tables[b], dataset, weights, clusters)
                   for a, b in COMPARISONS if a in tables and b in tables}
    out["differences"] = {pair: difference_summary(*d) for pair, d in differences.items()}
    return rounded(out), differences


def cell(x, signed=False) -> str:
    return "–" if x is None else (f"{x:+.2f}" if signed else f"{x:.2f}")


def interval(d: dict) -> str:
    return f"{d['diff']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"


def unprompted_note(report: dict) -> List[str]:
    lines = [f"Unprompted instruments hold {report['unprompted_pixel_share']:.2f}% of the instrument pixels. "
             "A class absent from the first frame of a sequence cannot be initialized there: those frames are "
             "left out of mcIoU*, of the per-class rows and of trackable bIoU, and count as IoU 0 in Challenge IoU.", ""]
    lines += ["| Class | Sequences where prompted | Evaluable frames | Sequences where it appears unprompted | Frames that cannot be evaluated |",
              "|---|---|---|---|---|"]
    for name, c in report["classes"].items():
        lines.append(f"| {name} | {c['prompted_sequences']} | {c['evaluable_frames']} | "
                     f"{len(c['unprompted_sequences'])} | {c['unevaluable_frames']} |")
    return lines


def dataset_section(dataset: str, d: dict) -> List[str]:
    kept_all = "" if d["sam3_deleted_entries"] is None else f" The SAM3 run deleted {d['sam3_deleted_entries']} memory entries."
    lines = [f"## {DATASET_TITLES[dataset]}", "",
             f"{next(iter(d['rules'].values()))['num_frames']} frames, {len(d['per_video'])} sequences, "
             f"{d['bootstrap_clusters']} source videos (bootstrap unit).", "",
             "Runs: " + "; ".join(f"{RULE_TITLES[rule]} = {run}" for rule, run in d["runs"].items()) + "." + kept_all, "",
             "| Rule | bIoU | Trackable bIoU | Challenge IoU | Composite | mcIoU* | Leak rate | Mislabel rate |",
             "|---|---|---|---|---|---|---|---|"]
    for rule, r in d["rules"].items():
        lines.append(f"| {RULE_TITLES[rule]} | " + " | ".join(cell(r[k]) for k in (
            "biou", "trackable_biou", "challenge_iou", "composite", "mciou_star", "leak_rate", "mislabel_rate")) + " |")
    lines += ["", "Differences with 95% bootstrap intervals over source videos:", "",
              "| Difference | bIoU | Trackable bIoU | Challenge IoU | Composite |", "|---|---|---|---|---|"]
    for pair, diff in d["differences"].items():
        a, b = pair.split(" - ")
        lines.append(f"| {RULE_TITLES[a]} − {RULE_TITLES[b]} | " + " | ".join(interval(diff[m]) for m in METRICS) + " |")
    class_names = list(d["rules"]["SAM3"]["per_class"])
    lines += ["", "Per prompted class, IoU / failure rate (share of frames with IoU < 0.5), in %:", "",
              "| Rule | " + " | ".join(f"{n} ({d['rules']['SAM3']['per_class'][n]['frames']} frames)" for n in class_names) + " |",
              "|---|" + "---|" * len(class_names)]
    for rule, r in d["rules"].items():
        lines.append(f"| {RULE_TITLES[rule]} | " + " | ".join(
            f"{r['per_class'][n]['iou']:.2f} / {r['per_class'][n]['failure_rate']:.2f}" for n in class_names) + " |")
    lines += [""] + unprompted_note(d["unprompted"]) + [""]
    worst = max((abs(c["recomputed"] - c["stored"]) for checks in d["checks"].values() for c in checks.values()), default=None)
    lines += [f"Check: bIoU, mcIoU* and Challenge IoU against the stored metrics.json / classaware_offline.json, "
              f"largest absolute difference {cell(worst)}.", ""]
    return lines


OVERVIEW_PAIRS = ("two-path - Q50", "two-path - SAM3", "Q50 - SAM3", "topk - Q50")
METRIC_TITLES = {"biou": "bIoU", "trackable_biou": "Trackable bIoU", "challenge_iou": "Challenge IoU", "composite": "Composite"}


def overview(datasets: dict, mean_of_sets: dict) -> List[str]:
    lines = ["## Overview: what is left of the two-path tracker's advantage", "",
             "| Test set | Metric | Two-path − Rank rule | Two-path − SAM3 | Rank rule − SAM3 | Top-6 − Rank rule |", "|---|---|---|---|---|---|"]
    blocks = [(DATASET_TITLES[dataset], d["differences"]) for dataset, d in datasets.items()]
    if mean_of_sets:
        blocks.append((f"Mean of the {len(datasets)} test sets", mean_of_sets))
    for title, differences in blocks:
        for m in METRICS:
            lines.append(f"| {title} | {METRIC_TITLES[m]} | " + " | ".join(interval(differences[p][m]) for p in OVERVIEW_PAIRS) + " |")
    return lines + [""]


def per_video_table(dataset: str, d: dict) -> List[str]:
    shown = ("SAM3", "delall", "Q50", "topk", "two-path", "online")
    lines = [f"## {DATASET_TITLES[dataset]}", "", "bIoU / trackable bIoU / Challenge IoU per video.", "",
             "| Video | Frames | Prompted classes | Two-path pick | " + " | ".join(RULE_TITLES[r] for r in shown) + " |",
             "|---|---|---|---|" + "---|" * len(shown)]
    for tag, v in d["per_video"].items():
        triples = [" / ".join(cell(v["rules"][r][k]) for k in ("biou", "trackable_biou", "challenge_iou")) for r in shown]
        lines.append(f"| {tag} | {v['rules']['SAM3']['num_frames']} | {', '.join(v['prompted'])} | "
                     f"{RULE_TITLES[v['two_path_pick']]} | " + " | ".join(triples) + " |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results")
    ap.add_argument("out")
    for dataset in TEST_RUNS:
        ap.add_argument(f"--{dataset}", help=f"data root of {DATASET_TITLES[dataset]}")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets, differences = {}, {}
    with Pool(a.workers) as pool:
        for dataset in TEST_RUNS:
            if getattr(a, dataset):
                datasets[dataset], differences[dataset] = evaluate_dataset(dataset, getattr(a, dataset), Path(a.results), pool, a.resamples)
                print(dataset, json.dumps({rule: {k: r[k] for k in METRICS} for rule, r in datasets[dataset]["rules"].items()}), flush=True)
    mean_of_sets = rounded(mean_over_datasets(differences)) if len(differences) > 1 else {}
    json.dump({"datasets": datasets, "mean_over_test_sets": mean_of_sets}, open(out_dir / "multimetric.json", "w"), indent=1)
    summary = ["# Binary, trackable-only and class-aware metrics of the saved test predictions", "",
               "All values in %. Definitions: scripts/multimetric_offline.py. Intervals: 95% bootstrap over source videos, "
               f"{a.resamples} resamples; the mean over test sets averages the per-set differences.", ""] + overview(datasets, mean_of_sets)
    videos = ["# Per-video results", ""]
    for dataset, d in datasets.items():
        summary += dataset_section(dataset, d)
        videos += per_video_table(dataset, d)
    (out_dir / "summary.md").write_text("\n".join(summary))
    (out_dir / "per_video.md").write_text("\n".join(videos))


if __name__ == "__main__":
    main()
