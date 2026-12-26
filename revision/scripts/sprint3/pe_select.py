"""Preregistered P-E reading (prereg.md + prereg_addendum.md of 20261218-2020_sam3seg).

For each held-out Cholec source video, the motion threshold is the largest of 3-6 whose P1 Challenge IoU drop
against the full-frame P1 run stays below 0.75 on the other videos (3 if none does); the held-out video then
takes that threshold's predictions. The stitched run is written for scripts/pilot_eval.py, for P1 and for P0.
usage: python pe_select.py  (on the server)
"""
import json
import shutil
from multiprocessing import Pool
from pathlib import Path

from multimetric_offline import CLASS_NAMES, class_ids_of, evaluate_runs, source_video, summarize

R = Path("/workspace/results/ipcai")
ROOT = "/workspace/data/CholecSeg8k"
THRESHOLDS = (3, 4, 5, 6)
LIMIT = 0.75


def chiou(table, tags):
    return summarize({t: table[t] for t in tags}, class_ids_of("cholecdev"), CLASS_NAMES["cholecdev"])["challenge_iou"]


def choose(full, prefix, tables):
    tags = list(tables[full])
    chosen = {}
    for v in sorted({source_video("cholecdev", t) for t in tags}):
        inner = [t for t in tags if source_video("cholecdev", t) != v]
        base = chiou(tables[full], inner)
        ok = [m for m in THRESHOLDS if base - chiou(tables[f"{prefix}{m}"], inner) < LIMIT]
        chosen[v] = max(ok) if ok else THRESHOLDS[0]
    return chosen


def stitch(chosen, prefix, out_name, tags):
    for t in tags:
        src = R / f"{prefix}{chosen[source_video('cholecdev', t)]}" / "preds" / t
        dst = R / out_name / "preds" / t
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    keyframes = {}
    for t in tags:
        log = json.load(open(R / f"{prefix}{chosen[source_video('cholecdev', t)]}" / "keyframes.json"))[t]
        keyframes[t] = {k: v for k, v in log.items() if k != "keys"}
    (R / out_name / "keyframes.json").write_text(json.dumps(keyframes, indent=1))
    return chosen


def main():
    runs = {"P1full": "DEVcholecL_P1keep", "P0full": "DEVcholecL_keepFeat",
            **{f"DEVcholecL_P1KFm{m}": f"DEVcholecL_P1KFm{m}" for m in THRESHOLDS},
            **{f"DEVcholecL_keepKFm{m}": f"DEVcholecL_keepKFm{m}" for m in THRESHOLDS}}
    with Pool(16) as pool:
        tables = evaluate_runs("cholecdev", ROOT, {k: R / v for k, v in runs.items()}, pool)
    tables["DEVcholecL_P1full"], tables["DEVcholecL_keepfull"] = tables.pop("P1full"), tables.pop("P0full")
    chosen = choose("DEVcholecL_P1full", "DEVcholecL_P1KFm", tables)
    tags = list(tables["DEVcholecL_P1full"])
    stitch(chosen, "DEVcholecL_P1KFm", "DEVcholecL_P1KFsel", tags)
    stitch(chosen, "DEVcholecL_keepKFm", "DEVcholecL_keepKFsel", tags)
    report = {"chosen": chosen}
    for p in ("P1", "P0"):
        log = json.load(open(R / f"DEVcholecL_{'P1' if p == 'P1' else 'keep'}KFsel" / "keyframes.json"))
        report[f"{p}_keyframe_share"] = sum(v["keyframes"] for v in log.values()) / sum(v["frames"] for v in log.values())
    Path("/workspace/sprint2/pe_select.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
