"""Error object-frames and class-aware metrics of development runs (sprint 2 pilots).

usage: python scripts/pilot_eval.py RESULTS_DIR DATASET DATA_ROOT OUT_JSON RUN [RUN ...]
DATASET is ev17train or cholecdev; RUN names a directory of RESULTS_DIR holding preds/.
Per run: error object-frames as in scripts/correction_schedules.py, split into visible objects with
IoU < 0.5 and absent objects still drawn, overall and per source video; Challenge IoU, trackable
bIoU and their mean (scripts/multimetric_offline.py).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from correction_schedules import object_errors  # noqa: E402
from multimetric_offline import CLASS_NAMES, class_ids_of, evaluate_runs, sequence_index, source_video, summarize  # noqa: E402


def main():
    results, dataset, root, out_json, *runs = sys.argv[1:]
    results = Path(results)
    tags = list(sequence_index(dataset, root))
    report = {}
    gt_visible = {}
    for tag in tags:
        frame_ids, load_gt, prompted, _ = sequence_index(dataset, root)[tag]
        for f in frame_ids[1:]:
            gt = load_gt(f)
            if gt is not None:
                gt_visible.setdefault(tag, {})[int(f)] = {int(c) for c in prompted if (gt == c).any()}
    with Pool(16) as pool:
        tables = evaluate_runs(dataset, root, {r: results / r for r in runs}, pool)
        for run in runs:
            rows = [r for rs in pool.imap_unordered(object_errors, [(dataset, root, str(results / run), t) for t in tags])
                    for r in rs]
            per_video = {}
            for tag, fid, c, err in rows:
                per_video[source_video(dataset, tag)] = per_video.get(source_video(dataset, tag), 0) + err
            visible = sum(err for tag, fid, c, err in rows if c in gt_visible[tag].get(fid, ()))
            summary = summarize(tables[run], class_ids_of(dataset), CLASS_NAMES[dataset])
            report[run] = {"errors": sum(e for *_, e in rows), "errors_visible": visible,
                           "errors_absent": sum(e for *_, e in rows) - visible, "errors_per_video": per_video,
                           **{k: summary[k] for k in ("biou", "trackable_biou", "challenge_iou")},
                           "composite": (summary["trackable_biou"] + summary["challenge_iou"]) / 2}
            print(run, {k: round(v, 2) if isinstance(v, float) else v for k, v in report[run].items() if k != "errors_per_video"},
                  flush=True)
    Path(out_json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
