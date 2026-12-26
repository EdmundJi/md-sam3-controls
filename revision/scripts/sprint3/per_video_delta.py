"""ChIoU per source video, and the gain without the source video whose removal lowers the whole-set gain most.
usage: python per_video_delta.py DATASET DATA_ROOT BASE RUN [RUN ...]"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

from multimetric_offline import CLASS_NAMES, class_ids_of, evaluate_runs, source_video, summarize

R = Path("/workspace/results/ipcai")
dataset, root, base, *runs = sys.argv[1:]
with Pool(16) as pool:
    tables = evaluate_runs(dataset, root, {r: R / r for r in [base, *runs]}, pool)
tags = list(tables[base])
videos = sorted({source_video(dataset, t) for t in tags})
chiou = lambda run, ts: summarize({t: tables[run][t] for t in ts}, class_ids_of(dataset), CLASS_NAMES[dataset])["challenge_iou"]
for run in runs:
    gain = chiou(run, tags) - chiou(base, tags)
    per = {v: round(chiou(run, [t for t in tags if source_video(dataset, t) == v]) - chiou(base, [t for t in tags if source_video(dataset, t) == v]), 2) for v in videos}
    without = {v: chiou(run, [t for t in tags if source_video(dataset, t) != v]) - chiou(base, [t for t in tags if source_video(dataset, t) != v]) for v in videos}
    top = max(videos, key=lambda v: gain - without[v])
    print(run, "gain", round(gain, 2), "per-video", per, "| without largest contributor", top, round(without[top], 2))
