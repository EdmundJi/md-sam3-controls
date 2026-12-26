"""Batch 27b (docs/council_20261218/sprint3_lines.md): output gates on the ReMeDI memory tracks before their reliability-weighted fusion, so that a hidden class gives its pixels back.
usage: python gate_then_fuse.py DATASET SOURCE_SUFFIX [HEAD_NAME=PREDS_DIR ...]     (SOURCE_SUFFIX P1 takes the unmodified SAM3 tracks, batch 27c; PARTNER-* the partner's trackers, batch 28; env POOL, default 3; needs the GateCurve_P1 run; writes controls/gate_then_fuse_<SOURCE_SUFFIX>_<DATASET>.json)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

import absent_gate as G
import absent_gate2  # noqa: F401  (makes G.withdrawn read a gate as (h, o))
import assign_p1 as A
import presence_ba as P
from gate_curve import CONTROLS, FIXED_GATE, WORKERS, load
from head_gate import drawn_classes
from multimetric_offline import evaluate_runs, sequence_index
from remedi_identity import ClassTrack
from score_batch_b import SOURCES


def class_tracks(run, tag, shape):
    evidence = dict(np.load(A.R / run / "remedi" / f"{tag}.npz"))
    masks = dict(np.load(A.R / run / "class_masks" / f"{tag}.npz"))
    names = sorted(p.name for p in (A.R / f"{run}_fused" / "preds" / tag).iterdir())
    position = {int(Path(n).stem): i for i, n in enumerate(names)}
    return {c: ClassTrack(evidence, masks, c, shape, position) for c in sorted({int(k[1:].split("_")[0]) for k in evidence})}


def remedi_candidates(run, tag, shape, frames):
    tracks = class_tracks(run, tag, shape)
    return {f["fid"]: {c: (np.packbits(v.mask(f["li"])), float(v.reliability[v.at[f["li"]]])) for c, v in tracks.items() if f["li"] in v.at}
            for f in frames}


def logged_candidates(run, s):
    log = json.loads((A.R / run / "object_logs.json").read_text())[s["tag"]]
    presence = {int(c): {li: 1.0 if li == s["first"][int(c)][0] else 2 / (1 + np.exp(-x)) - 1 for li, x in zip(v["frames"], v["obj_score_logits"])}
                for c, v in log.items()}
    masks, _ = G.class_masks(run, s["tag"])
    return {f["fid"]: {c: (bits, presence[c][f["li"]]) for c, bits in masks.get(f["fid"], {}).items()} for f in s["frames"]}


def fuse_frame(s, f, hidden):
    label, best = np.zeros(s["mask_shape"], np.uint8), np.full(s["mask_shape"], -1.0, np.float32)
    for c, (bits, reliability) in s["candidates"][f["fid"]].items():
        if c not in hidden:
            wins = G.unpack(bits, *s["mask_shape"]) & (reliability > best)
            label[wins], best[wins] = c, reliability
    return label


def load_tracks(task):
    dataset, tag, run = task
    s = load((dataset, tag, run is not None))
    if run is None:
        return s
    root, feat_run = G.SETS[dataset][0], G.SETS[dataset][2]
    (H, W), load_gt = s["mask_shape"], sequence_index(dataset, root)[tag][1]
    feats = np.load(A.R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    s["candidates"] = remedi_candidates(run, tag, (H, W), s["frames"]) if (A.R / run / "remedi").exists() else logged_candidates(run, s)
    for f in s["frames"]:
        li, fid = f["li"], f["fid"]
        f["regions"] = G.frame_tracks(maps[fid].astype(np.float32), load_gt(fid), {c: b for c, (b, _) in s["candidates"][fid].items()}, li, s["first"], H, W)
        if (A.R / f"{run}_fused").exists():
            saved = cv2.imread(str(A.R / f"{run}_fused" / "preds" / tag / f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(saved, fuse_frame(s, f, set())), (tag, fid)
    return s


def render(task):
    run, held, train, folder = task
    torch.set_num_threads(1)
    torch.manual_seed(0)
    chosen = [s for s in SEQS if s["video"] == held and "candidates" in s]
    n_classes = 1 + max(c for s in SEQS for c in s["first"])
    base_xy = A.training_set(SEQS, {s["video"] for s in SEQS} - set(train)) if train else None
    for s in chosen:
        out = A.R / run / "preds" / s["tag"]
        out.mkdir(parents=True, exist_ok=True)
        if train:
            A.score_sequence(base_xy, s, n_classes, "final")
        for f in s["frames"]:
            if train:
                hidden = {t["c"] for t in f["regions"] if G.withdrawn(t, FIXED_GATE, "final")}
            elif folder is None:
                hidden = set()
            else:
                hidden = {t["c"] for t in f["regions"]} - drawn_classes(Path(folder) / s["tag"] / f"{f['fid']:05d}.png")
            cv2.imwrite(str(out / f"{f['fid']:05d}.png"), fuse_frame(s, f, hidden))


def main():
    global SEQS
    dataset, suffix, heads = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
    root, prefix = G.SETS[dataset][0], G.SETS[dataset][4]
    source, p1 = G.SETS[dataset][3] if suffix == "P1" else f"{prefix}_{suffix}", f"{prefix}_GateCurve_P1"
    tags = list(sequence_index(dataset, root))
    scored = tags[::SOURCES[dataset][1]]
    with Pool(WORKERS) as pool:
        SEQS = pool.map(load_tracks, [(dataset, t, source if t in set(scored) else None) for t in tags], chunksize=1)
    draws = json.load(open(CONTROLS / "surgery_draws.json"))[dataset]
    levels = {"1": "1", "all": max(draws, key=int)}
    videos = sorted({s["video"] for s in SEQS if "candidates" in s})
    plans = {f"linear{n}_d{d}": draws[k][d] for n, k in levels.items() for d in draws[k]}
    runs = {name: f"{prefix}_{suffix}_GateFirst_{name}" for name in ("ungated", *plans, *heads)}
    tasks = [(runs[n], v, plans[n][v] if n in plans else None, heads.get(n)) for n in runs for v in videos]
    with Pool(WORKERS) as pool:
        pool.map(render, tasks, chunksize=1)
        names = {"P1": p1, **runs}
        rows = {r: P.rows_of(dataset, root, r, scored, pool) for r in names.values()}
        tables = evaluate_runs(dataset, root, {r: A.R / r for r in names.values()}, pool)
    classes, report = P.eligible(rows[p1]), {}
    for name, r in names.items():
        report[name] = {"ba": round(P.mean_ba(P.tally_of(rows[r], classes)), 4),
                        "fwr": round(P.false_withdrawal(rows[p1], rows[r]), 4),
                        "challenge_iou": round(100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in scored]))), 2)}
        print(dataset, name, json.dumps(report[name]), flush=True)
    (CONTROLS / f"gate_then_fuse_{suffix}_{dataset}.json").write_text(json.dumps(report, indent=1))
    print("GATEFIRST", dataset, flush=True)


if __name__ == "__main__":
    main()
