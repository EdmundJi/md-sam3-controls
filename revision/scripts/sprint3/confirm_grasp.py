"""One-shot GraSP confirmation (docs/council_20261218/prereg_grasp.md). Everything fitted or chosen comes from the
training surgeries; "graspdry" rehearses the code with CASE021 as the test set and the other seven as training set.
"ct20test" and "ct20dry" (VID110) do the same for CholecTrack20 (prereg_ct20.md).
usage: python confirm_grasp.py heads graspdry|grasptest|ct20dry|ct20test
       python confirm_grasp.py gate graspdry|grasptest ARM          class-head gate on ARM -> <ARM>_Gate3c8h
       python confirm_grasp.py controls graspdry|grasptest ARM      object-score, prior and detector gates on ARM
       python confirm_grasp.py verdict graspdry|grasptest
ARM is a run-name suffix that exists for both prefixes (GRASPtr_<ARM> and GRASPte_<ARM>).
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

import absent_gate as G
import absent_gate2 as G2
import absent_gate3 as G3
import assign_p1 as A
import det_gate as D
import presence_ba as P
import simple_gates as S
from absent_eval import R
from export_heads import causal_heads, score_with_saved_heads
from random_withdraw import random_report
from multimetric_offline import evaluate_runs, sequence_index, source_video
from src.data.extra_datasets import (CAT_REHEARSAL_CASES, CAT_TEST_CASES, CIS_REHEARSAL_VIDEOS, CIS_TEST_VIDEOS, CT20_REHEARSAL_VIDEOS, CT20_TEST_VIDEOS, GRASP_REHEARSAL_CASES,
                                     GRASP_TEST_CASES)

TRAIN = {"grasptest": "grasptrain", "graspdry": "grasptrain", "ct20test": "ct20train", "ct20dry": "ct20train",
         "cistest": "cistrain", "cisdry": "cistrain", "cattest": "cattrain", "catdry": "cattrain"}
TRAIN_PROBE_ONCE = {"grasptrain": "PROBE_grasptr_once", "ct20train": "PROBE_ct20tr_once"}
REHEARSED = {"graspdry": GRASP_REHEARSAL_CASES, "ct20dry": CT20_REHEARSAL_VIDEOS, "cisdry": CIS_REHEARSAL_VIDEOS,
             "catdry": CAT_REHEARSAL_CASES}
MAIN = "VM50Q_Gate3c8h"
BASE = "P1cm"
CONTROLS = ("P1cm", "P1Q50cm", "P1cm_ObjGate3c8", "P1cm_Prior", "P1cm_DetGate3c8")
SECONDARY = ("P1cm_Gate3c8h", "P1Q50cm_Gate3c8h")
DESCRIPTIVE = ("VM50Q", "VM50_Gate3c8h", "P1Q50cm_ObjGate3c8", "P1Q50cm_Prior", "P1Q50cm_DetGate3c8")
MIN_GAIN, MAX_FWR, MAX_IOU_LOSS, MIN_POSITIVE = 0.05, 0.05, 0.5, 4
ROUNDING = 1e-9
EXPECTED = {"grasptest": (GRASP_TEST_CASES, 71), "graspdry": (GRASP_REHEARSAL_CASES, 4),
            "ct20test": (CT20_TEST_VIDEOS, 20), "ct20dry": (CT20_REHEARSAL_VIDEOS, 3),
            "cistest": (CIS_TEST_VIDEOS, None), "cisdry": (CIS_REHEARSAL_VIDEOS, 3), "cattest": (CAT_TEST_CASES, None), "catdry": (CAT_REHEARSAL_CASES, 1)}
SUBSET_SWITCHES = ("SEQ_EVERY", "SEQ_FROM", "SEQ_TAGS", "OUT_SUFFIX", "HEADS_FILE", "HEADS_OUT", "MDSAM3_NUM_MASKMEM")
WORKERS = int(os.environ.get("EVAL_WORKERS", 5))


def training_tags(dataset):
    train = TRAIN[dataset]
    index = sequence_index(train, G.SETS[train][0])
    return {t: v for t, v in index.items() if source_video(train, t) not in REHEARSED.get(dataset, ())}


def require_complete(dataset, index):
    cases, segments = EXPECTED[dataset]
    found = {source_video(dataset, t) for t in index}
    switches = [k for k in SUBSET_SWITCHES if k in os.environ]
    if found != cases or segments not in (None, len(index)) or switches:
        raise RuntimeError(f"incomplete set: {sorted(found)}, {len(index)} segments, switches {switches}")


def training_sequences(dataset):
    root, probe, feat_run, base_run, _ = G.SETS[TRAIN[dataset]]
    return [A.load_sequence(TRAIN[dataset], root, probe, feat_run, base_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in training_tags(dataset).items()]


def unseen_sequence(dataset, feat_run, tag, frame_ids, load_gt, H, W):
    feats = np.load(A.R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    first, frames = {}, []
    for li, fid in enumerate(frame_ids):
        gt = load_gt(fid)
        if gt is None:
            continue
        fmap = maps[int(fid)].astype(np.float32)
        for c in np.unique(gt[gt > 0]):
            first.setdefault(int(c), (li, A.pooled(fmap, gt == c)))
        frames.append(dict(li=li, fid=int(fid), dets=[]))
    return dict(tag=tag, video=source_video(dataset, tag), frames=frames, first=first, H=H, W=W)


def unseen_sequences(dataset):
    root, _, feat_run, _, _ = G.SETS[dataset]
    return [unseen_sequence(dataset, feat_run, tag, fids, gt, H, W)
            for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]


def class_count(train):
    return 1 + max(c for s in train for c in s["first"])


def heads_file(dataset):
    return f"/workspace/sprint2/heads_{dataset}.npz"


def write_heads(dataset):
    require_complete(dataset, sequence_index(dataset, G.SETS[dataset][0]))
    train = training_sequences(dataset)
    base_xy, n_classes = A.training_set(train, set()), class_count(train)
    arrays = {}
    for s in unseen_sequences(dataset):
        starts, heads = causal_heads(base_xy, s["first"], n_classes)
        arrays[f"{s['tag']}_start"] = np.array(starts)
        for name, values in zip(("w", "b", "seen"), zip(*heads)):
            arrays[f"{s['tag']}_{name}"] = np.stack(values)
    np.savez(os.environ.get("HEADS_OUT", heads_file(dataset)), **arrays)


def object_logs(run):
    return json.load(open(A.R / run / "object_logs.json"))


def apply_class_gate(dataset, arm):
    root, _, feat_run, _, prefix = G.SETS[dataset]
    train_root, _, train_feat, _, train_prefix = G.SETS[TRAIN[dataset]]
    train, unseen = training_sequences(dataset), unseen_sequences(dataset)
    for seqs, name, r, feat, run in ((train, TRAIN[dataset], train_root, train_feat, f"{train_prefix}_{arm}"),
                                     (unseen, dataset, root, feat_run, f"{prefix}_{arm}")):
        logs = object_logs(run)
        for s in seqs:
            G.attach_tracks(s, name, r, feat, run)
            G2.attach_scores(s, logs)
    gate = G3.choose_gate(train, None, class_count(train))
    heads = np.load(heads_file(dataset))
    for s in unseen:
        score_with_saved_heads(heads, s, "final")
        s["gate"] = gate
    G.write(unseen, f"{prefix}_{arm}", f"{prefix}_{arm}_Gate3c8h")
    print(json.dumps({"arm": arm, "gate": gate}), flush=True)
    return gate


def apply_control_gates(dataset, arm):
    root, probe, _, _, prefix = G.SETS[dataset]
    train_name = TRAIN[dataset]
    train_root, *_, train_prefix = G.SETS[train_name]
    tags, train_tags = list(sequence_index(dataset, root)), list(training_tags(dataset))
    run = f"{prefix}_{arm}"
    with Pool(WORKERS) as pool:
        train = [t for ts in pool.imap(D.with_detector_score, [
            (train_name, train_root, f"{train_prefix}_{arm}", t, TRAIN_PROBE_ONCE[train_name]) for t in train_tags]) for t in ts]
        unseen = [t for ts in pool.imap(D.with_detector_score, [(dataset, root, run, t, probe) for t in tags]) for t in ts]
        obj, det = S.choose_threshold(train), S.choose_threshold(train, "det", D.DET)
        prior = S.mostly_absent(train)
        rules = {"ObjGate3c8": lambda t: obj is not None and t["obj"] < obj, "Prior": lambda t: t["c"] in prior,
                 "DetGate3c8": lambda t: det is not None and t["det"] < det}
        for name, rule in rules.items():
            drop = {tag: {} for tag in tags}
            for t in filter(rule, unseen):
                drop[t["tag"]].setdefault(t["fid"], set()).add(t["c"])
            pool.map(S.render, [(run, f"{run}_{name}", tag, drop[tag]) for tag in tags])
    print(json.dumps({"arm": arm, "obj": obj, "det": det, "prior": sorted(prior)}), flush=True)


def sign_flip_p(differences):
    differences = differences[np.isfinite(differences)]
    flips = np.array(list(itertools.product((1, -1), repeat=len(differences)))) @ differences
    return float((flips >= differences.sum() - 1e-12).mean())


def compare(per_video, main, other):
    names = len(per_video[main])
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.choice(names, names), minlength=names) for _ in range(P.REPS)]
    boot = [P.ba_of(np.tensordot(w, per_video[main], 1)) - P.ba_of(np.tensordot(w, per_video[other], 1)) for w in draws]
    cases = np.array([P.ba_of(a) - P.ba_of(b) for a, b in zip(per_video[main], per_video[other])])
    return {"gain": P.ba_of(per_video[main].sum(0)) - P.ba_of(per_video[other].sum(0)),
            "ci95": np.nanpercentile(boot, [2.5, 97.5]).tolist(), "per_case": cases.round(4).tolist(),
            "positive": int((cases > 0).sum()), "sign_flip_p": sign_flip_p(cases)}


def judge(per_video, fwr, iou):
    primary_tests = {r: compare(per_video, MAIN, r) for r in CONTROLS}
    primary = {"gain_and_interval": all(t["gain"] >= MIN_GAIN - ROUNDING and t["ci95"][0] > 0 for t in primary_tests.values()),
               "direction": all(t["positive"] >= MIN_POSITIVE for t in primary_tests.values()),
               "false_withdrawal": fwr <= MAX_FWR + ROUNDING,
               "challenge_iou": iou[MAIN] >= iou[BASE] - MAX_IOU_LOSS - ROUNDING}
    report = {"primary_tests": primary_tests, "primary": primary, "primary_passed": all(primary.values())}
    if not report["primary_passed"]:
        return {**report, "secondary": "not tested"}
    secondary_tests = {r: compare(per_video, MAIN, r) for r in SECONDARY}
    return {**report, "secondary_tests": secondary_tests, "secondary_passed": all(
        t["gain"] > 0 and t["ci95"][0] > 0 and t["positive"] >= MIN_POSITIVE for t in secondary_tests.values())}


def verdict(dataset):
    root, *_, prefix = G.SETS[dataset]
    index = sequence_index(dataset, root)
    require_complete(dataset, index)
    tags = list(index)
    videos = sorted({source_video(dataset, t) for t in tags})
    runs = (*CONTROLS, *SECONDARY, MAIN, *DESCRIPTIVE)
    random_withdrawal = json.load(open(random_report(f"{prefix}_{MAIN}")))
    with Pool(WORKERS) as pool:
        rows = {r: P.rows_of(dataset, root, f"{prefix}_{r}", tags, pool) for r in runs}
        tables = evaluate_runs(dataset, root, {r: R / f"{prefix}_{r}" for r in (BASE, MAIN)}, pool)
    assert all(set(rs) == set(rows[BASE]) for rs in rows.values()), "runs cover different frames"
    assert all(set(t) == set(tags) and not any(s.missing_predictions for s in t.values()) for t in tables.values())
    iou = {r: 100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in tags]))) for r in tables}
    classes = P.eligible(rows[BASE])
    per_video = {r: np.array([[P.tally_of(rs, classes, lambda t, v=v: int(source_video(dataset, t) == v))[c]
                               for c in classes] for v in videos], float) for r, rs in rows.items()}
    fwr = P.false_withdrawal(rows[BASE], rows[MAIN])
    print(json.dumps({"videos": videos, "segments": len(tags), "classes": classes,
                      "ba": {r: P.ba_of(v.sum(0)) for r, v in per_video.items()}, "fwr": fwr, "challenge_iou": iou,
                      "random_withdrawal": random_withdrawal,
                      **judge(per_video, fwr, iou)}, indent=1))


if __name__ == "__main__":
    torch.manual_seed(0)
    {"heads": write_heads, "gate": apply_class_gate, "controls": apply_control_gates, "verdict": verdict}[sys.argv[1]](*sys.argv[2:])
