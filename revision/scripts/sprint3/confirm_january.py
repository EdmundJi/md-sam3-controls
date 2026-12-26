"""SAM3 + linear output gate against SAM3 on CholecInstanceSeg and Cataract-1K (docs/council_20261218/prereg_january.md).
Heads, gate choice and rendering are those of the GraSP and CholecTrack20 confirmations; overlaps go to the class with the higher
presence score in every arm. "cisdry" and "catdry" rehearse the code on training surgeries.
usage: python confirm_january.py training cistrain|cattrain                leave-one-surgery-out reading; writes controls/january_<SET>.json
       python confirm_january.py verdict cisdry|catdry|cistest|cattest      fits, renders, judges; writes controls/january_<SET>.json
       python confirm_january.py describe cisdry|catdry|cistest|cattest     arms without a verdict, only after it; needs the <PREFIX>_REMEDI run
       python confirm_january.py seeds SET                                 after training or verdict: the linear layer refitted from
                                                                           five other random starts, gate thresholds kept
"""
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

import absent_gate as G
import absent_gate2 as G2
import absent_gate3 as G3
import assign_p1 as A
import confirm_fair_baseline as FB
import confirm_grasp as C
import per_class_iou as I
import presence_ba as P
import simple_gates as S
from export_heads import causal_heads, score_with_saved_heads
from gate_curve import CONTROLS, FIXED_GATE
from gate_then_fuse import fuse_frame, logged_candidates, remedi_candidates
from multimetric_offline import CLASS_NAMES, METRICS, evaluate_runs, paired_difference, resampling_weights, sequence_index, source_video

P.REPS = RESAMPLES = 10000
G3.WRONG_COST = WRONG_COST = 8.0
MIN_GAIN, MAX_FWR, MAX_IOU_LOSS, ROUNDING = 0.05, 0.05, 0.5, 1e-9
MIN_POSITIVE = {"cistest": 4, "cattest": 15, "cisdry": 1, "catdry": 1}
SINGLE_SURGERY_DRAWS = 3
OTHER_SEEDS = (1, 2, 3, 4, 5)


def fix_class_count(dataset):
    """A test surgery may show an instrument that no training surgery shows."""
    C.class_count = lambda train: 1 + len(CLASS_NAMES[dataset])


def names(dataset):
    base = f"{G.SETS[dataset][4]}_P1cm"
    return base, f"{base}_Gate3c8h"


def readings(dataset, runs, reference, pool):
    root = G.SETS[dataset][0]
    tags = list(sequence_index(dataset, root))
    videos = sorted({source_video(dataset, t) for t in tags})
    rows = {r: P.rows_of(dataset, root, r, tags, pool) for r in runs}
    tables = evaluate_runs(dataset, root, {r: A.R / r for r in runs}, pool)
    assert all(set(rs) == set(rows[reference]) for rs in rows.values()), "runs cover different frames"
    assert all(set(t) == set(tags) and not any(s.missing_predictions for s in t.values()) for t in tables.values())
    classes = P.eligible(rows[reference])
    per_video = {r: np.array([[P.tally_of(rs, classes, lambda t, v=v: int(source_video(dataset, t) == v))[c]
                               for c in classes] for v in videos], float) for r, rs in rows.items()}
    weights, column = resampling_weights(len(videos), RESAMPLES, 0), METRICS.index("challenge_iou")
    report = {"videos": videos, "segments": len(tags), "classes": classes, "runs": {}, "against_reference": {}}
    for r in runs:
        report["runs"][r] = {"ba": P.ba_of(per_video[r].sum(0)), "fwr": P.false_withdrawal(rows[reference], rows[r]),
                             "challenge_iou": 100 * float(np.nanmean(np.concatenate([tables[r][t].challenge for t in tags])))}
        if r != reference:
            point, draws = paired_difference(tables[r], tables[reference], dataset, weights, videos)
            report["against_reference"][r] = {"ba": C.compare(per_video, r, reference), "challenge_iou": float(point[column]),
                                              "challenge_ci95": np.percentile(draws[:, column], [2.5, 97.5]).tolist()}
    return report


def judge(dataset, report, base, gated):
    test, run = report["against_reference"][gated], report["runs"]
    checks = {"gain_and_interval": test["ba"]["gain"] >= MIN_GAIN - ROUNDING and test["ba"]["ci95"][0] > 0,
              "direction": test["ba"]["positive"] >= MIN_POSITIVE[dataset],
              "false_withdrawal": run[gated]["fwr"] <= MAX_FWR + ROUNDING,
              "challenge_iou": run[gated]["challenge_iou"] >= run[base]["challenge_iou"] - MAX_IOU_LOSS - ROUNDING}
    return {"checks": checks, "confirmed": all(checks.values())}


def verdict(dataset):
    fix_class_count(dataset)
    base, gated = names(dataset)
    tags = list(sequence_index(dataset, G.SETS[dataset][0]))
    C.write_heads(dataset)
    torch.manual_seed(0)
    gate = C.apply_class_gate(dataset, "P1cm")
    with Pool(C.WORKERS) as pool:
        frames = sum(pool.imap(FB.render, [(dataset, t, gate, base, gated) for t in tags]))
        report = readings(dataset, [f"{base}_Fused", f"{gated}_Fused"], f"{base}_Fused", pool)
        by_class_number = readings(dataset, [base, gated], base, pool)
    report = {"gate": gate, "wrong_cost": G3.WRONG_COST, "frames": frames, **judge(dataset, report, f"{base}_Fused", f"{gated}_Fused"), **report,
              "overlap_by_class_number": by_class_number}
    (CONTROLS / f"january_{dataset}.json").write_text(json.dumps(report, indent=1))
    print("VERDICT_WRITTEN", dataset, flush=True)


def training(dataset):
    base, gated = names(dataset)
    here, settings = Path(__file__).parent, {**os.environ, "G3_COST": f"{WRONG_COST:.0f}", "G3_SHARED_HEAD": "1"}
    for script in (["export_heads.py", dataset], ["absent_gate3.py", dataset, base]):
        subprocess.run([sys.executable, str(here / script[0]), *script[1:]], env=settings, check=True)
    gates = json.loads(Path(f"/workspace/sprint2/{gated}.json").read_text())["chosen"]
    tags = list(sequence_index(dataset, G.SETS[dataset][0]))
    with Pool(C.WORKERS) as pool:
        pool.map(FB.render, [(dataset, t, gates[source_video(dataset, t)], base, gated) for t in tags], chunksize=1)
        report = {"gates": gates, **readings(dataset, [f"{base}_Fused", f"{gated}_Fused"], f"{base}_Fused", pool)}
    (CONTROLS / f"january_{dataset}.json").write_text(json.dumps(report, indent=1))
    print("TRAINING_READ", dataset, flush=True)


def head_arrays(base_xy, s, n_classes):
    starts, heads = causal_heads(base_xy, s["first"], n_classes)
    return {f"{s['tag']}_start": np.array(starts), **{f"{s['tag']}_{k}": np.stack(v) for k, v in zip(("w", "b", "seen"), zip(*heads))}}


def write_arm(run, s, hidden_of):
    folder = A.R / run / "preds" / s["tag"]
    folder.mkdir(parents=True, exist_ok=True)
    for f in s["frames"]:
        cv2.imwrite(str(folder / f"{f['fid']:05d}.png"), fuse_frame(s, f, hidden_of(f)))


def hidden_by(gate):
    return lambda f: {t["c"] for t in f["regions"] if G2.withdrawn(t, gate, "final")}


def loaded_segment(dataset, tag):
    root, _, feat_run, *_ = G.SETS[dataset]
    base, _ = names(dataset)
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    s = C.unseen_sequence(dataset, feat_run, tag, frame_ids, load_gt, H, W)
    G.attach_tracks(s, dataset, root, feat_run, base)
    G2.attach_scores(s, C.object_logs(base))
    s["candidates"] = logged_candidates(base, s)
    return s


def seed_segment(task):
    dataset, tag, seed, gate = task
    torch.set_num_threads(1)
    s = loaded_segment(dataset, tag)
    torch.manual_seed(seed)
    score_with_saved_heads(head_arrays(TRAINING_WITHOUT[s["video"]], s, 1 + len(CLASS_NAMES[dataset])), s, "final")
    write_arm(f"{names(dataset)[0]}_Seed{seed}_Fused", s, hidden_by(gate))


def seeds(dataset):
    global TRAINING_WITHOUT
    chosen = json.loads((CONTROLS / f"january_{dataset}.json").read_text())
    tags = list(sequence_index(dataset, G.SETS[dataset][0]))
    videos = {source_video(dataset, t) for t in tags}
    gates = chosen.get("gates") or dict.fromkeys(videos, chosen["gate"])
    if dataset in C.TRAIN:
        train = C.training_sequences(dataset)
        TRAINING_WITHOUT = dict.fromkeys(videos, A.training_set(train, set()))
    else:
        root, probe, feat_run, base_run, _ = G.SETS[dataset]
        train = [A.load_sequence(dataset, root, probe, feat_run, base_run, t, fids, gt, H, W)
                 for t, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
        TRAINING_WITHOUT = {v: A.training_set(train, {v}) for v in videos}
    base, gated = names(dataset)
    arms = [f"{base}_Fused", f"{gated}_Fused", *(f"{base}_Seed{n}_Fused" for n in OTHER_SEEDS)]
    with Pool(C.WORKERS) as pool:
        pool.map(seed_segment, [(dataset, t, n, gates[source_video(dataset, t)]) for n in OTHER_SEEDS for t in tags], chunksize=1)
        report = readings(dataset, arms, arms[0], pool)
    (CONTROLS / f"january_{dataset}_seeds.json").write_text(json.dumps(report, indent=1))
    print("SEEDS_READ", dataset, flush=True)


def describe_segment(task):
    dataset, tag = task
    torch.set_num_threads(1)
    torch.manual_seed(0)
    root, _, feat_run, _, prefix = G.SETS[dataset]
    base, _ = names(dataset)
    _, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    s = loaded_segment(dataset, tag)
    all_labels = np.load(C.heads_file(dataset))
    write_arm(f"{base}_ObjGate_Fused", s, lambda f: {t["c"] for t in f["regions"] if OBJECT_LIMIT is not None and t["obj"] < OBJECT_LIMIT})
    score_with_saved_heads(all_labels, s, "final")
    write_arm(f"{base}_Fixed_Fused", s, hidden_by(FIXED_GATE))
    for i, base_xy in enumerate(SINGLE_SURGERIES):
        score_with_saved_heads(head_arrays(base_xy, s, N_CLASSES), s, "final")
        write_arm(f"{base}_One{i}_Fused", s, hidden_by(FIXED_GATE))
    remedi = f"{prefix}_REMEDI"
    feats = np.load(A.R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    s["candidates"] = remedi_candidates(remedi, tag, (H, W), s["frames"])
    for f in s["frames"]:
        masks = {c: bits for c, (bits, _) in s["candidates"][f["fid"]].items()}
        f["regions"] = G.frame_tracks(maps[f["fid"]].astype(np.float32), load_gt(f["fid"]), masks, f["li"], s["first"], H, W)
    score_with_saved_heads(all_labels, s, "final")
    write_arm(f"{remedi}_Ungated_Fused", s, lambda f: set())
    write_arm(f"{remedi}_Fixed_Fused", s, hidden_by(FIXED_GATE))


def describe(dataset):
    global SINGLE_SURGERIES, N_CLASSES, OBJECT_LIMIT
    assert (CONTROLS / f"january_{dataset}.json").exists(), "the verdict comes first"
    fix_class_count(dataset)
    root, *_, prefix = G.SETS[dataset]
    base, gated = names(dataset)
    train_name, tags = C.TRAIN[dataset], list(sequence_index(dataset, root))
    train = C.training_sequences(dataset)
    N_CLASSES, videos = C.class_count(train), sorted({s["video"] for s in train})
    drawn = np.random.default_rng(0).choice(videos, SINGLE_SURGERY_DRAWS, replace=False).tolist()
    SINGLE_SURGERIES = [A.training_set(train, set(videos) - {v}) for v in drawn]
    arms = [f"{base}_Fused", f"{gated}_Fused", f"{base}_ObjGate_Fused", f"{base}_Fixed_Fused",
            *(f"{base}_One{i}_Fused" for i in range(SINGLE_SURGERY_DRAWS)), f"{prefix}_REMEDI_Ungated_Fused", f"{prefix}_REMEDI_Fixed_Fused"]
    with Pool(C.WORKERS) as pool:
        tracks = [t for ts in pool.imap(S.tracks_of, [(train_name, G.SETS[train_name][0], G.SETS[train_name][3], t)
                                                      for t in C.training_tags(dataset)]) for t in ts]
    OBJECT_LIMIT = S.choose_threshold(tracks)
    with Pool(C.WORKERS) as pool:
        pool.map(describe_segment, [(dataset, t) for t in tags], chunksize=1)
        report = {"single_surgeries": drawn, "object_limit": OBJECT_LIMIT, **readings(dataset, arms, arms[0], pool)}
        report["per_instrument"] = {r: I.readings(dataset, root, r, tags, pool) for r in arms}
    random_control = subprocess.run([sys.executable, str(Path(__file__).with_name("random_withdraw.py")), dataset, root, arms[0], arms[0], arms[1]],
                                    check=True, capture_output=True, text=True).stdout
    report["random_withdrawal"] = json.loads(random_control.strip().splitlines()[-1])
    (CONTROLS / f"january_{dataset}_describe.json").write_text(json.dumps(report, indent=1))
    print("DESCRIBED", dataset, flush=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    {"training": training, "verdict": verdict, "describe": describe, "seeds": seeds}[sys.argv[1]](*sys.argv[2:])
