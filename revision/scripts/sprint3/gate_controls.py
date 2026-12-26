"""Batch 15 (docs/council_20261218/sprint3_lines.md): a whole-frame presence classifier and a prompt-free region head as
alternatives to the class-head gate, and the gate's readings against the number of annotated surgeries. Development
sets, P1 tracks, no re-rendering: a class is shown when its track covers more than 0.1% of the frame and is kept.
usage: python gate_controls.py DATASET [main] (main: only the current class head, with its saved thresholds; env POOL, default 8; writes /workspace/initexp/controls/<DATASET>.json)
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import absent_gate as G
import absent_gate2 as G2
import absent_gate3 as G3
import assign_p1 as A
import presence_ba as P
from multimetric_offline import sequence_index, source_video

OUT = Path("/workspace/initexp/controls")
COUNTS, DRAWS, FIXED_GATE = (1, 2, 3, 5), 3, (0.1, None)
EVERY = {"grasptrain": 5}
COST = 8


def frame_descriptor(fmap):
    parts = [fmap.mean((1, 2)), fmap.max((1, 2))]
    return np.concatenate([p / (np.linalg.norm(p) + 1e-8) for p in parts])


def load(task):
    dataset, tag = task
    root, probe, feat_run, base_run, _ = G.SETS[dataset]
    frame_ids, load_gt, _, (H, W) = sequence_index(dataset, root)[tag]
    s = A.load_sequence(dataset, root, probe, feat_run, base_run, tag, frame_ids, load_gt, H, W)
    G.attach_tracks(s, dataset, root, feat_run, base_run)
    G2.attach_scores(s, json.load(open(A.R / base_run / "object_logs.json")))
    feats = np.load(A.R / feat_run / "features" / f"{tag}.npz")
    maps = {int(f): m for f, m in zip(feats["frame_ids"], feats["maps"])}
    x, y = A.training_set([s], set())
    truth = {f["li"]: set(np.unique(load_gt(f["fid"]))) - {0} for f in s["frames"]}
    frames = [dict(li=f["li"], frame_desc=frame_descriptor(maps[f["fid"]].astype(np.float32)), present=truth[f["li"]],
                   tracks=[{k: t[k] for k in ("c", "desc", "absent", "correct", "obj")} for t in f["regions"]]) for f in s["frames"]]
    rows = [(li, c, c in truth[li]) for li in truth for c, (start, _) in s["first"].items() if li > start]
    return dict(tag=tag, video=s["video"], first=s["first"], frames=frames, rows=rows, x=x, y=y)


def fit_frames(seqs, n_classes):
    frames = [f for s in seqs for f in s["frames"][::2]]
    x = torch.tensor(np.stack([f["frame_desc"] for f in frames]), dtype=torch.float32) * 10
    y = torch.tensor([[float(c in f["present"]) for c in range(1, n_classes)] for f in frames])
    positive = y.sum(0).clamp(min=1)
    weight = torch.where(y > 0, len(y) / (2 * positive), len(y) / (2 * (len(y) - positive).clamp(min=1)))
    layer = torch.nn.Linear(x.shape[1], n_classes - 1)
    opt = torch.optim.LBFGS(layer.parameters(), max_iter=300)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(layer(x), y, weight=weight) + 1e-3 * layer.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
    return lambda desc: 1 / (1 + np.exp(-(w @ (desc * 10) + b)))


def linear(x, y, n_classes, allowed):
    layer = A.fit(x, y, n_classes)
    w, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()

    def probabilities(desc):
        logits = np.where(allowed, w @ (desc * 10) + b, -np.inf)
        e = np.exp(logits - logits.max())
        return e / e.sum()
    return probabilities


def pooled_samples(seqs):
    return [d for s in seqs for d in s["x"]], [c for s in seqs for c in s["y"]]


def frame_scores(train, held, n_classes):
    classify = fit_frames(train, n_classes)
    return [[(t, float(classify(f["frame_desc"])[t["c"] - 1])) for f in s["frames"] for t in f["tracks"]] for s in held]


def region_scores(train, held, n_classes):
    x, y = pooled_samples(train)
    allowed = np.isin(np.arange(n_classes), [0, *y])
    probabilities = linear(x, y, n_classes, allowed)
    return [[(t, float(probabilities(t["desc"])[t["c"]])) for f in s["frames"] for t in f["tracks"]] for s in held]


def prompted_scores(train, held, n_classes):
    x, y = pooled_samples(train)
    out = []
    for s in held:
        starts, scored = sorted({li for li, _ in s["first"].values()}), []
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else float("inf")
            seen = {c: d for c, (li, d) in s["first"].items() if li <= start}
            own = [(d, c) for c, d in seen.items() if d is not None for _ in range(20)]
            probabilities = linear(x + [d for d, _ in own], y + [c for _, c in own], n_classes,
                                   np.isin(np.arange(n_classes), [0, *seen]))
            scored += [(t, float(probabilities(t["desc"])[t["c"]])) for f in s["frames"] if start <= f["li"] < end
                       for t in f["tracks"]]
        out.append(scored)
    return out


SCORERS = {"FrameGate": frame_scores, "RegionNoPrompt": region_scores, "ClassHead": prompted_scores}


def withdrawn(track, p, gate):
    return p < gate[0] or (gate[1] is not None and track["obj"] < gate[1])


def objective(scored, gate):
    return sum(1 if t["absent"] else -COST if t["correct"] else 0 for seq in scored for t, p in seq if withdrawn(t, p, gate))


def start_worker(seqs):
    global SEQS, N_CLASSES
    SEQS, N_CLASSES = seqs, 1 + max(c for s in seqs for c in s["first"])
    torch.set_num_threads(1)


def score_fold(task):
    kind, train_videos, held_video = task
    torch.manual_seed(0)
    held = [s for s in SEQS if s["video"] == held_video]
    scored = SCORERS[kind]([s for s in SEQS if s["video"] in train_videos], held, N_CLASSES)
    return [[({k: t[k] for k in ("absent", "correct", "obj", "c")}, p) for t, p in seq] for seq in scored]


def nested_gate(inner):
    eligible = [g for g in G2.G.GATES if sum(objective(scored, g) > 0 for scored in inner) >= G3.MIN_VIDEOS]
    return max(eligible, key=lambda g: sum(objective(s, g) for s in inner)) if eligible else G3.NO_GATE


def readings(seqs, scored_by_tag, gate_of, eligible):
    tally, right, lost = {c: np.zeros(4) for c in eligible}, 0, 0
    for s in seqs:
        flat = [(f["li"], t) for f in s["frames"] for t in f["tracks"]]
        kept = {(li, t["c"]) for (li, t), (_, p) in zip(flat, scored_by_tag[s["tag"]]) if not withdrawn(t, p, gate_of[s["video"]])}
        for (li, t) in flat:
            if t["correct"]:
                right, lost = right + 1, lost + ((li, t["c"]) not in kept)
        for li, c, present in s["rows"]:
            if c in tally:
                tally[c][(0 if present else 2) + int(((li, c) in kept) != present)] += 1
    return {"ba": round(P.ba_of(np.stack([tally[c] for c in eligible])), 4), "fwr": round(lost / right, 4)}


def eligible_classes(seqs):
    rows = [(c, present) for s in seqs for _, c, present in s["rows"]]
    return sorted(c for c in {c for c, _ in rows} if min(rows.count((c, True)), rows.count((c, False))) >= P.MIN_SUPPORT)


def main():
    dataset = sys.argv[1]
    tags = list(sequence_index(dataset, G.SETS[dataset][0]))
    with Pool(int(os.environ.get("POOL", 8))) as pool:
        seqs = pool.map(load, [(dataset, t) for t in tags], chunksize=1)
    eligible = eligible_classes(seqs)
    videos = sorted({s["video"] for s in seqs})
    curve_seqs = seqs[::EVERY.get(dataset, 1)]
    keep, curve_eligible = {s["tag"] for s in curve_seqs}, eligible_classes(curve_seqs)
    report = {"classes": eligible, "videos": len(videos)}
    ungated = {s["tag"]: [(t, 1.0) for f in s["frames"] for t in f["tracks"]] for s in seqs}
    report["P1"] = readings(seqs, ungated, dict.fromkeys(videos, (0.0, None)), eligible)
    others = {v: tuple(o for o in videos if o != v) for v in videos}
    if sys.argv[2:] == ["main"]:
        from init_eval import saved_gates
        with Pool(int(os.environ.get("POOL", 8)), start_worker, (seqs,)) as pool:
            outer = pool.map(score_fold, [("ClassHead", others[v], v) for v in videos], chunksize=1)
        by_tag = {s["tag"]: sc for v, found in zip(videos, outer) for s, sc in zip([s for s in seqs if s["video"] == v], found)}
        got = {"P1": report["P1"], "ClassHead": readings(seqs, by_tag, saved_gates(G.SETS[dataset][-1], "P1"), eligible)}
        (OUT / f"{dataset}_main.json").write_text(json.dumps(got))
        print("MAIN", dataset, got, flush=True)
        return
    with Pool(int(os.environ.get("POOL", 8)), start_worker, (seqs,)) as pool:
        for kind in ("FrameGate", "RegionNoPrompt"):
            inner = [(kind, tuple(o for o in others[v] if o != i), i) for v in videos for i in others[v]]
            unique = list({(k, tr, i): None for k, tr, i in inner})
            scores = dict(zip(unique, pool.map(score_fold, unique, chunksize=1)))
            gates = {v: nested_gate([scores[kind, tuple(o for o in others[v] if o != i), i] for i in others[v]]) for v in videos}
            outer = dict(zip(videos, pool.map(score_fold, [(kind, others[v], v) for v in videos], chunksize=1)))
            by_tag = {s["tag"]: sc for v in videos for s, sc in zip([s for s in seqs if s["video"] == v], outer[v])}
            report[kind] = {**readings(seqs, by_tag, gates, eligible), "gates": gates}
            print(dataset, kind, report[kind], flush=True)
        rng, tasks = np.random.default_rng(0), []
        for n in (*[n for n in COUNTS if n < len(videos) - 1], len(videos) - 1):
            for draw in range(DRAWS if n < len(videos) - 1 else 1):
                tasks += [(n, draw, v, tuple(rng.choice(others[v], n, replace=False))) for v in videos]
        found = pool.map(score_fold, [("ClassHead", tr, v) for _, _, v, tr in tasks], chunksize=1)
    curve = {}
    for (n, draw, v, _), scored in zip(tasks, found):
        curve.setdefault((n, draw), {}).update({s["tag"]: sc for s, sc in zip([s for s in seqs if s["video"] == v], scored)})
    report["curve"] = {}
    for (n, draw), by_tag in sorted(curve.items()):
        got = readings(curve_seqs, by_tag, dict.fromkeys(videos, FIXED_GATE), curve_eligible)
        report["curve"].setdefault(str(n), []).append(got)
        print(dataset, "annotated surgeries", n, "draw", draw, got, flush=True)
    report["curve_P1"] = readings(curve_seqs, {t: u for t, u in ungated.items() if t in keep}, dict.fromkeys(videos, (0.0, None)), curve_eligible)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{dataset}.json").write_text(json.dumps(report, indent=1))
    print("CONTROLS", dataset, flush=True)


if __name__ == "__main__":
    main()
