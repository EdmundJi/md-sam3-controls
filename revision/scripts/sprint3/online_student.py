"""Exploratory (line alpha, development sets only): SAM3 as a sparse teacher for a real-time student that keeps
learning inside the same video.

Per held-out source video: the student (LR-ASPP MobileNetV3) starts from a model trained on the teacher's output for
the other videos. Walking each sequence in order, every k-th frame is a keyframe whose label is the teacher's (a saved
run: the P1 tracker, or its gated version); the student takes STEPS_PER_KEY gradient steps on a replay buffer of the
keyframes seen so far, then predicts the frames up to the next keyframe. Teacher latency is ignored (the keyframe
label is assumed available when the next frames arrive).
Arms written, each as a run: <prefix>_OL_<teacher>_k<k> (student between keyframes) and <prefix>_ZOH_<teacher>_k<k>
(the last keyframe's label held until the next one).
usage: python online_student.py ev17train|cholecdev|sardev TEACHER_RUN K [K ...]
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import distill as D
import multimetric_offline as M
from absent_gate import SETS

D.STEPS = 1500
STEPS_PER_KEY = int(os.environ.get("OL_STEPS", 20))
BATCH = 8
TAG = os.environ.get("OL_TAG", "")
if "OL_SIZE" in os.environ:
    D.SIZE = tuple(int(v) for v in os.environ["OL_SIZE"].split("x"))


def sequences(dataset, root):
    if dataset == "ev17train":
        return M.ev17_train_sequences(root)
    if dataset == "sardev":
        return M.sarrarp_sequences(root, "dev")
    return M.cholec_sequences(root, "dev")


def teacher_label(run, tag, fid):
    return cv2.imread(str(D.R / run / "preds" / tag / f"{fid:05d}.png"), cv2.IMREAD_GRAYSCALE)


def save(run, tag, fid, label):
    d = D.R / run / "preds" / tag
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"{fid:05d}.png"), label)


def adapt(model, buffer, opt):
    model.train()
    for _ in range(STEPS_PER_KEY):
        idx = np.random.randint(len(buffer), size=BATCH)
        xb = torch.stack([buffer[i][0] for i in idx]).cuda()
        yb = torch.stack([buffer[i][1] for i in idx]).cuda()
        flip = torch.rand(BATCH, device="cuda") < 0.5
        xb[flip], yb[flip] = xb[flip].flip(-1), yb[flip].flip(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model((xb - D.MEAN.cuda()) / D.STD.cuda())["out"], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


@torch.no_grad()
def infer(model, x, shape):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(((x[None] - D.MEAN) / D.STD).cuda())["out"]
    return F.interpolate(logits.float(), size=shape, mode="bilinear").argmax(1)[0].byte().cpu().numpy()


def run_sequence(model, seq, teacher, k, out_ol, out_zoh, cost):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    buffer, held = [], None
    for li, (fid, path) in enumerate(zip(seq["frame_ids"], seq["frame_files"])):
        x = D.tensor_image(path)
        if li % k == 0:
            label = teacher_label(teacher, seq["seq_tag"], fid)
            held = label
            buffer.append((x, torch.from_numpy(cv2.resize(label, D.SIZE[::-1], interpolation=cv2.INTER_NEAREST)).long()))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            adapt(model, buffer, opt)
            torch.cuda.synchronize()
            cost["adapt_ms"].append(1000 * (time.perf_counter() - t0))
            save(out_ol, seq["seq_tag"], fid, label)
            save(out_zoh, seq["seq_tag"], fid, label)
        else:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = infer(model, x, held.shape)
            cost["infer_ms"].append(1000 * (time.perf_counter() - t0))
            save(out_ol, seq["seq_tag"], fid, pred)
            save(out_zoh, seq["seq_tag"], fid, held)


def main():
    dataset, teacher, *ks = sys.argv[1:]
    ks = [int(k) for k in ks]
    root, _, _, _, prefix = SETS[dataset]
    n_classes = {"ev17train": 8, "cholecdev": 3, "sardev": 4}[dataset]
    rows = D.frame_table(dataset, root, teacher)
    seqs = sequences(dataset, root)
    report = {}
    for outer in sorted({r["video"] for r in rows}):
        base = D.train(*D.load_train([r for r in rows if r["video"] != outer]), n_classes)
        state = {n: v.clone() for n, v in base.state_dict().items()}
        for seq in seqs:
            if M.source_video(dataset, seq["seq_tag"]) != outer:
                continue
            for k in ks:
                base.load_state_dict(state)
                cost = report.setdefault(f"k{k}", {"adapt_ms": [], "infer_ms": []})
                run_sequence(base, seq, teacher, k, f"{prefix}_OL{TAG}_{teacher}_k{k}", f"{prefix}_ZOH_{teacher}_k{k}", cost)
        print(outer, flush=True)
    summary = {k: {"adapt_ms_median": round(float(np.median(v["adapt_ms"])), 1), "keyframes": len(v["adapt_ms"]),
                   "infer_ms_p95": round(float(np.percentile(v["infer_ms"], 95)), 2)}
               for k, v in report.items()}
    Path(f"/workspace/sprint2/online_student{TAG}_{dataset}_{teacher}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
