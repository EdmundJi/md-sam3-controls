"""Exploratory (line D4, development sets only): a real-time student segmenter trained on frozen-SAM3 output.

Leave-one-video-out: for each held-out source video an LR-ASPP MobileNetV3-Large (ImageNet backbone) is trained on
the frames of the other videos and predicts every frame of the held-out one with no prompt at all. The training
labels come from SOURCE:
  gt        full ground truth (upper bound)
  <RUN>     the label maps a run saved (e.g. DEVev17tr_P1cm, or the gated DEVev17tr_P1Gate2)
Writes <prefix>_Stu_<SOURCE>/preds and its median inference time per frame (batch 1, fp16, on the GPU).
usage: python distill.py ev17train|cholecdev|sardev SOURCE
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

import multimetric_offline as M
from absent_gate import SETS

R = Path("/workspace/results/ipcai")
SIZE = (384, 480)
STEPS = 3000
BATCH = 16
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def frame_table(dataset, root, source):
    seqs = (M.ev17_train_sequences(root) if dataset == "ev17train"
            else M.sarrarp_sequences(root, "dev") if dataset == "sardev" else M.cholec_sequences(root, "dev"))
    index = M.sequence_index(dataset, root)
    rows = []
    for s in seqs:
        tag = s["seq_tag"]
        load_gt = index[tag][1]
        for fid, path in zip(s["frame_ids"], s["frame_files"]):
            if source == "gt":
                label = load_gt(fid)
            else:
                p = R / source / "preds" / tag / f"{fid:05d}.png"
                label = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
            if label is not None:
                rows.append(dict(tag=tag, fid=int(fid), path=path, video=M.source_video(dataset, tag), label=label))
    return rows


def tensor_image(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, SIZE[::-1], interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255


def load_train(rows):
    x = torch.stack([tensor_image(r["path"]) for r in rows])
    y = torch.stack([torch.from_numpy(cv2.resize(r["label"], SIZE[::-1], interpolation=cv2.INTER_NEAREST)).long()
                     for r in rows])
    return x, y


def train(x, y, n_classes):
    torch.manual_seed(0)
    model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
                                      num_classes=n_classes).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS)
    model.train()
    for _ in range(STEPS):
        idx = torch.randint(len(x), (BATCH,))
        xb, yb = x[idx].cuda(), y[idx].cuda()
        flip = torch.rand(BATCH, device="cuda") < 0.5
        xb[flip], yb[flip] = xb[flip].flip(-1), yb[flip].flip(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model((xb - MEAN.cuda()) / STD.cuda())["out"], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def predict(model, rows, out_dir, times):
    for r in rows:
        xb = ((tensor_image(r["path"])[None] - MEAN) / STD).cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xb)["out"]
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t0))
        H, W = r["label"].shape
        pred = F.interpolate(logits.float(), size=(H, W), mode="bilinear").argmax(1)[0].byte().cpu().numpy()
        d = out_dir / "preds" / r["tag"]
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{r['fid']:05d}.png"), pred)


def main():
    dataset, source = sys.argv[1:3]
    root, _, _, _, prefix = SETS[dataset]
    rows = frame_table(dataset, root, source)
    gt_rows = {(r["tag"], r["fid"]): r for r in frame_table(dataset, root, "gt")}
    n_classes = {"ev17train": 8, "cholecdev": 3, "sardev": 4}[dataset]
    out_dir = R / f"{prefix}_Stu_{source}"
    times = []
    for outer in sorted({r["video"] for r in rows}):
        train_rows = [r for r in rows if r["video"] != outer]
        model = train(*load_train(train_rows), n_classes)
        held = [gt_rows[k] for k in sorted(gt_rows) if gt_rows[k]["video"] == outer]
        predict(model, held, out_dir, times)
        print(outer, len(train_rows), "train frames", flush=True)
    report = {"source": source, "median_ms": round(float(np.median(times[10:])), 2),
              "p95_ms": round(float(np.percentile(times[10:], 95)), 2), "gpu": torch.cuda.get_device_name(0)}
    (out_dir / "timing.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
