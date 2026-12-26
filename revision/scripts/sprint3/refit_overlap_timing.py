"""Time of the two steps that stream_timing.py leaves out: refitting the linear layer when a class first appears, and giving
overlapping pixels to the class with the higher presence score. Training surgeries only, always without the surgery of the segment.
The refit is the function used for every result, on the CPU and with the same code on the GPU. The overlap rule is run on the
stored class masks, as numpy code (used for every result) and as one argmax on the GPU; both must give the same labels.
usage: python refit_overlap_timing.py OUT_JSON SEGMENTS_PER_SET DATASET [DATASET ...]
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

import absent_gate as G
import assign_p1 as A
from gate_then_fuse import logged_candidates
from multimetric_offline import sequence_index


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def refit_seconds(base_xy, first, n_classes, device):
    seconds = []
    with torch.device(device):
        for start in sorted({li for li, _ in first.values()}):
            begun = {c: (start, d) for c, (li, d) in first.items() if li <= start}
            t0 = now()
            refit(base_xy, begun, n_classes)
            seconds.append(now() - t0)
    return seconds


def refit(base_xy, first, n_classes):
    x, y = list(base_xy[0]), list(base_xy[1])
    for c, (_, d) in first.items():
        if d is not None:
            x.extend([d] * 20)
            y.extend([c] * 20)
    return A.fit(x, y, n_classes)


def label_numpy(classes, masks, scores):
    label, best = np.zeros(masks.shape[1:], np.uint8), np.full(masks.shape[1:], -1.0, np.float32)
    for c, mask, score in zip(classes, masks, scores):
        wins = mask & (score > best)
        label[wins], best[wins] = c, score
    return label


def label_gpu(classes, masks, scores):
    best, winner = torch.where(masks, scores[:, None, None], -1.0).max(0)
    return torch.where(best > -1.0, classes[winner], 0)


def overlap_milliseconds(run, s):
    shape = G.class_masks(run, s["tag"])[1]
    rows = []
    for per_class in logged_candidates(run, s).values():
        if not per_class:
            continue
        classes = np.array(list(per_class), np.uint8)
        masks = np.stack([G.unpack(bits, *shape) for bits, _ in per_class.values()]).astype(bool)
        scores = np.array([score for _, score in per_class.values()], np.float32)
        on_gpu = [torch.from_numpy(a).cuda() for a in (classes, masks, scores)]
        t0 = now()
        by_numpy = label_numpy(classes, masks, scores)
        t1 = now()
        by_gpu = label_gpu(*on_gpu)
        t2 = now()
        assert np.array_equal(by_numpy, by_gpu.cpu().numpy()), (s["tag"], "ties or a different rule")
        rows.append((len(classes), 1000 * (t1 - t0), 1000 * (t2 - t1)))
    return rows[1:]


def other_gpu_programs():
    listed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return len(listed.split("\n")) - 1


def spread(values):
    return {"n": len(values), "mean": round(float(np.mean(values)), 4), "median": round(float(np.median(values)), 4),
            "p95": round(float(np.percentile(values, 95)), 4), "max": round(float(np.max(values)), 4)}


def main():
    out, wanted, *datasets = sys.argv[1:]
    report = {"gpu": torch.cuda.get_device_name(0), "cpu_threads": torch.get_num_threads(), "load_at_start": os.getloadavg()[0],
              "programs_on_gpus_at_start": other_gpu_programs()}
    for dataset in datasets:
        root, probe, feat_run, base_run, prefix = G.SETS[dataset]
        run = f"{prefix}_P1cm" if (A.R / f"{prefix}_P1cm").exists() else f"{prefix}_P1"
        seqs = [A.load_sequence(dataset, root, probe, feat_run, base_run, tag, fids, gt, H, W)
                for tag, (fids, gt, _, (H, W)) in sequence_index(dataset, root).items()]
        n_classes = 1 + max(c for s in seqs for c in s["first"])
        chosen = [seqs[i] for i in np.unique(np.linspace(0, len(seqs) - 1, int(wanted)).round().astype(int))]
        fits, overlaps, sizes = {"cpu": [], "cuda": []}, [], []
        for k, s in enumerate(chosen):
            base_xy = A.training_set(seqs, {s["video"]})
            sizes.append(len(base_xy[0]))
            for device in fits:
                if k == 0:
                    refit_seconds(base_xy, s["first"], n_classes, device)
                fits[device] += refit_seconds(base_xy, s["first"], n_classes, device)
            overlaps += overlap_milliseconds(run, s)
        counts, by_numpy, by_gpu = np.array(overlaps).T
        report[dataset] = {"segments": len(chosen), "training_examples": spread(sizes), "refits_per_segment": round(len(fits["cpu"]) / len(chosen), 2),
                           "refit_s_cpu": spread(fits["cpu"]), "refit_s_gpu": spread(fits["cuda"]), "classes_per_frame": round(float(counts.mean()), 2),
                           "overlap_ms_numpy": spread(by_numpy), "overlap_ms_gpu": spread(by_gpu)}
        print(dataset, json.dumps(report[dataset]), flush=True)
    report |= {"load_at_end": os.getloadavg()[0], "programs_on_gpus_at_end": other_gpu_programs()}
    json.dump(report, open(out, "w"), indent=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
