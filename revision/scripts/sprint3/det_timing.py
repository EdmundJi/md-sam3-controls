"""Exclusive-GPU timing of the SAM3 text-prompt detector used for gap-filling, split into the image backbone
(set_image, which the video tracker computes anyway) and each text prompt's decoding on top of it.
usage: python det_timing.py DATASET DATA_ROOT SPLIT N_FRAMES OUT_JSON
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path[:0] = ["/workspace/md-sam3", "/workspace/md-sam3/src"]
from detector_probe import PROMPTS, build_processor  # noqa: E402
from src.data.extra_datasets import cholec_sequences, ev17_train_sequences, sarrarp_sequences  # noqa: E402

MODEL = "/workspace/models/facebook/sam3/sam3.pt"


def frames(dataset, root, split, n):
    seqs = (ev17_train_sequences(root) if dataset == "ev17train"
            else sarrarp_sequences(root, split) if dataset == "sarrarp" else cholec_sequences(root, split))
    files = [f for s in seqs for f in s["frame_files"]]
    step = max(1, len(files) // n)
    return files[::step][:n]


def synced(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, 1000 * (time.perf_counter() - t0)


def main():
    dataset, root, split, n, out_json = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    prompts = PROMPTS["cholec" if dataset == "cholec" else dataset]
    processor = build_processor(MODEL, 0.05)
    files = frames(dataset, root, split, n)
    backbone, per_prompt, load = [], {p: [] for p in prompts}, []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, path in enumerate(files):
            t0 = time.perf_counter()
            image = Image.open(path).convert("RGB")
            load.append(1000 * (time.perf_counter() - t0))
            state, ms = synced(lambda: processor.set_image(image))
            if i >= 5:
                backbone.append(ms)
            for p in prompts:
                processor.reset_all_prompts(state)
                _, ms = synced(lambda: processor.set_text_prompt(p, state))
                if i >= 5:
                    per_prompt[p].append(ms)
    report = {"gpu": torch.cuda.get_device_name(0), "frames_timed": len(backbone),
              "image_load_ms": round(float(np.median(load)), 1),
              "backbone_ms_median": round(float(np.median(backbone)), 1),
              "backbone_ms_p95": round(float(np.percentile(backbone, 95)), 1),
              "prompt_ms_median": {p: round(float(np.median(v)), 1) for p, v in per_prompt.items()},
              "all_prompts_ms_median": round(float(np.median(np.sum([per_prompt[p] for p in prompts], 0))), 1),
              "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    json.dump(report, open(out_json, "w"), indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
