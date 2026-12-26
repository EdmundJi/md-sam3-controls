"""Text-prompted SAM3 detections on every frame of a development set, saved for offline matching.

usage: python src/detector_probe.py --dataset ev17train|ev17test|cholec|sarrarp|grasp [--split dev] --data-root D
           --model-path sam3.pt --output-dir OUT [--threshold 0.1] [--scale 4] [--presence-once]
Writes OUT/<seq_tag>.npz: per detection its frame index, prompt index, score, box and a mask
downsampled by --scale and bit-packed; OUT/prompts.json maps prompt index to text.
SAM3's image processor multiplies the detection score by the presence probability although pred_logits already
contain it (score = p * presence^2); --presence-once gives p * presence, and saves the presence probability as well.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
for p in ("/workspace/SAM3-DMS",):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
from src.data.extra_datasets import (cataract_sequences, cholec_sequences, cholecinstance_sequences, cholectrack_sequences, ev17_test_sequences, ev17_train_sequences,  # noqa: E402
                                     grasp_sequences, sarrarp_sequences)

PROMPTS = {
    "ev17train": ["surgical instrument", "bipolar forceps", "prograsp forceps", "large needle driver",
                  "vessel sealer", "grasping retractor", "monopolar curved scissors", "ultrasound probe"],
    "cholec": ["surgical instrument", "grasper", "L-hook electrode"],
}
PROMPTS["ev17test"] = PROMPTS["ev17train"]
PROMPTS["sarrarp"] = ["surgical instrument", "robotic instrument", "suction tool", "needle holder"]
PROMPTS["grasp"] = ["surgical instrument", "bipolar forceps", "prograsp forceps", "large needle driver",
                    "monopolar curved scissors", "suction instrument", "clip applier", "laparoscopic grasper"]
PROMPTS["ct20"] = ["surgical instrument", "grasper", "bipolar forceps", "L-hook electrode", "surgical scissors",
                   "clip applier", "irrigator", "specimen bag"]
PROMPTS["cis"] = [*PROMPTS["ct20"][:7], "snare"]
PROMPTS["cat"] = ["surgical instrument", "surgical knife", "gauge", "spatula", "capsulorhexis cystotome", "phacoemulsification tip",
                  "irrigation-aspiration tip", "lens injector", "capsulorhexis forceps", "katena forceps"]


def build_processor(model_path, threshold):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(checkpoint_path=model_path, load_from_HF=False, device="cuda")
    return Sam3Processor(model, device="cuda", confidence_threshold=threshold)


def apply_presence_once(processor):
    forward = processor.model.forward_grounding

    def without_presence(*args, **kwargs):
        out = forward(*args, **kwargs)
        processor.presence = float(out["presence_logit_dec"].float().sigmoid().flatten()[0])
        out["presence_logit_dec"] = torch.full_like(out["presence_logit_dec"], float("inf"))
        return out
    processor.model.forward_grounding = without_presence


def probe_sequence(processor, seq, prompts, scale):
    rows = {"frame": [], "prompt": [], "score": [], "box": [], "mask": [], "presence": []}
    for li, path in enumerate(seq["frame_files"]):
        image = Image.open(path).convert("RGB")
        state = processor.set_image(image)
        for pi, text in enumerate(prompts):
            processor.reset_all_prompts(state)
            out = processor.set_text_prompt(text, state)
            for score, box, mask in zip(out["scores"].float().cpu().numpy(), out["boxes"].float().cpu().numpy(),
                                        out["masks"][:, 0].cpu().numpy()):
                small = mask[scale // 2::scale, scale // 2::scale]
                rows["frame"].append(li)
                rows["prompt"].append(pi)
                rows["score"].append(score)
                rows["presence"].append(getattr(processor, "presence", np.nan))
                rows["box"].append(box)
                rows["mask"].append(np.packbits(small))
        shape = mask_shape(image.size, scale)
    return rows, shape


def mask_shape(size, scale):
    w, h = size
    return len(range(scale // 2, h, scale)), len(range(scale // 2, w, scale))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(PROMPTS))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--presence-once", action="store_true")
    args, _ = ap.parse_known_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompts = PROMPTS[args.dataset]
    (out / "prompts.json").write_text(json.dumps(prompts))
    seqs = (ev17_train_sequences(args.data_root) if args.dataset == "ev17train"
            else ev17_test_sequences(args.data_root) if args.dataset == "ev17test"
            else sarrarp_sequences(args.data_root, args.split) if args.dataset == "sarrarp"
            else grasp_sequences(args.data_root, args.split) if args.dataset == "grasp"
            else cholectrack_sequences(args.data_root, args.split) if args.dataset == "ct20"
            else cholecinstance_sequences(args.data_root, args.split) if args.dataset == "cis"
            else cataract_sequences(args.data_root, args.split) if args.dataset == "cat"
            else cholec_sequences(args.data_root, args.split))
    keep = os.environ.get("SEQ_TAGS")
    if keep:
        seqs = [s for s in seqs if s["seq_tag"] in set(keep.split(","))]
    processor = build_processor(args.model_path, args.threshold)
    if args.presence_once:
        apply_presence_once(processor)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for seq in seqs:
            t0 = time.time()
            rows, shape = probe_sequence(processor, seq, prompts, args.scale)
            mask_bytes = np.stack(rows["mask"]) if rows["mask"] else np.zeros((0, 0), np.uint8)
            np.savez_compressed(out / f"{seq['seq_tag']}.npz", frame=np.array(rows["frame"], np.int32),
                                prompt=np.array(rows["prompt"], np.int16), score=np.array(rows["score"], np.float32),
                                presence=np.array(rows["presence"], np.float32),
                                box=np.array(rows["box"], np.float32).reshape(-1, 4), mask=mask_bytes,
                                mask_shape=np.array(shape), frame_ids=np.array(seq["frame_ids"]))
            print(f"{seq['seq_tag']}: {len(seq['frame_files'])} frames, {len(rows['score'])} detections, "
                  f"{time.time() - t0:.0f}s", flush=True)
    (out / "done").write_text("ok")


if __name__ == "__main__":
    main()
