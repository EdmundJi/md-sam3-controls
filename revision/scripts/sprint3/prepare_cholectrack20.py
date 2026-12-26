"""CholecTrack20 in the GraSP directory layout: frames/<VID>/<frame>.jpg for every annotated frame and
annotations/segmentations/<VID>/<frame>.png, a class label map (instrument id + 1), for every fifth of them. A label map
is painted from the ground-truth boxes: SAM3's mask for each box, cut to the box, larger boxes first. Frames whose label
map would not show exactly the annotated classes get none and are listed in unscored/<VID>.json.
The release misplaces two files: the images of VID31 lie in the folder of VID30, and the annotations of VID30 repeat
the boxes of VID17, so VID30 is unusable.
Frame numbers are 1-based at 25 fps, so test frames are read from the mp4 at index number - 1.
usage: python prepare_cholectrack20.py SOURCE OUT VID [VID ...]      (test videos need CT20_LOCKED_PREREG)
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.data.extra_datasets import CT20_TEST_VIDEOS

SCORED_EVERY = 5
IMAGES_OF = {"VID31": "VID30"}
UNUSABLE = {"VID30"}
SIZE = (854, 480)
MIN_BOX_FILL = 0.02
FPS = 25
INSTRUMENTS = range(7)
CHECKPOINT = "/workspace/models/facebook/sam3/sam3.pt"


def find_video(source, video):
    if video in UNUSABLE:
        raise RuntimeError(f"{video} has no annotations of its own")
    folder = next(source.glob(f"*/{video}"))
    if video in CT20_TEST_VIDEOS and not Path(os.environ.get("CT20_LOCKED_PREREG", "/nonexistent")).is_file():
        raise RuntimeError(f"{video} is a test video")
    return folder


def write_jpeg(path, image):
    if (image.shape[1], image.shape[0]) != SIZE:
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])


def frames_from_mp4(path, wanted, out):
    capture, wanted, position = cv2.VideoCapture(str(path)), set(wanted), 0
    if abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
        raise RuntimeError(f"{path} runs at {capture.get(cv2.CAP_PROP_FPS)} fps")
    while wanted:
        position += 1
        if not capture.grab():
            raise RuntimeError(f"{path} ends before frame {min(wanted)}")
        if position in wanted:
            write_jpeg(out / f"{position:05d}.jpg", capture.retrieve()[1])
            wanted.remove(position)


def write_frames(folder, annotations, out):
    out.mkdir(parents=True, exist_ok=True)
    numbers = sorted(map(int, annotations))
    images = next(folder.parents[1].glob(f"*/{IMAGES_OF.get(folder.name, folder.name)}")) / "Frames"
    if not images.is_dir():
        frames_from_mp4(folder / f"{folder.name}.mp4", numbers, out)
        return numbers
    numbers = [n for n in numbers if (images / f"{n:06d}.png").exists()]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda n: write_jpeg(out / f"{n:05d}.jpg", cv2.imread(str(images / f"{n:06d}.png"))), numbers))
    return numbers


def pixel_box(tool_bbox):
    x, y, w, h = tool_bbox
    W, H = SIZE
    x0, y0 = int(np.clip(np.floor(x * W), 0, W - 1)), int(np.clip(np.floor(y * H), 0, H - 1))
    return x0, y0, int(np.clip(np.ceil((x + w) * W), x0 + 1, W)), int(np.clip(np.ceil((y + h) * H), y0 + 1, H))


def mask_in_box(model, state, box):
    x0, y0, x1, y1 = box
    masks, _, _ = model.predict_inst(state, box=np.array(box, np.float32), multimask_output=False)
    inside = np.zeros(SIZE[::-1], bool)
    inside[y0:y1, x0:x1] = masks[0][y0:y1, x0:x1] > 0
    drawn = inside.sum() >= MIN_BOX_FILL * (x1 - x0) * (y1 - y0)
    if not drawn:
        inside[y0:y1, x0:x1] = True
    return inside, drawn


def label_map(model, processor, path, tools):
    state = processor.set_image(Image.open(path).convert("RGB"))
    boxes = sorted(((pixel_box(t["tool_bbox"]), t["instrument"] + 1) for t in tools),
                   key=lambda b: -(b[0][2] - b[0][0]) * (b[0][3] - b[0][1]))
    label, filled = np.zeros(SIZE[::-1], np.uint8), 0
    for box, cls in boxes:
        mask, drawn = mask_in_box(model, state, box)
        label[mask] = cls
        filled += not drawn
    return label, filled


def shows_every_class(label, tools):
    return all(t["instrument"] in INSTRUMENTS for t in tools) and (
        set(np.unique(label[label > 0]).tolist()) == {t["instrument"] + 1 for t in tools})


def main():
    source, out, *videos = sys.argv[1:]
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(checkpoint_path=CHECKPOINT, load_from_HF=False, device="cuda", enable_inst_interactivity=True)
    processor = Sam3Processor(model, device="cuda")
    for video in videos:
        folder = find_video(Path(source), video)
        annotations = json.load(open(folder / f"{video}.json"))["annotations"]
        frames, masks = Path(out) / "frames" / video, Path(out) / "annotations" / "segmentations" / video
        numbers = write_frames(folder, annotations, frames)
        masks.mkdir(parents=True, exist_ok=True)
        boxes = filled = 0
        unscored = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for n in numbers[::SCORED_EVERY]:
                tools = [t for t in annotations[str(n)] if t["instrument"] in INSTRUMENTS]
                label, f = label_map(model, processor, frames / f"{n:05d}.jpg", tools)
                boxes, filled = boxes + len(tools), filled + f
                if shows_every_class(label, annotations[str(n)]):
                    cv2.imwrite(str(masks / f"{n:05d}.png"), label)
                else:
                    unscored.append(n)
        (Path(out) / "unscored").mkdir(exist_ok=True)
        json.dump(unscored, open(Path(out) / "unscored" / f"{video}.json", "w"))
        print(f"{video}: {len(numbers)} frames, {len(numbers[::SCORED_EVERY])} scored, {boxes} boxes, "
              f"{filled} without a mask (box filled), unscored frames {unscored}", flush=True)
    print("PREPARED", flush=True)


if __name__ == "__main__":
    main()
