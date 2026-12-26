"""Keyframe-only tracking: SAM3 on selected frames, optical-flow warping of the last keyframe mask between."""
import time

import cv2
import numpy as np

FLOW_SCALE = 4


def small_grey(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(image, (image.shape[1] // FLOW_SCALE, image.shape[0] // FLOW_SCALE),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def select_keyframes(greys, stride=0, motion=0.0, max_gap=8, forced=()):
    if stride:
        return sorted(set(range(0, len(greys), stride)) | set(forced))
    keys, reference = [0], greys[0]
    for i in range(1, len(greys)):
        if i in forced or np.abs(greys[i] - reference).mean() > motion or i - keys[-1] >= max_gap:
            keys.append(i)
            reference = greys[i]
    return keys


def warp_label(label, key_grey, grey):
    flow = cv2.calcOpticalFlowFarneback(grey.astype(np.uint8), key_grey.astype(np.uint8), None, 0.5, 3, 15, 3, 5, 1.2, 0)
    H, W = label.shape
    flow = cv2.resize(flow, (W, H)) * FLOW_SCALE
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(label, xs + flow[..., 0], ys + flow[..., 1], cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def run_keyframes(inferencer, frame_files, init_masks, greys, keys):
    t0 = time.time()
    key_preds = inferencer.run_sequence([frame_files[i] for i in keys], init_masks, 0)
    sam_seconds = time.time() - t0
    preds, t1 = {}, time.time()
    key_set = dict(zip(keys, range(len(keys))))
    last, key_grey = None, None
    for i in range(len(frame_files)):
        if i in key_set:
            last, key_grey = key_preds.get(key_set[i]), greys[i]
            if last is not None:
                preds[i] = last
        elif last is not None:
            preds[i] = warp_label(last, key_grey, greys[i])
    return preds, {"keyframes": len(keys), "frames": len(frame_files), "sam_seconds": sam_seconds,
                   "fill_seconds": time.time() - t1}
