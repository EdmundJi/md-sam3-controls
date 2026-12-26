"""Random histories: frames read, their temporal positions and the DRM write decision of the partner's DAM4SAM port
against the official rules (jovanavidenovic/DAM4SAM aad389b8: sam2/modeling/sam2_base.py 545-665,
sam2_utils.select_closest_cond_frames, dam4sam_tracker.py 210-254).
usage: python test_dam4sam_port.py PORT_FILE
"""
import ast
import random
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SLOTS, MAX_COND, STRIDE, MAX_POINTERS = 7, 4, 5, 16


def load_port(path):
    tree = ast.parse(open(path).read())
    names = {"_mask_bbox_np", "_bbox_iou", "dam4sam_distractor_min_iou", "dam4sam_should_write_drm", "dam4sam_select_slots"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = {"MemEntry": object, "Dict": Dict, "List": List, "Optional": Optional, "Tuple": Tuple, "np": np, "cv2": cv2}
    exec(compile(ast.Module(nodes, []), path, "exec"), scope)
    return scope["dam4sam_select_slots"], scope["dam4sam_should_write_drm"]


def official(now, drm, visible):
    cond = {0, *drm}
    before = max(t for t in cond if t < now - 1) if any(t < now - 1 for t in cond) else None
    chosen = {0} | ({before} if before is not None else set())
    rest = sorted((t for t in cond if t not in chosen and t != now - 1), key=lambda t: abs(t - now))
    chosen |= set(rest[:MAX_COND - len(chosen)])
    memory = {t for t in visible if t not in cond}
    ram, prev = [], None
    for i in range(SLOTS - len(chosen)):
        if i == 0:
            prev = now - 1
            found = (prev in visible or prev in cond) and prev not in chosen
            step = 1
        else:
            if prev < 0:
                break
            prev, step = ((prev - 1) // STRIDE) * STRIDE, STRIDE
            found = prev in memory
        while not found:
            prev -= step
            if prev <= 0:
                break
            found = prev in memory
        if found and prev > 0:
            ram.append(prev)
    pointers = {t for t in range(max(1, now - MAX_POINTERS + 1), now) if t in memory or (t in cond and t not in chosen)}
    newest_uses_encoding_zero = [(SLOTS - 1 - rank, t) for rank, t in enumerate(ram)]
    return sorted(chosen), newest_uses_encoding_zero, sorted(pointers)


def official_write(now, last, iou, sizes, distractor):
    seen = [s for s in sizes[-300:] if s >= 1][-10:]
    ratio = sizes[-1] / np.median(seen) if len(sizes) > 1 and sizes[-1] >= 1 else -1
    return bool(iou > 0.8 and 0.8 <= ratio <= 1.2 and (now - last > 5 or last == -1) and distractor)


def square(side, left=0):
    mask = np.zeros((64, 128), bool)
    mask[:side, left:left + side] = True
    return mask


def write_mismatches(port_write, rng, trials):
    wrong, shown, written = 0, False, 0
    for _ in range(trials):
        now = rng.choice((1, 2, 3, 8, 40, 299, 300, 301, 302, 340))
        empty = rng.choice((0.0, 0.3, 0.97, 1.0))
        sizes = [0 if rng.random() < empty else rng.randint(300, 500) for _ in range(now - 1)]
        side = rng.choice((0, 17, 20, 21, 22))
        best, distractor = square(side), rng.random() < 0.8
        alternative = best | square(10, 80) if distractor else best
        sizes.append(int(best.sum()))
        last, iou = rng.choice((-1, max(1, now - 5), max(1, now - 6))), rng.choice((0.8, 0.81, 0.95))
        history = [(t, float(s)) for t, s in enumerate(sizes[:-1], 1) if s >= 1]
        got = bool(port_write(now, 0, last, iou, float(sizes[-1]), history, best, [alternative, best]))
        want = official_write(now, last, iou, sizes, distractor)
        written += want
        wrong += got != want
        if got != want and not shown:
            shown = True
            print("write: frame", now, "visible before", len(history), "size", sizes[-1], "last", last, "iou", iou, "port", got, "official", want)
    return wrong, written


def main():
    (port, port_write), rng = load_port(sys.argv[1]), random.Random(0)
    wrong, shown, trials = {"cond": 0, "ram and position": 0, "pointers": 0}, set(), 5000
    for _ in range(trials):
        now = rng.randint(2, 120)
        hidden = rng.choice((0.0, 0.1, 0.5))
        visible = {t for t in range(1, now) if rng.random() >= hidden}
        gap = (lambda a: a and rng.random() < 0.8)
        if gap(now > 30):
            start = rng.randint(1, now - 1)
            visible -= set(range(start, min(now, start + rng.randint(5, 40))))
        drm, last = [], -10
        for t in sorted(visible):
            if t - last > 5 and rng.random() < 0.15:
                drm.append(t)
                last = t
        entry = lambda t: SimpleNamespace(frame_idx=t)
        c, s, p = port(now, 0, entry(0), [entry(t) for t in drm], {t: entry(t) for t in range(1, now)}, visible)
        got = (sorted(e.frame_idx for e in c), [(pos, e.frame_idx) for pos, e in s], sorted(e.frame_idx for _, e in p))
        for name, a, b in zip(wrong, got, official(now, drm, visible)):
            if a != b:
                wrong[name] += 1
                if name not in shown:
                    shown.add(name)
                    print(name, "frame", now, "drm", drm, "port", a, "official", b)
    wrong["write"], written = write_mismatches(port_write, rng, trials)
    print("trials", trials, "mismatches", wrong, "official writes", written)
    sys.exit(any(wrong.values()))


if __name__ == "__main__":
    main()
