"""Checks that a frame refused by verified_memory.py is never read again: its memory entry is overwritten with NaN when it
is dropped, and the masks and scores must equal those of the normal run.
usage: python forget_check.py graspdry VM50Q     (first sequence; env as in verified_memory.py)
"""
import json
import os
import sys

import numpy as np
import torch

import verified_memory as V

dropped = []


def poison(value):
    if torch.is_tensor(value) and value.is_floating_point():
        value.fill_(float("nan"))
    elif isinstance(value, dict):
        for v in value.values():
            poison(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            poison(v)


def forget(memory, li):
    entry = memory.pop(li, None)
    if entry is not None:
        dropped.append(li)
        poison({k: v for k, v in entry.items() if k != "maskmem_pos_enc"})


def main():
    dataset, arm = sys.argv[1:]
    prefix, loader = V.SETS[dataset][4], V.LOADERS[dataset]
    V.LOADERS[dataset] = lambda root: loader(root)[:1]
    V.forget = forget
    os.environ["OUT_SUFFIX"] = "poisoned"
    sys.argv = ["verified_memory.py", dataset, arm]
    with torch.inference_mode():
        V.main()
    new, old = (json.load(open(V.A.R / f"{prefix}_{arm}{s}" / "object_logs.json")) for s in ("poisoned", ""))
    for tag, logs in new.items():
        a, b = (np.load(V.A.R / f"{prefix}_{arm}{s}" / "class_masks" / f"{tag}.npz") for s in ("poisoned", ""))
        same = logs == old[tag] and all(np.array_equal(a[k], b[k]) for k in a.files)
        print(tag, "dropped", len(dropped), "NEVER READ AGAIN" if same and dropped else "DIFFERENT")


if __name__ == "__main__":
    main()
