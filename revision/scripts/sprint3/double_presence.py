"""PROBE_x_once (score = p * presence) -> the processor default score p * presence^2 used by the frozen class-head recipe."""
import sys
from pathlib import Path
import numpy as np
src, dst = map(Path, sys.argv[1:3]); dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.npz")):
    z = dict(np.load(f)); score = z["score"] * z.pop("presence")
    keep = score > 0.05
    for k in ("frame", "prompt", "box"): z[k] = z[k][keep]
    z["mask"], z["score"] = (z["mask"][keep] if len(keep) else z["mask"]), score[keep]
    np.savez_compressed(dst / f.name, **z)
print(len(list(dst.glob("*.npz"))), "files")
