"""Paired per-sequence bootstrap over the corrected (2026-08-14) results.

EV17 weights are exact (they reproduce the published aggregates); EV18 weights
were solved from the aggregates. bIoU only -- per-class denominators pool frames
per class and cannot be re-weighted from per_video.csv.
"""
import csv, json, os, random, sys
from pathlib import Path

random.seed(0)
V2 = Path(__file__).resolve().parents[1] / "results_server_backup/2026-08-14_v2"

EV17_W = {i: (74 if i <= 8 else 299) for i in range(1, 11)}
EV18_W = {1: 249, 2: 248, 3: 248}


def per_seq(name, key="dataset_id"):
    p = V2 / f"{name}_seed1" / "per_video.csv"
    if not p.exists():
        return None
    out = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            out[int(r[key])] = float(r["iou"])
    return out


def wmean(v, w):
    keys = [k for k in v if k in w]
    return sum(v[k] * w[k] for k in keys) / sum(w[k] for k in keys)


def boot(a, b, w, n=20000):
    keys = sorted(k for k in a if k in b and k in w)
    pt = (sum((a[k] - b[k]) * w[k] for k in keys) / sum(w[k] for k in keys))
    ds = []
    for _ in range(n):
        s = [random.choice(keys) for _ in keys]
        ds.append(sum((a[k] - b[k]) * w[k] for k in s) / sum(w[k] for k in s))
    ds.sort()
    win = sum(1 for k in keys if a[k] - b[k] > 1e-9)
    loss = sum(1 for k in keys if b[k] - a[k] > 1e-9)
    return pt, ds[int(.025 * n)], ds[int(.975 * n)], win, loss, len(keys) - win - loss


def table(title, contrasts, w, key="dataset_id"):
    print("=" * 78)
    print(title)
    print("=" * 78)
    for x, y in contrasts:
        a, b = per_seq(x, key), per_seq(y, key)
        if a is None or b is None:
            print(f"  {x:16s} - {y:16s}  (missing)")
            continue
        pt, lo, hi, wn, ls, ti = boot(a, b, w)
        flag = "" if (lo > 0 or hi < 0) else "   <-- CI spans 0"
        print(f"  {x:16s} - {y:16s}: {pt:+6.2f} pp  [{lo:+6.2f},{hi:+6.2f}]  "
              f"W/L/T={wn}/{ls}/{ti}{flag}")
    print()


table("EV17 bIoU, paired bootstrap over 10 sequences", [
    # does reliability-based selection cause the gain? (rate-matched controls)
    ("EV17_C2_fix", "EV17_C0_fix"),
    ("EV17_C2_fix", "EV17_C2-random"),
    ("EV17_C2_fix", "EV17_C2-stride"),
    ("EV17_C2-random", "EV17_C0_fix"),
    ("EV17_C4-SRG_fix", "EV17_C4-SRG-random"),
    ("EV17_C4-SRG_fix", "EV17_C4-SRG-stride"),
    # which configuration wins
    ("EV17_C2-SRG", "EV17_C2_fix"),
    ("EV17_C2-SRG", "EV17_C0_fix"),
    ("EV17_C2-SRG", "EV17_C4-SRG_fix"),
    ("EV17_C4-SRG_fix", "EV17_C4_fix"),
    # DMS deconfound
    ("EV17_C4-GG", "EV17_C2_fix"),
    ("EV17_C4_fix", "EV17_C4-GG"),
], EV17_W)

table("EV18 bIoU, paired bootstrap over 3 sequences (weak by construction)", [
    ("EV18_C2", "EV18_C0"),
    ("EV18_C4-SRG", "EV18_C2"),
    ("EV18_C4-SRG", "EV18_C0"),
    ("EV18_C4-GG", "EV18_C2"),
    ("EV18_C4", "EV18_C4-GG"),
    ("EV18_C2-SRG", "EV18_C2"),
], EV18_W, key="seq_id")

# leave-one-out on EV18
print("EV18 leave-one-sequence-out (bIoU):")
for x, y in [("EV18_C4-SRG", "EV18_C2"), ("EV18_C2", "EV18_C0")]:
    a, b = per_seq(x, "seq_id"), per_seq(y, "seq_id")
    if not a or not b:
        continue
    full = wmean(a, EV18_W) - wmean(b, EV18_W)
    parts = []
    for drop in sorted(EV18_W):
        w = {k: v for k, v in EV18_W.items() if k != drop}
        parts.append(f"drop s{drop}: {wmean(a, w) - wmean(b, w):+6.2f}")
    print(f"  {x} - {y}: full {full:+6.2f} | " + " | ".join(parts))

# EV17 per-sequence detail for the headline contrast
print()
print("EV17 per-sequence, C2-SRG vs C2 vs C0:")
a, b, c = per_seq("EV17_C2-SRG"), per_seq("EV17_C2_fix"), per_seq("EV17_C0_fix")
if a and b and c:
    for k in sorted(EV17_W):
        print(f"  DS{k:<2d} (w={EV17_W[k]:3d}): C0={c[k]:6.2f}  C2={b[k]:6.2f}  "
              f"C2-SRG={a[k]:6.2f}   vsC2={a[k]-b[k]:+6.2f}  vsC0={a[k]-c[k]:+6.2f}")
