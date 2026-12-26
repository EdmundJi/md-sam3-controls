"""Re-derive EV17/EV18 aggregates from per-sequence CSVs and run paired
bootstrap over sequences. No GPU needed - uses backed-up per_video.csv."""
import csv, itertools, random
from pathlib import Path

random.seed(0)
ROOT = Path(__file__).resolve().parents[1] / "results_server_backup"

# ---------- EV17 ----------
# frame weights: DS1-DS8 = 74 evaluated frames, DS9/DS10 = 299 (frame 0 excluded)
EV17_W = {i: (74 if i <= 8 else 299) for i in range(1, 11)}

EV17_CFG = {
    "C0":    "results/C0_seed1",
    "C1":    "results/C1_seed1",
    "C2":    "results/C2_seed1",
    "C4":    "results/C4_seed1",
    "SRG":   "2026-08-13_srg_campaign/C4-SRG_seed1",
}

def load(path, key="dataset_id"):
    rows = {}
    with open(ROOT / path / "per_video.csv") as f:
        for r in csv.DictReader(f):
            rows[int(r[key])] = {k: float(v) for k, v in r.items() if k != key}
    return rows

ev17 = {name: load(p) for name, p in EV17_CFG.items()}

def wmean(vals, weights):
    tot = sum(weights.values())
    return sum(vals[k] * weights[k] for k in vals) / tot

print("=" * 74)
print("EV17: frame-weighted bIoU recomputed from per-sequence CSV")
print("=" * 74)
for name, rows in ev17.items():
    vals = {k: v["iou"] for k, v in rows.items()}
    print(f"  {name:5s} recomputed={wmean(vals, EV17_W):6.2f}")

def paired_bootstrap(a, b, weights, n=20000):
    """Bootstrap resample sequences (with replacement), weighted by frames."""
    keys = sorted(a)
    diffs = []
    for _ in range(n):
        samp = [random.choice(keys) for _ in keys]
        wtot = sum(weights[k] for k in samp)
        d = sum((a[k] - b[k]) * weights[k] for k in samp) / wtot
        diffs.append(d)
    diffs.sort()
    lo, hi = diffs[int(0.025 * n)], diffs[int(0.975 * n)]
    point = sum((a[k] - b[k]) * weights[k] for k in keys) / sum(weights[k] for k in keys)
    frac_pos = sum(1 for d in diffs if d > 0) / n
    return point, lo, hi, frac_pos

def sign_test(a, b, tol=1e-9):
    keys = sorted(a)
    pos = sum(1 for k in keys if a[k] - b[k] > tol)
    neg = sum(1 for k in keys if b[k] - a[k] > tol)
    tie = len(keys) - pos - neg
    return pos, neg, tie

print()
print("EV17 paired bootstrap over 10 sequences (bIoU), 95% CI:")
for x, y in [("SRG", "C2"), ("SRG", "C0"), ("C4", "C2"), ("C2", "C0"), ("SRG", "C4")]:
    a = {k: v["iou"] for k, v in ev17[x].items()}
    b = {k: v["iou"] for k, v in ev17[y].items()}
    pt, lo, hi, fp = paired_bootstrap(a, b, EV17_W)
    p, n_, t = sign_test(a, b)
    star = "  <-- CI spans 0" if lo <= 0 <= hi else ""
    print(f"  {x:4s} - {y:3s}: {pt:+6.2f} pp  [{lo:+6.2f}, {hi:+6.2f}]  "
          f"P(>0)={fp:.3f}  win/loss/tie={p}/{n_}/{t}{star}")

print()
print("EV17 per-sequence deltas SRG - C2:")
for k in sorted(EV17_W):
    d = ev17["SRG"][k]["iou"] - ev17["C2"][k]["iou"]
    print(f"  DS{k:<2d} (w={EV17_W[k]:3d}): C2={ev17['C2'][k]['iou']:6.2f} "
          f"SRG={ev17['SRG'][k]['iou']:6.2f}  delta={d:+6.2f}")

# ---------- EV18 ----------
print()
print("=" * 74)
print("EV18: effect of the dead seq_4 (paper claims it is EXCLUDED)")
print("=" * 74)
EV18_CFG = {
    "C0":  "results/EV18_C0_seed1",
    "C1":  "results/EV18_C1_seed1",
    "C2":  "results/EV18_C2_seed1",
    "C4":  "results/EV18_C4_seed1",
    "SRG": "2026-08-13_srg_campaign/EV18_C4-SRG_seed1",
}
ev18 = {name: load(p, key="seq_id") for name, p in EV18_CFG.items()}
# evaluated frames solved from published aggregates (total 993); seq_4 = 25.0%
W4 = {1: 249, 2: 248, 3: 248, 4: 248}  # solved: reproduces all published EV18 aggregates
W3 = {1: 249, 2: 248, 3: 248}

print(f"{'cfg':5s} {'reported(4seq)':>14s} {'seq1-3 only':>12s} {'shift':>7s}   per-seq bIoU")
for name, rows in ev18.items():
    v4 = {k: rows[k]["iou"] for k in W4}
    v3 = {k: rows[k]["iou"] for k in W3}
    m4, m3 = wmean(v4, W4), wmean(v3, W3)
    per = "  ".join(f"s{k}={rows[k]['iou']:5.2f}" for k in sorted(rows))
    print(f"{name:5s} {m4:14.2f} {m3:12.2f} {m3-m4:+7.2f}   {per}")

print()
print("EV18 key contrasts, 4-seq (as published) vs 3-seq (as the paper describes):")
for x, y in [("SRG", "C2"), ("SRG", "C0"), ("C4", "C2"), ("C2", "C0")]:
    a4 = {k: ev18[x][k]["iou"] for k in W4}; b4 = {k: ev18[y][k]["iou"] for k in W4}
    a3 = {k: ev18[x][k]["iou"] for k in W3}; b3 = {k: ev18[y][k]["iou"] for k in W3}
    d4 = wmean(a4, W4) - wmean(b4, W4)
    d3 = wmean(a3, W3) - wmean(b3, W3)
    print(f"  {x:4s} - {y:3s}:  published {d4:+6.2f} pp   ->  seq1-3 only {d3:+6.2f} pp")

print()
print("EV18 per-sequence deltas SRG - C2 (seq_1-3):")
for k in sorted(W3):
    print(f"  seq_{k}: C2={ev18['C2'][k]['iou']:6.2f} SRG={ev18['SRG'][k]['iou']:6.2f} "
          f"delta={ev18['SRG'][k]['iou']-ev18['C2'][k]['iou']:+6.2f}")
print("EV18 per-sequence deltas SRG - C0 (seq_1-3):")
for k in sorted(W3):
    print(f"  seq_{k}: C0={ev18['C0'][k]['iou']:6.2f} SRG={ev18['SRG'][k]['iou']:6.2f} "
          f"delta={ev18['SRG'][k]['iou']-ev18['C0'][k]['iou']:+6.2f}")

# NOTE: mcIoU and per-class means below are ESTIMATES. The true aggregate pools
# frames per class (denominator = frames where that class is in GT), which the
# per-sequence CSV does not record, so these cannot be recovered exactly without
# re-running the evaluator. bIoU figures above ARE exact (they reproduce the
# published aggregates to <0.01 pp). Direction and rough magnitude only here.
print()
print("EV18 class-aware mcIoU, seq_1-3 sequence mean (ESTIMATE):")
for name, rows in ev18.items():
    print(f"  {name:5s} published(all 4 seq)={rows and '':0s}"
          f"seq1-3 mean={sum(rows[k]['mciou'] for k in W3) / 3:6.2f}")

print()
print("EV18 per-part, seq_1-3 unweighted mean (ESTIMATE):")
print(f"{'cfg':5s} {'shaft':>8s} {'clasper':>8s} {'wrist':>8s}")
for name, rows in ev18.items():
    s = sum(rows[k]["shaft"] for k in W3) / 3
    c = sum(rows[k]["clasper"] for k in W3) / 3
    w = sum(rows[k]["wrist"] for k in W3) / 3
    print(f"{name:5s} {s:8.2f} {c:8.2f} {w:8.2f}")

# exhaustive leave-one-out on EV18 (only 3 sequences)
print()
print("EV18 leave-one-sequence-out, SRG - C2 (seq1-3):")
for drop in sorted(W3):
    keys = [k for k in W3 if k != drop]
    wt = {k: W3[k] for k in keys}
    a = {k: ev18["SRG"][k]["iou"] for k in keys}
    b = {k: ev18["C2"][k]["iou"] for k in keys}
    print(f"  drop seq_{drop}: delta={wmean(a, wt)-wmean(b, wt):+6.2f} pp")
