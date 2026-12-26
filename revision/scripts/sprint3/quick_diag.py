"""Exploratory quick checks (line A4, development sets only), each meant to kill a candidate direction cheaply.

entry   (trocar prior) share of ground-truth instrument masks that touch the image border (within 2% of its size),
        for re-entries (class present, absent on the previous labelled frame, after its first appearance) versus all
        present masks: if nearly every mask touches the border, "enters from the border" cannot single out re-entry.
smoke   (visibility-gated memory) are the base run's error onsets (class wrong on a frame, right on the previous one)
        concentrated in or just after low-visibility frames? A frame is low-visibility when, within its sequence, it
        is in the lowest decile of sharpness (variance of the Laplacian) or the highest decile of the dark channel
        (mean per-pixel minimum over RGB, which smoke and glare raise). Reported: share of onsets within WINDOW
        frames after a low-visibility frame, against the share of all scored frames in such windows.
usage: python quick_diag.py DATASET DATA_ROOT BASE_RUN WINDOW
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from absent_eval import object_rows
from multimetric_offline import sequence_index

R = Path("/workspace/results/ipcai")
BORDER = 0.02


def touches_border(mask):
    H, W = mask.shape
    b = max(1, int(BORDER * min(H, W)))
    return bool(mask[:b].any() or mask[-b:].any() or mask[:, :b].any() or mask[:, -b:].any())


def entry_rows(task):
    dataset, root, tag = task
    fids, load_gt, _, _ = sequence_index(dataset, root)[tag]
    seen, prev, rows = set(), {}, []
    for fid in fids:
        gt = load_gt(fid)
        if gt is None:
            continue
        for c in np.unique(gt[gt > 0]):
            c = int(c)
            reentry = c in seen and not prev.get(c, True)
            rows.append((reentry, touches_border(gt == c)))
            seen.add(c)
        prev = {c: bool((gt == c).any()) for c in seen}
    return rows


def frame_quality(path):
    img = cv2.imread(path)
    small = cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(small.min(axis=2).mean())


def frame_files(dataset, root):
    import multimetric_offline as M
    seqs = (M.ev17_train_sequences(root) if dataset == "ev17train"
            else M.sarrarp_sequences(root, M.DEV_SPLITS[dataset]) if dataset.startswith("sar")
            else M.cholec_sequences(root, "dev"))
    return {s["seq_tag"]: dict(zip(s["frame_ids"], s["frame_files"])) for s in seqs}


def smoke_task(task):
    dataset, root, run, tag, files, window = task
    q = {fid: frame_quality(p) for fid, p in files.items()}
    fids = sorted(q)
    sharp = np.array([q[f][0] for f in fids])
    dark = np.array([q[f][1] for f in fids])
    low = (sharp <= np.percentile(sharp, 10)) | (dark >= np.percentile(dark, 90))
    order = {f: i for i, f in enumerate(fids)}
    in_window = np.zeros(len(fids), bool)
    for i in np.nonzero(low)[0]:
        in_window[i:i + window + 1] = True
    rows = object_rows((dataset, root, str(R / run), tag))
    err = {(fid, c): e for _, fid, c, e, _, _ in rows}
    scored = sorted({fid for _, fid, *_ in rows})
    onsets = []
    for _, fid, c, e, _, _ in rows:
        i = scored.index(fid)
        if e and i and not err.get((scored[i - 1], c), False):
            onsets.append(bool(in_window[order[fid]]))
    frames = [bool(in_window[order[f]]) for f in scored]
    return onsets, frames


def main():
    dataset, root, run, window = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    tags = list(sequence_index(dataset, root))
    files = frame_files(dataset, root)
    with Pool(8) as pool:
        entries = [r for rs in pool.imap(entry_rows, [(dataset, root, t) for t in tags]) for r in rs]
        smoke = pool.map(smoke_task, [(dataset, root, run, t, files[t], window) for t in tags])
    reentry = [b for r, b in entries if r]
    onsets = [o for os_, _ in smoke for o in os_]
    frames = [f for _, fs in smoke for f in fs]
    report = {"entry": {"masks": len(entries), "border_share_all": round(float(np.mean([b for _, b in entries])), 4),
                        "reentries": len(reentry),
                        "border_share_reentry": round(float(np.mean(reentry)), 4) if reentry else None},
              "smoke": {"onsets": len(onsets), "onset_share_after_low_vis": round(float(np.mean(onsets)), 4) if onsets else None,
                        "frame_share_after_low_vis": round(float(np.mean(frames)), 4) if frames else None}}
    Path(f"/workspace/sprint2/quick_diag_{dataset}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
