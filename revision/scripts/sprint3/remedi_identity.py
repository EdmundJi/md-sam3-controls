"""ReMeDI-SAM3, re-identification and quality-weighted fusion, applied to a finished remedi_track.py run.
usage: python remedi_identity.py RUN_FOLDER OUT_FOLDER [--no-reid]

Causal: a frame's label uses only frames up to it. Choices the paper leaves open:
box-agreement limit AGREEMENT, similarity averaged over a bank, at most BANK newest entries per class
(the authors' rebuttal says 15), and no output during the K-frame check (their Fig. 3 shows the miss).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

TAU_REL, K, AGREEMENT, BANK = 0.95, 3, 0.8, 15


class ClassTrack:
    def __init__(self, evidence, masks, c, shape, position):
        self.frames = evidence[f"c{c}_frames"]
        self.at = {int(t): i for i, t in enumerate(self.frames)}
        self.reliability, self.logit = evidence[f"c{c}_reliability"], evidence[f"c{c}_logit"]
        self.descriptor = evidence[f"c{c}_descriptor"].astype(np.float32)
        good = (self.reliability >= TAU_REL) & (evidence[f"c{c}_agreement"] >= AGREEMENT)
        self.admitted = good
        bits = masks[f"c{c}_bits"]
        self.masks = {position[int(f)]: bits[i] for i, f in enumerate(masks[f"c{c}_frame_ids"])}
        self.shape = shape

    def mask(self, t):
        return np.unpackbits(self.masks[t], count=self.shape[0] * self.shape[1]).reshape(self.shape).astype(bool)


class Verifier:
    """Class shown by one track, frame by frame; 0 while a recovery is being checked."""

    def __init__(self, c, track):
        self.c, self.track, self.label, self.window, self.start, self.occluded = c, track, c, None, None, False

    def show(self, i, banks):
        if not self.track.logit[i] > 0:
            self.occluded, self.window, self.label = True, None, self.c
        elif self.occluded:
            self.occluded, self.window, self.start = False, [], self.track.frames[i]
        if self.window is not None:
            self.window.append(self.track.descriptor[i])
            if len(self.window) == K:
                scores = {k: np.mean([similarity(bank, d, self.start) for d in self.window]) for k, bank in banks.items()}
                self.label, self.window = max(scores, key=lambda k: (scores[k], k == self.c)), None
        return 0 if self.window is not None else self.label


def similarity(bank, descriptor, before):
    entries = [d for t, d in bank if t < before][-BANK:]
    return float((np.stack(entries) @ descriptor).mean()) if entries else -np.inf


def identities(tracks):
    """Descriptors join the bank of the class their track is shown as, and none join during a check."""
    banks, verifiers, shown = {c: [] for c in tracks}, {c: Verifier(c, v) for c, v in tracks.items()}, {c: {} for c in tracks}
    for t in sorted({int(f) for v in tracks.values() for f in v.frames}):
        present = [c for c, v in tracks.items() if t in v.at]
        for c in present:
            shown[c][t] = verifiers[c].show(tracks[c].at[t], banks)
        for c in present:
            i = tracks[c].at[t]
            if shown[c][t] and tracks[c].admitted[i]:
                banks[shown[c][t]].append((t, tracks[c].descriptor[i]))
    return shown


def fuse(tracks, n_frames, shape, reid):
    shown = identities(tracks) if reid else {c: {int(t): c for t in v.frames} for c, v in tracks.items()}
    for t in range(n_frames):
        label, best = np.zeros(shape, np.uint8), np.full(shape, -1.0, np.float32)
        for c, v in tracks.items():
            if shown[c].get(t):
                wins = v.mask(t) & (v.reliability[v.at[t]] > best)
                label[wins], best[wins] = shown[c][t], v.reliability[v.at[t]]
        yield t, label


def self_test():
    a, b = np.eye(2, dtype=np.float32)

    def track(descriptors, logits, c):
        n = len(logits)
        e = {f"c{c}_frames": np.arange(n), f"c{c}_logit": np.array(logits), f"c{c}_descriptor": np.array(descriptors),
             f"c{c}_reliability": np.where(np.arange(n) < 2, 1.0, 0.5), f"c{c}_agreement": np.ones(n)}
        m = {f"c{c}_bits": np.packbits(np.ones((n, 4), bool), axis=1), f"c{c}_frame_ids": np.arange(n)}
        return ClassTrack(e, m, c, (2, 2), {i: i for i in range(n)})

    logits = [1, 1, -1, 1, 1, 1, 1]
    other = track([b] * 7, [1] * 7, 2)
    swapped = {1: track([a, a, a, b, b, b, b], logits, 1), 2: other}
    assert list(identities(swapped)[1].values()) == [1, 1, 1, 0, 0, 2, 2]
    kept = {1: track([a] * 7, logits, 1), 2: other}
    assert list(identities(kept)[1].values()) == [1, 1, 1, 0, 0, 1, 1]
    returning = track([a, a, a, b, b, b, b, b, b, b], [1, 1, -1, 1, 1, 1, -1, 1, 1, 1], 1)
    returning.admitted[:] = True
    silent = track([b] * 3, [1] * 3, 2)
    assert list(identities({1: returning, 2: silent})[1].values()) == [1, 1, 1, 0, 0, 2, 1, 0, 0, 2]


def main():
    source, out = map(Path, sys.argv[1:3])
    if out.exists():
        raise FileExistsError(out)
    for path in sorted((source / "remedi").glob("*.npz")):
        evidence, masks = np.load(path), np.load(source / "class_masks" / path.name)
        names = sorted(p.name for p in (source / "preds" / path.stem).iterdir())
        position = {int(Path(n).stem): i for i, n in enumerate(names)}
        classes = sorted({int(k[1:].split("_")[0]) for k in evidence.files})
        shape = tuple(int(v) for v in masks["shape"])
        evidence, masks = dict(evidence), dict(masks)
        tracks = {c: ClassTrack(evidence, masks, c, shape, position) for c in classes}
        folder = out / "preds" / path.stem
        folder.mkdir(parents=True)
        for t, label in fuse(tracks, len(names), shape, "--no-reid" not in sys.argv):
            cv2.imwrite(str(folder / names[t]), label)
    print("IDENTITY", out)


if __name__ == "__main__":
    self_test()
    if sys.argv[1:] == ["test"]:
        sys.exit(print("ok"))
    main()
