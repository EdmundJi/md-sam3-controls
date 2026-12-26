"""Per-surgery balanced accuracy of LAST minus each other run, with the exact one-sided sign-flip p value.
usage: python per_case.py DATASET DATA_ROOT BASE RUN [RUN ...]"""
import itertools, sys
from multiprocessing import Pool
import numpy as np
import presence_ba as P
from multimetric_offline import sequence_index, source_video
if __name__ == "__main__":
    dataset, root, base, *runs = sys.argv[1:]
    tags = list(sequence_index(dataset, root))
    with Pool(6) as pool:
        table = {r: P.rows_of(dataset, root, r, tags, pool) for r in [base, *runs]}
    classes = P.eligible(table[base]); videos = sorted({source_video(dataset, t) for t in tags})
    ba = {r: np.array([P.mean_ba(P.tally_of(rows, classes, lambda t, v=v: int(source_video(dataset, t) == v))) for v in videos]) for r, rows in table.items()}
    print("videos", videos)
    for r in ba: print(r, ba[r].round(3).tolist())
    last = runs[-1]
    for r in [base, *runs[:-1]]:
        d = ba[last] - ba[r]
        flips = np.array(list(itertools.product((1, -1), repeat=len(d)))) @ d
        print("minus", r, d.round(3).tolist(), "positive", int((d > 0).sum()), "/", len(d), "p", round(float((flips >= d.sum() - 1e-12).mean()), 4))
