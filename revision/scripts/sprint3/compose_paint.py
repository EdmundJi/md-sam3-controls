"""Paint the pixels a gap-filling run added to its base (class k where the base had background) onto another run,
where that run has background. Writes OUT_RUN for scripts/pilot_eval.py.
usage: python compose_paint.py BASE_RUN DISC_RUN TARGET_RUN OUT_RUN
"""
import sys

import cv2

from assign_p1 import R


def main():
    base_run, disc_run, target_run, out_run = sys.argv[1:5]
    for seq in sorted((R / target_run / "preds").iterdir()):
        out_dir = R / out_run / "preds" / seq.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(seq.glob("*.png")):
            out = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            disc_path = R / disc_run / "preds" / seq.name / path.name
            if disc_path.exists():
                base = cv2.imread(str(R / base_run / "preds" / seq.name / path.name), cv2.IMREAD_GRAYSCALE)
                disc = cv2.imread(str(disc_path), cv2.IMREAD_GRAYSCALE)
                added = (disc > 0) & (base == 0) & (out == 0)
                out[added] = disc[added]
            cv2.imwrite(str(out_dir / path.name), out)


if __name__ == "__main__":
    main()
