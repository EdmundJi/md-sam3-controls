"""Is a prepared CholecTrack20 split complete? Every annotated frame has its image, every fifth one its label map (or is
listed as unscored), and the split has the expected number of segments.
usage: python check_prepared_ct20.py SOURCE ROOT SPLIT SEGMENTS VID [VID ...]
"""
import json
import sys
from pathlib import Path

from prepare_cholectrack20 import SCORED_EVERY
from src.data.extra_datasets import cholectrack_sequences

MAX_UNSCORED = 0.01


def numbers(folder, suffix):
    return sorted(int(p.stem) for p in folder.glob(f"*{suffix}"))


def problems_of(source, root, video):
    annotated = sorted(map(int, json.load(open(next(source.glob(f"*/{video}/{video}.json"))))["annotations"]))
    unscored = json.load(open(root / "unscored" / f"{video}.json"))
    due = annotated[::SCORED_EVERY]
    checks = {"frames": numbers(root / "frames" / video, ".jpg") == annotated,
              "label maps": numbers(root / "annotations" / "segmentations" / video, ".png") == sorted(set(due) - set(unscored)),
              "unscored": len(unscored) <= MAX_UNSCORED * len(due)}
    return [f"{video} {name}" for name, passed in checks.items() if not passed]


def main():
    source, root, split, segments, *videos = sys.argv[1:]
    problems = [p for v in videos for p in problems_of(Path(source), Path(root), v)]
    tags = [s["seq_tag"] for s in cholectrack_sequences(root, split)]
    if len(tags) != int(segments) or {t.split("_")[0] for t in tags} != set(videos):
        problems.append(f"{len(tags)} segments of {sorted({t.split('_')[0] for t in tags})}")
    print("INCOMPLETE" if problems else "COMPLETE", problems)
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
