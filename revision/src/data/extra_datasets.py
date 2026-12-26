"""Development and confirmation data beyond the EV17/EV18 test protocol.

ev17train  EndoVis 2017 training release, datasets 1-8, frames 0-224 (development).
           Per-instrument binary masks are merged into the type labels of the
           test release (1 BF, 2 PF, 3 LND, 4 VS, 5 GR, 6 MCS, 7 other).
cholec     CholecSeg8k: 101 clips of 80 frames from 17 cholecystectomy videos;
           temporally contiguous clips are joined into one sequence, which
           starts at its first frame showing an instrument (sequences with
           fewer than 40 frames left are dropped).
           Instrument classes grasper (watershed id 31 -> 1) and L-hook
           electrocautery (32 -> 2); everything else is background. Clips
           without an instrument in their first frame cannot be initialized
           and are skipped. Split by video: CHOLEC_DEV_VIDEOS for development,
           the rest for confirmation.

sarrarp    SAR-RARP50 (robot-assisted radical prostatectomy, suturing step): 50
           operations in 54 video files, masks at 1 Hz (prepared with
           scripts/prepare_sarrarp.py). One sequence per video file, tracked on
           the annotated frames only and starting at the first one showing an
           instrument. Instrument categories: robotic instrument (tool clasper,
           wrist and shaft, ids 1-3 -> 1), suction tool (6 -> 2) and needle
           holder (7 -> 3); needle, thread, clamps and catheter are background.
           Split: official test release (videos 41-50), train release, or dev:
           the train videos numbered 4, 8, ..., 40 (labelled pool of the
           gap-filling confirmation, docs/council_20261218/prereg_sar.md), or
           explore: the other 36 train video files.
           Never used for development (fourth test set, preregistered).

grasp      GraSP 1 fps release (robot-assisted radical prostatectomy, 13 cases at 1 fps, instrument masks every
           35 s, classes 1-7 as in the release: bipolar forceps, prograsp forceps, large needle driver, monopolar
           curved scissors, suction instrument, clip applier, laparoscopic grasper). Each case is cut into
           GRASP_SEGMENT-frame segments (whole videos are too long to hold in memory); a segment starts at its first
           annotated frame showing an instrument and is dropped with fewer than 40 frames left. Split: the official
           train cases (development) or test cases (confirmation, read once after the preregistration is locked);
           split train_gt / test_gt keeps only the annotated frames of each segment (for feature and detector caches).
cholectrack20  CholecTrack20 (laparoscopic cholecystectomy, tool boxes at 1 fps; classes 1-7: grasper, bipolar, hook,
           scissors, clipper, irrigator, specimen bag), cut into segments like GraSP. Every fifth annotated frame is
           scored, against masks that SAM3 draws from the ground-truth boxes. Split: official training and validation
           videos except VID30 (development) or the official test videos that do not occur in CholecSeg8k (confirmation).

cis        CholecInstanceSeg (laparoscopic cholecystectomy, instance polygons at 1 fps from the first to the last second,
           including frames without an instrument; classes 1-7: grasper, bipolar, hook, scissors, clipper, irrigator, snare),
           the 15 fully annotated surgeries, cut into segments like GraSP and scored on every fifth frame.
cat        Cataract-1K (cataract surgery, polygons on one frame in five seconds; classes 1-9: knife, gauge, spatula,
           cystotome, phacoemulsification tip, irrigation-aspiration, lens injector, capsulorhexis forceps, Katena forceps),
           tracked at 1 fps. The first ten case numbers are the training surgeries, the other twenty the test.
           Both are prepared with scripts/sprint3/prepare_january.py.

ev17test   EndoVis 2017 test release in the same format (tags ds1-ds10), for confirmation runs.

Each sequence dict has seq_tag, dataset_id (int), frame_files, frame_ids,
init_frame_id and gt(frame_id, H, W) -> HxW uint8 type map (or None).
"""
import os
import re
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

EV17_TRAIN_TYPES = [("Bipolar_Forceps", 1), ("Prograsp_Forceps", 2), ("Large_Needle_Driver", 3),
                    ("Vessel_Sealer", 4), ("Grasping_Retractor", 5),
                    ("Monopolar_Curved_Scissors", 6), ("Other", 7)]
CHOLEC_DEV_VIDEOS = {"video12", "video17", "video18", "video20", "video24"}
CHOLEC_IDS = {31: 1, 32: 2}


def _resize(m, H, W):
    return m if m.shape == (H, W) else cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)


def ev17_train_sequences(root: str) -> List[Dict]:
    root = Path(root)
    out = []
    for ds in range(1, 9):
        part = "instrument_1_4_training" if ds <= 4 else "instrument_5_8_training"
        base = root / part / f"instrument_dataset_{ds}"
        frames = sorted(base.glob("left_frames/frame*.png"), key=lambda p: int(p.stem[5:]))
        folders = []
        for d in sorted((base / "ground_truth").iterdir()):
            t = [tid for key, tid in EV17_TRAIN_TYPES if key.lower() in d.name.lower()]
            if not d.is_dir() or not t:
                raise ValueError(f"unmapped label folder {d}")
            folders.append((d, t[0]))

        def gt(fid, H, W, folders=folders):
            m = np.zeros((H, W), np.uint8)
            found = False
            for d, tid in folders:
                p = d / f"frame{fid:03d}.png"
                if p.exists():
                    found = True
                    b = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    m[_resize(b, H, W) > 0] = tid
            return m if found else None
        ids = [int(p.stem[5:]) for p in frames]
        out.append({"seq_tag": f"tr{ds}", "dataset_id": 100 + ds, "frame_files": [str(p) for p in frames],
                    "frame_ids": ids, "init_frame_id": ids[0], "gt": gt})
    return out


def ev17_test_sequences(root: str) -> List[Dict]:
    from src.data.endovis17 import get_test_sequences, load_gt_mask
    return [{"seq_tag": f"ds{s['dataset_id']}", "dataset_id": s["dataset_id"], "frame_files": s["frame_files"],
             "frame_ids": s["frame_ids"], "init_frame_id": s["init_frame_id"],
             "gt": (lambda d: lambda fid, H, W: load_gt_mask(d, fid, H, W))(s["gt_dir"])}
            for s in get_test_sequences(root)]


def cholec_sequences(root: str, split: str = "all", merge: bool = True) -> List[Dict]:
    """merge=True joins temporally contiguous clips of a video (clip k+1 starts
    80 frames after clip k) into one sequence; 80-frame clips are too short for
    memory retention to matter."""
    root = Path(root)
    groups = []
    for video_dir in sorted(p for p in root.glob("video*") if p.is_dir()):
        video = video_dir.name
        if (split == "dev" and video not in CHOLEC_DEV_VIDEOS) or (split == "test" and video in CHOLEC_DEV_VIDEOS):
            continue
        clips = sorted((p for p in video_dir.glob(f"{video}_*") if p.is_dir()), key=lambda p: int(p.name.rsplit("_", 1)[1]))
        for c in clips:
            start = int(c.name.rsplit("_", 1)[1])
            if merge and groups and groups[-1][0] == video and groups[-1][2] + 80 == start:
                groups[-1][1].append(c)
                groups[-1][2] = start
            else:
                groups.append([video, [c], start])
    out = []
    for i, (video, clips, _) in enumerate(groups):
        frames, owner = [], {}
        for c in clips:
            fs = sorted(c.glob("frame_*_endo.png"), key=lambda p: int(re.search(r"frame_(\d+)_", p.name).group(1)))
            for f in fs:
                fid = int(re.search(r"frame_(\d+)_", f.name).group(1))
                frames.append((fid, f))
                owner[fid] = c
        ids = [fid for fid, _ in frames]
        assert ids == sorted(ids) and len(set(ids)) == len(ids), clips

        def gt(fid, H, W, owner=owner):
            c = owner.get(fid)
            p = None if c is None else c / f"frame_{fid}_endo_watershed_mask.png"
            if p is None or not p.exists():
                return None
            w = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            m = np.zeros(w.shape, np.uint8)
            for v, cl in CHOLEC_IDS.items():
                m[w == v] = cl
            return _resize(m, H, W)
        H, W = cv2.imread(str(frames[0][1])).shape[:2]
        # start at the first frame showing an instrument (needed to initialize)
        k = next((j for j, fid in enumerate(ids) if (lambda m: m is not None and m.any())(gt(fid, H, W))), None)
        if k is None or len(ids) - k < 40:
            continue
        frames, ids = frames[k:], ids[k:]
        out.append({"seq_tag": f"{video}_{ids[0]:05d}", "dataset_id": 1000 + i,
                    "frame_files": [str(f) for _, f in frames],
                    "frame_ids": ids, "init_frame_id": ids[0], "gt": gt, "n_clips": len(clips)})
    return out


SAR_IDS = {1: 1, 2: 1, 3: 1, 6: 2, 7: 3}
SAR_TEST_VIDEOS = {f"video_{i}" for i in range(41, 51)}
SAR_DEV_VIDEOS = {f"video_{i:02d}" for i in range(4, 41, 4)}


def sarrarp_sequences(root: str, split: str = "all") -> List[Dict]:
    root = Path(root)
    out = []
    videos = sorted((p for p in root.glob("video_*") if (p / "DONE").exists()),
                    key=lambda p: [int(x) for x in p.name[6:].split("_")])
    for i, vdir in enumerate(videos):
        test = vdir.name in SAR_TEST_VIDEOS
        if (split == "test" and not test) or (split in ("train", "explore") and test) or \
                (split == "dev" and vdir.name not in SAR_DEV_VIDEOS) or \
                (split == "explore" and vdir.name in SAR_DEV_VIDEOS):
            continue
        ids = sorted(int(p.stem) for p in (vdir / "segmentation").glob("*.png"))

        def gt(fid, H, W, vdir=vdir):
            p = vdir / "segmentation" / f"{fid:09d}.png"
            if not p.exists():
                return None
            w = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            m = np.zeros(w.shape, np.uint8)
            for v, cl in SAR_IDS.items():
                m[w == v] = cl
            return _resize(m, H, W)
        k = next((j for j, fid in enumerate(ids) if gt(fid, 1080, 1920).any()), None)
        if k is None or len(ids) - k < 40:
            continue
        ids = ids[k:]
        out.append({"seq_tag": vdir.name, "dataset_id": 2000 + i,
                    "frame_files": [str(vdir / "frames" / f"{fid:09d}.png") for fid in ids],
                    "frame_ids": ids, "init_frame_id": ids[0], "gt": gt})
    return out


GRASP_TEST_CASES = {"CASE041", "CASE047", "CASE050", "CASE051", "CASE053"}
GRASP_REHEARSAL_CASES = {"CASE021"}
GRASP_REHEARSAL_STRIDE = 5
GRASP_SEGMENT = 600
CT20_TEST_VIDEOS = {"VID06", "VID07", "VID39", "VID92", "VID111"}
CT20_CHOLECSEG8K_VIDEOS = {"VID01", "VID12", "VID25"}
CT20_REHEARSAL_VIDEOS = {"VID110"}
CIS_TEST_VIDEOS = {"VID14", "VID15", "VID22", "VID29"}
CIS_REHEARSAL_VIDEOS = {"VID23"}
CAT_TEST_CASES = {f"CASE{n}" for n in (5072, 5104, 5180, 5299, 5300, 5301, 5303, 5304, 5305, 5309, 5315, 5316, 5317, 5319,
                                       5325, 5329, 5334, 5335, 5340, 5353)}
CAT_REHEARSAL_CASES = {"CASE5057"}


def _grasp_cases(split):
    """"test" stays closed until GRASP_LOCKED_PREREG names the locked preregistration; "dry" is a training surgery that
    stands in for the test set when the confirmation code is rehearsed."""
    name = split.split("_")[0]
    if name == "test" and not Path(os.environ.get("GRASP_LOCKED_PREREG", "/nonexistent")).is_file():
        raise RuntimeError("GraSP test set is closed until the preregistration is locked")
    return {"test": lambda c: c in GRASP_TEST_CASES, "dry": lambda c: c in GRASP_REHEARSAL_CASES}.get(
        name, lambda c: c not in GRASP_TEST_CASES)


def _ct20_videos(split):
    name = split.split("_")[0]
    if name == "test" and not Path(os.environ.get("CT20_LOCKED_PREREG", "/nonexistent")).is_file():
        raise RuntimeError("CholecTrack20 test set is closed until the preregistration is locked")
    return {"test": lambda v: v in CT20_TEST_VIDEOS, "dry": lambda v: v in CT20_REHEARSAL_VIDEOS}.get(
        name, lambda v: v not in CT20_TEST_VIDEOS | CT20_CHOLECSEG8K_VIDEOS)


def january_lock_present():
    return Path(os.environ.get("JANUARY_LOCKED_PREREG", "/nonexistent")).is_file()


def _january_cases(split, test, rehearsal):
    name = split.split("_")[0]
    if name == "test" and not january_lock_present():
        raise RuntimeError("the test surgeries are closed until the preregistration is locked")
    return {"test": lambda c: c in test, "dry": lambda c: c in rehearsal}.get(name, lambda c: c not in test)


def cholecinstance_sequences(root: str, split: str = "train") -> List[Dict]:
    return _segments(root, "VID*", _january_cases(split, CIS_TEST_VIDEOS, CIS_REHEARSAL_VIDEOS), split.endswith("_gt"), 9000)


def cataract_sequences(root: str, split: str = "train") -> List[Dict]:
    return _segments(root, "CASE*", _january_cases(split, CAT_TEST_CASES, CAT_REHEARSAL_CASES), split.endswith("_gt"), 12000)


def cholectrack_sequences(root: str, split: str = "train") -> List[Dict]:
    """Prepared by scripts/sprint3/prepare_cholectrack20.py."""
    return _segments(root, "VID*", _ct20_videos(split), split.endswith("_gt"), 6000)


def grasp_sequences(root: str, split: str = "train") -> List[Dict]:
    out = _segments(root, "CASE*", _grasp_cases(split), split.endswith("_gt"), 3000)
    return out[::GRASP_REHEARSAL_STRIDE] if split.startswith("dry") else out


def _segments(root, pattern, in_split, gt_only, first_id):
    root = Path(root)
    out = []
    for i, case in enumerate(sorted(p.name for p in (root / "frames").glob(pattern))):
        if not in_split(case):
            continue
        frames = sorted(int(p.stem) for p in (root / "frames" / case).glob("*.jpg"))
        masks = root / "annotations" / "segmentations" / case

        def gt(fid, H, W, masks=masks):
            p = masks / f"{fid:05d}.png"
            if not p.exists():
                return None
            return _resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), H, W)
        for k in range(0, len(frames), GRASP_SEGMENT):
            ids = frames[k:k + GRASP_SEGMENT]
            start = next((j for j, fid in enumerate(ids) if (masks / f"{fid:05d}.png").exists()
                          and gt(fid, 800, 1280).any()), None)
            if start is None or len(ids) - start < 40:
                continue
            ids = ids[start:]
            if gt_only:
                ids = [fid for fid in ids if (masks / f"{fid:05d}.png").exists()]
            out.append({"seq_tag": f"{case}_s{k // GRASP_SEGMENT:02d}", "dataset_id": first_id + 100 * i + k // GRASP_SEGMENT,
                        "frame_files": [str(root / "frames" / case / f"{fid:05d}.jpg") for fid in ids],
                        "frame_ids": ids, "init_frame_id": ids[0], "gt": gt})
    return out


def extract_class_masks(type_mask: np.ndarray) -> Dict[int, np.ndarray]:
    return {c: (type_mask == c).astype(np.uint8) for c in range(1, 10) if (type_mask == c).any()}
