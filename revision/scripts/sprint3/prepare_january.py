"""CholecInstanceSeg ("cis") and Cataract-1K ("cat") in the GraSP directory layout: frames/<CASE>/<frame>.jpg at 1 fps and
annotations/segmentations/<CASE>/<frame>.png, a class label map, for every fifth frame. Instances of one class are merged; where
polygons of two classes overlap, the smaller polygon stays on top.
cis: SOURCE is the folder of the two release archives; frame numbers are the release's seconds.
cat: SOURCE holds videos/ and annotations/; annotated image i >= 3 of a case shows the video at 5i - 10.5 s (images 1 and 2 are both the
first moment and are skipped), so frame k is read at k + 0.5 s and image i belongs to frame 5i - 11. An annotated frame is the
one of the video frames around that moment that matches the annotated picture best; without a match the preparation fails.
usage: python prepare_january.py cis|cat SOURCE OUT CASE [CASE ...]      (test cases need JANUARY_LOCKED_PREREG)
"""
import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from src.data.extra_datasets import CAT_TEST_CASES, CIS_TEST_VIDEOS, january_lock_present

SCORED_EVERY = 5
CIS_CLASSES = {"grasper": 1, "bipolar": 2, "hook": 3, "scissors": 4, "clipper": 5, "irrigator": 6, "snare": 7}
CAT_CLASSES = {"Slit Knife": 1, "Incision Knife": 1, "Gauge": 2, "Spatula": 3, "Capsulorhexis Cystotome": 4, "Phacoemulsification Tip": 5,
               "Irrigation-Aspiration": 6, "Lens Injector": 7, "Capsulorhexis Forceps": 8, "Katena Forceps": 9}
CAT_ANATOMY = {"Lens", "Pupil", "Cornea", "cornea1", "pupil1"}
CIS_TEST_FRAMES = {"VID14": 1709, "VID15": 2059, "VID22": 1533, "VID29": 2351}
CAT_SIZE = (1024, 768)
MIN_MATCH = 0.999
USUAL_OFFSETS = (0, 1, 2)
SEARCH = range(-6, 10)


def label_map(polygons, size):
    label = np.zeros(size[::-1], np.uint8)
    for cls, rings in sorted(polygons, key=lambda p: -cv2.contourArea(np.float32(p[1][0]))):
        cv2.fillPoly(label, [np.round(np.float64(r)).astype(np.int32) for r in rings], cls)
    return label


def folders(out, case):
    frames, masks = Path(out) / "frames" / case, Path(out) / "annotations" / "segmentations" / case
    for d in (frames, masks):
        d.mkdir(parents=True, exist_ok=True)
    return frames, masks


def write(path, image, *options):
    if not cv2.imwrite(str(path), image, *options):
        raise RuntimeError(f"cannot write {path}")


def write_jpeg(path, image):
    write(path, image, [cv2.IMWRITE_JPEG_QUALITY, 95])


def cis_polygon(shape):
    if shape["shape_type"] != "polygon" or len(shape["points"]) < 3:
        raise RuntimeError(f"not a polygon: {shape['label']}")
    return CIS_CLASSES[shape["label"]], [shape["points"]]


def cis_case(source, out, case):
    images = zipfile.ZipFile(Path(source) / "cholecinstance_seg_reference_image_set.zip")
    labels = zipfile.ZipFile(Path(source) / "cholecinstanceseg.zip")
    member = lambda archive, ext: {int(Path(n).stem.rsplit("_", 1)[1]): n for n in archive.namelist() if f"/{case}_t50_full/" in n and n.endswith(ext)}
    pictures, polygons = member(images, ".png"), member(labels, ".json")
    if sorted(pictures) != sorted(polygons) or sorted(pictures) != list(range(len(pictures))):
        raise RuntimeError(f"{case}: images and annotations differ or have gaps")
    if len(pictures) != CIS_TEST_FRAMES.get(case, len(pictures)):
        raise RuntimeError(f"{case}: {len(pictures)} frames")
    frames, masks = folders(out, case)
    shown = 0
    for n in range(len(pictures)):
        image = cv2.imdecode(np.frombuffer(images.read(pictures[n]), np.uint8), cv2.IMREAD_COLOR)
        write_jpeg(frames / f"{n:05d}.jpg", image)
        if n % SCORED_EVERY == 0:
            annotation = json.loads(labels.read(polygons[n]))
            size = (image.shape[1], image.shape[0])
            if annotation.get("imageWidth") and (annotation["imageWidth"], annotation["imageHeight"]) != size:
                raise RuntimeError(f"{case} frame {n}: annotated at another size")
            label = label_map([cis_polygon(s) for s in annotation["shapes"]], size)
            shown += bool(label.any())
            write(masks / f"{n:05d}.png", label)
    return len(pictures), len(range(0, len(pictures), SCORED_EVERY)), shown


def thumbnail(image):
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= small.mean()
    return small / np.linalg.norm(small)


def cat_polygons(annotation):
    for o in annotation["objects"]:
        if o["classTitle"] not in CAT_ANATOMY:
            yield CAT_CLASSES[o["classTitle"]], [o["points"]["exterior"], *o["points"]["interior"]]


def cat_annotations(source, release):
    for path in sorted((Path(source) / "annotations" / release / "ann").glob("*.json")):
        number = int(path.name.split(".")[0].split("_")[-1])
        if number >= 3:
            yield 5 * number - 11, path


def most_alike_frame(source, release, picture):
    video = cv2.VideoCapture(str(Path(source) / "videos" / f"{release}.mp4"))
    alike = []
    while video.grab():
        alike.append(float((thumbnail(video.retrieve()[1]) * picture).sum()))
    return int(np.argmax(np.nan_to_num(alike, nan=-1.0)))


def cat_case(source, out, case):
    release = f"case_{case[4:]}"
    video = cv2.VideoCapture(str(Path(source) / "videos" / f"{release}.mp4"))
    fps, count = video.get(cv2.CAP_PROP_FPS), int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    annotated = dict(cat_annotations(source, release))
    wanted = {round((k + 0.5) * fps) + d: k for k in range(int(count / fps) + 1) for d in (SEARCH if k in annotated else (1,))}
    found = {}
    for position in range(count):
        if not video.grab():
            break
        if position in wanted:
            found.setdefault(wanted[position], []).append(video.retrieve()[1])
    if set(annotated) - set(found):
        raise RuntimeError(f"{case}: annotated images after the end of the video")
    frames, masks = folders(out, case)
    shown = 0
    for k, images in found.items():
        if k in annotated:
            path, annotation = annotated[k], json.loads(annotated[k].read_text())
            if (annotation["size"]["width"], annotation["size"]["height"]) != CAT_SIZE:
                raise RuntimeError(f"{path.name}: annotated at another size")
            picture = thumbnail(cv2.imread(str(path.parents[1] / "img" / path.name[:-5])))
            matches = np.nan_to_num([float((thumbnail(image) * picture).sum()) for image in images], nan=-1.0)
            if not max(matches) >= MIN_MATCH:
                offset, expected = SEARCH[int(np.argmax(matches))], round((k + 0.5) * fps)
                if offset not in USUAL_OFFSETS or most_alike_frame(source, release, picture) != expected + offset:
                    raise RuntimeError(f"{path.name} does not show second {k + 0.5}")
                print(f"{path.name}: taken between two frames, the nearest is {max(matches):.4f} alike", flush=True)
            images = [images[int(np.argmax(matches))]]
            label = label_map(list(cat_polygons(annotation)), CAT_SIZE)
            shown += bool(label.any())
            write(masks / f"{k:05d}.png", label)
        write_jpeg(frames / f"{k:05d}.jpg", cv2.resize(images[0], CAT_SIZE, interpolation=cv2.INTER_CUBIC))
    return len(found), len(annotated), shown


def prepare(task):
    kind, source, out, case = task
    cv2.setNumThreads(1)
    return case, {"cis": cis_case, "cat": cat_case}[kind](source, out, case)


def main():
    kind, source, out, *cases = sys.argv[1:]
    if set(cases) & (CIS_TEST_VIDEOS | CAT_TEST_CASES) and not january_lock_present():
        raise RuntimeError("the test surgeries are closed until the preregistration is locked")
    with Pool(min(len(cases), 12)) as pool:
        for case, (frames, scored, shown) in pool.imap_unordered(prepare, [(kind, source, out, c) for c in cases]):
            print(f"{case}: {frames} frames, {scored} scored, {shown} of them show an instrument", flush=True)
    print("PREPARED", flush=True)


if __name__ == "__main__":
    main()
