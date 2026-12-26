"""The reference implementation against the code that produced the paper's results (../revision)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REVISION = Path(__file__).resolve().parents[1] / "revision"
sys.path[:0] = [str(Path(__file__).parent), str(REVISION / "scripts/sprint3"), str(REVISION / "scripts"), str(REVISION)]

import assign_p1
import export_heads
import output_gate as gate
from gate_then_fuse import fuse_frame
from reassign_offline import pooled

INSTRUMENTS = 4


@pytest.fixture
def labelled():
    random = np.random.default_rng(1)
    centres = random.normal(size=(1 + INSTRUMENTS, 256))
    classes = random.integers(0, 1 + INSTRUMENTS, 300).tolist()
    descriptors = [centres[c] + random.normal(size=256) for c in classes]
    return centres, [(d / np.linalg.norm(d)).astype(np.float32) for d in descriptors], classes


def test_descriptor_matches():
    random = np.random.default_rng(2)
    features, mask = random.normal(size=(256, 72, 72)).astype(np.float32), np.zeros((480, 854), bool)
    mask[100:220, 300:500] = True
    assert np.array_equal(gate.mask_descriptor(features, mask), pooled(features, mask))


def test_refitted_layers_and_probabilities_match(labelled):
    centres, descriptors, classes = labelled
    unit = {c: (centres[c] / np.linalg.norm(centres[c])).astype(np.float32) for c in (1, 2, 3)}
    first = {2: (0, unit[2]), 1: (0, unit[1]), 3: (40, unit[3])}
    g = gate.OutputGate(descriptors, classes, INSTRUMENTS)
    for start, new in ((0, (2, 1)), (40, (3,))):
        g.add_prompts({c: unit[c] for c in new})
        torch.manual_seed(0)
        known = {c: v for c, v in first.items() if v[0] <= start}
        x = descriptors + [d for _, d in known.values() for _ in range(20)]
        y = classes + [c for c in known for _ in range(20)]
        layer = assign_p1.fit(x, y, 1 + INSTRUMENTS)
        assert np.array_equal(g.weight, layer.weight.detach().numpy())
        head = object.__new__(export_heads.CausalHead)
        head.start, head.w, head.b = np.array([start]), g.weight[None], g.bias[None]
        head.seen = np.isin(np.arange(1 + INSTRUMENTS), [0, *known])[None]
        assert np.allclose(g.probabilities(descriptors[0]), head.probabilities(descriptors[0], start), atol=1e-7)


def test_overlaps_match():
    random = np.random.default_rng(3)
    shape = (60, 80)
    masks = {c: random.random(shape) < 0.5 for c in (1, 2, 3)}
    scores = {1: gate.presence_score(0.4), 2: gate.presence_score(3.0), 3: gate.presence_score(-1.0)}
    segment = {"mask_shape": shape, "candidates": {0: {c: (np.packbits(masks[c]), scores[c]) for c in masks}}}
    for hidden in (set(), {2}, {1, 2, 3}):
        assert np.array_equal(gate.label_map(masks, scores, set(masks) - hidden, shape), fuse_frame(segment, {"fid": 0}, hidden))


def test_gate_hides_what_does_not_look_like_its_class(labelled):
    centres, descriptors, classes = labelled
    g = gate.OutputGate(descriptors, classes, INSTRUMENTS)
    g.add_prompts({c: centres[c] / np.linalg.norm(centres[c]) for c in (1, 2)})
    mask, looks_like_two = np.ones((100, 100), bool), np.broadcast_to(centres[2][:, None, None], (256, 20, 20))
    assert g.shows(2, mask, looks_like_two)
    assert not g.shows(1, mask, looks_like_two)
