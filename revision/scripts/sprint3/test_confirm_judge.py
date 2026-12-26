"""Synthetic cases for the decision code of confirm_grasp.py (the counterexamples of the first code review)."""
import numpy as np
import pytest

import confirm_grasp as C
import presence_ba as P
from export_heads import CausalHead

GOOD_IOU = {C.BASE: 60.0, C.MAIN: 70.0}


def surgeries(true_negatives, absent=10, present=10, n=5):
    return np.array([[[present, 0, true_negatives, absent - true_negatives]]] * n, float)


def tables(main, others, secondary=None):
    return {C.MAIN: main, **{r: others for r in C.CONTROLS}, **{r: others if secondary is None else secondary for r in C.SECONDARY}}


def test_gain_of_exactly_the_margin_counts():
    report = C.judge(tables(surgeries(4), surgeries(3)), 0.0, GOOD_IOU)
    assert report["primary_passed"] and report["secondary_passed"]


def test_gain_below_the_margin_fails():
    assert not C.judge(tables(surgeries(49, 1000), surgeries(0, 1000)), 0.0, GOOD_IOU)["primary_passed"]


def test_undefined_surgery_is_left_out_of_the_sign_flip():
    main, other = surgeries(10), surgeries(0)
    for a in (main, other):
        a[4, 0, 2:] = 0
    test = C.compare(tables(main, other), C.MAIN, C.BASE)
    assert test["positive"] == 4 and test["sign_flip_p"] == 1 / 16


def test_all_five_positive_gives_the_smallest_p():
    assert C.compare(tables(surgeries(10), surgeries(0)), C.MAIN, C.BASE)["sign_flip_p"] == 1 / 32


def test_no_correct_baseline_frame_cannot_pass_the_safety_condition():
    fwr = P.false_withdrawal({("a", 1, 1): ("a", 1, 1, True, False, True)}, {("a", 1, 1): ("a", 1, 1, False, True, True)})
    assert np.isnan(fwr) and not C.judge(tables(surgeries(10), surgeries(0)), fwr, GOOD_IOU)["primary_passed"]


def test_secondary_is_not_computed_after_a_primary_failure():
    report = C.judge(tables(surgeries(3), surgeries(3), surgeries(0)), 0.0, GOOD_IOU)
    assert report["secondary"] == "not tested" and "secondary_tests" not in report


@pytest.mark.parametrize("index, switch", [({f"CASE0{c}_s00": 0 for c in (41, 47, 50, 51)}, None), ({"CASE021_s00": 0}, None)])
def test_missing_surgeries_or_segments_are_refused(index, switch):
    with pytest.raises(RuntimeError):
        C.require_complete("grasptest", index)


def test_subset_switch_is_refused(monkeypatch):
    index = {f"CASE021_s{k:02d}": 0 for k in (0, 5, 10, 15)}
    C.require_complete("graspdry", index)
    monkeypatch.setenv("SEQ_EVERY", "2")
    with pytest.raises(RuntimeError):
        C.require_complete("graspdry", index)


@pytest.mark.parametrize("absent", (*C.CONTROLS, *C.SECONDARY, C.MAIN, *C.DESCRIPTIVE))
def test_verdict_needs_every_reported_run(monkeypatch, tmp_path, absent):
    def rows_of(dataset, root, run, tags, pool):
        if run == f"GRASPte_{absent}":
            raise FileNotFoundError(run)
        return {}

    monkeypatch.setattr(C, "sequence_index", lambda *a: {"CASE041_s00": 0})
    monkeypatch.setattr(C, "require_complete", lambda *a: None)
    monkeypatch.setattr(C, "random_report", lambda gated: tmp_path / "random.json")
    monkeypatch.setattr(C, "evaluate_runs", lambda *a: pytest.fail("a missing run was not noticed"))
    monkeypatch.setattr(C.P, "rows_of", rows_of)
    (tmp_path / "random.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match=f"_{absent}$"):
        C.verdict("grasptest")


def test_gate_and_tracking_loop_read_the_same_head():
    rng = np.random.default_rng(0)
    x = list(rng.normal(size=(60, 8)).astype(np.float32))
    first = {1: (0, x[1]), 2: (5, x[2])}
    starts, heads = C.causal_heads((x, [k % 3 for k in range(60)]), first, 3)
    file = {"a_start": np.array(starts), **{f"a_{n}": np.stack(v) for n, v in zip(("w", "b", "seen"), zip(*heads))}}
    frames = [dict(li=li, dets=[], regions=[dict(desc=d)]) for li, d in enumerate(x)]
    C.score_with_saved_heads(file, dict(tag="a", frames=frames), "final")
    loop = CausalHead(file, "a")
    for f in frames:
        assert np.array_equal(f["regions"][0]["final"], loop.probabilities(f["regions"][0]["desc"], f["li"]))
    assert frames[0]["regions"][0]["final"][2] == 0 and frames[5]["regions"][0]["final"][2] > 0
