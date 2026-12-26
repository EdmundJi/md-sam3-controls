# When should SAM3 forget, and when should it stay silent?

Code, locked protocols and all readings for the IPCAI 2027 paper (submitted as *"When should SAM3 forget? Rate-matched
controls and a two-path tracker for surgical instrument segmentation"*).

SAM3 often keeps drawing a surgical instrument after it has left the view. The paper asks whether to change what the
tracker **remembers** or what it **shows**.

* **Remember.** Rules that delete unreliable frames from memory, against controls that delete as many frames at random or
  with the same gaps. Code and results of the first submission: [`MEMORY_RULES.md`](MEMORY_RULES.md). The paper no longer
  recommends the two-path tracker described there.
* **Show.** An output gate: one linear layer on features SAM3 has already computed judges every mask before it is shown.
  It is fitted on labelled surgeries of the same procedure; SAM3 stays frozen.

| Test set, opened once | Presence balanced accuracy, SAM3 → SAM3 + gate | Better in | Correct masks withdrawn |
|---|---|---|---|
| CholecInstanceSeg, 4 cholecystectomies (primary) | 0.804 → 0.904, +0.100 [0.067, 0.133] | 4 of 4 | 2.7% |
| Cataract-1K, 20 cataract operations (secondary) | 0.756 → 0.950, +0.194 [0.162, 0.228] | 20 of 20 | 3.0% |

In two earlier tests the registered method was the gate combined with a memory rule. It passed on GraSP and failed on
CholecTrack20, where it withdrew 6.0% of the correct masks (limit 5%).

## Use the gate

[`output_gate/output_gate.py`](output_gate/output_gate.py) is a short reference implementation. It needs numpy, OpenCV and PyTorch.

```python
from output_gate import OutputGate, mask_descriptor

gate = OutputGate(descriptors, classes, n_instruments=7, threshold=0.1)     # labelled surgeries; class 0 = false detections
gate.add_prompts({c: mask_descriptor(features, prompt_mask)})               # whenever class c appears for the first time
visible = gate.shows(c, mask, features)                                     # every later frame
```

`features` is SAM3's coarsest encoder output (256 channels). The frame that carries the prompt is always shown.

## Check the results without a GPU

```bash
python revision/check_locked_files.py            # code and protocols against the recorded fingerprints
python revision/tables/make_r1_tables.py         # supplementary tables from the stored readings
python revision/scripts/shift_controls.py results   # controls with the same gaps (Table 1)
python -m pytest output_gate                     # the reference implementation against the code that was run
```

## Where to find what

`revision/src` and `revision/scripts` are the complete code that produced the CholecInstanceSeg and Cataract-1K results, byte
for byte, including exploratory scripts. It was locked before the test surgeries were opened; one script that prepares the
cataract images was changed after that ([details](revision/protocols/README.md)). Scripts written later are
listed by `check_locked_files.py`. The scripts behind the paper:

| Paper | Code in `revision/` | Readings in `revision/readings/` |
|---|---|---|
| Table 2a, S16: confirmation | `scripts/sprint3/january_test.sh`, `confirm_january.py`, `prepare_january.py`, `whole_january.py` | `readings_20261226/january_*.json` |
| Table 2b: first two tests, fair overlaps | `confirm_fair_baseline.py` | `readings_20261224/fair_baseline_*.json` |
| Table 2c, S11: first two tests | `run_confirm_grasp.sh`, `run_confirm_ct20.sh`, `confirm_grasp.py`, `confirm_family2.py` | `*_verdict.*` |
| Table 3, S12: other trackers and label budgets | `gate_then_fuse.py`, `final_table.py`, `comparators/` | `readings_20261224/` |
| Section 5.5, S12: no labels, or labels from other procedures (added after the confirmation) | `cross_gate.py` | `readings_20261226/cross_gate_*.json` |
| S13, S14: memory rules A–C, ReMeDI-SAM3 | `comparators/run_batch_a_mem_baselines.py`, `remedi_track.py`, `remedi_identity.py` | `readings_20261224/` |
| Section 5.4, S15: whole surgeries, prompts | `whole_surgery_fair.py`, `init_prompts.py`, `init_eval.py` | `readings_20261225/`, `readings_20261223/prompt*` |
| Section 5.6, S15: time | `stream_timing.py`, `january_timing.py`, `refit_overlap_timing.py` | `readings_20261224/timing_exclusive.json`, `readings_20261226/timing_january.json`, `readings_20261226/timing_refit_overlap.json` |

Protocols, with an English version of the last one: [`revision/protocols`](revision/protocols/README.md).

Names in code and file names:

| Name | Meaning |
|---|---|
| `P1` | SAM3, each class prompted at its first appearance |
| `Gate3c8h` | the output gate; a withdrawn correct mask costs 8 when the threshold is chosen |
| `Q50` | rank rule |
| `VM50Q` | rank rule plus: a frame enters memory only if the gate's class probability is at least 0.5 |
| `pods_abs0`, `safe_pods_noq`, `safe_pods_pm` | our memory rules A, B, C |
| `dense_s`, `sasvi_*` | frame-wise head, SASVi-style tracker |
| `_Fused` | overlaps go to the class with the higher presence score, otherwise to the higher class number |

## Run it

1. Install [SAM3-DMS](https://github.com/FudanCVL/SAM3-DMS) at commit `88475d9` and the SAM3 weights. We used Python 3.12,
   PyTorch 2.8.0 and RTX 5090 or RTX PRO 6000 cards.
2. The scripts expect `/workspace/SAM3-DMS`, `/workspace/models/facebook/sam3/sam3.pt`, `/workspace/data` and
   `/workspace/results/ipcai`. The scripts in `comparators/` take their folders as arguments; the defaults are those of our server.
3. Set the paths, then follow the header of each script:

```bash
export MDSAM3_ROOT=$PWD/revision H=$PWD/revision/scripts/sprint3
export PYTHONPATH=/workspace/SAM3-DMS:$MDSAM3_ROOT/scripts:$MDSAM3_ROOT:$H
```

The full snapshot has only been run on our server, not from this repository.

Not included: images, annotations, SAM3 features, predicted masks and weights. EndoVis, CholecSeg8k, SAR-RARP50, GraSP,
CholecTrack20, CholecInstanceSeg and Cataract-1K have to be obtained from their authors.

## Use of AI assistants

Claude wrote the output gate, its tests and evaluation, and the protocols. Gemini, called "agy" in comments and protocols,
wrote `revision/comparators/`. Codex reviewed code and statistics.

## Licence

MIT for our own code. One file is a port under a non-commercial licence; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
