# Protocol: confirmation on CholecInstanceSeg and Cataract-1K (English translation)

Translation of `prereg_january_locked.md`. The Chinese file is the locked one (SHA-256 `a67d6685…50ecdcf4`). Part 1 was
written on 2026-12-25, before either data set was opened.

Decision of 2026-12-25: we do not wait for access to PhaKIR and run as soon as the data are downloaded. **The method is
therefore frozen from now on** (originally planned for 3 January). No method is added and no setting is changed after this.

The lock has two steps:
1. **This file (now)**: method, split, metrics, decision rule. Once written, only part 2 may be added.
2. **Part 2 (after the training surgeries have been opened and the rehearsal has passed, before the test surgeries are
   opened)**: code fingerprints, training readings, number of segments, class mapping. Part 1 may not be changed.

Seen when this was written: the surgery numbers and file list of CholecInstanceSeg; the paper, description page and file
names of Cataract-1K. No image, annotation or prediction had been seen.

## Question

On surgeries never used before, does SAM3 with the output gate judge better than SAM3 whether an instrument is present,
without withdrawing too many correct masks?

This is the one main comparison for the reviewers. On GraSP and CholecTrack20, "SAM3 + gate" was chosen as the main method
after the results had been seen. This is its first confirmation as the main method.

## Data

**Primary test: CholecInstanceSeg (laparoscopic cholecystectomy, one frame per second, annotated from start to end)**
- Test: VID14, VID15, VID22, VID29, 7652 frames in all. They are not among the 17 surgeries of CholecSeg8k or the 20 of CholecTrack20.
- Training labels: the other 11 fully annotated surgeries (VID01, 12, 18, 23, 25, 26, 27, 35, 43, 48, 52). Some of them
  appeared in earlier development sets; they are used for training only, and this is stated.
- Seven instrument classes; several instruments of one class form one object. Frames without instruments are tracked and
  scored too (which was not possible on CholecTrack20).

**Secondary test: Cataract-1K (cataract surgery, 30 operations, one annotated frame every 5 seconds, 9 instrument classes)**
- Ordered by case number, the first 10 operations give the training labels and the last 20 are the test.
- Frames are extracted from the original videos at one per second for tracking; only annotated frames are scored. Blurred
  frames removed by the authors are not scored. Iris, pupil and lens count as background.
- Another specialty, microscope images and thin instruments show how far the method carries. **The result is reported
  either way and does not affect the decision on the primary test.**

**Rules for both sets**
- Segments of 600 frames (10 minutes); a remainder shorter than 40 frames is dropped. Each segment starts at its first
  annotated frame that shows an instrument.
- First appearances, training of the linear layer and scoring use one frame every 5 seconds, as on CholecTrack20; tracking runs on every frame.
- Each class is prompted once, with the ground-truth mask, at its first appearance.
- If a test surgery, a segment or a prediction is missing, no decision is made.

## Method (identical to "SAM3 + gate" in the GraSP and CholecTrack20 tests, except for overlaps)

- Frozen SAM3, one tracker per class.
- Gate: mean feature inside the mask → one linear layer → the mask is not shown if the probability is below h. The gate
  (h, o) is chosen by leaving out one training surgery at a time: +1 for a withdrawn wrong mask, −8 for a withdrawn correct
  one. Grid and code are unchanged; "withdraw nothing" may be chosen.
- **Overlapping pixels go to the class with the higher presence score**, for SAM3 with and without the gate. The earlier
  registered tests gave them to the higher class number, which handicaps SAM3.

## Metrics

- **Primary: presence balanced accuracy (BA).** A class counts only with at least 20 frames present and 20 frames absent.
- **False withdrawal rate (FWR)**: of the masks SAM3 has right (same overlap rule, IoU ≥ 0.5), the share no longer shown with the gate.
- **Challenge IoU**: only classes that are present.
- Intervals: 95%, from 10000 resamplings of the surgeries.

## Decision (separately for each set, no pooling)

SAM3 with the gate minus SAM3; "confirmed" only if all four hold:

| | CholecInstanceSeg (4) | Cataract-1K (20) |
|---|---|---|
| BA gain | ≥ 0.05, lower bound > 0 | ≥ 0.05, lower bound > 0 |
| Direction | all 4 surgeries improve | at least 15 improve |
| FWR | ≤ 5% | ≤ 5% |
| Challenge IoU | not lower by more than 0.5 | not lower by more than 0.5 |

With 4 surgeries the smallest one-sided p of a sign-flip test is 1/16. Passing the primary test therefore only means "it
held on another 4 new surgeries" and is not strong evidence on its own.

## Descriptive only, not part of the decision

- ReMeDI memory, and ReMeDI memory + gate.
- The gate with fixed h = 0.1; the gate with a single labelled surgery (mean of 3 draws, h = 0.1).
- SAM3's own score as a gate; withdrawing as many masks at random.
- IoU of each instrument (masks of absent instruments count as errors); the older rule that overlaps go to the higher class number.
- Tracking the 4 CholecInstanceSeg surgeries as a whole with one prompt per class: BA, FWR, longest continuous false mask;
  frames without instruments are listed separately.

## Rules for the run

- First write the code, check the alignment and rehearse everything on training surgeries, then lock the code fingerprints.
  Test surgeries are neither unpacked nor opened before that.
- Each test runs once. Only a technical failure before the decision (lost connection, memory, disk) allows a complete rerun
  with the same code, and the reason is recorded.
- BA, FWR and IoU in the logs are not looked at before the decision.
- Whatever the training readings are, method and decision rule stay, and the test is run.
- A failure is reported in the paper and the reply as well, beside GraSP and CholecTrack20.
- PhaKIR: if access is granted by 2027-01-08, a separate protocol with the same method and decision rule is written; if later, it is not part of this revision.

## Part 2 (completed 2026-12-26; only training surgeries had been opened; time of the lock and fingerprints at the end)

**Differences from part 1**
- Split, method, metrics and decision rule are unchanged.
- Part 1 says "iris as background"; in the released annotations this class is called Cornea, and there is no separate
  iris. Cornea, pupil and lens count as background.
- Part 1 allows a complete rerun after a technical failure but does not say what happens if the preparation fails; this is added under "Code and execution".
- In each cataract operation the 1st and 2nd annotated images both show the start of the video and are almost identical. They are not used; scoring starts with the 3rd.

**CholecInstanceSeg**
- Classes: grasper 1, bipolar 2, hook 3, scissors 4, clipper 5, irrigator 6, snare 7.
- Frame numbers are seconds, starting at 0 without gaps. The 4 test surgeries must have exactly 1709, 2059, 1533 and 2351 frames.
- The frames at seconds 0, 5, 10, … are used for first appearances and scoring.
- Where polygons overlap, the smaller one lies on top.
- By the rules there should be 14 segments. There can be fewer only if a segment shows no instrument or has fewer than 40
  frames left from its first instrument on; this follows from the rules and does not count as missing data.

**Cataract-1K**
- Classes: knife (both kinds merged) 1, gauge 2, spatula 3, capsulorhexis cystotome 4, phacoemulsification tip 5,
  irrigation-aspiration tip 6, lens injector 7, capsulorhexis forceps 8, Katena forceps 9. Cornea, pupil and lens are background.
- Training: 5013, 5014, 5015, 5016, 5017, 5032, 5051, 5057, 5058, 5063. The other 20 cases are the test.
- Annotated image i corresponds to second 5i − 10.5 of the video. This was found by matching the 690 training images, all
  within 0 to 2 frames. Tracking uses the frames at seconds 0.5, 1.5, 2.5, …
- For an annotated second, the frame most similar to the annotated image is taken from 6 frames before to 9 frames after
  the expected time (60 frames per second; within 0 to 2 frames on the training operations). If the similarity is below 0.999, the script stops and the preparation has failed.
- Images are enlarged from 512×384 to the 1024×768 of the annotations.

**Use of the training labels (as before)**
- Background examples are the false alarms of SAM3's text detector on the training surgeries; the conversion of the detection score (`double_presence.py`) is unchanged.
- Detection prompts. Cholecystectomy: surgical instrument, grasper, bipolar forceps, L-hook electrode, surgical scissors,
  clip applier, irrigator, snare. Cataract: surgical instrument, surgical knife, gauge, spatula, capsulorhexis cystotome,
  phacoemulsification tip, irrigation-aspiration tip, lens injector, capsulorhexis forceps, katena forceps.
- The detector is not run on test surgeries.

**Descriptive arms**
- One labelled surgery: 3 training surgeries drawn with random seed 0, one fit for each.
- ReMeDI + gate uses the fixed h = 0.1, as on the development sets.
- SAM3's own score as a gate: the threshold is chosen on all training surgeries, in the same way as before.
- Random withdrawal: as many masks as the gate withdraws, per surgery and class, 20 seeds.
- Random starts: the linear layer starts from random values. The decision uses seed 0 (as the scripts of the GraSP and
  CholecTrack20 confirmations did). After the decision it is refitted with seeds 1 to 5, with unchanged thresholds, and the range is reported.
- These arms and ReMeDI are scored only after the decision has been written.

**Code and execution**
- `january_test.sh` runs in stages: preparation → tracking → decision → ReMeDI → description → whole surgeries. Each stage
  first checks the code fingerprints; a stage that has run cannot run again; without the locked file the test surgeries cannot be opened.
- Only `confirm_january.py verdict` writes the decision.
- If a stage fails because of connection, memory or disk before the decision is written: delete all outputs of this test, run everything again with the same code, record the reason.
- If the preparation fails (an unregistered class name, annotated image and video do not match, different numbers of images
  and annotations): no tracking. If the files themselves prove a problem of format or matching, only the preparation is
  changed, the change is recorded, and the preparation is repeated. If not, the test is recorded as "could not be carried out". Surgeries are not removed in order to continue.
- After the decision, a failed descriptive stage may be repaired and repeated; the reason is recorded and its incomplete output deleted first. The decision is not recomputed.
- When code is changed under the two rules above, only the line of the changed file is replaced in the list of
  fingerprints, and old and new fingerprints go into the appendix of this file. To repeat the preparation, only its status record is cleared. If the fingerprint of any other file changes, the test script refuses to run.
- Besides the code, these have fingerprints that are checked before each stage: SAM3's source code and weights, images and
  annotations of the training surgeries, the tracks and features used for training, and this file after the lock. The fingerprint of the list `january_inputs_sha256.txt` itself is given in the commit message.
- If BA cannot be computed for a surgery (no class is both present and absent), it counts as "not improved" for the direction.
- The number of classes is fixed at 7 (cholecystectomy) and 9 (cataract): if a test shows an instrument that no training
  surgery shows, the linear layer can still score it, from the prompt at its first appearance.

**Rehearsal**: VID23 and CASE5057 were run through the whole procedure as if they were test surgeries. The result had to equal, pixel by pixel, the same fold of the leave-one-surgery-out run on the training set.
- Cataract: passed at once. Same threshold; all 348 tracked frames and 70 scored frames identical.
- Cholecystectomy: **did not pass at first**. Same threshold, but 1 of 328 scored frames differed (second 1280 of VID23): the probability of the bipolar forceps was 0.1006 in one run and 0.0975 in the other, with a threshold of 0.1.
- Cause: the training script did not fix the random start of the linear layer, while the decision script uses seed 0. The
  fit stops after at most 300 steps, so another start gives slightly different weights. Features and first appearances were identical.
- Action: the code of the method and the decision was not touched. The checking script now also fits the training fold
  from seed 0. After that the weights were identical bit by bit and the masks pixel by pixel on both sets (cholecystectomy 1636 and 328 frames, cataract 348 and 70).
- Effect of the seed: with seeds 1 to 5 on the training sets, BA changes by at most 0.0002 (cholecystectomy) and 0 (cataract).
- Whole surgeries: VID23 was tracked from start to end in one go (1636 frames, one prompt per class); tracking and scoring finished normally.

**Training readings** (one surgery left out at a time; same overlap rule for both; only to check the procedure, not a test result)

| | Cholecystectomy, 11: SAM3 | with gate | Cataract, 10: SAM3 | with gate |
|---|---|---|---|---|
| BA | 0.776 | 0.914 | 0.704 | 0.926 |
| BA gain | | +0.138 [0.111, 0.164], 11/11 | | +0.223 [0.171, 0.271], 10/10 |
| Challenge IoU | 65.8 | 72.3 | 47.2 | 70.4 |
| FWR | 0.1% | 3.2% | 0.0% | 3.1% |

- Thresholds: h was 0.05 or 0.1 in the cholecystectomy folds and 0.1 or 0.2 in the cataract folds; only the fold of CASE5057 also used o = 0.5.
- Baseline of the FWR: without the gate SAM3 already has 0.1% on cholecystectomy, because some correct masks cover less than
  0.1% of the image and do not count as shown. The decision uses the registered definition and does not subtract this (slightly to the gate's disadvantage). On cataract it is 0.
- **Risk stated beforehand**: the FWR differs greatly between surgeries. On cholecystectomy it is 15.0% for VID23 and 6.2%
  for VID35 and at most 3.8% for the other 9; on cataract 14.3% for CASE5032, 7.0% for CASE5058 and at most 4.7% for the
  others. With only 4 test cholecystectomies, one such surgery could bring the total above 5%. The method is frozen and is not adjusted for this.

**Blind review**: one round by a Claude subagent (Codex was not used), 12 points, 4 of them blocking, all fixed:
- When choosing the threshold, the decision step weighted wrong and correct withdrawals with a cost of 3 instead of the registered 8. It is now fixed at 8 and written into the decision file.
- The ReMeDI arm lacked a merging step; the descriptive stage would have failed.
- An error occurred if the training surgeries lacked the instrument with the highest class number.
- It was not written down what happens if the preparation fails.
- Minor: no error when a file could not be written, black images could pass the matching, the shape of the annotations was
  not checked, the random seed was not reset before choosing the threshold, the rehearsal did not use the test script
  itself. All changed. A second round found nothing blocking. The training surgeries were converted again with the changed code and were identical byte by byte.
- Three changes after the review were not reviewed again: the list of fingerprints skips macOS metadata files; the checking
  script fixes the seed; the descriptive arm "random starts" was added (all other descriptive outputs were identical byte by byte before and after).

**Time of the lock and code fingerprints**
- Locked: 2026-12-26 05:27:29. No image, annotation or prediction of the test surgeries of either set had been opened.
- Code: `scripts/sprint3/january_code_sha256.txt` (148 files); SHA-256 of the list: `95acbf49bf130c6d88f1038d29bdcd3a5b435284ec34ead089103899f4dd9614`.
- Inputs: `january_inputs_sha256.txt` on the server, created after this file was in place; its SHA-256 is recorded in `prereg_january.sha256`.
