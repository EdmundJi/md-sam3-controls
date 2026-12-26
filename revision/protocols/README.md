# Protocols

Written in Chinese and kept as they were. [`prereg_january_locked_en.md`](prereg_january_locked_en.md) is an English
translation of the one behind the main result. Times are Beijing time.

They are our own dated files, not entries in a public registry, and none was committed to version control before its test
was run. The dates and fingerprints come from our records.

| File | Written or locked | Test | Primary method | Outcome |
|---|---|---|---|---|
| `prereg_gate.md` | 2026-12-20 02:30 | test videos of EndoVis 2017, CholecSeg8k, SAR-RARP50 | an earlier output gate | inconclusive (S11) |
| `prereg_grasp_snapshot_2108.md` | 2026-12-22 21:08, a draft that was not locked | GraSP, 5 surgeries | the label-free rule A was run under it | see next row |
| `prereg_grasp_locked.md` | 2026-12-23 00:33 | GraSP, 5 surgeries | gate + memory rule (`VM50Q`); separately rule A | both passed |
| `prereg_ct20_locked.md` | 2026-12-23 13:28 | CholecTrack20, 5 surgeries | gate + memory rule, unchanged; separately rule A | both failed: 6.0% and 6.1% of the correct masks withdrawn, limit 5% |
| `prereg_january_part1_locked.md` | 2026-12-25 23:48 | CholecInstanceSeg, 4; Cataract-1K, 20 | SAM3 + gate | method, split, metrics and decision rule, before any data were opened |
| `prereg_january_locked.md` | 2026-12-26 05:27 | the same | the same | passed on both |

## Changes after the last lock

The preparation of the cataract test failed twice (2026-12-26, 05:28 to 05:35), before any track or prediction of these
operations existed. By the rule for failed preparations only `prepare_january.py` was changed. The training operations,
converted again, were identical byte by byte, and no operation or image was left out.

1. The annotation files of case 5315 are named `case_53153_01` instead of `case53153_01`, so the case number was read from
   the wrong place.
2. Two annotated images (`case5329_10`, `case5340_19`) fall between two video frames while an instrument moves fast, with a
   similarity of 0.9986 and 0.9855 instead of 0.999. Such an image is now accepted if the best match in the whole video lies
   0 to 2 frames after the expected time.

| `prepare_january.py` | SHA-256 |
|---|---|
| at the lock | `c43e4a1b48fa5b0c001d180e762e1355e1c6936bcb21303e1da31e3e6f7a4e3a` |
| after change 1 | `c73b0de5bee3a967cd9f3c11d184f009eb59f383044577370abba54b3ef97692` |
| after change 2, in this repository | `3a639138bd7a8010f2e40991b4d8e195e2a4b886a9b6b5ccd0e8c9e96c9f9b2f` |

`scripts/sprint3/january_code_sha256.txt` contains the last line. With the first one in its place, the list has the
fingerprint `95acbf49…` named in the protocol.

## Older lists

`confirm_code_sha256.txt` and `ct20_code_sha256.txt` list the code of the first two tests. Some of those files were
extended later for new data sets, so not all of them match the versions in this repository.
