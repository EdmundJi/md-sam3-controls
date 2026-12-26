# Third-party code

The MIT licence of this repository covers our own code. These parts follow the work of others:

| File | Source | Licence |
|---|---|---|
| `revision/src/models/sam2long.py` | port of [SAM2Long](https://github.com/Mark12Ding/SAM2Long) to SAM3 | CC BY-NC 4.0; the file is **not** covered by the MIT licence and may not be used commercially |
| `revision/comparators/run_batch_a_faithful_baselines.py` (DAM4SAM functions), `revision/scripts/sprint3/test_dam4sam_port.py` | memory rules of [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM) (commit `aad389b8`), rewritten for SAM3 | Apache 2.0 |
| `revision/comparators/run_sasvi_control*.py` | the re-prompting rule of [SASVi](https://github.com/MECLabTUDA/SASVi), rewritten for SAM3 | CC BY 4.0 |

ReMeDI-SAM3 has no public code; `revision/scripts/sprint3/remedi_*.py` follows the paper.

SAM3, its weights, SAM3-DMS and the data sets are not included. They have their own licences.
